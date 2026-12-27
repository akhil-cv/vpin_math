"""OU-Poisson compound-Poisson model: math foundations (requirement.md §3-7).

Latent state S_t = [X_t, A_t] (directional pressure, log activity), correlated
Ornstein-Uhlenbeck factors. Buy/sell arrival intensities share total rate
exp(A_t) split by logistic(X_t). Trade sizes are positive marks with raw
moments m1=E[M], m2=E[M^2]. Signed volume is compound-Poisson; estimation
uses a Gaussian moment-matched quasi-likelihood (NOT an exact distribution).

Time is kept in one unit everywhere (config `time_unit`, default minutes);
kappa/sigma are per that unit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.special import expit

PARAM_KEYS = ("x_bar", "kappa_x", "sigma_x", "a_bar", "kappa_a", "sigma_a", "rho")

# Nested models (req §15): which state dynamics are switched on.
MODEL_FREE = {
    "M0": (),  # constant states
    "M1": ("x_bar", "kappa_x", "sigma_x", "a_bar"),  # OU X only
    "M2": ("x_bar", "a_bar", "kappa_a", "sigma_a"),  # OU A only
    "M3": PARAM_KEYS[:6],  # independent OUs (rho fixed 0)
    "M4": PARAM_KEYS,  # full correlated OU
}


@dataclass
class OuPoissonConfig:
    """Calibration/filter settings (analogous to the old BetaStateConfig)."""

    calibration_start_day: str = "2022-01-03"
    calibration_end_day: str = "2022-01-07"
    model: str = "M4"
    filter_method: str = "ukf"  # "ukf" (default) or "ekf" benchmark
    time_unit: str = "minutes"  # "minutes" or "seconds"
    m1: float | None = None  # fixed externally from trade-size marks
    m2: float | None = None  # raw second moment (not variance!)
    r_d: float = 0.0  # fixed BVC/measurement variance sensitivity parameter
    r_delta_init: float = 0.10
    c_delta_init: float | None = None  # None -> -mean(log_dt) + a_bar init
    initial: dict[str, Any] = field(default_factory=dict)
    min_observations: int = 100
    maxiter: int = 200
    n_starts: int = 4
    seed: int = 42
    reset_daily: bool = True  # filter re-initialised each symbol-day (locked design choice)
    # Activity anchor: "anchored" fixes c_delta = log(V_target/m1);
    # "free" estimates c_delta jointly with a_bar (legacy behaviour)
    c_delta_mode: str = "free"
    c_delta_fixed: float | None = None
    # Block-anchor forecasts + causal deviation breaches (forecasts.py)
    forecast_steps: tuple[int, ...] = (1, 5, 15)
    forecast_y_col: str = "signed_imbalance"  # normalised imbalance D_hat/volume in [-1, 1]
    forecast_dt_mode: str = "target"  # "target" fixed target duration; actual/median are pseudo-forecasts
    forecast_target_dt: float = 1.0  # fixed ex-ante duration, in time_unit
    forecast_samples: int = 4000
    forecast_seed: int = 1729
    forecast_extreme_threshold: float = 0.8
    breach_quantile: float = 0.90     # causal rolling quantile of |deviation_h{h}|
    breach_window: int = 250
    breach_min_periods: int = 50
    # Optimiser progress prints
    progress: bool = True
    progress_every: int = 10  # print every N optimiser iterations


def logistic_stable(x):
    """p = 1/(1+exp(-x)), numerically stable for large |x|."""
    return expit(np.asarray(x, dtype=float)) if np.ndim(x) else float(expit(float(x)))


def arrival_intensities(X, A):
    """Return (lambda_plus, lambda_minus, p_buy, lambda_total) for states X, A."""
    p = logistic_stable(X)
    total = np.exp(np.clip(np.asarray(A, dtype=float), -50, 50))
    return total * p, total * (1.0 - p), p, total


def compound_poisson_signed_volume_moments(X, A, dt, m1, m2):
    """E[D|S] and Var(D|S): dt*e^A*m1*tanh(X/2), dt*e^A*m2 (req §4.2)."""
    X = np.asarray(X, dtype=float)
    scale = np.asarray(dt, dtype=float) * np.exp(np.clip(np.asarray(A, dtype=float), -50, 50))
    mean = scale * float(m1) * np.tanh(X / 2.0)
    var = scale * float(m2)
    return mean, var


def stationary_covariance(params: Mapping[str, float]) -> np.ndarray:
    """Stationary covariance of the correlated OU pair."""
    kx, ka = float(params["kappa_x"]), float(params["kappa_a"])
    sx, sa, rho = float(params["sigma_x"]), float(params["sigma_a"]), float(params["rho"])
    cxx = sx * sx / (2.0 * kx) if kx > 0 else 0.0
    caa = sa * sa / (2.0 * ka) if ka > 0 else 0.0
    cxa = rho * sx * sa / (kx + ka) if (kx + ka) > 0 else 0.0
    return np.array([[cxx, cxa], [cxa, caa]])


def ou_transition(dt: float, params: Mapping[str, float]):
    """Exact irregular-time OU transition for elapsed dt (req §7, no Euler).

    Returns (phi, mean, Q): state_pred = mean + phi * (state - long-run mean),
    with phi = diag(e^{-kx dt}, e^{-ka dt}) and exact covariance Q built from
    -expm1 for small-dt stability.
    """
    kx, ka = float(params["kappa_x"]), float(params["kappa_a"])
    sx, sa, rho = float(params["sigma_x"]), float(params["sigma_a"]), float(params["rho"])
    dt = float(dt)
    if dt < 0:
        raise ValueError("dt must be non-negative")
    phi_x = np.exp(-kx * dt)
    phi_a = np.exp(-ka * dt)
    phi = np.diag([phi_x, phi_a])
    mean = np.array([float(params["x_bar"]) * (1.0 - phi_x),
                     float(params["a_bar"]) * (1.0 - phi_a)])
    qxx = sx * sx / (2.0 * kx) * (-np.expm1(-2.0 * kx * dt)) if kx > 0 else 0.0
    qaa = sa * sa / (2.0 * ka) * (-np.expm1(-2.0 * ka * dt)) if ka > 0 else 0.0
    if kx + ka > 0:
        qxa = rho * sx * sa / (kx + ka) * (-np.expm1(-(kx + ka) * dt))
    else:
        qxa = 0.0
    Q = np.array([[qxx, qxa], [qxa, qaa]])
    return phi, mean, Q


def half_lives(params: Mapping[str, float]) -> dict[str, float]:
    """Persistence half-lives log(2)/kappa, in the config time unit."""
    out = {}
    for key, name in (("kappa_x", "x"), ("kappa_a", "a")):
        k = float(params[key])
        out[f"half_life_{name}"] = float(np.log(2.0) / k) if k > 0 else float("inf")
    return out


def validate_params(params: Mapping[str, float]) -> None:
    for key in PARAM_KEYS:
        if key not in params or not np.isfinite(float(params[key])):
            raise ValueError(f"Parameter {key!r} missing or non-finite")
    if params["kappa_x"] <= 0 or params["kappa_a"] <= 0:
        raise ValueError("kappa_x/kappa_a must be positive")
    if params["sigma_x"] < 0 or params["sigma_a"] < 0:
        raise ValueError("sigma_x/sigma_a must be non-negative")
    if not -1.0 < float(params["rho"]) < 1.0:
        raise ValueError("rho must lie in (-1, 1)")
    Q0 = stationary_covariance(params)
    if np.linalg.eigvalsh(Q0).min() < -1e-12:
        raise ValueError("Stationary covariance is not positive semidefinite")
