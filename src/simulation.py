"""Synthetic data generation + parameter-recovery experiments (req §14.8).

Simulates correlated OU states -> conditional independent Poisson buy/sell
arrivals -> positive compound-Poisson marks -> signed volume. Clean mode
(D_hat = true signed volume) first; measurement noise optional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .ou_poisson import arrival_intensities, ou_transition, stationary_covariance
except ImportError:
    from ou_poisson import arrival_intensities, ou_transition, stationary_covariance


def _lognormal_from_moments(rng, size, m1, m2):
    var_log = np.log(max(m2 / (m1 ** 2), 1.0 + 1e-12))
    mu_log = np.log(m1) - 0.5 * var_log
    return rng.lognormal(mu_log, np.sqrt(var_log), size=size)


def simulate_ou_poisson(params: dict, m1: float, m2: float, n_days: int = 5,
                        buckets_per_day: int = 100, dt_minutes: float | None = None,
                        seed: int = 0, symbol: str = "SYN", add_noise: bool = False,
                        r_d: float = 0.0, r_delta: float = 0.05, c_delta: float | None = None):
    """Return (frame, true_params). Frame mimics observation.build_model_frame output.

    Bucket durations are generated FROM activity, dt_j = exp(c_delta - A_j
    (+ eps_delta if add_noise)) -- the corresponding observation of req §6.1
    -- unless dt_minutes is given (fixed grid; log_dt then still follows the
    activity equation). Per bucket the state is held at its start-of-bucket
    value (the same approximation the working observation model makes), and
    the OU state then evolves exactly over dt_j. Daily reset mirrors the
    locked filter convention. c_delta defaults to a_bar (typical dt ~1min).
    """
    from datetime import date, timedelta

    if c_delta is None:
        c_delta = float(params["a_bar"])
    rng = np.random.default_rng(seed)
    mean0 = np.array([params["x_bar"], params["a_bar"]], dtype=float)
    P0 = stationary_covariance(params)
    L0 = np.linalg.cholesky(P0 + 1e-12 * np.eye(2))
    rows = []
    base_day = date(2022, 1, 3)
    for d in range(n_days):
        day = base_day + timedelta(days=d)
        state = mean0 + L0 @ rng.standard_normal(2)  # stationary start of day
        clock = pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=3, minutes=45)
        for b in range(buckets_per_day):
            eps_delta = rng.normal(0.0, np.sqrt(r_delta)) if add_noise else 0.0
            log_dt_true = c_delta - state[1] + eps_delta
            dt_j = float(dt_minutes) if dt_minutes is not None else float(np.clip(np.exp(log_dt_true), 0.02, 60.0))
            lam_p, lam_m, _, _ = arrival_intensities(state[0], state[1])
            n_plus = rng.poisson(float(lam_p) * dt_j)
            n_minus = rng.poisson(float(lam_m) * dt_j)
            v_plus = float(_lognormal_from_moments(rng, n_plus, m1, m2).sum()) if n_plus else 0.0
            v_minus = float(_lognormal_from_moments(rng, n_minus, m1, m2).sum()) if n_minus else 0.0
            d_true = v_plus - v_minus
            start = clock
            end = clock + pd.Timedelta(minutes=dt_j)
            d_hat = d_true
            if add_noise:
                var_d = dt_j * m2 * np.exp(np.clip(state[1], -50, 50)) + r_d
                d_hat = d_true + rng.normal(0.0, np.sqrt(var_d))
            rows.append({
                "symbol": symbol, "day": day, "bucket_no": b,
                "bucket_start": start, "bucket_end": end,
                "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                "volume": v_plus + v_minus, "n_trades": int(n_plus + n_minus),
                "buy_volume": v_plus, "sell_volume": v_minus,
                "D_true": d_true, "D_hat": d_hat,
                "dt": dt_j, "dt_seconds": dt_j * 60.0,
                "log_dt": float(np.log(dt_j)) if dt_minutes is not None else float(log_dt_true),
                "is_first_bucket": b == 0, "obs_valid": True,
                "X_true": float(state[0]), "A_true": float(state[1]),
                "duration_seconds": dt_j * 60.0,
            })
            # evolve state exactly over this bucket's duration
            phi, mean_tr, Q = ou_transition(dt_j, params)
            Lq = np.linalg.cholesky(Q + 1e-12 * np.eye(2))
            state = mean_tr + phi @ state + Lq @ rng.standard_normal(2)
            clock = end
    return pd.DataFrame(rows), dict(params)


def recovery_experiment(true_params: dict, m1: float, m2: float, config,
                        n_reps: int = 3, seed0: int = 100):
    """Fit the same estimator on simulated frames; return bias/RMSE table."""
    try:
        from .estimation import fit_ou_poisson_qml
    except ImportError:
        from estimation import fit_ou_poisson_qml
    from copy import deepcopy

    rows = []
    for r in range(n_reps):
        frame, _ = simulate_ou_poisson(true_params, m1, m2, seed=seed0 + r)
        days = sorted(frame["day"].unique())
        cfg = deepcopy(config)
        cfg.calibration_start_day = str(days[0])
        cfg.calibration_end_day = str(days[-1])
        cfg.m1, cfg.m2 = float(m1), float(m2)
        cfg.c_delta_init = 0.0
        try:
            _, est, _ = fit_ou_poisson_qml(frame, cfg)
            row = {"rep": r, "success": True}
            for k in ("x_bar", "kappa_x", "sigma_x", "a_bar", "kappa_a", "sigma_a", "rho"):
                row[f"est_{k}"] = float(est[k])
                row[f"err_{k}"] = float(est[k]) - float(true_params[k])
        except Exception as exc:  # noqa: BLE001 - failure rate is a reported statistic
            row = {"rep": r, "success": False, "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
    df = pd.DataFrame(rows)
    summary = []
    for k in ("x_bar", "kappa_x", "sigma_x", "a_bar", "kappa_a", "sigma_a", "rho"):
        col = f"err_{k}"
        if col in df:
            summary.append({"param": k, "true": float(true_params[k]),
                            "bias": float(df[col].mean()),
                            "rmse": float(np.sqrt((df[col] ** 2).mean()))})
    return df, pd.DataFrame(summary)
