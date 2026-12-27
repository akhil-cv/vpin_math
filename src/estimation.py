"""Calibration: parameter transforms, initial values, multi-start L-BFGS-B.

Free parameters are the OU params of the chosen nested model (ou_poisson.
MODEL_FREE) plus c_delta and log(R_delta). kappa/sigma via exp, rho via
tanh (req §8.3). m1/m2/R_D stay FIXED (identification): m1/m2 come from
trade-size marks, R_D is exercised as a sensitivity grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

try:
    from .filter_ukf import filter_frame
    from .ou_poisson import MODEL_FREE, OuPoissonConfig, half_lives
except ImportError:
    from filter_ukf import filter_frame
    from ou_poisson import MODEL_FREE, OuPoissonConfig, half_lives

_BASE = {"x_bar": 0.0, "kappa_x": 0.05, "sigma_x": 0.11,
         "a_bar": 0.0, "kappa_a": 0.05, "sigma_a": 0.11, "rho": 0.0}
_FIXED_BY_MODEL = {
    "M0": {"sigma_x": 1e-6, "sigma_a": 1e-6, "rho": 0.0},
    "M1": {"sigma_a": 1e-6, "rho": 0.0},
    "M2": {"sigma_x": 1e-6, "rho": 0.0},
    "M3": {"rho": 0.0},
    "M4": {},
}
_POSITIVE = ("kappa_x", "sigma_x", "kappa_a", "sigma_a")


def free_keys(config: OuPoissonConfig) -> list[str]:
    keys = list(MODEL_FREE[config.model])
    if config.c_delta_mode != "anchored":  # anchored: c_delta fixed = log(V_target/m1)
        keys.append("c_delta")
    return keys + ["r_delta"]


def pack(params: dict, keys: list[str]) -> np.ndarray:
    theta = []
    for k in keys:
        v = float(params[k])
        if k in _POSITIVE or k == "r_delta":
            theta.append(np.log(max(v, 1e-10)))
        elif k == "rho":
            theta.append(np.arctanh(np.clip(v, -0.98, 0.98)))
        else:
            theta.append(v)
    return np.array(theta, dtype=float)


def unpack(theta: np.ndarray, keys: list[str], base: dict) -> dict:
    params = dict(base)
    for t, k in zip(theta, keys):
        if k == "r_delta":
            params[k] = float(np.exp(np.clip(t, np.log(1e-4), 6.0)))  # bounded away from 0
        elif k in _POSITIVE:
            params[k] = float(np.exp(np.clip(t, -12.0, 6.0)))
        elif k == "rho":
            params[k] = float(0.995 * np.tanh(t))
        else:
            params[k] = float(t)
    return params


def initial_params(frame: pd.DataFrame, config: OuPoissonConfig) -> dict:
    """Descriptive-statistic starts (initial values, NOT estimates)."""
    df = frame.copy()
    vol = pd.to_numeric(df["volume"], errors="coerce").sum()
    buy_frac = (pd.to_numeric(df["buy_volume"], errors="coerce").sum() / vol) if vol > 0 else 0.5
    buy_frac = float(np.clip(buy_frac, 0.02, 0.98))
    log_dt = pd.to_numeric(df["log_dt"], errors="coerce").dropna()
    a_bar = float(-log_dt.mean()) if len(log_dt) else 0.0  # with c_delta = 0
    params = dict(_BASE)
    params["x_bar"] = float(np.log(buy_frac / (1.0 - buy_frac)))
    params["a_bar"] = a_bar
    params["c_delta"] = float(config.c_delta_init) if config.c_delta_init is not None else 0.0
    params["r_delta"] = float(config.r_delta_init)
    # stationary sd 0.5 at the kappa start: sigma = 0.5*sqrt(2*kappa)
    params["sigma_x"] = 0.5 * np.sqrt(2.0 * params["kappa_x"])
    params["sigma_a"] = 0.5 * np.sqrt(2.0 * params["kappa_a"])
    params.update({k: float(v) for k, v in config.initial.items() if k in params})
    params.update(_FIXED_BY_MODEL[config.model])
    if config.c_delta_mode == "anchored":
        if config.c_delta_fixed is None or not np.isfinite(config.c_delta_fixed):
            raise ValueError("anchored mode requires config.c_delta_fixed = log(volume_target/m1)")
        params["c_delta"] = float(config.c_delta_fixed)
        # start A at the level consistent with the anchor and mean duration
        params["a_bar"] = float(config.c_delta_fixed - log_dt.mean()) if len(log_dt) else float(config.c_delta_fixed)
        if "a_bar" in config.initial:
            params["a_bar"] = float(config.initial["a_bar"])
    return params


def _objective(theta, keys, base, calib, config):
    params = unpack(theta, keys, base)
    try:
        _, nll = filter_frame(calib, params, config.m1, config.m2, config.r_d,
                              params["c_delta"], params["r_delta"],
                              method=config.filter_method, reset_daily=config.reset_daily)
    except Exception:  # noqa: BLE001 - optimiser must see a finite penalty surface
        return 1e100
    return nll if np.isfinite(nll) else 1e100


def fit_ou_poisson_qml(frame: pd.DataFrame, config: OuPoissonConfig):
    """Calibrate on the config date window, filter the full frame.

    Returns (filtered_df, params_dict, starts_df). params_dict includes
    half-lives, optimiser diagnostics and every start's result (req §8.4).
    """
    if config.m1 is None or config.m2 is None:
        raise ValueError("config.m1/m2 must be set from trade-size marks before fitting")
    if config.model not in MODEL_FREE:
        raise ValueError(f"Unknown model {config.model!r}; use one of {sorted(MODEL_FREE)}")
    if config.c_delta_mode not in {"anchored", "free"}:
        raise ValueError("c_delta_mode must be 'anchored' or 'free'")
    if config.c_delta_mode == "anchored" and (config.c_delta_fixed is None
                                              or not np.isfinite(config.c_delta_fixed)):
        raise ValueError("anchored mode requires config.c_delta_fixed = log(volume_target/m1)")
    keys = free_keys(config)
    base = initial_params(frame, config)

    df = frame.copy()
    df["day"] = pd.to_datetime(df["day"]).dt.date
    start = pd.Timestamp(config.calibration_start_day).date()
    end = pd.Timestamp(config.calibration_end_day).date()
    calib_mask = (df["day"] >= start) & (df["day"] <= end) & df.get("obs_valid", True)
    calib = df.loc[calib_mask].copy()
    if len(calib) < config.min_observations:
        raise ValueError(f"Only {len(calib)} calibration observations; need >= {config.min_observations}")

    rng = np.random.default_rng(config.seed)
    starts = []
    best = None
    n_starts = max(1, int(config.n_starts))
    for s in range(n_starts):
        theta0 = pack(base, keys)
        if s > 0:  # deterministic seeded perturbations of the start
            theta0 = theta0 + rng.normal(0.0, 0.35, size=len(theta0))
            theta0 = pack(unpack(theta0, keys, base), keys)  # re-clip to valid range
        _iter = {"n": 0}
        _bar = None
        if config.progress:
            try:
                from tqdm.auto import tqdm as _tqdm

                _bar = _tqdm(total=int(config.maxiter), desc=f"start {s + 1}/{n_starts}", leave=False)
            except Exception:  # noqa: BLE001 - fall back to prints
                _bar = None

        def _progress(xk, _iter=_iter, _s=s, _bar=_bar):
            _iter["n"] += 1
            if _bar is not None:
                _bar.update(1)
            elif config.progress and _iter["n"] % max(1, int(config.progress_every)) == 0:
                print(f"  [fit {config.model}/{config.filter_method}] start {_s + 1}/{n_starts} "
                      f"iter {_iter['n']}", flush=True)

        if config.progress:
            print(f"[fit {config.model}/{config.filter_method}] start {s + 1}/{n_starts} "
                  f"on {len(calib)} calibration rows, maxiter={config.maxiter}", flush=True)
        fit = minimize(_objective, theta0, args=(keys, base, calib, config),
                       method="L-BFGS-B", options={"maxiter": int(config.maxiter)},
                       callback=_progress)
        if _bar is not None:
            _bar.close()
        if config.progress:
            print(f"  [fit] start {s + 1}/{n_starts} done: nll={float(fit.fun):.2f} "
                  f"success={bool(fit.success)} nit={int(getattr(fit, 'nit', 0))}", flush=True)
        grad_norm = float(np.linalg.norm(fit.jac)) if getattr(fit, "jac", None) is not None else np.nan
        rec = {"start": s, "nll": float(fit.fun), "success": bool(fit.success),
               "message": str(fit.message), "nit": int(getattr(fit, "nit", 0)),
               "grad_norm": grad_norm}
        rec.update({k: float(v) for k, v in unpack(fit.x, keys, base).items()})
        starts.append(rec)
        if best is None or fit.fun < best.fun:
            best = fit

    params = unpack(best.x, keys, base)
    result, nll_full = filter_frame(df, params, config.m1, config.m2, config.r_d,
                                    params["c_delta"], params["r_delta"],
                                    method=config.filter_method, reset_daily=config.reset_daily)
    params.update({
        "model": config.model, "filter_method": config.filter_method,
        "m1": float(config.m1), "m2": float(config.m2), "r_d": float(config.r_d),
        "calibration_start_day": str(start), "calibration_end_day": str(end),
        "calibration_observations": int(len(calib)), "calibration_nll": float(best.fun),
        "full_nll": float(nll_full), "optimizer_success": bool(best.success),
        "optimizer_message": str(best.message),
        "time_unit": config.time_unit,
        "forecast_steps": [int(h) for h in config.forecast_steps],
        "forecast_y_col": config.forecast_y_col,
        "forecast_dt_mode": config.forecast_dt_mode,
        "forecast_target_dt": float(config.forecast_target_dt),
        "forecast_samples": int(config.forecast_samples),
        "forecast_seed": int(config.forecast_seed),
        "forecast_extreme_threshold": float(config.forecast_extreme_threshold),
        "breach_quantile": float(config.breach_quantile),
        "breach_window": int(config.breach_window),
        "breach_min_periods": int(config.breach_min_periods),
        "c_delta_mode": config.c_delta_mode,
        "c_delta_fixed": float(config.c_delta_fixed) if config.c_delta_fixed is not None else None,
    })
    params.update(half_lives(params))
    starts_df = pd.DataFrame(starts)
    return result, params, starts_df


def filter_with_params(frame: pd.DataFrame, params: dict, config: OuPoissonConfig):
    """Out-of-sample filtering with fixed parameters (req §14.9)."""
    return filter_frame(frame, params, float(params.get("m1", config.m1)),
                        float(params.get("m2", config.m2)), float(config.r_d),
                        float(params["c_delta"]), float(params["r_delta"]),
                        method=config.filter_method, reset_daily=config.reset_daily)
