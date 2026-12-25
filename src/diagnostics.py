"""Diagnostic tables: residuals, activity, states, rolling, OOS (req §14).

Small plain functions on filtered frames (columns from filter_ukf.filter_frame).
No statsmodels dependency; Ljung-Box uses the standard chi-square form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _clean(values) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    return x[np.isfinite(x)]


def acf(values, max_lag: int = 20) -> np.ndarray:
    x = _clean(values)
    if len(x) < 3:
        return np.full(max_lag + 1, np.nan)
    x = x - x.mean()
    denom = float(x @ x)
    return np.array([1.0 if k == 0 else float(x[:-k] @ x[k:]) / denom if denom > 0 else np.nan
                     for k in range(max_lag + 1)])


def pacf(values, max_lag: int = 10) -> np.ndarray:
    x = _clean(values)
    out = np.full(max_lag + 1, np.nan)
    for k in range(1, max_lag + 1):
        if len(x) <= k + 2:
            break
        y = x[k:]
        X = np.column_stack([np.ones(len(y))] +
                            [x[k - lag: len(x) - lag] for lag in range(1, k + 1)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[k] = beta[-1]
    out[0] = 1.0
    return out


def ljung_box(values, lags: int = 10) -> dict:
    x = _clean(values)
    n = len(x)
    if n < lags + 2:
        return {"stat": np.nan, "p_value": np.nan, "lags": int(lags), "n": int(n)}
    r = acf(x, lags)[1:]
    stat = float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    return {"stat": stat, "p_value": float(stats.chi2.sf(stat, lags)),
            "lags": int(lags), "n": int(n)}


def _moments(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "skew": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x)),
            "min": float(x.min()), "p01": float(np.quantile(x, 0.01)),
            "p99": float(np.quantile(x, 0.99)), "max": float(x.max())}


def residual_summary(frame: pd.DataFrame, acf_lags: int = 10) -> dict:
    """Signed-volume standardised residuals + innovation diagnostics."""
    e = _clean(pd.to_numeric(frame.get("std_residual_D"), errors="coerce"))
    z = _clean(pd.to_numeric(frame.get("innov_D_z"), errors="coerce"))
    out = {f"resid_{k}": v for k, v in _moments(e).items()}
    out.update({f"innov_{k}": v for k, v in _moments(z).items()})
    out["frac_abs_resid_gt2"] = float(np.mean(np.abs(e) > 2)) if len(e) else np.nan
    out["frac_abs_resid_gt3"] = float(np.mean(np.abs(e) > 3)) if len(e) else np.nan
    out["resid_acf1"] = float(acf(e, 1)[1]) if len(e) > 2 else np.nan
    lb = ljung_box(e, acf_lags)
    out["resid_ljungbox_stat"] = lb["stat"]
    out["resid_ljungbox_p"] = lb["p_value"]
    # dependence of residuals on activity / duration (simple correlations)
    for col in ("A_filt", "log_dt"):
        if col in frame.columns:
            pair = frame[[col]].assign(e=e if len(e) == len(frame) else pd.to_numeric(
                frame.get("std_residual_D"), errors="coerce")).dropna()
            out[f"resid_corr_{col}"] = float(pair[col].corr(pair["e"])) if len(pair) > 2 else np.nan
    return out


def activity_summary(frame: pd.DataFrame, acf_lags: int = 10) -> dict:
    """Duration/activity observation fit (req §14.6; equation is an approximation)."""
    if "log_dt" not in frame.columns or "logdt_filt" not in frame.columns:
        return {"n": 0}
    resid = _clean((pd.to_numeric(frame["log_dt"], errors="coerce") -
                    pd.to_numeric(frame["logdt_filt"], errors="coerce")).to_numpy(float))
    out = {f"duration_resid_{k}": v for k, v in _moments(resid).items()}
    out["duration_resid_acf1"] = float(acf(resid, 1)[1]) if len(resid) > 2 else np.nan
    lb = ljung_box(resid, acf_lags)
    out["duration_ljungbox_p"] = lb["p_value"]
    return out


def rolling_summary(frame: pd.DataFrame, col: str) -> dict:
    x = _clean(pd.to_numeric(frame.get(col), errors="coerce"))
    out = {f"{col}_{k}": v for k, v in _moments(x).items()}
    out[f"{col}_acf1"] = float(acf(x, 1)[1]) if len(x) > 2 else np.nan
    out[f"{col}_acf5"] = float(acf(x, 5)[5]) if len(x) > 5 else np.nan
    return out


def state_summary(frame: pd.DataFrame) -> dict:
    out = {}
    for col in ("X_filt", "A_filt"):
        if col in frame.columns:
            out.update({f"{col}_{k}": v for k, v in _moments(_clean(frame[col])).items()})
    return out


def oos_summary(frame: pd.DataFrame, split_col: str = "split") -> pd.DataFrame:
    """Per-split quasi-nll / residual table. Splits must be chronological (req §14.9)."""
    if split_col not in frame.columns:
        frame = frame.assign(**{split_col: "all"})
    rows = []
    for name, group in frame.groupby(split_col, sort=False, observed=True):
        nll = pd.to_numeric(group.get("filter_nll"), errors="coerce")
        rows.append({"split": str(name), "n": int(nll.notna().sum()),
                     "mean_filter_nll": float(nll.mean()) if nll.notna().any() else np.nan,
                     "mean_std_residual": float(pd.to_numeric(group.get("std_residual_D"), errors="coerce").mean()),
                     "std_std_residual": float(pd.to_numeric(group.get("std_residual_D"), errors="coerce").std())})
    return pd.DataFrame(rows)


def summarize_series(frame: pd.DataFrame, acf_lags: int = 10, rolling_cols=()) -> dict:
    """One-row diagnostic summary for a filtered model frame."""
    out = {}
    out.update(residual_summary(frame, acf_lags))
    out.update(activity_summary(frame, acf_lags))
    out.update(state_summary(frame))
    for col in rolling_cols:
        out.update(rolling_summary(frame, col))
    return out


def forecast_scores(frame: pd.DataFrame, horizons=(1, 5, 15), y_col: str = "signed_imbalance",
                    split_col: str | None = "split") -> pd.DataFrame:
    """Per-horizon forecast-vs-actual scores (identical rows per horizon).

    y is normalised bucket imbalance; fc_h{h} comes from forecasts.py.
    Baselines on the same rows: zero forecast. Split column used if present.
    """
    rows = []
    y_all = pd.to_numeric(frame[y_col], errors="coerce") if y_col in frame.columns else \
        pd.to_numeric(frame["D_hat"], errors="coerce") / pd.to_numeric(frame["volume"], errors="coerce")
    splits = frame[split_col].astype(str) if split_col and split_col in frame.columns else pd.Series("all", index=frame.index)
    for h in horizons:
        h = int(h)
        fc_col, dev_col, br_col = f"fc_h{h}", f"deviation_h{h}", f"deviation_breach_h{h}"
        if fc_col not in frame.columns:
            continue
        for split_name, idx in splits.groupby(splits, sort=False).groups.items():
            sub_y = y_all.loc[idx]
            sub_fc = pd.to_numeric(frame.loc[idx, fc_col], errors="coerce")
            ok = sub_y.notna() & sub_fc.notna()
            if ok.sum() < 5:
                continue
            err = (sub_y[ok] - sub_fc[ok]).to_numpy(float)
            yv = sub_y[ok].to_numpy(float)
            rows.append({
                "horizon": h, "split": str(split_name), "n": int(ok.sum()),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))),
                "bias": float(np.mean(err)),
                "corr": float(np.corrcoef(yv, sub_fc[ok].to_numpy(float))[0, 1]) if np.std(yv) > 0 else np.nan,
                "rmse_zero_baseline": float(np.sqrt(np.mean(yv ** 2))),
                "breach_rate": float(pd.to_numeric(frame.loc[idx, br_col], errors="coerce")[ok].mean())
                if br_col in frame.columns else np.nan,
            })
    return pd.DataFrame(rows)


def nested_comparison(fits: dict[str, dict]) -> pd.DataFrame:
    """fits: {model_name: params_dict} -> comparison table with AIC/BIC on quasi-nll."""
    rows = []
    for name, p in fits.items():
        n = int(p.get("calibration_observations", 0))
        k = int(p.get("n_free_params", 0))
        nll = float(p.get("calibration_nll", np.nan))
        rows.append({"model": name, "n": n, "n_params": k, "quasi_nll": nll,
                     "aic_quasi": 2 * nll + 2 * k if n else np.nan,
                     "bic_quasi": 2 * nll + k * np.log(n) if n > 1 else np.nan,
                     "half_life_x": p.get("half_life_x"), "half_life_a": p.get("half_life_a")})
    return pd.DataFrame(rows)
