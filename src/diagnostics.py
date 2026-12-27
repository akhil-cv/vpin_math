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


def activity_validation(frame: pd.DataFrame, m1: float | None = None,
                        split_col: str | None = "split") -> pd.DataFrame:
    """Physical-activity check: model-implied arrivals/volume vs actuals.

    arrivals_ratio = n_trades / (dt * e^{A_filt})
    volume_ratio   = V / (dt * m1 * e^{A_filt})
    Both should centre on 1 if A keeps its physical arrivals-rate meaning
    (anchored spec). m1 falls back to a `m1` column / params value if given.
    """
    if m1 is None:
        m1 = float(frame["m1"].iloc[0]) if "m1" in frame.columns else None
    if m1 is None or not np.isfinite(m1):
        raise ValueError("activity_validation needs m1 (argument or frame column)")
    df = frame.copy()
    dt = pd.to_numeric(df["dt"], errors="coerce")
    exp_a = np.exp(np.clip(pd.to_numeric(df["A_filt"], errors="coerce"), -50, 50))
    df["_arrivals_ratio"] = pd.to_numeric(df["n_trades"], errors="coerce") / (dt * exp_a) \
        if "n_trades" in df.columns else np.nan
    df["_volume_ratio"] = pd.to_numeric(df["volume"], errors="coerce") / (dt * float(m1) * exp_a) \
        if "volume" in df.columns else np.nan
    group_cols = ["symbol"] + ([split_col] if split_col and split_col in df.columns else [])
    rows = []
    for keys, group in df.groupby(group_cols, sort=False, observed=True):
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        row["n"] = int(len(group))
        for col in ("_arrivals_ratio", "_volume_ratio"):
            vals = group[col].replace([np.inf, -np.inf], np.nan).dropna()
            name = col.strip("_")
            if len(vals):
                row[f"{name}_median"] = float(vals.median())
                row[f"{name}_q10"] = float(vals.quantile(0.10))
                row[f"{name}_q90"] = float(vals.quantile(0.90))
                row[f"{name}_logmean"] = float(np.log(vals.where(vals > 0)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def forecast_scores(frame: pd.DataFrame, horizons=(1, 5, 15), y_col: str = "signed_imbalance",
                    split_col: str | None = "split", extreme_threshold: float = 0.8) -> pd.DataFrame:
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
            # Distribution scores use one common set of rows with complete
            # predictive summaries. CRPS is approximated from the reported
            # 1/5/50/95/99% quantiles; log score uses a Gaussian fitted to q05/q95.
            pred_col = f"fc_mean_h{h}"
            q_cols = {q: f"fc_q{int(q * 100):02d}_h{h}" for q in (.05, .95, .01, .99)}
            med_col = f"fc_median_h{h}"
            ppos_col, pneg_col, pext_col = (f"fc_prob_positive_h{h}", f"fc_prob_negative_h{h}",
                                            f"fc_prob_extreme_h{h}")
            if pred_col in frame.columns:
                dist = pd.DataFrame({"y": sub_y, "mean": pd.to_numeric(frame.loc[idx, pred_col], errors="coerce"),
                                     "median": pd.to_numeric(frame.loc[idx, med_col], errors="coerce")
                                     if med_col in frame.columns else np.nan,
                                     "q05": pd.to_numeric(frame.loc[idx, q_cols[.05]], errors="coerce")
                                     if q_cols[.05] in frame.columns else np.nan,
                                     "q95": pd.to_numeric(frame.loc[idx, q_cols[.95]], errors="coerce")
                                     if q_cols[.95] in frame.columns else np.nan,
                                     "q01": pd.to_numeric(frame.loc[idx, q_cols[.01]], errors="coerce")
                                     if q_cols[.01] in frame.columns else np.nan,
                                     "q99": pd.to_numeric(frame.loc[idx, q_cols[.99]], errors="coerce")
                                     if q_cols[.99] in frame.columns else np.nan,
                                     "p_pos": pd.to_numeric(frame.loc[idx, ppos_col], errors="coerce")
                                     if ppos_col in frame.columns else np.nan,
                                     "p_neg": pd.to_numeric(frame.loc[idx, pneg_col], errors="coerce")
                                     if pneg_col in frame.columns else np.nan,
                                     "p_ext": pd.to_numeric(frame.loc[idx, pext_col], errors="coerce")
                                     if pext_col in frame.columns else np.nan})
                dok = dist.notna().all(axis=1)
                d = dist.loc[dok]
                if len(d):
                    actual = d["y"].to_numpy(float)
                    qgrid = np.array([.01, .05, .50, .95, .99])
                    qmat = d[["q01", "q05", "median", "q95", "q99"]].to_numpy(float)
                    pinball = np.maximum(qgrid * (actual[:, None] - qmat),
                                         (qgrid - 1.0) * (actual[:, None] - qmat))
                    crps = 2.0 * np.trapezoid(pinball, qgrid, axis=1)
                    sd = np.maximum((d["q95"].to_numpy(float) - d["q05"].to_numpy(float)) / 3.289707,
                                    1e-9)
                    z = (actual - d["mean"].to_numpy(float)) / sd
                    log_score = .5 * np.log(2.0 * np.pi * sd * sd) + .5 * z * z
                    extreme = (np.abs(actual) > float(extreme_threshold)).astype(float)
                    rows[-1].update({
                        "predictive_n": int(len(d)),
                        "coverage_90": float(np.mean((actual >= d["q05"]) & (actual <= d["q95"]))),
                        "width_90": float(np.mean(d["q95"] - d["q05"])),
                        "coverage_98": float(np.mean((actual >= d["q01"]) & (actual <= d["q99"]))),
                        "width_98": float(np.mean(d["q99"] - d["q01"])),
                        "crps_quantile_approx": float(np.mean(crps)),
                        "log_score_gaussian_approx": float(np.mean(log_score)),
                        "brier_positive": float(np.mean((d["p_pos"] - (actual > 0)) ** 2)),
                        "brier_negative": float(np.mean((d["p_neg"] - (actual < 0)) ** 2)),
                        "brier_extreme": float(np.mean((d["p_ext"] - extreme) ** 2)),
                        "extreme_probability_mean": float(d["p_ext"].mean()),
                        "extreme_observed_rate": float(extreme.mean()),
                        "rmse_integrated": float(np.sqrt(np.mean((actual - d["mean"]) ** 2))),
                        "rmse_zero_baseline_distribution_rows": float(np.sqrt(np.mean(actual ** 2))),
                        "rmse_plugin": float(np.sqrt(np.mean((actual - pd.to_numeric(
                            frame.loc[d.index, f"fc_plugin_h{h}" if f"fc_plugin_h{h}" in frame.columns else fc_col],
                            errors="coerce")) ** 2))),
                        "outside_bounds_pct": float(100.0 * pd.to_numeric(
                            frame.loc[d.index, f"fc_outside_bounds_h{h}"], errors="coerce").mean())
                            if f"fc_outside_bounds_h{h}" in frame.columns else np.nan,
                    })
    return pd.DataFrame(rows)


def forecast_calibration(frame: pd.DataFrame, horizons=(1, 5, 15),
                         y_col: str = "signed_imbalance", split_col: str | None = "split",
                         extreme_threshold: float = 0.8, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table for predicted P(|imbalance| > threshold)."""
    y = pd.to_numeric(frame[y_col], errors="coerce") if y_col in frame.columns else \
        pd.to_numeric(frame["D_hat"], errors="coerce") / pd.to_numeric(frame["volume"], errors="coerce")
    splits = frame[split_col].astype(str) if split_col and split_col in frame.columns \
        else pd.Series("all", index=frame.index)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows = []
    for h in horizons:
        col = f"fc_prob_extreme_h{int(h)}"
        if col not in frame.columns:
            continue
        p = pd.to_numeric(frame[col], errors="coerce")
        event = (y.abs() > float(extreme_threshold)).astype(float)
        for split, idx in splits.groupby(splits, sort=False).groups.items():
            data = pd.DataFrame({"p": p.loc[idx], "event": event.loc[idx]}).dropna()
            data["bin"] = pd.cut(data["p"].clip(0, 1), edges, include_lowest=True, duplicates="drop")
            for bin_name, group in data.groupby("bin", observed=True, sort=True):
                rows.append({"horizon": int(h), "split": str(split), "probability_bin": str(bin_name),
                             "n": int(len(group)), "predicted_probability": float(group["p"].mean()),
                             "observed_extreme_rate": float(group["event"].mean()),
                             "threshold": float(extreme_threshold)})
    return pd.DataFrame(rows)


def _split_groups(frame: pd.DataFrame, split_col: str | None):
    if split_col and split_col in frame.columns:
        return [(str(k), g) for k, g in frame.groupby(split_col, sort=False, observed=True)]
    return [("all", frame)]


def _pair_metrics(actual, pred, prefix: str) -> dict:
    a = pd.to_numeric(actual, errors="coerce")
    p = pd.to_numeric(pred, errors="coerce")
    ok = a.notna() & p.notna() & np.isfinite(a) & np.isfinite(p)
    if ok.sum() < 5:
        return {f"{prefix}_n": int(ok.sum())}
    err = (a[ok] - p[ok]).to_numpy(float)
    av, pv = a[ok].to_numpy(float), p[ok].to_numpy(float)
    return {
        f"{prefix}_n": int(ok.sum()), f"{prefix}_bias": float(err.mean()),
        f"{prefix}_rmse": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_corr": float(np.corrcoef(av, pv)[0, 1]) if np.std(pv) > 0 and np.std(av) > 0 else np.nan,
    }


def activity_diagnostics(frame: pd.DataFrame, params: dict | None = None, m1: float | None = None,
                         split_col: str | None = "split") -> pd.DataFrame:
    """L1 Activity: duration fit + physical arrivals/volume ratios, per split."""
    rows = []
    for split_name, group in _split_groups(frame, split_col):
        row = {"split": split_name}
        row.update({f"activity_{k}": v for k, v in activity_summary(group).items()})
        try:
            act = activity_validation(group, m1=m1 if m1 is not None else (params or {}).get("m1"),
                                      split_col=None)
            if len(act):
                for k, v in act.iloc[0].items():
                    if k not in ("symbol", "split", "n"):
                        row[f"activity_{k}"] = v
        except Exception:  # noqa: BLE001 - ratios are diagnostics, never fatal
            pass
        if params:
            row["activity_sigma_a"] = float(params.get("sigma_a", np.nan))
            row["activity_half_life_a"] = float(params.get("half_life_a", np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


def directional_diagnostics(frame: pd.DataFrame, params: dict | None = None,
                            split_col: str | None = "split") -> pd.DataFrame:
    """L2 Directional pressure: X distribution/collapse + 1-step directional skill."""
    if "signed_imbalance" in frame.columns:
        y_all = pd.to_numeric(frame["signed_imbalance"], errors="coerce")
    elif "y_forecast_target" in frame.columns:
        y_all = pd.to_numeric(frame["y_forecast_target"], errors="coerce")
    else:
        y_all = pd.to_numeric(frame["D_hat"], errors="coerce") / pd.to_numeric(frame["volume"], errors="coerce")
    sigma_x = float(params["sigma_x"]) if params and "sigma_x" in params else np.nan
    kappa_x = float(params["kappa_x"]) if params and "kappa_x" in params else np.nan
    stat_sd = sigma_x / np.sqrt(2.0 * kappa_x) if np.isfinite(sigma_x) and kappa_x > 0 else np.nan
    rows = []
    for split_name, group in _split_groups(frame, split_col):
        y = y_all.loc[group.index]
        x_filt = pd.to_numeric(group.get("X_filt"), errors="coerce")
        x_pred = pd.to_numeric(group.get("X_pred"), errors="coerce")
        ok = y.notna() & x_pred.notna()
        sign_ok = ok & (y != 0)
        rows.append({
            "split": split_name,
            "direction_x_filt_mean": float(x_filt.mean()) if x_filt.notna().any() else np.nan,
            "direction_x_filt_std": float(x_filt.std()) if x_filt.notna().sum() > 1 else np.nan,
            "direction_x_pred_std": float(x_pred.std()) if x_pred.notna().sum() > 1 else np.nan,
            "direction_stationary_sd": float(stat_sd) if np.isfinite(stat_sd) else np.nan,
            "direction_std_ratio": float(x_filt.std() / stat_sd) if np.isfinite(stat_sd) and stat_sd > 0 else np.nan,
            "direction_collapsed": bool(np.isfinite(sigma_x) and sigma_x < 1e-3),
            "direction_sigma_x": sigma_x, "direction_kappa_x": kappa_x,
            "direction_x_bar": float(params["x_bar"]) if params and "x_bar" in params else np.nan,
            "direction_half_life_x": float(params.get("half_life_x", np.nan)) if params else np.nan,
            "direction_acf1_xfilt": float(acf(x_filt, 1)[1]) if x_filt.notna().sum() > 2 else np.nan,
            "direction_acf1_y": float(acf(y, 1)[1]) if y.notna().sum() > 2 else np.nan,
            "direction_corr_xpred_y": float(np.corrcoef(x_pred[ok], y[ok])[0, 1]) if ok.sum() > 2 and x_pred[ok].std() > 0 else np.nan,
            "direction_corr_xfilt_y": float(np.corrcoef(x_filt[ok], y[ok])[0, 1]) if ok.sum() > 2 and x_filt[ok].std() > 0 else np.nan,
            "direction_sign_accuracy": float(((x_pred[sign_ok] > 0) == (y[sign_ok] > 0)).mean()) if sign_ok.sum() else np.nan,
        })
    return pd.DataFrame(rows)


def volume_diagnostics(frame: pd.DataFrame, params: dict | None = None, m1: float | None = None,
                       split_col: str | None = "split") -> pd.DataFrame:
    """L3 Volumes: actual BVC buy/sell/total vs model expected buy/sell/total."""
    df = frame
    if "buy_pred" not in df.columns or "sell_pred" not in df.columns:
        try:
            from .forecasts import add_expected_buy_sell
        except ImportError:
            from forecasts import add_expected_buy_sell
        df = add_expected_buy_sell(df, m1=m1 if m1 is not None else (params or {}).get("m1"))
    rows = []
    for split_name, group in _split_groups(df, split_col):
        row = {"split": split_name}
        row.update(_pair_metrics(group["buy_volume"], group["buy_pred"], "buy"))
        row.update(_pair_metrics(group["sell_volume"], group["sell_pred"], "sell"))
        row.update(_pair_metrics(group["volume"], group["buy_pred"] + group["sell_pred"], "total"))
        if "buy_filt" in group.columns:
            row.update(_pair_metrics(group["buy_volume"], group["buy_filt"], "buy_filt"))
            row.update(_pair_metrics(group["sell_volume"], group["sell_filt"], "sell_filt"))
        rows.append(row)
    return pd.DataFrame(rows)


def _expected_abs_gaussian(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.clip(np.asarray(sigma, dtype=float), 0.0, None)
    mu = np.asarray(mu, dtype=float)
    from scipy.special import ndtr

    out = np.abs(mu)
    pos = sigma > 0
    out[pos] = (sigma[pos] * np.sqrt(2.0 / np.pi) * np.exp(-mu[pos] ** 2 / (2.0 * sigma[pos] ** 2))
                + mu[pos] * (2.0 * ndtr(mu[pos] / sigma[pos]) - 1.0))
    return out


def add_model_rolling_outputs(frame: pd.DataFrame, windows=(50,), m1: float | None = None,
                              reset_daily: bool = False) -> pd.DataFrame:
    """Add model-implied rolling SOI / VPIN-style columns next to actuals.

    soi_model_W    = rolling sum(D_filt_scaled) / rolling sum(V)
    vpin_model_W   = rolling sum(E|D|_scaled)   / rolling sum(V),
    E|D| from the scaled one-step predictive Gaussian.
    """
    try:
        from .forecasts import add_scaled_signed_volume
    except ImportError:
        from forecasts import add_scaled_signed_volume
    out = frame.copy()
    if "D_filt_scaled" not in out.columns or "D_pred_scaled" not in out.columns:
        out = add_scaled_signed_volume(out)
    out["day"] = pd.to_datetime(out["day"]).dt.date
    out = out.sort_values(["symbol", "day", "bucket_start"], kind="stable").reset_index(drop=True)
    vol = pd.to_numeric(out["volume"], errors="coerce")
    m1_use = float(m1) if m1 is not None else (float(out["m1"].iloc[0]) if "m1" in out.columns and len(out) else np.nan)
    mu_s = pd.to_numeric(out["D_pred_scaled"], errors="coerce").to_numpy(float)
    if "var_D_pred" in out.columns and np.isfinite(m1_use):
        scale = vol.to_numpy(float) / (pd.to_numeric(out["dt"], errors="coerce").to_numpy(float)
                                       * m1_use * np.exp(np.clip(pd.to_numeric(out["A_pred"], errors="coerce").to_numpy(float), -50, 50)))
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        sigma_s = np.sqrt(np.clip(pd.to_numeric(out["var_D_pred"], errors="coerce").to_numpy(float), 0, None)) * scale
    else:
        sigma_s = np.full(len(out), np.nan)
    eabs = _expected_abs_gaussian(mu_s, sigma_s)
    keys = ["symbol", "day"] if reset_daily else ["symbol"]

    def _rsum(series):
        return pd.Series(series, index=out.index).groupby(
            [out[k] for k in keys], sort=False).transform(lambda x: x.rolling(window=w, min_periods=w).sum())

    for w in windows:
        w = int(w)
        vol_sum = _rsum(vol)
        out[f"soi_model_pred_{w}"] = _rsum(pd.to_numeric(out["D_pred_scaled"], errors="coerce")) / vol_sum
        out[f"soi_model_{w}"] = _rsum(pd.to_numeric(out["D_filt_scaled"], errors="coerce")) / vol_sum
        out[f"vpin_model_{w}"] = _rsum(pd.Series(eabs, index=out.index)) / vol_sum
    return out


def rolling_diagnostics(frame: pd.DataFrame, windows=(50,), m1: float | None = None,
                        split_col: str | None = "split", reset_daily: bool = False) -> pd.DataFrame:
    """L5 Rolling: actual SOI/VPIN-style vs model-implied, per window/split."""
    try:
        from .imbalance import add_rolling_outputs
    except ImportError:
        from imbalance import add_rolling_outputs
    out = frame.copy()
    need = [f"soi_{int(w)}" for w in windows] + [f"vpin_style_{int(w)}" for w in windows]
    if not all(c in out.columns for c in need):
        out = add_rolling_outputs(out, windows=tuple(windows), reset_daily=reset_daily)
    out = add_model_rolling_outputs(out, windows=tuple(windows), m1=m1, reset_daily=reset_daily)
    rows = []
    for split_name, group in _split_groups(out, split_col):
        for w in windows:
            w = int(w)
            row = {"split": split_name, "window": w}
            row.update({f"rolling_soi_{k}": v for k, v in
                        _pair_metrics(group[f"soi_{w}"], group[f"soi_model_{w}"], "soi").items()})
            row.update({f"rolling_vpin_{k}": v for k, v in
                        _pair_metrics(group[f"vpin_style_{w}"], group[f"vpin_model_{w}"], "vpin").items()})
            row["rolling_soi_actual_mean"] = float(pd.to_numeric(group[f"soi_{w}"], errors="coerce").mean())
            row["rolling_soi_model_mean"] = float(pd.to_numeric(group[f"soi_model_{w}"], errors="coerce").mean())
            row["rolling_vpin_actual_mean"] = float(pd.to_numeric(group[f"vpin_style_{w}"], errors="coerce").mean())
            row["rolling_vpin_model_mean"] = float(pd.to_numeric(group[f"vpin_model_{w}"], errors="coerce").mean())
            rows.append(row)
    return pd.DataFrame(rows)


def imbalance_diagnostics(frame: pd.DataFrame, horizons=(1, 5, 15),
                          split_col: str | None = "split") -> pd.DataFrame:
    """L4 Imbalance: D_hat and normalised y vs theoretical/predicted, per split."""
    rows = []
    for split_name, group in _split_groups(frame, split_col):
        row = {"split": split_name}
        row.update({f"imbalance_pred_{k}": v for k, v in
                    _pair_metrics(group["D_hat"], group["mu_D_pred"], "x").items()})
        row.update({f"imbalance_filt_{k}": v for k, v in
                    _pair_metrics(group["D_hat"], group["mu_D_filt"], "x").items()})
        err = (pd.to_numeric(group["D_hat"], errors="coerce")
               - pd.to_numeric(group["mu_D_pred"], errors="coerce")).dropna()
        var_d = pd.to_numeric(group["D_hat"], errors="coerce").var()
        row["imbalance_pred_pseudo_r2"] = float(1.0 - err.var() / var_d) if var_d and var_d > 0 else np.nan
        if "var_D_pred" in group.columns:
            sd = np.sqrt(np.clip(pd.to_numeric(group["var_D_pred"], errors="coerce"), 0, None))
            row["imbalance_coverage95"] = float((err.abs() < 1.96 * sd.loc[err.index]).mean()) if len(err) else np.nan
        rs = residual_summary(group)
        for k in ("resid_mean", "resid_std", "resid_acf1", "frac_abs_resid_gt2"):
            if k in rs:
                row[f"imbalance_{k}"] = rs[k]
        for h in horizons:
            col = f"deviation_breach_h{int(h)}"
            if col in group.columns:
                row[f"imbalance_breach_rate_h{int(h)}"] = float(pd.to_numeric(group[col], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def model_diagnostics_summary(frame: pd.DataFrame, params: dict | None = None, m1: float | None = None,
                              horizons=(1, 5, 15), windows=(50,), split_col: str | None = "split") -> pd.DataFrame:
    """Wide roll-up: L1 activity + L2 direction + L3 volumes + L4 imbalance + L5 rolling, per split."""
    m1_use = float(m1) if m1 is not None else (params or {}).get("m1")
    tables = [
        activity_diagnostics(frame, params=params, m1=m1_use, split_col=split_col),
        directional_diagnostics(frame, params=params, split_col=split_col),
        volume_diagnostics(frame, params=params, m1=m1_use, split_col=split_col),
        imbalance_diagnostics(frame, horizons=horizons, split_col=split_col),
    ]
    out = tables[0]
    for tab in tables[1:]:
        out = pd.merge(out, tab, on="split", how="outer")
    roll = rolling_diagnostics(frame, windows=windows, m1=m1_use, split_col=split_col)
    if len(roll):
        # flatten (split x window) -> cols rolling_<metric>_<window>, one row per split
        parts = []
        for _w, gw in roll.groupby("window"):
            part = gw.drop(columns=["window"]).copy()
            part.columns = [c if c == "split" else f"{c}_{int(_w)}" for c in part.columns]
            parts.append(part)
        roll_wide = parts[0]
        for part in parts[1:]:
            roll_wide = pd.merge(roll_wide, part, on="split", how="outer")
        out = pd.merge(out, roll_wide, on="split", how="outer")
    return out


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
