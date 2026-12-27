"""Block-anchor forecasts and causal deviation breaches (h = 1/5/15).

Target y_t is the bucket normalised imbalance signed_imbalance = D_hat/volume
in [-1, 1]. From each block anchor (buckets h-1, 2h-1, ... within a
symbol-day) the OU mean is propagated with NO observation updates; the
forecast is tanh(X/2) of the propagated state, target-aligned like
VPIN_Latent's fc_h{h}. These are pseudo-forecasts (realised dt used as the
clock when dt_mode="actual").

Breach rule: |deviation_h{h}| exceeds the causal rolling q90 of past
|deviation_h{h}| (shift(1); ~10% breach rate by construction after warm-up).
Longer horizons deviate more -- report counts per horizon, never pooled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

try:
    from .ou_poisson import ou_transition
except ImportError:
    from ou_poisson import ou_transition

DEFAULT_HORIZONS = (1, 5, 15)


def integrated_tanh_mean(mu_x: float, var_x: float, order: int = 40) -> float:
    """Compute E[tanh(X/2)] for X ~ N(mu_x, var_x) by Gauss-Hermite quadrature."""
    mu_x, var_x = float(mu_x), max(float(var_x), 0.0)
    if var_x <= 1e-15:
        return float(np.tanh(mu_x / 2.0))
    nodes, weights = np.polynomial.hermite.hermgauss(int(order))
    values = np.tanh((mu_x + np.sqrt(2.0 * var_x) * nodes) / 2.0)
    return float(np.dot(weights, values) / np.sqrt(np.pi))


def joint_ou_samples(mean, covariance, params: dict, dt: float, n_samples: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Draw one exact joint OU transition, retaining X/A covariance and diffusion."""
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    phi, transition_mean, q = ou_transition(float(dt), params)
    pred_mean = transition_mean + phi @ mean
    pred_cov = phi @ covariance @ phi.T + q
    pred_cov = 0.5 * (pred_cov + pred_cov.T)
    vals, vecs = np.linalg.eigh(pred_cov)
    if vals.min() < -1e-9:
        raise ValueError("OU predictive covariance is not positive semidefinite")
    root = vecs @ np.diag(np.sqrt(np.clip(vals, 0.0, None)))
    return pred_mean + rng.standard_normal((int(n_samples), 2)) @ root.T


def _y(frame: pd.DataFrame, y_col: str) -> pd.Series:
    if y_col in frame.columns:
        return pd.to_numeric(frame[y_col], errors="coerce")
    vol = pd.to_numeric(frame["volume"], errors="coerce")
    return pd.to_numeric(frame["D_hat"], errors="coerce") / vol


def add_scaled_signed_volume(frame: pd.DataFrame) -> pd.DataFrame:
    """Add display-scale signed volumes: V_j * tanh(X/2) for pred/filt states.

    Pure display normalisation (realised V_j used ex-post); the likelihood
    quantities mu_D_pred/mu_D_filt are left untouched.
    """
    out = frame.copy()
    vol = pd.to_numeric(out["volume"], errors="coerce")
    out["D_pred_scaled"] = vol * np.tanh(pd.to_numeric(out["X_pred"], errors="coerce") / 2.0)
    out["D_filt_scaled"] = vol * np.tanh(pd.to_numeric(out["X_filt"], errors="coerce") / 2.0)
    return out


def add_expected_buy_sell(frame: pd.DataFrame, m1: float | None = None) -> pd.DataFrame:
    """Add expected buy/sell volumes from predicted/filtered latent states.

    buy_pred  = dt*m1*e^{A_pred} * logistic(X_pred)   (realised-dt pseudo-forecast)
    sell_pred = dt*m1*e^{A_pred} * (1 - logistic(X_pred))
    and filt analogues with X_filt/A_filt. If volume_target is present and
    finite, also ex-ante versions scaled to the bucket target:
    buy_pred_exante = V_target * logistic(X_pred) (likewise sell/filt).
    Identities: buy - sell == mu_D_* ; buy + sell == expected total volume.
    """
    from scipy.special import expit

    out = frame.copy()
    m1_use = float(m1) if m1 is not None else out["m1"].iloc[0] if "m1" in out.columns else None
    if m1_use is None or not np.isfinite(m1_use):
        raise ValueError("add_expected_buy_sell needs m1 (argument or frame column)")
    dt = pd.to_numeric(out["dt"], errors="coerce")
    for suffix, xcol, acol in (("pred", "X_pred", "A_pred"), ("filt", "X_filt", "A_filt")):
        if xcol not in out.columns or acol not in out.columns:
            continue
        exp_vol = dt * float(m1_use) * np.exp(np.clip(pd.to_numeric(out[acol], errors="coerce"), -50, 50))
        p_buy = expit(pd.to_numeric(out[xcol], errors="coerce"))
        out[f"buy_{suffix}"] = exp_vol * p_buy
        out[f"sell_{suffix}"] = exp_vol * (1.0 - p_buy)
        if "volume_target" in out.columns:
            vt = pd.to_numeric(out["volume_target"], errors="coerce")
            out[f"buy_{suffix}_exante"] = vt * p_buy
            out[f"sell_{suffix}_exante"] = vt * (1.0 - p_buy)
    return out


def add_block_forecasts(frame: pd.DataFrame, params: dict, horizons=DEFAULT_HORIZONS,
                        y_col: str = "signed_imbalance", dt_mode: str = "target",
                        m1: float | None = None, m2: float | None = None,
                        n_samples: int = 4000, seed: int | None = None,
                        extreme_threshold: float = 0.8,
                        target_dt: float | None = None) -> pd.DataFrame:
    """Add target-aligned fc_h{h} and deviation_h{h} = y - fc_h{h} columns.

    Also adds D-unit forecasts fcD_h{h} = dt_target * m1 * e^{A_path} *
    tanh(X_path/2) (both states propagated, no updates) and
    deviationD_h{h} = D_hat - fcD_h{h}, when m1 is available
    (argument, else params["m1"]).
    """
    if dt_mode not in {"target", "actual", "median"}:
        raise ValueError("dt_mode must be 'target', 'actual', or 'median'")
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    if not 0.0 < extreme_threshold < 1.0:
        raise ValueError("extreme_threshold must be between 0 and 1")
    out = frame.copy()
    out["day"] = pd.to_datetime(out["day"]).dt.date
    out = out.sort_values(["symbol", "day", "bucket_start"], kind="stable").reset_index(drop=True)
    y = _y(out, y_col).to_numpy(float)
    out["y_forecast_target"] = y
    dt = pd.to_numeric(out["dt"], errors="coerce").to_numpy(float)
    x_filt = pd.to_numeric(out["X_filt"], errors="coerce").to_numpy(float)
    x_pred = pd.to_numeric(out["X_pred"], errors="coerce").to_numpy(float)
    a_filt = pd.to_numeric(out["A_filt"], errors="coerce").to_numpy(float) \
        if "A_filt" in out.columns else np.full(len(out), np.nan)
    d_hat = pd.to_numeric(out["D_hat"], errors="coerce").to_numpy(float) \
        if "D_hat" in out.columns else y * pd.to_numeric(out["volume"], errors="coerce").to_numpy(float)
    x_bar, kappa_x = float(params["x_bar"]), float(params["kappa_x"])
    a_bar, kappa_a = float(params.get("a_bar", 0.0)), float(params.get("kappa_a", 0.0))
    m1_use = float(m1) if m1 is not None else params.get("m1")
    m2_use = float(m2) if m2 is not None else params.get("m2")
    r_d = float(params.get("r_d", params.get("R_D", 0.0)))
    fixed_dt = float(target_dt if target_dt is not None else params.get("forecast_target_dt", 1.0))
    base_seed = int(params.get("forecast_seed", 1729) if seed is None else seed)
    if dt_mode == "target" and (not np.isfinite(fixed_dt) or fixed_dt <= 0):
        raise ValueError("target_dt / forecast_target_dt must be positive")
    cov_cols = {"xx": "P_filt_xx", "xa": "P_filt_xa", "aa": "P_filt_aa"}
    if m1_use is not None and m2_use is not None and not set(cov_cols.values()).issubset(out.columns):
        raise ValueError("Full predictive forecasts need filtered covariance columns from filter_with_params")

    group_idx = [np.asarray(sorted(idx)) for idx in
                 out.groupby(["symbol", "day"], sort=False, observed=True).groups.values()]

    for h in horizons:
        h = int(h)
        fc = np.full(len(out), np.nan)
        fc_d = np.full(len(out), np.nan)
        if h == 1:
            fc = np.tanh(x_pred / 2.0)  # exactly the 1-step predicted normalised mean
            if m1_use is not None and "mu_D_pred" in out.columns:
                fc_d = pd.to_numeric(out["mu_D_pred"], errors="coerce").to_numpy(float)
        else:
            for idx in group_idx:
                med_dt = float(np.nanmedian(dt[idx])) if len(idx) else 1.0
                for a_pos in range(h - 1, len(idx), h):
                    a = idx[a_pos]
                    if not np.isfinite(x_filt[a]):
                        continue
                    elapsed = 0.0
                    for j in range(1, h + 1):
                        if a_pos + j >= len(idx):
                            break
                        t = idx[a_pos + j]
                        step_dt = dt[t] if dt_mode == "actual" and np.isfinite(dt[t]) else med_dt
                        elapsed += step_dt
                        x_path = x_bar + np.exp(-kappa_x * elapsed) * (x_filt[a] - x_bar)
                        fc[t] = np.tanh(x_path / 2.0)
                        if m1_use is not None and np.isfinite(a_filt[a]):
                            a_path = a_bar + np.exp(-kappa_a * elapsed) * (a_filt[a] - a_bar)
                            fc_d[t] = step_dt * float(m1_use) * np.exp(np.clip(a_path, -50, 50)) * np.tanh(x_path / 2.0)
        out[f"fc_h{h}"] = fc
        out[f"deviation_h{h}"] = y - fc
        if m1_use is not None:
            out[f"fcD_h{h}"] = fc_d
            out[f"deviationD_h{h}"] = d_hat - fc_d

        # Full predictive distribution.  The legacy fc_h/fcD_h columns above
        # retain their documented plug-in/pseudo-forecast definitions.
        if m1_use is None or m2_use is None:
            continue
        stats = {name: np.full(len(out), np.nan) for name in (
            "mean", "median", "q05", "q95", "q01", "q99", "prob_positive",
            "prob_negative", "prob_extreme", "plugin", "directional_mean",
            "D_mean", "D_q05", "D_q95",
            "D_var_observation", "D_var_state", "D_var_total", "outside_bounds")}
        for gi, idx in enumerate(group_idx):
            med_dt = float(np.nanmedian(dt[idx])) if len(idx) else fixed_dt
            if h == 1:
                anchors = [(pos - 1, pos, 1) for pos in range(1, len(idx))]
            else:
                anchors = [(a_pos, a_pos + j, j) for a_pos in range(h - 1, len(idx), h)
                           for j in range(1, h + 1) if a_pos + j < len(idx)]
            for anchor_pos, target_pos, lead in anchors:
                anchor, target = int(idx[anchor_pos]), int(idx[target_pos])
                mean0 = np.array([x_filt[anchor], a_filt[anchor]], dtype=float)
                cov0 = np.array([[out.at[anchor, cov_cols["xx"]], out.at[anchor, cov_cols["xa"]]],
                                 [out.at[anchor, cov_cols["xa"]], out.at[anchor, cov_cols["aa"]]]], dtype=float)
                if not np.isfinite(mean0).all() or not np.isfinite(cov0).all():
                    continue
                rng = np.random.default_rng(base_seed + 1009 * h + 7919 * gi + target_pos)
                vals, vecs = np.linalg.eigh(0.5 * (cov0 + cov0.T))
                if vals.min() < -1e-9:
                    raise ValueError("Filtered covariance is not positive semidefinite")
                root = vecs @ np.diag(np.sqrt(np.clip(vals, 0.0, None)))
                states = mean0 + rng.standard_normal((int(n_samples), 2)) @ root.T
                step_durations = []
                for step in range(1, lead + 1):
                    future_pos = anchor_pos + step
                    future_dt = dt[int(idx[future_pos])] if future_pos < len(idx) else np.nan
                    step_durations.append(fixed_dt if dt_mode == "target" else
                                          future_dt if dt_mode == "actual" and np.isfinite(future_dt) else med_dt)
                step_dt = float(step_durations[-1])
                state_mean = mean0.copy()
                for step_dt_i in step_durations:
                    phi, trans_mean, q = ou_transition(step_dt_i, params)
                    state_mean = trans_mean + phi @ state_mean
                    states = trans_mean + states @ phi.T
                    q = 0.5 * (q + q.T)
                    eig, basis = np.linalg.eigh(q)
                    if eig.min() < -1e-9:
                        raise ValueError("OU transition covariance is not positive semidefinite")
                    qroot = basis @ np.diag(np.sqrt(np.clip(eig, 0.0, None)))
                    states += rng.standard_normal(states.shape) @ qroot.T
                x_s, a_s = states[:, 0], states[:, 1]
                exp_a = np.exp(np.clip(a_s, -50.0, 50.0))
                d_mean = step_dt * float(m1_use) * exp_a * np.tanh(x_s / 2.0)
                d_var = np.maximum(step_dt * float(m2_use) * exp_a + r_d, 0.0)
                d_s = d_mean + rng.standard_normal(int(n_samples)) * np.sqrt(d_var)
                volume_target = float(params.get("volume_target", np.nan))
                if "volume_target" in out.columns and np.isfinite(pd.to_numeric(out["volume_target"], errors="coerce").iloc[target]):
                    volume_target = float(out["volume_target"].iloc[target])
                if np.isfinite(volume_target) and volume_target > 0:
                    denominator = volume_target
                    convention = "fixed_target_volume"
                else:
                    denominator = float(step_dt * float(m1_use) * np.mean(exp_a))
                    convention = "model_expected_total_volume"
                if not np.isfinite(denominator) or denominator <= 0:
                    continue
                y_s = d_s / denominator
                stats["mean"][target] = float(np.mean(y_s))
                stats["median"][target] = float(np.median(y_s))
                for key, qtile in (("q05", .05), ("q95", .95), ("q01", .01), ("q99", .99)):
                    stats[key][target] = float(np.quantile(y_s, qtile))
                stats["prob_positive"][target] = float(np.mean(y_s > 0))
                stats["prob_negative"][target] = float(np.mean(y_s < 0))
                stats["prob_extreme"][target] = float(np.mean(np.abs(y_s) > extreme_threshold))
                stats["plugin"][target] = float(np.tanh(state_mean[0] / 2.0))
                stats["directional_mean"][target] = float(np.mean(np.tanh(x_s / 2.0)))
                stats["D_mean"][target] = float(np.mean(d_s))
                stats["D_q05"][target], stats["D_q95"][target] = np.quantile(d_s, [.05, .95])
                stats["D_var_observation"][target] = float(np.mean(d_var))
                stats["D_var_state"][target] = float(np.var(d_mean, ddof=0))
                stats["D_var_total"][target] = float(np.var(d_s, ddof=0))
                stats["outside_bounds"][target] = float(np.mean(np.abs(y_s) > 1.0))
                out.at[target, f"fc_volume_convention_h{h}"] = convention
                out.at[target, f"fc_target_dt_h{h}"] = step_dt
        names = {"mean": "fc_mean", "median": "fc_median", "q05": "fc_q05",
                 "q95": "fc_q95", "q01": "fc_q01", "q99": "fc_q99",
                 "prob_positive": "fc_prob_positive", "prob_negative": "fc_prob_negative",
                 "prob_extreme": "fc_prob_extreme", "plugin": "fc_plugin",
                 "directional_mean": "fc_tanh_mean",
                 "D_mean": "fcD_mean",
                 "D_q05": "fcD_q05", "D_q95": "fcD_q95",
                 "D_var_observation": "fcD_var_observation",
                 "D_var_state": "fcD_var_state", "D_var_total": "fcD_var_total",
                 "outside_bounds": "fc_outside_bounds"}
        for key, name in names.items():
            out[f"{name}_h{h}"] = stats[key]
        out[f"fc_duration_mode_h{h}"] = dt_mode
    return out


def add_deviation_breaches(frame: pd.DataFrame, horizons=DEFAULT_HORIZONS, quantile: float = 0.90,
                           window: int = 250, min_periods: int = 50,
                           reset_daily: bool = False) -> pd.DataFrame:
    """Add causal q90 threshold/breach/direction/CDF columns per horizon."""
    out = frame.copy()
    out["day"] = pd.to_datetime(out["day"]).dt.date
    out = out.sort_values(["symbol", "day", "bucket_start"], kind="stable").reset_index(drop=True)
    keys = ["symbol", "day"] if reset_daily else ["symbol"]

    for h in horizons:
        h = int(h)
        dev_col = f"deviation_h{h}"
        if dev_col not in out.columns:
            raise ValueError(f"Missing {dev_col!r}; run add_block_forecasts first.")
        dev = pd.to_numeric(out[dev_col], errors="coerce")
        abs_dev = dev.abs()
        threshold = abs_dev.groupby([out[k] for k in keys], sort=False).transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=min_periods).quantile(quantile))
        out[f"threshold_h{h}"] = threshold

        def _past_cdf(x: pd.Series) -> pd.Series:
            past = x.shift(1)
            mu = past.rolling(window=window, min_periods=min_periods).mean()
            sd = past.rolling(window=window, min_periods=min_periods).std(ddof=1)
            return pd.Series(ndtr((x - mu) / sd.where(sd > 0)), index=x.index)

        out[f"deviation_cdf_h{h}"] = dev.groupby([out[k] for k in keys], sort=False).transform(_past_cdf)
        breach = (abs_dev > threshold) & dev.notna() & threshold.notna()
        out[f"deviation_breach_h{h}"] = breach.fillna(False).astype(bool)
        out[f"toxicity_candidate_h{h}"] = out[f"deviation_breach_h{h}"]  # alias, VPIN_Latent parity
        out[f"breach_direction_h{h}"] = np.select(
            [dev > threshold, dev < -threshold], ["positive", "negative"], default="none")

    if 1 in [int(h) for h in horizons]:
        out["deviation_breach"] = out["deviation_breach_h1"]
        out["toxicity_candidate"] = out["toxicity_candidate_h1"]
        out["toxicity_direction"] = out["breach_direction_h1"]
    return out
