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

DEFAULT_HORIZONS = (1, 5, 15)


def _y(frame: pd.DataFrame, y_col: str) -> pd.Series:
    if y_col in frame.columns:
        return pd.to_numeric(frame[y_col], errors="coerce")
    vol = pd.to_numeric(frame["volume"], errors="coerce")
    return pd.to_numeric(frame["D_hat"], errors="coerce") / vol


def add_block_forecasts(frame: pd.DataFrame, params: dict, horizons=DEFAULT_HORIZONS,
                        y_col: str = "signed_imbalance", dt_mode: str = "actual") -> pd.DataFrame:
    """Add target-aligned fc_h{h} and deviation_h{h} = y - fc_h{h} columns."""
    if dt_mode not in {"actual", "median"}:
        raise ValueError("dt_mode must be 'actual' or 'median'")
    out = frame.copy()
    out["day"] = pd.to_datetime(out["day"]).dt.date
    out = out.sort_values(["symbol", "day", "bucket_start"], kind="stable").reset_index(drop=True)
    y = _y(out, y_col).to_numpy(float)
    out["y_forecast_target"] = y
    dt = pd.to_numeric(out["dt"], errors="coerce").to_numpy(float)
    x_filt = pd.to_numeric(out["X_filt"], errors="coerce").to_numpy(float)
    x_pred = pd.to_numeric(out["X_pred"], errors="coerce").to_numpy(float)
    x_bar, kappa_x = float(params["x_bar"]), float(params["kappa_x"])

    group_idx = [np.asarray(sorted(idx)) for idx in
                 out.groupby(["symbol", "day"], sort=False, observed=True).groups.values()]

    for h in horizons:
        h = int(h)
        fc = np.full(len(out), np.nan)
        if h == 1:
            fc = np.tanh(x_pred / 2.0)  # exactly the 1-step predicted normalised mean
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
                        elapsed += dt[t] if dt_mode == "actual" and np.isfinite(dt[t]) else med_dt
                        x_path = x_bar + np.exp(-kappa_x * elapsed) * (x_filt[a] - x_bar)
                        fc[t] = np.tanh(x_path / 2.0)
        out[f"fc_h{h}"] = fc
        out[f"deviation_h{h}"] = y - fc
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
