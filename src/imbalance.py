"""Rolling SOI (primary) and VPIN-style imbalance (secondary), req §10.

SOI_{t,W}  = sum(D_hat_j) / sum(V_j)          -- signs cancel
VPIN_{t,W} = sum(|D_hat_j|) / sum(V_j)        -- absolute imbalance accumulates
These are different statistics; VPIN's numerator is sum|D_j|, NEVER |sum D_j|.
Rolling outputs are derived ex-post; the structural model fits bucket-level
(non-overlapping) observations only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling(frame: pd.DataFrame, window: int, min_periods: int | None,
             reset_daily: bool, signed_col: str):
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods is None:
        min_periods = window
    df = frame.copy()
    df["day"] = pd.to_datetime(df["day"]).dt.date
    df = df.sort_values(["symbol", "day", "bucket_start"], kind="stable").reset_index(drop=True)
    signed = pd.to_numeric(df.get(signed_col, df.get("D_hat")), errors="coerce")
    vol = pd.to_numeric(df["volume"], errors="coerce")
    cols = ["symbol", "day"] if reset_daily else ["symbol"]
    g = df.groupby(cols, sort=False, observed=True)
    rolling_signed = signed.groupby([df[c] for c in cols], sort=False).transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).sum())
    rolling_abs = signed.abs().groupby([df[c] for c in cols], sort=False).transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).sum())
    rolling_vol = vol.groupby([df[c] for c in cols], sort=False).transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).sum())
    return df, rolling_signed, rolling_abs, rolling_vol


def rolling_soi(frame: pd.DataFrame, window: int = 50, min_periods: int | None = None,
                reset_daily: bool = True, signed_col: str = "D_hat") -> pd.Series:
    """Rolling signed volume SOI = sum(D_hat)/sum(V) over the window."""
    _, s, _, v = _rolling(frame, window, min_periods, reset_daily, signed_col)
    return (s / v).rename(f"soi_{window}")


def rolling_vpin_style(frame: pd.DataFrame, window: int = 50, min_periods: int | None = None,
                       reset_daily: bool = True, signed_col: str = "D_hat") -> pd.Series:
    """Rolling VPIN-style imbalance = sum(|D_hat|)/sum(V) over the window."""
    _, _, a, v = _rolling(frame, window, min_periods, reset_daily, signed_col)
    return (a / v).rename(f"vpin_style_{window}")


def add_rolling_outputs(frame: pd.DataFrame, windows=(50,), min_periods: int | None = None,
                        reset_daily: bool = True) -> pd.DataFrame:
    """Add soi_<W> and vpin_style_<W> columns for each window."""
    out = frame.copy()
    for w in windows:
        out[f"soi_{int(w)}"] = rolling_soi(out, int(w), min_periods, reset_daily).to_numpy()
        out[f"vpin_style_{int(w)}"] = rolling_vpin_style(out, int(w), min_periods, reset_daily).to_numpy()
    return out
