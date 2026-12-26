"""Observation layer: BVC frame -> model frame, and trade-size mark moments.

Working observation (req §6):
    Y_j = [log(dt_j), D_hat_j]
    h(S_j) = [c_delta - A_j, dt_j * m1 * e^{A_j} * tanh(X_j/2)]
    H_j = diag(R_delta, dt_j * m2 * e^{A_j} + R_D)

`dt` is elapsed time between successive bucket ends within a symbol-day
(minutes by default). First bucket of a day uses its own duration and is
flagged; overnight gaps never enter dt (daily filter reset, locked choice).
D_hat is RAW signed volume (buy_volume - sell_volume), not the normalized
`signed_imbalance` column from bvc.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_mark_moments(trades: pd.DataFrame, trim_quantiles: tuple[float, float] | None = None):
    """Empirical raw moments m1=E[M], m2=E[M^2] of unsigned trade sizes.

    Returns (summary_dict, daily_df). Trimming, if configured, is applied
    only to the moment estimate and recorded; the raw trades are untouched.
    Buy/sell-specific mark equality cannot be tested from unsigned sizes.
    """
    if "vol" not in trades.columns:
        raise ValueError("trades must contain a 'vol' column")
    sizes = pd.to_numeric(trades["vol"], errors="coerce").dropna()
    sizes = sizes[sizes > 0]
    used = sizes
    trim_note = "none"
    if trim_quantiles is not None:
        lo, hi = trim_quantiles
        lo_v, hi_v = sizes.quantile(lo), sizes.quantile(hi)
        used = sizes[(sizes >= lo_v) & (sizes <= hi_v)]
        trim_note = f"kept [{lo_v:g}, {hi_v:g}] ({len(used)}/{len(sizes)} trades)"

    def _moments(s: pd.Series) -> dict:
        m1 = float(s.mean())
        m2 = float((s ** 2).mean())
        return {
            "n": int(len(s)), "m1": m1, "m2": m2,
            "variance": float(m2 - m1 ** 2), "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "skew": float(s.skew()), "excess_kurtosis": float(s.kurtosis()),
            "min": float(s.min()), "p50": float(s.median()),
            "p95": float(s.quantile(0.95)), "p99": float(s.quantile(0.99)), "max": float(s.max()),
        }

    summary = _moments(used)
    n_top = max(1, int(round(0.01 * len(used))))
    summary["top_1pct_share"] = float(used.nlargest(n_top).sum() / used.sum()) if used.sum() > 0 else np.nan
    summary["trim"] = trim_note
    summary["sample_period"] = (
        f"{trades['ts'].min()} .. {trades['ts'].max()}" if "ts" in trades.columns else "unknown"
    )
    daily = (
        trades.assign(_m=pd.to_numeric(trades["vol"], errors="coerce"))
        .query("_m > 0")
        .groupby(trades["day"].astype(str))["_m"]
        .agg(n="size", m1="mean", m2=lambda s: float((s ** 2).mean()))
        .reset_index(names=["day", "n", "m1", "m2"])
        if "day" in trades.columns else pd.DataFrame()
    )
    return summary, daily


def anchored_c_delta(volume_target: float, m1: float) -> float:
    """Fixed duration intercept for the anchored spec: log(V_target / m1).

    With log(dt) = c_delta - A and E[V] = dt*m1*e^A, fixing
    c_delta = log(V_target/m1) anchors E[V] = V_target, so the activity
    level A keeps its physical arrivals-rate meaning without adding V
    as a likelihood observation.
    """
    if volume_target is None or not np.isfinite(volume_target) or volume_target <= 0:
        raise ValueError("volume_target must be a positive finite number")
    if m1 is None or not np.isfinite(m1) or m1 <= 0:
        raise ValueError("m1 must be a positive finite number")
    return float(np.log(float(volume_target) / float(m1)))


def build_model_frame(bvc: pd.DataFrame, time_unit: str = "minutes",
                      target_volume: float | None = None) -> pd.DataFrame:
    """Add D_hat (raw), dt, log_dt and validity flags to one BVC frame.

    target_volume: effective fixed-volume bucket target for this series
    (carried as a constant `volume_target` column; used only to anchor
    c_delta in the anchored observation mode, never as an observation).
    """
    required = {"symbol", "day", "bucket_start", "bucket_end", "volume",
                "buy_volume", "sell_volume", "n_trades"}
    missing = required.difference(bvc.columns)
    if missing:
        raise ValueError(f"Missing BVC columns: {sorted(missing)}")
    if time_unit not in {"minutes", "seconds"}:
        raise ValueError("time_unit must be 'minutes' or 'seconds'")

    df = bvc.copy()
    df["buy_volume"] = pd.to_numeric(df["buy_volume"], errors="coerce")
    df["sell_volume"] = pd.to_numeric(df["sell_volume"], errors="coerce")
    df["D_hat"] = df["buy_volume"] - df["sell_volume"]  # raw signed volume

    group = df.groupby(["symbol", "day"], sort=False, observed=True)
    df["is_first_bucket"] = group.cumcount() == 0
    prev_end = group["bucket_end"].shift(1)
    elapsed_s = (df["bucket_end"] - prev_end).dt.total_seconds()
    own_dur_s = pd.to_numeric(df.get("duration_seconds"), errors="coerce")
    if own_dur_s is None:
        own_dur_s = (df["bucket_end"] - df["bucket_start"]).dt.total_seconds()
    df["dt_seconds"] = elapsed_s.where(~df["is_first_bucket"], own_dur_s)
    df["dt"] = df["dt_seconds"] / 60.0 if time_unit == "minutes" else df["dt_seconds"]
    df["log_dt"] = np.where(df["dt"] > 0, np.log(df["dt"].where(df["dt"] > 0)), np.nan)
    df["obs_valid"] = df["D_hat"].notna() & np.isfinite(df["D_hat"]) & (df["dt"] > 0)
    df["volume_target"] = float(target_volume) if target_volume is not None else np.nan
    df["series"] = df["clock"].astype(str) if "clock" in df.columns else ""
    return df


def observation_mean(state: np.ndarray, dt: float, m1: float, c_delta: float) -> np.ndarray:
    """h(S) = [c_delta - A, dt*m1*e^A*tanh(X/2)] for state [X, A]."""
    X, A = float(state[0]), float(state[1])
    return np.array([c_delta - A,
                     dt * m1 * np.exp(np.clip(A, -50, 50)) * np.tanh(X / 2.0)])


def observation_cov(state_A: float, dt: float, m2: float, r_d: float, r_delta: float) -> np.ndarray:
    """Diagonal working covariance H = diag(R_delta, dt*m2*e^A + R_D)."""
    var_d = dt * m2 * np.exp(np.clip(state_A, -50, 50)) + r_d
    return np.diag([r_delta, max(var_d, 1e-12)])
