"""Plots for the OU-Poisson QML pipeline.

Gapless bucket-index axis with day separators (VPIN_Latent convention).
Each function takes ONE series frame (any slice works: by date, .iloc, mask)
and only plots precomputed columns -- no re-estimation here.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats as _stats


def _save(fig, output_path, show):
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _prepare(df: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    out = df.copy()
    if symbol is not None:
        out = out.loc[out["symbol"].astype(str) == str(symbol)]
    elif "symbol" in out.columns and out["symbol"].nunique() > 1:
        raise ValueError("Multiple symbols: pass symbol='...' to plot one at a time.")
    if out.empty:
        raise ValueError("No rows to plot.")
    out["bucket_start"] = pd.to_datetime(out["bucket_start"], utc=True)
    return out.sort_values("bucket_start", kind="stable").reset_index(drop=True)


def _gapless_axis(df: pd.DataFrame, timezone: str | None = None):
    display = df["bucket_start"]
    if timezone:
        display = display.dt.tz_convert(timezone)
    day = display.dt.date
    boundaries = np.flatnonzero(day.ne(day.shift()).fillna(True).to_numpy())[1:]
    sample = np.linspace(0, len(df) - 1, min(12, max(2, len(df)))).astype(int) if len(df) else np.array([], dtype=int)
    tick_pos = np.unique(np.concatenate([boundaries, sample])) if len(df) else np.array([], dtype=int)
    tick_labels = [display.iloc[int(i)].strftime("%d-%m %H:%M") for i in tick_pos]
    return np.arange(len(df), dtype=float), boundaries, tick_pos, tick_labels


def _draw_day_lines(axes, boundaries):
    for ax in np.atleast_1d(axes):
        for b in boundaries:
            ax.axvline(float(b) - 0.5, color="0.55", linewidth=0.8, linestyle="--", alpha=0.7, zorder=0)


def _draw_candles(ax, df: pd.DataFrame, x: np.ndarray, width: float = 0.65):
    for xpos, row in zip(x, df.itertuples(index=False)):
        o, h, l, c = row.open, row.high, row.low, row.close
        if not np.all(np.isfinite([o, h, l, c])):
            continue
        color = "tab:green" if c >= o else "tab:red"
        ax.vlines(xpos, l, h, color=color, linewidth=0.8, alpha=0.9)
        if c == o:
            ax.hlines(o, xpos - width / 2, xpos + width / 2, color=color, linewidth=1.2)
        else:
            ax.add_patch(Rectangle((xpos - width / 2, min(o, c)), width, abs(c - o),
                                   facecolor=color, edgecolor=color, linewidth=0.5, alpha=0.8))


def _finish(fig, axes, x, tick_pos, tick_labels, title, output_path, show, timezone=None):
    for ax in np.atleast_1d(axes):
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=8)
        ax.grid(True, alpha=0.2)
    fig.suptitle(title, fontsize=13)
    if np.atleast_1d(axes).size:
        np.atleast_1d(axes)[-1].set_xlabel(f"Bucket ({timezone or 'UTC'}, session gaps omitted)")
    return _save(fig, output_path, show), axes


def plot_state_price(df: pd.DataFrame, symbol: str | None = None, title: str | None = None,
                     output_path=None, timezone: str | None = None, show: bool = False,
                     figsize=(16, 11)):
    """Price candles | actual D_hat | scaled model D (V*tanh(X/2)) | std innovation.

    Actual and scaled-model signed volume get separate panels (shared
    y-limits) so the model lines are visible despite the scale gap in raw
    mu_D units. Scaled columns are computed on the fly if absent.
    """
    df = _prepare(df, symbol)
    if "D_pred_scaled" not in df.columns and "X_pred" in df.columns:
        try:
            from .forecasts import add_scaled_signed_volume
        except ImportError:
            from forecasts import add_scaled_signed_volume
        df = add_scaled_signed_volume(df)
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.6, 1.8, 1.8, 1.0]})
    _draw_candles(axes[0], df, x)
    axes[0].set_ylabel("Price"); axes[0].set_title("Price (OHLC)")
    # Panel 2: actual signed volume alone
    axes[1].plot(x, df["D_hat"], color="0.35", lw=0.8, alpha=0.7, label="BVC signed volume D_hat")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("Signed volume"); axes[1].set_title("Actual BVC signed volume D_hat")
    axes[1].legend(loc="best", fontsize=8)
    # Panel 3: model signed volume scaled to actual bucket volume, own panel
    if "D_pred_scaled" in df.columns:
        axes[2].plot(x, df["D_pred_scaled"], color="tab:blue", lw=1.1, label="Predicted D scaled = V*tanh(X_pred/2)")
    if "D_filt_scaled" in df.columns:
        axes[2].plot(x, df["D_filt_scaled"], color="tab:orange", lw=1.1, label="Fitted D scaled = V*tanh(X_filt/2)")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_ylabel("Signed volume (scaled)"); axes[2].set_title("Model signed volume scaled to bucket volume V")
    axes[2].legend(loc="best", fontsize=8)
    axes[1].set_ylim(axes[2].get_ylim())  # shared scale: honestly comparable panels
    if "innov_D_z" in df.columns:
        axes[3].plot(x, df["innov_D_z"], color="tab:purple", lw=0.8, label="Standardised innovation (D)")
        for s in (2.0, -2.0):
            axes[3].axhline(s, color="tab:red", ls="--", lw=0.9)
        axes[3].set_ylabel("Innovation z"); axes[3].legend(loc="best", fontsize=8)
    _draw_day_lines(axes, boundaries)
    return _finish(fig, axes, x, tick_pos, tick_labels,
                   title or f"{df['symbol'].iloc[0]}: price, signed volume, innovation",
                   output_path, show, timezone)


def plot_states(df: pd.DataFrame, symbol: str | None = None, title: str | None = None,
                output_path=None, timezone: str | None = None, show: bool = False, figsize=(16, 7)):
    """Filtered directional state X_t and activity state A_t."""
    df = _prepare(df, symbol)
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, constrained_layout=True)
    for ax, col, lab in ((axes[0], "X_filt", "Directional pressure X (filtered)"),
                         (axes[1], "A_filt", "Log activity A (filtered)")):
        if col in df.columns:
            ax.plot(x, df[col], lw=0.9, color="tab:blue")
        if ("X_pred" if col.startswith("X") else "A_pred") in df.columns:
            ax.plot(x, df["X_pred" if col.startswith("X") else "A_pred"], lw=0.7, ls="--",
                    color="tab:orange", label="One-step predicted")
            ax.legend(fontsize=8)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel(col); ax.set_title(lab)
    _draw_day_lines(axes, boundaries)
    return _finish(fig, axes, x, tick_pos, tick_labels,
                   title or f"{df['symbol'].iloc[0]}: latent states", output_path, show, timezone)


def plot_duration_fit(df: pd.DataFrame, symbol: str | None = None, title: str | None = None,
                      output_path=None, timezone: str | None = None, show: bool = False, figsize=(16, 5)):
    """Observed log duration vs model-implied (filtered/predicted) activity."""
    df = _prepare(df, symbol)
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.plot(x, df["log_dt"], color="0.35", lw=0.8, alpha=0.6, label="Observed log(dt)")
    if "logdt_filt" in df.columns:
        ax.plot(x, df["logdt_filt"], color="tab:blue", lw=1.0, label="Fitted c_delta - A_filt")
    if "logdt_pred" in df.columns:
        ax.plot(x, df["logdt_pred"], color="tab:orange", lw=0.9, ls="--", label="Predicted c_delta - A_pred")
    ax.set_ylabel("log(dt)"); ax.set_title("Activity/duration fit (approximation: endogenous stopping time)")
    ax.legend(fontsize=8)
    _draw_day_lines([ax], boundaries)
    return _finish(fig, [ax], x, tick_pos, tick_labels,
                   title or "Duration fit", output_path, show, timezone)


def plot_buy_sell(df: pd.DataFrame, symbol: str | None = None, title: str | None = None,
                  output_path=None, timezone: str | None = None, show: bool = False, figsize=(16, 8)):
    """Buy volume (actual vs pred/filt) and sell volume (actual vs pred/filt), own panels."""
    df = _prepare(df, symbol)
    if "buy_pred" not in df.columns:
        try:
            from .forecasts import add_expected_buy_sell
        except ImportError:
            from forecasts import add_expected_buy_sell
        df = add_expected_buy_sell(df)  # needs m1 column/frame or volume_target path in caller
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, constrained_layout=True)
    for ax, actual, pred, filt, lab in (
            (axes[0], "buy_volume", "buy_pred", "buy_filt", "Buy volume"),
            (axes[1], "sell_volume", "sell_pred", "sell_filt", "Sell volume")):
        ax.plot(x, df[actual], color="0.35", lw=0.8, alpha=0.6, label=f"Actual BVC {actual}")
        if pred in df.columns:
            ax.plot(x, df[pred], color="tab:blue", lw=1.0, label=f"Predicted {pred}")
        if filt in df.columns:
            ax.plot(x, df[filt], color="tab:orange", lw=1.0, label=f"Fitted {filt}")
        ax.set_ylabel(lab); ax.set_title(f"{lab}: BVC actual vs model expected")
        ax.legend(loc="best", fontsize=8)
    lo = min(float(df["buy_volume"].min()), float(df["sell_volume"].min()))
    hi = max(float(df["buy_volume"].max()), float(df["sell_volume"].max()))
    for ax in axes:
        ax.set_ylim(lo, hi)
    _draw_day_lines(axes, boundaries)
    return _finish(fig, axes, x, tick_pos, tick_labels,
                   title or f"{df['symbol'].iloc[0]}: buy vs sell volume (actual vs model)",
                   output_path, show, timezone)


def plot_rolling_soi_vpin(df: pd.DataFrame, soi_col: str = "soi_50", vpin_col: str = "vpin_style_50",
                          symbol: str | None = None, title: str | None = None,
                          output_path=None, timezone: str | None = None, show: bool = False, figsize=(16, 6),
                          model_soi_col: str | None = None, model_vpin_col: str | None = None):
    """Rolling signed SOI vs VPIN-style absolute imbalance (different statistics).

    Optional dashed overlays: model-implied SOI/VPIN-style columns
    (diagnostics.add_model_rolling_outputs). Auto-detected from the window
    suffix of soi_col/vpin_col when not passed explicitly.
    """
    df = _prepare(df, symbol)
    _win = soi_col.rsplit("_", 1)[-1]
    model_soi_col = model_soi_col or (f"soi_model_{_win}" if f"soi_model_{_win}" in df.columns else None)
    model_vpin_col = model_vpin_col or (f"vpin_model_{_win}" if f"vpin_model_{_win}" in df.columns else None)
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, constrained_layout=True)
    if soi_col in df.columns:
        axes[0].plot(x, df[soi_col], lw=0.9, color="tab:blue", label=soi_col)
    if model_soi_col and model_soi_col in df.columns:
        axes[0].plot(x, df[model_soi_col], lw=1.1, color="tab:orange", ls="--", label=f"model {model_soi_col}")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("SOI"); axes[0].set_title("Rolling signed volume SOI (signs cancel)")
    axes[0].legend(fontsize=8)
    if vpin_col in df.columns:
        axes[1].plot(x, df[vpin_col], lw=0.9, color="tab:red", label=vpin_col)
    if model_vpin_col and model_vpin_col in df.columns:
        axes[1].plot(x, df[model_vpin_col], lw=1.1, color="tab:purple", ls="--", label=f"model {model_vpin_col}")
    axes[1].set_ylabel("VPIN-style"); axes[1].set_title("Rolling VPIN-style imbalance (sum|D|/sumV)")
    axes[1].set_ylim(0, 1); axes[1].legend(fontsize=8)
    _draw_day_lines(axes, boundaries)
    return _finish(fig, axes, x, tick_pos, tick_labels,
                   title or "Rolling SOI vs VPIN-style", output_path, show, timezone)


def _clean_returns(df: pd.DataFrame) -> np.ndarray:
    if "return" not in df.columns:
        raise ValueError("Requires BVC 'return' column.")
    vals = pd.to_numeric(df["return"], errors="coerce").to_numpy(float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        raise ValueError("Need at least 10 finite returns.")
    return vals


def summarize_returns(df: pd.DataFrame) -> dict:
    vals = _clean_returns(df)
    jb_stat, jb_p = _stats.jarque_bera(vals)
    return {"n": int(len(vals)), "mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
            "skew": float(_stats.skew(vals)), "excess_kurtosis": float(_stats.kurtosis(vals)),
            "jarque_bera_stat": float(jb_stat), "jarque_bera_p": float(jb_p)}


def plot_residuals(df: pd.DataFrame, col: str = "std_residual_D", title: str | None = None,
                   output_path=None, show: bool = False, figsize=(12, 5), acf_lags: int = 20):
    """Histogram + Normal QQ + ACF of a standardised residual/innovation column."""
    try:
        from .diagnostics import acf as _acf
    except ImportError:
        from diagnostics import acf as _acf
    vals = pd.to_numeric(df.get(col), errors="coerce").dropna().to_numpy(float)
    if len(vals) < 10:
        raise ValueError(f"Need >=10 finite values in {col!r}.")
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    axes[0].hist(vals, bins=40, color="tab:blue", alpha=0.7)
    xs = np.linspace(-4, 4, 200)
    axes[0].plot(xs, _stats.norm.pdf(xs, vals.mean(), vals.std(ddof=1)) * len(vals) * (vals.max() - vals.min()) / 40,
                 color="tab:red", lw=1.2, label="Matched Normal")
    axes[0].set_title(f"Histogram: {col}"); axes[0].legend(fontsize=8)
    # (osm, osr), _ = _stats.probplot(vals, dist="norm", fit=False)
    theo = _stats.norm.ppf((np.arange(1, len(vals) + 1) - 0.5) / len(vals), vals.mean(), vals.std(ddof=1))
    axes[1].scatter(theo, np.sort(vals), s=6, alpha=0.6)
    axes[1].plot(theo, theo, color="tab:red", lw=1.0)
    axes[1].set_xlabel("Theoretical Normal quantiles"); axes[1].set_ylabel("Empirical")
    axes[1].set_title("Normal QQ")
    r = _acf(vals, acf_lags)
    axes[2].bar(range(len(r)), r, color="tab:green", alpha=0.7)
    band = 1.96 / np.sqrt(len(vals))
    axes[2].axhline(band, color="tab:red", ls="--", lw=0.9); axes[2].axhline(-band, color="tab:red", ls="--", lw=0.9)
    axes[2].set_title("Residual ACF"); axes[2].set_xlabel("Lag")
    fig.suptitle(title or f"Residual diagnostics: {col}")
    return _save(fig, output_path, show), axes


def plot_return_kde(df: pd.DataFrame, title: str | None = None, output_path=None,
                    show: bool = False, figsize=(10, 5), bins: int = 50):
    vals = _clean_returns(df)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.hist(vals, bins=bins, density=True, color="tab:blue", alpha=0.5, label="Empirical returns")
    xs = np.linspace(vals.min(), vals.max(), 400)
    ax.plot(xs, _stats.norm.pdf(xs, vals.mean(), vals.std(ddof=1)), color="tab:red",
            lw=1.4, label="Matched Normal")
    kde = _stats.gaussian_kde(vals)
    ax.plot(xs, kde(xs), color="tab:green", lw=1.2, label="Gaussian KDE")
    ax.set_title(title or "Bucket log returns: KDE vs Normal"); ax.legend(fontsize=8)
    return _save(fig, output_path, show), ax


def plot_return_ppqq(df: pd.DataFrame, title: str | None = None, output_path=None,
                     show: bool = False, figsize=(11, 5)):
    vals = _clean_returns(df)
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    p = (np.arange(1, len(vals) + 1) - 0.5) / len(vals)
    emp = np.sort(_stats.norm.cdf((vals - vals.mean()) / vals.std(ddof=1)))
    axes[0].plot(p, emp, ".", ms=3, alpha=0.6)
    axes[0].plot(p, p, color="tab:red", lw=1.0)
    axes[0].set_title("P-P vs Normal"); axes[0].set_xlabel("Theoretical CDF"); axes[0].set_ylabel("Empirical CDF")
    theo = _stats.norm.ppf(p)
    axes[1].scatter(theo, np.sort((vals - vals.mean()) / vals.std(ddof=1)), s=5, alpha=0.6)
    axes[1].plot(theo, theo, color="tab:red", lw=1.0)
    axes[1].set_title("Q-Q vs Normal (z)"); axes[1].set_xlabel("Normal quantiles"); axes[1].set_ylabel("Empirical z")
    fig.suptitle(title or "Return P-P / Q-Q vs Normal")
    return _save(fig, output_path, show), axes


def plot_horizon_forecast(df: pd.DataFrame, horizon: int, symbol: str | None = None,
                          title: str | None = None, output_path=None,
                          timezone: str | None = None, show: bool = False, figsize=(16, 10)):
    """One horizon figure: OHLC+Close | actual y vs fc_h{h} | deviation vs +/-threshold.

    df is any slice of a filtered frame holding fc_h{h}/deviation_h{h}
    (forecasts.add_block_forecasts output). Breach buckets (deviation_breach_h{h})
    are shaded across all panels.
    """
    h = int(horizon)
    df = _prepare(df, symbol)
    y_col = "signed_imbalance" if "signed_imbalance" in df.columns else None
    if y_col is None:
        df["signed_imbalance"] = pd.to_numeric(df["D_hat"], errors="coerce") / pd.to_numeric(df["volume"], errors="coerce")
        y_col = "signed_imbalance"
    required = {y_col, f"fc_h{h}", f"deviation_h{h}"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"plot_horizon_forecast(h={h}) missing columns {sorted(missing)}; "
                         "run forecasts.add_block_forecasts first.")
    x, boundaries, tick_pos, tick_labels = _gapless_axis(df, timezone)
    breach_col = f"deviation_breach_h{h}"
    toxic = df[breach_col].fillna(False).astype(bool).to_numpy() if breach_col in df.columns \
        else np.zeros(len(df), dtype=bool)

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.8, 2.0, 1.6]})
    price_ax, fc_ax, dev_ax = axes
    for i in np.flatnonzero(toxic):
        for a in axes:
            a.axvspan(x[i] - 0.5, x[i] + 0.5, alpha=0.10, color="tab:orange", lw=0)
    _draw_candles(price_ax, df, x)
    close_ax = price_ax.twinx()
    close_ax.plot(x, df["close"], color="tab:blue", lw=1.1, label="Close")
    price_ax.set_ylabel("OHLC"); close_ax.set_ylabel("Close")
    price_ax.set_title("Price (candles) + Close")

    fc_ax.plot(x, df[y_col], color="0.35", lw=0.9, alpha=0.6, label="Actual y (D_hat/volume)")
    mean_col, median_col = f"fc_mean_h{h}", f"fc_median_h{h}"
    q05_col, q95_col = f"fc_q05_h{h}", f"fc_q95_h{h}"
    q01_col, q99_col = f"fc_q01_h{h}", f"fc_q99_h{h}"
    if all(c in df.columns for c in (q01_col, q99_col)):
        fc_ax.fill_between(x, pd.to_numeric(df[q01_col], errors="coerce"),
                           pd.to_numeric(df[q99_col], errors="coerce"),
                           color="tab:blue", alpha=.10, label="98% predictive interval")
    if all(c in df.columns for c in (q05_col, q95_col)):
        fc_ax.fill_between(x, pd.to_numeric(df[q05_col], errors="coerce"),
                           pd.to_numeric(df[q95_col], errors="coerce"),
                           color="tab:blue", alpha=.20, label="90% predictive interval")
    if mean_col in df.columns:
        fc_ax.plot(x, df[mean_col], color="tab:red", lw=1.4, label="Integrated predictive mean")
        if median_col in df.columns:
            fc_ax.plot(x, df[median_col], color="tab:purple", lw=1.1, ls=":",
                       label="Predictive median")
        # The previous point forecast remains visible to compare plug-in and
        # integrated means, including in samples where the two nearly agree.
        plugin_col = f"fc_plugin_h{h}" if f"fc_plugin_h{h}" in df.columns else f"fc_h{h}"
        fc_ax.plot(x, df[plugin_col], color="tab:gray", lw=.9, ls="--",
                   alpha=.8, label="Plug-in state forecast")
    else:
        fc_ax.plot(x, df[f"fc_h{h}"], color="tab:red", lw=1.4, label=f"Block forecast {h}p")
    if "X_pred" in df.columns and h == 1:
        fc_ax.plot(x, np.tanh(pd.to_numeric(df["X_pred"], errors="coerce") / 2.0),
                   color="tab:blue", lw=0.9, ls="--", alpha=0.7, label="1-step predicted tanh(X/2)")
    if toxic.any():
        fc_ax.scatter(x[toxic], df[y_col].to_numpy(float)[toxic], s=30, marker="o",
                      facecolors="none", edgecolors="tab:red", linewidths=0.9,
                      label=f"Breach ({h}p)", zorder=5)
    fc_ax.set_ylim(-1.05, 1.05); fc_ax.set_ylabel("Normalised imbalance")
    fc_ax.set_title(f"Actual vs {h}-period block forecast"); fc_ax.legend(loc="best", fontsize=8, ncol=3)

    dev_ax.axhline(0.0, color="black", lw=0.8)
    thr_col = f"threshold_h{h}"
    if thr_col in df.columns:
        dev_ax.plot(x, df[thr_col], color="tab:red", ls="--", lw=1.0, label="Causal q90 threshold")
        dev_ax.plot(x, -df[thr_col], color="tab:red", ls="--", lw=1.0)
    dev_ax.plot(x, df[f"deviation_h{h}"], color="tab:purple", lw=1.0, label=f"Deviation vs fc_h{h}")
    if toxic.any():
        dev_ax.scatter(x[toxic], df[f"deviation_h{h}"].to_numpy(float)[toxic],
                       color="tab:red", s=20, label=f"Breach ({h}p)")
    dev_ax.set_ylabel(f"Deviation (h={h})"); dev_ax.set_title("Signed deviation with causal q90 band")
    prob_col = f"fc_prob_extreme_h{h}"
    if prob_col in df.columns:
        prob_ax = dev_ax.twinx()
        prob_ax.plot(x, df[prob_col], color="tab:orange", lw=1.0, alpha=.85,
                     label="P(|imbalance| > threshold)")
        prob_ax.set_ylim(0, 1); prob_ax.set_ylabel("Extreme-event probability")
        h1, l1 = dev_ax.get_legend_handles_labels()
        h2, l2 = prob_ax.get_legend_handles_labels()
        dev_ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8, ncol=2)
    else:
        dev_ax.legend(loc="best", fontsize=8, ncol=2)
    _draw_day_lines(axes, boundaries)
    return _finish(fig, axes, x, tick_pos, tick_labels,
                   title or f"{df['symbol'].iloc[0]}: {h}p forecast vs actual",
                   output_path, show, timezone)
