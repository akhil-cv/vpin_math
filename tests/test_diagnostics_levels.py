import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from diagnostics import (
    activity_diagnostics, add_model_rolling_outputs, directional_diagnostics,
    imbalance_diagnostics, model_diagnostics_summary, rolling_diagnostics, volume_diagnostics,
)
from estimation import filter_with_params
from forecasts import add_block_forecasts, add_deviation_breaches, add_expected_buy_sell, add_scaled_signed_volume
from ou_poisson import OuPoissonConfig
from simulation import simulate_ou_poisson

TRUE = dict(x_bar=0.2, kappa_x=0.05, sigma_x=0.11, a_bar=2.0,
            kappa_a=0.03, sigma_a=0.07, rho=0.3)
M1, M2 = 100.0, 30000.0


def _frame(sigma_x=0.11, seed=31):
    frame, _ = simulate_ou_poisson(TRUE, M1, M2, n_days=6, buckets_per_day=80, seed=seed)
    frame["signed_imbalance"] = frame["D_hat"] / frame["volume"].replace(0, np.nan)
    frame["volume_target"] = M1 * np.exp(2.0)
    cfg = OuPoissonConfig(m1=M1, m2=M2, seed=42)
    params = dict(TRUE, sigma_x=sigma_x, c_delta=2.0, r_delta=0.05, m1=M1)
    result, _ = filter_with_params(frame, params, cfg)
    result["signed_imbalance"] = result["D_hat"] / result["volume"].replace(0, np.nan)
    result = add_block_forecasts(result, params, horizons=(1, 5, 15), m1=M1)
    result = add_deviation_breaches(result, horizons=(1, 5, 15), window=50, min_periods=20)
    result = add_scaled_signed_volume(result)
    result = add_expected_buy_sell(result, m1=M1)
    days = sorted(result["day"].unique())
    result["split"] = np.where(pd.to_datetime(result["day"]).dt.date <= days[3], "calibration", "test")
    return result, params


def test_level_tables_exist_with_expected_columns():
    frame, params = _frame()
    act = activity_diagnostics(frame, params=params, m1=M1)
    assert any(c.startswith("activity_arrivals_ratio") for c in act.columns)
    vol = volume_diagnostics(frame, params=params, m1=M1)
    for prefix in ("buy_rmse", "sell_rmse", "total_rmse", "buy_corr"):
        assert prefix in vol.columns
    imb = imbalance_diagnostics(frame)
    assert "imbalance_pred_pseudo_r2" in imb.columns
    assert "imbalance_coverage95" in imb.columns


def test_directional_collapse_flag():
    frame, params = _frame(sigma_x=0.0)
    d = directional_diagnostics(frame, params=params)
    assert bool(d.iloc[0]["direction_collapsed"]) is True
    assert float(d.iloc[0]["direction_sigma_x"]) == 0.0


def test_rolling_and_rollup():
    frame, params = _frame()
    frame = add_model_rolling_outputs(frame, windows=(50,), m1=M1)
    assert {"soi_model_50", "vpin_model_50"} <= set(frame.columns)
    assert np.isfinite(frame["soi_model_50"]).sum() > 100
    roll = rolling_diagnostics(frame, windows=(50,), m1=M1)
    assert "rolling_soi_rmse" in roll.columns or any(c.startswith("rolling_soi") for c in roll.columns)
    summary = model_diagnostics_summary(frame, params=params, m1=M1, windows=(50,))
    assert len(summary) >= 1
    cols = set(summary.columns)
    assert any(c.startswith("direction_") for c in cols)
    assert any(c.startswith("buy_") for c in cols)
    assert any(c.startswith("rolling_") for c in cols)


def test_buy_sell_plot_smoke():
    import matplotlib
    matplotlib.use("Agg")
    from plots import plot_buy_sell, plot_rolling_soi_vpin

    frame, _params = _frame()
    frame = add_model_rolling_outputs(frame, windows=(50,), m1=M1)
    fig, axes = plot_buy_sell(frame)
    assert len(axes) == 2
    import matplotlib.pyplot as plt
    plt.close(fig)
    fig, axes = plot_rolling_soi_vpin(frame, soi_col="soi_50", vpin_col="vpin_style_50")
    assert len(axes) == 2
    plt.close(fig)
