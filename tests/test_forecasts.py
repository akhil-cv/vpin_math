import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from diagnostics import forecast_scores
from estimation import filter_with_params
from forecasts import add_block_forecasts, add_deviation_breaches
from ou_poisson import OuPoissonConfig
from simulation import simulate_ou_poisson

TRUE = dict(x_bar=0.2, kappa_x=0.05, sigma_x=0.11, a_bar=2.0,
            kappa_a=0.03, sigma_a=0.07, rho=0.3)


def _filtered_frame(seed=11, n_days=6, buckets=80):
    cfg = OuPoissonConfig(m1=100.0, m2=30000.0, seed=42)
    frame, _ = simulate_ou_poisson(TRUE, 100.0, 30000.0, n_days=n_days,
                                   buckets_per_day=buckets, seed=seed)
    # signed_imbalance as BVC would emit it (normalised), for the forecast target
    frame["signed_imbalance"] = frame["D_hat"] / frame["volume"].where(frame["volume"] > 0)
    params = dict(TRUE, c_delta=TRUE["a_bar"], r_delta=0.05)
    result, _ = filter_with_params(frame, params, cfg)
    result["signed_imbalance"] = result["D_hat"] / result["volume"].where(result["volume"] > 0)
    return result, params


def test_block_forecasts_h1_equals_tanh_xpred_and_first_block_nan():
    frame, params = _filtered_frame()
    out = add_block_forecasts(frame, params, horizons=(1, 5, 15))
    # h=1 is exactly tanh(X_pred/2) on every row with a predicted state
    ok = np.isfinite(out["X_pred"])
    assert np.allclose(out.loc[ok, "fc_h1"], np.tanh(out.loc[ok, "X_pred"] / 2.0), atol=1e-12)
    # h=5: first block of each symbol-day (first 5 buckets) has no forecast
    first_day = out[out["day"] == out["day"].iloc[0]]
    assert first_day["fc_h5"].iloc[:5].isna().all()
    assert first_day["fc_h5"].iloc[5:10].notna().all()
    # deviation identity and bounds
    assert np.allclose(out["deviation_h5"].dropna(),
                       out.loc[out["deviation_h5"].dropna().index, "signed_imbalance"]
                       - out.loc[out["deviation_h5"].dropna().index, "fc_h5"])
    assert out["fc_h15"].dropna().abs().max() <= 1.0


def test_breach_threshold_is_causal():
    frame, params = _filtered_frame()
    out = add_block_forecasts(frame, params, horizons=(5,))
    out = add_deviation_breaches(out, horizons=(5,), quantile=0.90, window=50, min_periods=20)
    # perturb one deviation; its own threshold (shift(1)) must not move, later ones may
    i = 120
    orig_thr = out.loc[i, "threshold_h5"]
    perturbed = out.copy()
    perturbed.loc[i, "deviation_h5"] = perturbed.loc[i, "deviation_h5"] + 5.0
    perturbed = add_deviation_breaches(perturbed, horizons=(5,), quantile=0.90, window=50, min_periods=20)
    assert perturbed.loc[i, "threshold_h5"] == pytest.approx(orig_thr)
    # breach rate after warm-up is near the 10% construction rate (loose bounds)
    warm = out["deviation_breach_h5"].iloc[100:]
    assert 0.0 <= float(warm.mean()) <= 0.4
    assert set(out["breach_direction_h5"].unique()) <= {"positive", "negative", "none"}


def test_forecast_scores_table():
    frame, params = _filtered_frame()
    out = add_block_forecasts(frame, params, horizons=(1, 5, 15))
    out = add_deviation_breaches(out, horizons=(1, 5, 15), window=50, min_periods=20)
    out["split"] = "all"
    scores = forecast_scores(out, horizons=(1, 5, 15))
    assert set(scores["horizon"]) == {1, 5, 15}
    assert (scores["n"] > 50).all()
    assert (scores["corr"].abs() <= 1.0).all()
    assert (scores["rmse"] >= 0).all()


def test_horizon_plot_smoke():
    import matplotlib
    matplotlib.use("Agg")
    from plots import plot_horizon_forecast

    frame, params = _filtered_frame(buckets=40)
    out = add_block_forecasts(frame, params, horizons=(5,))
    out = add_deviation_breaches(out, horizons=(5,), window=20, min_periods=10)
    fig, axes = plot_horizon_forecast(out, horizon=5)
    assert len(axes) == 3  # OHLC+Close / actual-vs-fc / deviation
    import matplotlib.pyplot as plt
    plt.close(fig)
