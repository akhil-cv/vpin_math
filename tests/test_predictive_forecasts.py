import numpy as np
import pandas as pd
import pytest

from src.diagnostics import forecast_calibration, forecast_scores
from src.forecasts import add_block_forecasts, integrated_tanh_mean, joint_ou_samples
from src.ou_poisson import ou_transition


def _params(sigma_x=0.25, sigma_a=0.15):
    return dict(x_bar=0.2, kappa_x=0.4, sigma_x=sigma_x, a_bar=0.1,
                kappa_a=0.3, sigma_a=sigma_a, rho=0.65, m1=2.0, m2=5.0,
                r_d=0.2, volume_target=40.0, forecast_target_dt=1.0)


def _frame(n=8):
    return pd.DataFrame({
        "symbol": ["S"] * n, "day": ["2024-01-02"] * n,
        "bucket_start": pd.date_range("2024-01-02", periods=n, freq="min"),
        "dt": np.linspace(.5, 1.5, n), "X_filt": np.linspace(-.3, .4, n),
        "A_filt": np.linspace(0.0, .2, n), "P_filt_xx": .12, "P_filt_xa": .04,
        "P_filt_aa": .09, "X_pred": np.linspace(-.3, .4, n),
        "A_pred": np.linspace(0.0, .2, n), "D_hat": np.zeros(n),
        "volume": np.full(n, 100.0), "volume_target": np.full(n, 40.0),
        "signed_imbalance": np.zeros(n),
    })


def test_ou_covariance_psd_and_diffusion_limits():
    p = _params()
    _, _, q = ou_transition(1.2, p)
    assert np.linalg.eigvalsh(q).min() >= -1e-12
    p0 = dict(p, sigma_x=0.0)
    _, _, q0 = ou_transition(1.2, p0)
    assert q0[0, 0] == 0
    _, _, qshort = ou_transition(1e-14, p)
    assert qshort[0, 0] < 1e-12
    assert q[0, 0] > 0


def test_integrated_mean_zero_variance_and_quadrature_mc_agree():
    assert integrated_tanh_mean(.7, 0.0) == pytest.approx(np.tanh(.35))
    got = integrated_tanh_mean(.7, .8)
    rng = np.random.default_rng(53)
    expected = np.tanh(rng.normal(.7, np.sqrt(.8), 300_000) / 2).mean()
    assert got == pytest.approx(expected, abs=.003)


def test_joint_sampling_preserves_cross_covariance_and_diffusion():
    p = _params()
    samples = joint_ou_samples(np.zeros(2), np.zeros((2, 2)), p, 1.0, 80_000,
                               np.random.default_rng(10))
    _, _, q = ou_transition(1.0, p)
    assert np.cov(samples.T)[0, 1] == pytest.approx(q[0, 1], abs=.004)
    high = joint_ou_samples(np.zeros(2), np.zeros((2, 2)), dict(p, sigma_x=.8), 1.0,
                            80_000, np.random.default_rng(11))
    assert np.var(high[:, 0]) > np.var(samples[:, 0])


def test_distribution_reproducible_and_uses_fixed_target_volume():
    frame, params = _frame(), _params()
    a = add_block_forecasts(frame, params, horizons=(1,), m1=2, m2=5,
                            n_samples=600, seed=91, target_dt=1.0)
    b = add_block_forecasts(frame, params, horizons=(1,), m1=2, m2=5,
                            n_samples=600, seed=91, target_dt=1.0)
    pd.testing.assert_series_equal(a["fc_mean_h1"], b["fc_mean_h1"])
    assert a.loc[1:, "fc_mean_h1"].to_numpy() == pytest.approx(
        (a.loc[1:, "fcD_mean_h1"] / 40.0).to_numpy())
    assert np.allclose(a.loc[1:, "fcD_var_total_h1"],
                       a.loc[1:, "fcD_var_observation_h1"] + a.loc[1:, "fcD_var_state_h1"],
                       rtol=.15, atol=1e-3)


def test_more_ou_diffusion_widens_predictive_interval():
    frame = _frame()
    low = add_block_forecasts(frame, _params(sigma_x=.02), horizons=(1,), m1=2, m2=5,
                              n_samples=5000, seed=5)
    high = add_block_forecasts(frame, _params(sigma_x=.8), horizons=(1,), m1=2, m2=5,
                               n_samples=5000, seed=5)
    assert (high.loc[1:, "fc_q95_h1"] - high.loc[1:, "fc_q05_h1"]).mean() > (
        low.loc[1:, "fc_q95_h1"] - low.loc[1:, "fc_q05_h1"]).mean()


def test_target_duration_does_not_depend_on_realized_future_dt():
    frame, params = _frame(), _params()
    altered = frame.copy()
    altered.loc[1:, "dt"] = np.arange(100, 100 + len(altered) - 1)
    a = add_block_forecasts(frame, params, horizons=(1,), m1=2, m2=5,
                            n_samples=800, seed=7, dt_mode="target", target_dt=1.0)
    b = add_block_forecasts(altered, params, horizons=(1,), m1=2, m2=5,
                            n_samples=800, seed=7, dt_mode="target", target_dt=1.0)
    assert a["fc_mean_h1"].to_numpy() == pytest.approx(b["fc_mean_h1"].to_numpy(), nan_ok=True)


def test_predictive_scores_and_extreme_calibration_are_available():
    frame = _frame(30)
    frame["signed_imbalance"] = np.sin(np.arange(len(frame))) * .9
    out = add_block_forecasts(frame, _params(), horizons=(1,), m1=2, m2=5,
                              n_samples=500, seed=22)
    out["split"] = "test"
    scores = forecast_scores(out, horizons=(1,))
    assert scores.loc[0, "coverage_90"] >= 0.0
    assert np.isfinite(scores.loc[0, "crps_quantile_approx"])
    calibration = forecast_calibration(out, horizons=(1,), n_bins=4)
    assert len(calibration) > 0

