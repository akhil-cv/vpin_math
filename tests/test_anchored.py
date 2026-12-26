import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from diagnostics import activity_validation
from estimation import filter_with_params, fit_ou_poisson_qml, free_keys
from forecasts import add_block_forecasts, add_scaled_signed_volume
from observation import anchored_c_delta
from ou_poisson import OuPoissonConfig
from simulation import simulate_ou_poisson

TRUE = dict(x_bar=0.2, kappa_x=0.05, sigma_x=0.11, a_bar=2.0,
            kappa_a=0.03, sigma_a=0.07, rho=0.3)
M1, M2 = 100.0, 30000.0
# simulation default c_delta = a_bar = 2.0  =>  V_target = m1 * e^{c_delta}
V_TARGET = M1 * np.exp(2.0)


def _sim_frame(seed=21, n_days=6, buckets=80):
    frame, _ = simulate_ou_poisson(TRUE, M1, M2, n_days=n_days,
                                   buckets_per_day=buckets, seed=seed)
    frame["signed_imbalance"] = frame["D_hat"] / frame["volume"].replace(0, np.nan)
    frame["volume_target"] = V_TARGET
    return frame


def test_anchored_c_delta_formula():
    assert anchored_c_delta(V_TARGET, M1) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        anchored_c_delta(0, M1)


def test_anchored_free_keys_exclude_c_delta():
    cfg_free = OuPoissonConfig(c_delta_mode="free")
    cfg_anch = OuPoissonConfig(c_delta_mode="anchored", c_delta_fixed=2.0)
    assert "c_delta" in free_keys(cfg_free)
    assert "c_delta" not in free_keys(cfg_anch)


def test_anchored_fit_recovers_level_and_volume_ratio():
    frame = _sim_frame()
    days = sorted(frame["day"].unique())
    cfg = OuPoissonConfig(calibration_start_day=str(days[0]),
                          calibration_end_day=str(days[3]),
                          m1=M1, m2=M2, c_delta_mode="anchored",
                          c_delta_fixed=anchored_c_delta(V_TARGET, M1),
                          n_starts=1, maxiter=60, min_observations=50,
                          progress=False, seed=42)
    result, params, _starts = fit_ou_poisson_qml(frame, cfg)
    assert params["c_delta"] == pytest.approx(2.0)
    assert params["c_delta_mode"] == "anchored"
    assert params["a_bar"] == pytest.approx(TRUE["a_bar"], abs=0.7)
    # D-unit forecasts present and h=1 equals 1-step mu_D_pred
    result = add_block_forecasts(result, params, horizons=(1, 5), m1=M1)
    ok = np.isfinite(result["mu_D_pred"]) & np.isfinite(result["fcD_h1"])
    assert np.allclose(result.loc[ok, "fcD_h1"], result.loc[ok, "mu_D_pred"])
    # physical validation: implied volume ratio centres near 1 (anchored)
    act = activity_validation(result, m1=M1, split_col=None)
    vol_med = float(act.iloc[0]["volume_ratio_median"])
    assert 0.4 < vol_med < 2.5


def test_fcD_varies_with_activity_when_x_constant():
    frame = _sim_frame(buckets=40)
    cfg = OuPoissonConfig(m1=M1, m2=M2, seed=42)
    params = dict(TRUE, sigma_x=0.0, c_delta=2.0, r_delta=0.05, m1=M1)
    result, _ = filter_with_params(frame, params, cfg)
    result = add_block_forecasts(result, params, horizons=(5,), m1=M1)
    # X (nearly) constant after filtering with sigma_x=0 -> normalised fc ~constant,
    # but D-unit fcD must vary because A_filt varies.
    assert result["fc_h5"].std() < 0.05
    assert result["fcD_h5"].std() > 0


def test_scaled_signed_volume_columns():
    frame = _sim_frame(buckets=40)
    cfg = OuPoissonConfig(m1=M1, m2=M2, seed=42)
    params = dict(TRUE, c_delta=2.0, r_delta=0.05, m1=M1)
    result, _ = filter_with_params(frame, params, cfg)
    out = add_scaled_signed_volume(result)
    assert np.allclose(out["D_filt_scaled"].dropna(),
                       (out["volume"] * np.tanh(out["X_filt"] / 2)).loc[out["D_filt_scaled"].dropna().index])
