import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ou_poisson import arrival_intensities, half_lives, ou_transition, stationary_covariance

PARAMS = dict(x_bar=0.2, kappa_x=0.05, sigma_x=0.11, a_bar=2.0,
              kappa_a=0.03, sigma_a=0.07, rho=0.3)


def test_transition_phi_and_mean():
    phi, mean, _ = ou_transition(1.5, PARAMS)
    assert phi[0, 0] == pytest.approx(np.exp(-0.05 * 1.5))
    assert phi[1, 1] == pytest.approx(np.exp(-0.03 * 1.5))
    assert phi[0, 1] == phi[1, 0] == 0.0
    # one step from the long-run mean stays at the long-run mean:
    # E[X'] = mean_tr + phi @ x_bar == x_bar
    assert mean[0] + phi[0, 0] * PARAMS["x_bar"] == pytest.approx(PARAMS["x_bar"], abs=1e-12)
    assert mean[1] + phi[1, 1] * PARAMS["a_bar"] == pytest.approx(PARAMS["a_bar"], abs=1e-12)


def test_transition_covariance_symmetric_psd_and_large_dt():
    _, _, Q = ou_transition(2.0, PARAMS)
    assert Q[0, 1] == pytest.approx(Q[1, 0])
    assert np.linalg.eigvalsh(Q).min() >= -1e-12
    _, _, Q_big = ou_transition(1e5, PARAMS)
    assert Q_big == pytest.approx(stationary_covariance(PARAMS), abs=1e-8)


def test_small_kappa_dt_stability():
    p = dict(PARAMS, kappa_x=1e-9, kappa_a=1e-9)
    phi, _, Q = ou_transition(1e-6, p)
    assert np.isfinite(Q).all()
    assert Q[0, 0] == pytest.approx(PARAMS["sigma_x"] ** 2 * 1e-6, rel=1e-3)


def test_arrival_intensity_identities():
    lp, lm, p, tot = arrival_intensities(0.7, 2.0)
    assert lp + lm == pytest.approx(tot)
    assert np.log(lp / lm) == pytest.approx(0.7)
    assert 0 < p < 1


def test_half_lives():
    hl = half_lives(PARAMS)
    assert hl["half_life_x"] == pytest.approx(np.log(2) / 0.05)
    assert hl["half_life_a"] == pytest.approx(np.log(2) / 0.03)
