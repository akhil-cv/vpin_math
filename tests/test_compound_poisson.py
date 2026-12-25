import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ou_poisson import compound_poisson_signed_volume_moments
from simulation import simulate_ou_poisson


def test_moments_formulas():
    mean, var = compound_poisson_signed_volume_moments(0.0, 1.0, 2.0, m1=10.0, m2=250.0)
    assert float(mean) == pytest.approx(0.0)  # tanh(0)=0
    assert float(var) == pytest.approx(2.0 * np.exp(1.0) * 250.0)


def test_moments_vs_monte_carlo():
    # Constant state (sigma=0), fixed dt grid: compound-Poisson DGP directly.
    params = dict(x_bar=0.7, kappa_x=0.05, sigma_x=0.0, a_bar=2.0,
                  kappa_a=0.03, sigma_a=0.0, rho=0.0)
    frame, _ = simulate_ou_poisson(params, m1=100.0, m2=30000.0, n_days=1,
                                   buckets_per_day=20000, dt_minutes=1.0, seed=3)
    d = frame["D_true"].to_numpy()
    mean, var = compound_poisson_signed_volume_moments(0.7, 2.0, 1.0, 100.0, 30000.0)
    assert d.mean() == pytest.approx(float(mean), rel=0.06)
    assert d.var(ddof=1) == pytest.approx(float(var), rel=0.08)
    # Skellam applies to COUNTS difference, not volume: D is compound-Poisson.
    assert frame["buy_volume"].mean() > 0 and frame["sell_volume"].mean() > 0


def test_common_mark_moment_relation():
    # m2 is the RAW second moment: var(M) = m2 - m1^2.
    m1, m2 = 100.0, 30000.0
    assert m2 - m1 ** 2 == pytest.approx(20000.0)
