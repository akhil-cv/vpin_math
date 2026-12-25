import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from estimation import fit_ou_poisson_qml, pack, unpack, free_keys
from ou_poisson import OuPoissonConfig
from simulation import simulate_ou_poisson

TRUE = dict(x_bar=0.2, kappa_x=0.05, sigma_x=0.11, a_bar=2.0,
            kappa_a=0.03, sigma_a=0.07, rho=0.3)


def test_transform_roundtrip_constraints():
    from estimation import initial_params
    cfg = OuPoissonConfig(m1=100.0, m2=30000.0)
    frame, _ = simulate_ou_poisson(TRUE, 100.0, 30000.0, n_days=2, buckets_per_day=20, seed=5)
    base = initial_params(frame, cfg)
    keys = free_keys(cfg)
    back = unpack(pack(base, keys), keys, base)
    for k in keys:
        assert back[k] == pytest.approx(base[k], rel=1e-6)
    extreme = unpack(np.full(len(keys), 50.0), keys, base)
    assert -1 < extreme["rho"] < 1
    assert extreme["kappa_x"] > 0 and extreme["r_delta"] > 0


def test_ukf_synthetic_recovery_smoke():
    m1, m2 = 100.0, 30000.0
    frame, _ = simulate_ou_poisson(TRUE, m1, m2, n_days=6, buckets_per_day=60, seed=7)
    days = sorted(frame["day"].unique())
    cfg = OuPoissonConfig(calibration_start_day=str(days[0]),
                          calibration_end_day=str(days[3]),
                          m1=m1, m2=m2, n_starts=1, maxiter=80,
                          min_observations=50, seed=42)
    result, est, starts = fit_ou_poisson_qml(frame, cfg)
    assert len(starts) == 1 and np.isfinite(est["calibration_nll"])
    for k in ("x_bar", "kappa_x", "sigma_x", "a_bar", "kappa_a", "sigma_a", "rho"):
        assert np.isfinite(est[k])
    # well-identified levels recover; weakly-identified rho is NOT asserted tight
    assert est["x_bar"] == pytest.approx(TRUE["x_bar"], abs=0.6)
    assert est["a_bar"] == pytest.approx(TRUE["a_bar"], abs=0.6)
    assert est["kappa_x"] == pytest.approx(TRUE["kappa_x"], rel=1.5, abs=0.05)
    # filtered outputs sane
    for col in ("X_filt", "A_filt", "mu_D_filt", "std_residual_D"):
        assert np.isfinite(result[col]).sum() > 100
    assert result["std_residual_D"].std() == pytest.approx(1.0, abs=0.6)
