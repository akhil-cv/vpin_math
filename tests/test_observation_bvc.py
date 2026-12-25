import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bvc import classify_buckets
from observation import build_model_frame, estimate_mark_moments


def _buckets():
    ts0 = pd.Timestamp("2022-01-03 03:45:00", tz="UTC")
    rows = []
    price = 100.0
    for i in range(6):
        price *= 1.001
        rows.append({
            "symbol": "SYN", "day": ts0.date(), "clock": "volume", "bucket_no": i,
            "bucket_start": ts0 + pd.Timedelta(minutes=i), "bucket_end": ts0 + pd.Timedelta(minutes=i, seconds=45),
            "open": price, "high": price * 1.001, "low": price * 0.999, "close": price,
            "volume": 1000.0, "n_trades": 50, "duration_seconds": 45.0,
        })
    return pd.DataFrame(rows)


def test_bvc_bounds_conservation_and_first_bucket():
    out = classify_buckets(_buckets())
    assert ((out["buy_fraction"] >= 0) & (out["buy_fraction"] <= 1)).all()
    assert np.allclose(out["buy_volume"] + out["sell_volume"], out["volume"])
    assert out.iloc[0]["buy_fraction"] == pytest.approx(0.5)  # first bucket neutral


def test_model_frame_raw_signed_volume_and_dt():
    bvc = classify_buckets(_buckets())
    frame = build_model_frame(bvc, time_unit="minutes")
    # D_hat is RAW signed volume, not bvc's normalised signed_imbalance
    assert frame["D_hat"].iloc[1] == pytest.approx(bvc["buy_volume"].iloc[1] - bvc["sell_volume"].iloc[1])
    assert frame["is_first_bucket"].iloc[0]
    assert frame["dt"].iloc[0] == pytest.approx(45.0 / 60.0)       # own duration
    assert frame["dt"].iloc[1] == pytest.approx(1.0)               # diff of bucket ends
    assert np.isfinite(frame["log_dt"]).all()


def test_mark_moments_hand_calc():
    trades = pd.DataFrame({
        "vol": [10, 20, 30, 40], "day": ["2022-01-03"] * 4,
        "ts": pd.date_range("2022-01-03", periods=4, freq="min", tz="UTC"),
    })
    summary, daily = estimate_mark_moments(trades)
    assert summary["m1"] == pytest.approx(25.0)
    assert summary["m2"] == pytest.approx((100 + 400 + 900 + 1600) / 4)
    assert summary["variance"] == pytest.approx(summary["m2"] - summary["m1"] ** 2)
    assert daily.iloc[0]["m1"] == pytest.approx(25.0)
