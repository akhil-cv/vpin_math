import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from imbalance import rolling_soi, rolling_vpin_style


def _frame():
    ts0 = pd.Timestamp("2022-01-03 03:45:00", tz="UTC")
    return pd.DataFrame({
        "symbol": "SYN", "day": [ts0.date()] * 5,
        "bucket_start": [ts0 + pd.Timedelta(minutes=i) for i in range(5)],
        "volume": [100.0] * 5,
        "D_hat": [60.0, -20.0, 40.0, -80.0, 10.0],
    })


def test_hand_computed_rolling():
    frame = _frame()
    soi = rolling_soi(frame, window=3, reset_daily=True)
    vpin = rolling_vpin_style(frame, window=3, reset_daily=True)
    # window ending row 3 (idx2): sum D = 80 -> SOI 80/300; sum|D|=120 -> 0.4
    assert soi.iloc[2] == pytest.approx(80.0 / 300.0)
    assert vpin.iloc[2] == pytest.approx(120.0 / 300.0)
    assert np.isnan(soi.iloc[1])  # warm-up stays NaN, never zero-filled


def test_soi_cancels_vpin_does_not():
    frame = _frame()
    soi = rolling_soi(frame, window=5, min_periods=5, reset_daily=True).iloc[4]
    vpin = rolling_vpin_style(frame, window=5, min_periods=5, reset_daily=True).iloc[4]
    assert soi == pytest.approx(10.0 / 500.0)
    # sum|D| = 210, whereas |sum D| = 10: VPIN must use the former
    assert vpin == pytest.approx(210.0 / 500.0)
    assert vpin != pytest.approx(abs(soi))
