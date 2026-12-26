import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline import run_pipeline


def _synthetic_trades_csv(path: Path, n_days: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    rows, tid = [], 0
    start_day = pd.Timestamp("2022-01-03")
    for d in range(n_days):
        day = start_day + pd.Timedelta(days=d)
        price = 100.0
        for minute in range(375):
            for _ in range(12):
                price *= float(np.exp(rng.normal(0, 0.0005)))
                tid += 1
                rows.append({
                    "date": day.strftime("%Y-%m-%d"), "sym": "SYN", "tradeID": tid,
                    "time": f"{9 + (minute + 15) // 60:02d}:{(minute + 15) % 60:02d}:{rng.integers(0, 60):02d}",
                    "price": round(price, 2), "qty": int(rng.integers(1, 200)),
                })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_end_to_end_synthetic_file_pipeline(tmp_path):
    csv_path = _synthetic_trades_csv(tmp_path / "trades.csv")
    config = {
        "data": {"source": "file", "path": str(csv_path), "exchange": "NSE",
                 "session_start": "09:15:00", "session_end": "15:30:00",
                 "include_session_end": True},
        "clocks": {"intervals": ("1min",), "derive_bucket_params": True,
                   "session_minutes_per_day": 375},
        "bvc": {"cdf_method": "normal", "volatility_window": 30, "volatility_min_periods": 10},
        "marks": {},
        "model": {"series": ["volume_1min"], "calibration_days_first": 2,
                  "validation_days": 1, "test_days": 1, "model": "M4",
                  "filter_method": "ukf", "time_unit": "minutes", "r_d": 0.0,
                  "min_observations": 50, "maxiter": 30, "n_starts": 1, "seed": 42},
        "rolling": {"windows": [10], "min_periods": 10, "reset_daily": False},
        "diagnostics": {"acf_lags": 5},
        "output": {"root": str(tmp_path / "result"), "save_intermediate": True,
                   "save_plots": False, "display_timezone": "Asia/Kolkata"},
    }
    results = run_pipeline(deepcopy(config))
    assert results["data_summary"]["rows"] > 0
    assert (tmp_path / "result" / "volume_1min" / "ou_poisson_state.parquet").exists()
    assert (tmp_path / "result" / "ou_poisson_parameters.json").exists()
    assert (tmp_path / "result" / "run_manifest.json").exists()
    frame = results["ou_poisson"]["volume_1min"]
    assert {"X_filt", "A_filt", "D_hat", "soi_10", "vpin_style_10",
            "volume_target", "fcD_h5", "D_pred_scaled", "D_filt_scaled",
            "threshold_h5", "deviation_breach_h5"} <= set(frame.columns)
    assert results["ou_poisson_parameters"]["volume_1min"]["c_delta_mode"] == "anchored"
    assert set(frame["split"].unique()) >= {"calibration", "validation"}
