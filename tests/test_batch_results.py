import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline import run_for_symbols


def _synthetic_csv(path: Path, symbol: str, n_days: int = 3, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    rows, tid, price = [], 0, 100.0
    start_day = pd.Timestamp("2022-01-03")
    for d in range(n_days):
        day = start_day + pd.Timedelta(days=d)
        for minute in range(375):
            for _ in range(6):
                price *= float(np.exp(rng.normal(0, 0.0005)))
                tid += 1
                rows.append({
                    "date": day.strftime("%Y-%m-%d"), "sym": symbol, "tradeID": tid,
                    "time": f"{9 + (minute + 15) // 60:02d}:{(minute + 15) % 60:02d}:{rng.integers(0, 60):02d}",
                    "price": round(price, 2), "qty": int(rng.integers(1, 200)),
                })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _config(csv_path, symbol, root):
    return {
        "data": {"source": "file", "path": str(csv_path), "exchange": "NSE",
                 "session_start": "09:15:00", "session_end": "15:30:00",
                 "include_session_end": True, "symbols": [symbol]},
        "clocks": {"intervals": ("1min",), "derive_bucket_params": True,
                   "session_minutes_per_day": 375},
        "bvc": {"cdf_method": "normal", "volatility_window": 20, "volatility_min_periods": 10},
        "marks": {},
        "model": {"series": ["volume_1min"], "calibration_days_first": 2,
                  "validation_days": 0, "test_days": 0, "model": "M4",
                  "filter_method": "ukf", "time_unit": "minutes", "r_d": 0.0,
                  "c_delta_mode": "anchored", "min_observations": 50,
                  "maxiter": 25, "n_starts": 1, "seed": 42, "progress": False},
        "rolling": {"windows": [10], "min_periods": 10, "reset_daily": False},
        "diagnostics": {"acf_lags": 5},
        "output": {"root": str(root), "save_intermediate": True, "save_plots": True,
                   "save_return_plots": True, "save_horizon_plots": False,
                   "save_csv_results": True, "display_timezone": "Asia/Kolkata"},
    }


def test_batch_results_tree(tmp_path):
    results_root = tmp_path / "results"
    configs = []
    for i, symbol in enumerate(["SYN1", "SYN2"]):
        csv_path = _synthetic_csv(tmp_path / f"{symbol}.csv", symbol, seed=i)
        configs.append(_config(csv_path, symbol, results_root / symbol))

    results, manifest = run_for_symbols(deepcopy(configs))
    assert {m["symbol"] for m in manifest} == {"SYN1", "SYN2"}
    assert (results_root / "batch_summary.csv").exists()
    summary = pd.read_csv(results_root / "batch_summary.csv")
    assert set(summary["symbol"]) == {"SYN1", "SYN2"}
    assert set(summary["series"]) == {"volume_1min"}

    for symbol in ("SYN1", "SYN2"):
        root = results_root / symbol
        sdir = root / "volume_1min"
        assert (sdir / "ou_poisson_state.parquet").exists()
        assert (sdir / "filtered_results.csv").exists()
        assert (sdir / "rolling_results.csv").exists()
        assert (root / "parameters.csv").exists()
        assert (root / "forecast_scores.csv").exists()
        assert (root / "return_distribution_stats.csv").exists()
        assert (root / "plots" / "returns" / "volume_1min_kde.png").exists()
        assert (root / "plots" / "returns" / "volume_1min_ppqq.png").exists()
        assert (root / "plots" / "volume_1min" / "volume_1min_state_price.png").exists()
