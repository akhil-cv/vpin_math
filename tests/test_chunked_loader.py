import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data import _chunk_ranges, load_nse_trades_kdb_chunked


def test_chunk_ranges_cover_without_gaps():
    ranges = _chunk_ranges("03012022", "20012022", 7)
    assert ranges[0][0] == "2022-01-03"
    assert ranges[-1][1] == "2022-01-20"
    for (_, prev_end), (next_start, _) in zip(ranges, ranges[1:]):
        assert (pd.Timestamp(next_start) - pd.Timestamp(prev_end)).days == 1


class _FakeRes:
    def __init__(self, df):
        self._df = df

    def pd(self):
        return self._df.copy()


class _FakeQ:
    """Returns raw kdb-style frames sliced by the date bounds embedded in the query."""

    def __init__(self, raw):
        self.raw = raw
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        dates = [w for w in query.replace(",", " ").split() if w[:4].isdigit() and "." in w]
        lo, hi = dates[0].replace(".", "-"), dates[1].replace(".", "-")
        df = self.raw[(self.raw["date"] >= lo) & (self.raw["date"] <= hi)]
        return _FakeRes(df)

    def close(self):
        pass


def _raw_trades():
    rows = []
    tid = 0
    for day in pd.date_range("2022-01-03", "2022-01-20", freq="D"):
        for hh in ("09:30:00", "10:00:00"):
            tid += 1
            rows.append({
                "date": day.strftime("%Y-%m-%d"), "sym": "SYN", "tradeID": tid,
                "time": hh, "price": 100.0, "qty": 10,
            })
    return pd.DataFrame(rows)


def test_chunked_loader_with_fake_qconn():
    raw = _raw_trades()
    fake = _FakeQ(raw)
    out = load_nse_trades_kdb_chunked(
        ["SYN"], "03012022", "20012022", chunk_days=7, progress=False, qconn=fake)
    # 3 weekly chunks queried, all 36 trades canonicalised and consolidated
    assert len(fake.queries) == 3
    assert len(out) == len(raw)
    assert out["symbol"].unique().tolist() == ["SYN"]
    assert str(out["ts"].dt.tz) == "UTC"
    assert out["ts"].is_monotonic_increasing


def test_chunk_ranges_invalid():
    with pytest.raises(ValueError):
        _chunk_ranges("20012022", "03012022", 7)
    with pytest.raises(ValueError):
        _chunk_ranges("03012022", "20012022", 0)
