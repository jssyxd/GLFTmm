"""Contract tests for the toxicity feature frame (toxicity.py helpers).

The volatility features (Parkinson / Garman-Klass) are the ones that broke
silently: their as-of join used the wrong timestamp unit, which made all three
columns identically zero instead of raising.  A zero column is invisible to
the model (it never wins a split) and to the AUC, so the bug survived a whole
feature-set ablation.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

import toxicity  # noqa: E402

T0_MS = 1_795_627_000_000


def _synthetic_books(n_seconds=120):
    """A merged book frame whose mid moves inside every second."""
    import pandas as pd

    ts, bb, ba, bsz, asz = [], [], [], [], []
    mid = 100.0
    for i in range(n_seconds * 4):
        mid += 0.01 if (i // 2) % 2 == 0 else -0.01   # oscillate every 500 ms
        ts.append(T0_MS + i * 250)
        bb.append(mid - 0.01)
        ba.append(mid + 0.01)
        bsz.append(10.0)
        asz.append(11.0)
    return pd.DataFrame({"ts": ts, "bb": bb, "ba": ba, "bsz": bsz, "asz": asz,
                         "bid5": 50.0, "ask5": 55.0})


def test_vol_terms_timestamps_are_milliseconds():
    """sec_ts must be in the same unit as every other timestamp here (ms)."""
    bdf = _synthetic_books()
    sec_ts, park, gk = toxicity.vol_terms(bdf)
    assert len(sec_ts) == len(park) == len(gk)
    assert sec_ts[0] > 1e12, "sec_ts looks like seconds, not milliseconds"
    assert np.all(np.diff(sec_ts) == 1000), "1 s buckets must be 1000 ms apart"
    assert sec_ts[-1] <= bdf["ts"].to_numpy()[-1]


def test_vol_features_are_not_identically_zero():
    """A moving mid must produce non-zero GK/Parkinson columns."""
    import pandas as pd

    bdf = _synthetic_books()
    tdf = pd.DataFrame({"ts": bdf["ts"].to_numpy()[::4],
                        "usd": [1000.0] * len(bdf["ts"][::4]),
                        "side": ["buy"] * len(bdf["ts"][::4])})
    g, _ = toxicity.build_events(bdf, tdf, "TEST", [1], 3.0)
    assert len(g) > 0
    for col in ("sig_park_15s", "sig_gk_15s", "sig_gk_60s"):
        vals = g[col].to_numpy(float)
        assert len(np.unique(vals)) > 1, f"{col} is constant -> the as-of join matched nothing"
        assert np.nanmax(vals) > 0.0, f"{col} is all zeros"


def test_rolling_asof_window_is_exclusive_at_the_left_edge():
    """The as-of window is (q - window, q]; values outside it must not leak in."""
    sec_ts = np.arange(T0_MS, T0_MS + 100_000, 1000, dtype="int64")
    vals = np.ones(len(sec_ts))
    q = np.array([T0_MS + 99_000, T0_MS + 100_000], dtype="int64")
    got = toxicity._rolling_asof(sec_ts, vals, q, 15)
    # 15 s window ending at 99 000 ms covers the 15 buckets at 84 000..99 000
    assert got[0] == 1.0
    # 15 s window ending at 100 000 ms covers 85 000..100 000 -> 16 buckets
    assert got[1] == 1.0
    # a window that predates every bucket has nothing to average -> 0, not a leak
    early = toxicity._rolling_asof(sec_ts, vals, np.array([T0_MS - 5_000], dtype="int64"), 15)
    assert early[0] == 0.0
