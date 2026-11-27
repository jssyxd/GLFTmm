"""Fold construction and queue filtering: the two places where this repo could lie to itself.

Walk-forward without gap-aware segmentation fabricated 389 folds out of 45 minutes of data
(the recording has a 32-hour hole), most of them empty. And a maker backtest that ignores
the size resting ahead of the quote reported +3.3 bps per fill on INTC where the queue
filter reports -8.5 bps. Both are pinned here so a refactor cannot silently restore them.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

# walkforward needs numpy (like features/trainer); the rest of the suite is stdlib-only,
# so this file is skipped when pytest runs without it:
#   python -m pytest -q                                   # 16 tests, no numpy
#   uv run --with numpy --with pandas python -m pytest -q  # + these
np = pytest.importorskip("numpy")

import walkforward as W  # noqa: E402
from nt_backtest import queue_filter  # noqa: E402

MIN = 60_000


def test_segments_split_on_recording_gaps():
    ts = np.array([0, MIN, 2 * MIN, 40 * MIN, 41 * MIN], dtype=np.int64)
    segs = W.contiguous_segments(ts, gap_ms=10 * MIN)
    assert segs == [(0, 3), (3, 5)]


def test_folds_never_span_a_gap():
    ts = np.array(list(range(0, 30 * MIN, MIN)) + list(range(40 * MIN, 60 * MIN, MIN)), dtype=np.int64)
    folds = W.make_folds(ts, train_min=10, test_min=5, purge_min=1, anchored=False,
                         gap_ms=5 * MIN)
    assert folds, "expected folds inside each contiguous segment"
    for f in folds:
        assert f["train_end"] <= f["test_start"] - 60_000 + 1     # purge respected
        assert f["test_end"] - f["test_start"] == 5 * MIN
        assert f["train_end"] - f["train_start"] <= 10 * MIN + 1
    # no fold's test window may fall inside the 10-minute hole (30..40 min)
    for f in folds:
        assert not (30 * MIN < f["test_start"] < 40 * MIN)


def test_fold_count_is_bounded_by_data_not_by_the_gap():
    one_hour = np.arange(0, 60 * MIN, 1000, dtype=np.int64)
    folds = W.make_folds(one_hour, train_min=20, test_min=5, purge_min=1, anchored=False)
    assert 4 <= len(folds) <= 8      # (60-20-1)/5 = ~7, not hundreds


def test_anchored_train_always_starts_at_segment_start():
    ts = np.arange(0, 60 * MIN, 1000, dtype=np.int64)
    folds = W.make_folds(ts, train_min=20, test_min=5, purge_min=1, anchored=True)
    assert all(f["train_start"] == 0 for f in folds)
    assert folds[-1]["train_end"] > folds[0]["train_end"]


def _book(ts, bid_px, bid_sz, ask_px=101.0):
    return {"ts": ts, "b": [[bid_px, bid_sz]], "a": [[ask_px, 1.0]]}


def test_queue_filter_drops_a_fill_the_queue_could_not_reach():
    books = [_book(1000, 100.0, 500.0)]
    placements = {"o1": {"side": "buy", "px": 100.0, "qty": 1.0, "ts": 1000}}
    fills = [{"cid": "o1", "ts": 2000, "side": "buy", "px": 100.0, "qty": 1.0, "liquidity": "maker"}]
    trades = [{"ts": 1500, "p": 100.0, "s": 100.0, "side": "sell"}]   # 100 taker sells, 500 ahead
    kept, stats = queue_filter(fills, placements, books, trades)
    assert kept == [] and stats["queue_dropped"] == 1


def test_queue_filter_keeps_and_shrinks_when_volume_clears_the_queue():
    books = [_book(1000, 100.0, 10.0)]
    placements = {"o1": {"side": "buy", "px": 100.0, "qty": 5.0, "ts": 1000}}
    fills = [{"cid": "o1", "ts": 3000, "side": "buy", "px": 100.0, "qty": 5.0, "liquidity": "maker"}]
    trades = [{"ts": 1500, "p": 100.0, "s": 12.0, "side": "sell"}]    # 12 sold, 10 ahead -> 2 reachable
    kept, stats = queue_filter(fills, placements, books, trades)
    assert len(kept) == 1 and kept[0]["qty"] == pytest.approx(2.0)
    assert stats["queue_resized"] == 1


def test_queue_filter_counts_only_prints_at_or_through_our_price():
    books = [_book(1000, 100.0, 0.0)]
    placements = {"o1": {"side": "buy", "px": 100.0, "qty": 1.0, "ts": 1000}}
    fills = [{"cid": "o1", "ts": 3000, "side": "buy", "px": 100.0, "qty": 1.0, "liquidity": "maker"}]
    # 1000 prints ABOVE our bid do not consume our queue; one print at our price does
    trades = [{"ts": 1200, "p": 100.5, "s": 1000.0, "side": "sell"},
              {"ts": 2400, "p": 100.0, "s": 2.0, "side": "sell"}]
    kept, _ = queue_filter(fills, placements, books, trades)
    assert len(kept) == 1 and kept[0]["qty"] == pytest.approx(1.0)


def test_queue_filter_ignores_prints_from_the_wrong_aggressor():
    """A taker BUY print at our bid price did not trade against resting bids we own."""
    books = [_book(1000, 100.0, 0.0)]
    placements = {"o1": {"side": "buy", "px": 100.0, "qty": 1.0, "ts": 1000}}
    fills = [{"cid": "o1", "ts": 3000, "side": "buy", "px": 100.0, "qty": 1.0, "liquidity": "maker"}]
    trades = [{"ts": 1500, "p": 100.0, "s": 50.0, "side": "buy"}]
    kept, stats = queue_filter(fills, placements, books, trades)
    assert kept == [] and stats["queue_dropped"] == 1


def test_queue_filter_requires_a_through_print_when_the_level_was_not_captured():
    books = [_book(1000, 100.0, 5.0)]          # our 99.50 is far outside the captured book
    placements = {"o1": {"side": "buy", "px": 99.5, "qty": 1.0, "ts": 1000}}
    fills = [{"cid": "o1", "ts": 3000, "side": "buy", "px": 99.5, "qty": 1.0, "liquidity": "maker"}]
    at_price = [{"ts": 1500, "p": 99.5, "s": 50.0, "side": "sell"}]
    through = [{"ts": 1500, "p": 99.4, "s": 50.0, "side": "sell"}]
    assert queue_filter(fills, placements, books, at_price)[0] == []
    kept, stats = queue_filter(fills, placements, books, through)
    assert len(kept) == 1 and stats["queue_unknown_level"] == 1


def test_queue_filter_leaves_taker_fills_alone():
    books = [_book(1000, 100.0, 500.0)]
    placements = {"o1": {"side": "buy", "px": 100.5, "qty": 1.0, "ts": 1000}}
    fills = [{"cid": "o1", "ts": 2000, "side": "buy", "px": 100.5, "qty": 1.0, "liquidity": "taker"}]
    kept, stats = queue_filter(fills, placements, books, [])
    assert len(kept) == 1 and stats["queue_dropped"] == 0
