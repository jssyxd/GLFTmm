"""Book-frame semantics: a Lighter WS frame is a delta, not a book.

The recorder writes the venue's frames verbatim (full book on subscribe, changed
levels with absolute sizes afterwards).  Reading `b[0][0]` off a delta row - the
original bug - reports the highest *changed* bid as the best bid, which inflated
every measured spread by 2-4x.  These tests pin the merge rules that make the
offline pipeline agree with the live venue.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

from book_replay import iter_books, load_books  # noqa: E402
from lighter_client import BookKeeper, BookSnapshot  # noqa: E402


def snap(bids, asks, ts=1, snapshot=False):
    return BookSnapshot(market_id=1, ts_ms=ts,
                        bids=[(float(p), float(s)) for p, s in bids],
                        asks=[(float(p), float(s)) for p, s in asks],
                        is_snapshot=snapshot)


def test_delta_is_not_a_book():
    k = BookKeeper()
    k.apply(snap([(100.0, 5), (99.9, 5)], [(100.1, 5), (100.2, 5)], snapshot=True))
    merged = k.apply(snap([(99.8, 3)], [(100.3, 4)]))
    assert merged.best_bid == 100.0        # frame's first bid was 99.8, not the touch
    assert merged.best_ask == 100.1
    assert merged.spread_bps == pytest.approx(0.1 / 100.05 * 1e4, rel=1e-6)


def test_zero_size_removes_and_readding_restores():
    k = BookKeeper()
    k.apply(snap([(100.0, 5)], [(100.1, 5)], snapshot=True))
    k.apply(snap([(100.0, 0.0)], []))
    assert k.get(1).best_bid == 0.0
    k.apply(snap([(100.0, 7.0)], []))
    assert k.get(1).best_bid == 100.0 and k.get(1).bids[0][1] == 7.0


def test_snapshot_replaces_state():
    k = BookKeeper()
    k.apply(snap([(100.0, 5), (90.0, 5)], [(101.0, 5), (102.0, 5)], snapshot=True))
    merged = k.apply(snap([(120.0, 1)], [(121.0, 1)], snapshot=True))
    assert merged.bids == [(120.0, 1.0)] and merged.asks == [(121.0, 1.0)]


def test_delta_before_snapshot_is_dropped():
    k = BookKeeper()
    assert k.apply(snap([(100.0, 5)], [(101.0, 5)])) is None
    assert k.get(1) is None
    assert k.stats["dropped_invalid"] == 1


def test_crossed_book_invalidates_until_next_snapshot():
    """Lost updates show up as a crossed book; it must not be quoted from."""
    k = BookKeeper()
    k.apply(snap([(100.0, 5)], [(101.0, 5)], snapshot=True)
           )
    stale = k.apply(snap([(105.0, 1)], []))          # bid above the resting ask
    assert stale is None and 1 in k.invalid
    assert k.apply(snap([(106.0, 1)], [])) is None   # still invalid
    assert k.stats["dropped_invalid"] == 1   # the crossing frame itself is counted as "crossed"
    recovered = k.apply(snap([(104.0, 1)], [(105.0, 1)], snapshot=True))
    assert recovered.best_bid == 104.0 and 1 not in k.invalid


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_iter_books_replays_files_in_order(tmp_path):
    d = tmp_path / "rh" / "INTC"
    d.mkdir(parents=True)
    _write(d / "books-20260101-10.jsonl", [
        {"ts": 1000, "b": [[100.0, 5], [99.0, 5]], "a": [[101.0, 5], [102.0, 5]], "sn": 1},
        {"ts": 1100, "b": [[99.5, 2]], "a": [[101.0, 0.0]]},
    ])
    _write(d / "books-20260101-11.jsonl", [
        {"ts": 3600000, "b": [[99.4, 1]], "a": [[102.5, 1]]},
    ])
    books = load_books(str(tmp_path), "rh", "INTC")
    assert [b["ts"] for b in books] == [1000, 1100, 3600000]
    assert books[1]["b"][0] == [100.0, 5.0]          # unchanged best bid
    assert books[1]["a"][0] == [102.0, 5.0]          # 101.0 removed by the delta
    assert books[2]["b"][0] == [100.0, 5.0]          # state carried across the hour file


def test_legacy_recording_bootstraps_from_first_row(tmp_path):
    """Recorder v1 files have no "sn" flag; the first row is the subscribe snapshot."""
    d = tmp_path / "rh" / "USO"
    d.mkdir(parents=True)
    _write(d / "books-20260101-10.jsonl", [
        {"ts": 1000, "b": [[100.0, 5]], "a": [[100.2, 5]]},
        {"ts": 1100, "b": [[100.0, 1]], "a": []},
    ])
    books = load_books(str(tmp_path), "rh", "USO")
    assert len(books) == 2 and books[1]["b"][0] == [100.0, 1.0]


def test_max_levels_caps_emitted_book(tmp_path):
    d = tmp_path / "rh" / "XAG"
    d.mkdir(parents=True)
    bids = [[100.0 - i * 0.1, 1] for i in range(50)]
    asks = [[101.0 + i * 0.1, 1] for i in range(50)]
    _write(d / "books-20260101-10.jsonl", [{"ts": 1000, "b": bids, "a": asks, "sn": 1}])
    books = list(iter_books([str(d / "books-20260101-10.jsonl")], max_levels=5))
    assert len(books[0]["b"]) == 5 and len(books[0]["a"]) == 5
