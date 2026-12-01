"""Replay recorded Lighter L2 logs into full books.

Venue semantics, probed live on 2026-11-26 (RH chain, INTC market 30):

  subscribed/order_book   FULL book once per (re)connect: 248 bids / 627 asks, no zero sizes
  update/order_book       ONLY the levels that changed, `size` is the ABSOLUTE size at that
                          price, `size == 0` removes the level; 3-4 levels per frame,
                          one frame every 40-110 ms

Consequence, and the reason this module exists: **a JSONL row is not a book**.  The
first version of `recorder.py` wrote `snap.bids[:20]` of every frame, so a delta row's
first entry is just the highest changed level - reading `b[0][0]` as the best bid
widens the spread by a factor of 2-4 (INTC: 7.96 bps instead of 3.98).  Every number in
ANALYSIS.md §3.1 that was computed that way is wrong.

Replay rules:

  * a frame with `"sn": 1` replaces the whole book (the recorder marks the subscribe
    snapshot, so this is exact from recorder v2 onwards);
  * a frame without the flag is a delta - only the very first frame of the oldest file
    is promoted to a snapshot (legacy recordings, whose subscribe frames were truncated
    to 20 levels and are therefore approximate);
  * a delta before any snapshot is dropped;
  * a merged book that is crossed (best bid > best ask) means updates were lost, so the
    book is marked invalid and every row is dropped until the next snapshot.  Legacy
    files hit this at every recorder restart - e.g. INTC loses 96% of its rows because
    the 14:59->15:01 UTC hole left stale bids at 51.9 in a book that had fallen to 51.5.

Rows yielded: {"ts": ms, "b": [[price, size], ...], "a": [[price, size], ...]} - the same
shape `features.py`, `screen.py`, `backtest.py` and `params.py` already consume.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lighter_client import BookKeeper, BookSnapshot  # noqa: E402

MAX_LEVELS = 40        # levels kept per side in the emitted book (state keeps all)


def book_files(root: str, venue: str, symbol: str) -> list[str]:
    d = os.path.join(root, venue, symbol.replace("/", "_"))
    return sorted(glob.glob(os.path.join(d, "books-*.jsonl")))


def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile of an already-sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def sigma_1s_bps(ts_mids, min_obs: int = 60) -> float:
    """bps per sqrt(second) from one-second mid observations, standard deviation.

    Only pairs exactly one second apart are used: the recorder is stopped and restarted,
    and treating a 52-second hole as a one-second return inflates sigma by an order of
    magnitude.  Returns 0.0 when fewer than `min_obs` consecutive seconds exist.
    """
    sec_last: dict[int, float] = {}
    for ts, mid in ts_mids:
        if mid > 0:
            sec_last[int(ts) // 1000] = mid
    secs = sorted(sec_last)
    rets = [math.log(sec_last[b] / sec_last[a])
            for a, b in zip(secs, secs[1:]) if b - a == 1 and sec_last[a] > 0]
    if len(rets) < min_obs:
        return 0.0
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) * 1e4


def iter_frames(files: list[str]):
    """Yield (BookSnapshot, is_snapshot) in wall-clock order.

    Files are append-only per UTC hour, so name order == time order; lines inside a
    file are arrival order.  `ts` falls back to the microsecond field when present.
    """
    first = True
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                b, a = r.get("b"), r.get("a")
                if not b and not a:
                    continue
                ts = int(r.get("us", 0)) // 1000 or int(r.get("ts", 0))
                snap = BookSnapshot(
                    market_id=int(r.get("mid", 0)),
                    ts_ms=ts,
                    bids=[(float(p), float(s)) for p, s in b or ()],
                    asks=[(float(p), float(s)) for p, s in a or ()],
                    nonce=int(r.get("n", 0) or 0),
                    offset=int(r.get("of", 0) or 0),
                    is_snapshot=bool(r.get("sn")),
                )
                is_snap = snap.is_snapshot or first
                first = False
                yield snap, is_snap


def iter_books(files: list[str], max_levels: int = MAX_LEVELS,
               stats: dict | None = None):
    """Yield merged, uncrossed, two-sided books as {"ts","b","a"} dicts."""
    if not files:
        return
    keep = BookKeeper(max_levels=max_levels)
    counters: Counter = Counter()
    for snap, is_snap in iter_frames(files):
        merged = keep.apply(snap, snapshot=is_snap)
        if merged is None or not merged.bids or not merged.asks:
            continue
        counters["rows"] += 1
        yield {"ts": merged.ts_ms,
               "b": [[p, s] for p, s in merged.bids],
               "a": [[p, s] for p, s in merged.asks]}
    if stats is not None:
        stats.update(counters)
        stats.update(keep.stats)
        stats["invalid"] = len(keep.invalid)


def parquet_frames(root: str, venue: str, symbol: str) -> tuple[str | None, str | None]:
    """The columnar frames for this market, if the tree has them.

    scripts/build_live_dataset.py writes books_<venue>_<sym>.parquet (ts, b, a —
    the same rows iter_books yields) and trades_<venue>_<sym>.parquet.  Reading
    those instead of replaying every JSONL frame gives the same books and is the
    difference between a backtest that starts in seconds and one that does not.
    """
    for sep in ("_", "-"):
        stem = f"{venue}_{symbol.replace('/', sep)}"
        bpath = os.path.join(root, f"books_{stem}.parquet")
        if os.path.exists(bpath):
            return bpath, os.path.join(root, f"trades_{stem}.parquet")
    return None, None


def load_books(root: str, venue: str, symbol: str, max_levels: int = MAX_LEVELS,
               stats: dict | None = None) -> list[dict]:
    bpath, _ = parquet_frames(root, venue, symbol)
    if bpath:
        import pandas as pd

        df = pd.read_parquet(bpath)
        if "b" in df.columns:  # full levels
            return [{"ts": int(t), "b": [[float(x) for x in lv] for lv in b],
                     "a": [[float(x) for x in lv] for lv in a]}
                    for t, b, a in zip(df["ts"], df["b"], df["a"])]
        # the compact frame: the touch is all backtest.run() reads
        return [{"ts": int(t), "b": [[float(bb), float(bsz)]],
                 "a": [[float(ba), float(asz)]]}
                for t, bb, bsz, ba, asz in zip(df["ts"], df["bb"], df["bsz"],
                                               df["ba"], df["asz"])]
    return list(iter_books(book_files(root, venue, symbol), max_levels=max_levels, stats=stats))


def load_trades(root: str, venue: str, symbol: str) -> list[dict]:
    _, tpath = parquet_frames(root, venue, symbol)
    if tpath and os.path.exists(tpath):
        import pandas as pd

        df = pd.read_parquet(tpath)
        # backtest.run() reads the recording column names, not the frame's
        return [{"ts": int(r.ts), "p": float(r.px), "s": float(r.sz),
                 "usd": float(r.usd), "side": r.side}
                for r in df.itertuples(index=False)]
    d = os.path.join(root, venue, symbol.replace("/", "_"))
    out = []
    for f in sorted(glob.glob(os.path.join(d, "trades-*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            out.append({"ts": r["ts"], "p": r["p"], "s": r["s"],
                        "usd": r["usd"], "side": r["side"]})
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="replay books-*.jsonl into full books and report data quality")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", default="", help="comma separated; default = every recording")
    ap.add_argument("--max-levels", type=int, default=MAX_LEVELS)
    a = ap.parse_args()

    base = os.path.join(a.root, a.venue)
    syms = [s.strip() for s in a.symbols.split(",") if s.strip()] or \
           sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    for sym in syms:
        files = book_files(a.root, a.venue, sym)
        if not files:
            continue
        stats: Counter = Counter()
        books = load_books(a.root, a.venue, sym, a.max_levels, stats)
        frames = stats.get("snapshot", 0) + stats.get("delta", 0) + stats.get("dropped_invalid", 0)
        span = (books[-1]["ts"] - books[0]["ts"]) / 3.6e6 if len(books) > 1 else 0.0
        print(f"{a.venue}:{sym:12s} frames={frames:7d} books={len(books):7d} "
              f"snap={stats.get('snapshot', 0):3d} crossed={stats.get('crossed', 0):5d} "
              f"dropped={stats.get('dropped_invalid', 0):7d} span={span:5.2f}h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
