"""Per-fill markout: fill price vs the book mid at +1 s / +5 s / +30 s.

markout_h_bps = side_sign * (mid(t+h) - fill_price) / fill_price * 1e4
side_sign = +1 for a buy, -1 for a sell.

Two rules that matter more than the formula:

* **Bracket or nothing.** A mid is only used when the replayed series has a book
  on both sides of the instant asked for.  Without that guard a series that
  starts after the fill returns its first element as "the mid 5 s later", i.e. a
  value from hours in the future (measured on rh:INTC, 2026-12-03: 118 fills
  with no mid at the fill time but a confident markout_1s).
* **Only venue-priced fills.** `position_delta` rows carry the mid as the
  "price", so their markout is zero by construction and they must not enter the
  average.

Run it where the recordings live (the VPS, which has `data/raw`):

    uv run --with numpy --with pandas --with pyarrow python scripts/build_fill_markout.py \
        --raw /opt/lighter-mm/data/raw --fills /opt/lighter-mm/data/telemetry/fills/rh.jsonl \
        --venue rh --out /opt/lighter-mm/data/live_audit/markout_rh.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import datetime as dt

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "05_lighter_mm"))
from book_replay import book_files, iter_books  # noqa: E402

HORIZONS = (("1s", 1_000), ("5s", 5_000), ("30s", 30_000))


def probe_bracketed(ts: np.ndarray, mid: np.ndarray, at_ms: int,
                    slack_ms: int) -> float:
    """The last mid at or before `at_ms`, or NaN when the series does not cover it.

    `slack_ms` is how stale a book may be and still count as "the mid at that
    instant"; anything older means the recording has a hole there.
    """
    i = int(np.searchsorted(ts, at_ms, side="right")) - 1
    if i < 0:
        return float("nan")
    if at_ms - int(ts[i]) > slack_ms:
        return float("nan")
    return float(mid[i])


def forward_mid(ts: np.ndarray, mid: np.ndarray, at_ms: int, slack_ms: int) -> float:
    """The first mid at or after `at_ms`, or NaN when the series ends before it."""
    j = int(np.searchsorted(ts, at_ms, side="left"))
    if j >= len(ts):
        return float("nan")
    if int(ts[j]) - at_ms > slack_ms:
        return float("nan")
    return float(mid[j])


def load_fills(path: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    if "source" in df.columns:
        df = df[df["source"] != "position_delta"]
    df = df[df.get("size", 0) > 0]
    return df


def mid_series(raw: str, venue: str, symbol: str, keep=None) -> tuple[np.ndarray, np.ndarray]:
    files = book_files(raw, venue, symbol)
    if keep is not None:
        files = [f for f in files if keep(f)]
    ts, mid = [], []
    for r in iter_books(files, max_levels=1):
        b, a = r.get("b"), r.get("a")
        if not b or not a:
            continue
        ts.append(int(r["ts"]))
        mid.append((b[0][0] + a[0][0]) / 2.0)
    if not ts:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    t = np.array(ts, dtype=np.int64)
    m = np.array(mid, dtype=np.float64)
    o = np.argsort(t, kind="mergesort")
    return t[o], m[o]


def hour_filter(start_ms: int):
    """Keep book files from `start_ms`'s hour on (names are UTC: books-YYYYMMDD-HH)."""
    def keep(path: str) -> bool:
        base = os.path.basename(path)
        try:
            stamp, hour = base.split("-")[1], base.split("-")[2].split(".")[0]
            t = dt.datetime.strptime(stamp + hour, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
        except ValueError:
            return True
        return int(t.timestamp() * 1000) + 3_600_000 >= start_ms
    return keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--fills", required=True)
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--out", default="data/live_audit/markout.parquet")
    ap.add_argument("--staleness-ms", type=int, default=5_000,
                    help="how stale a book may be and still be 'the mid now'")
    a = ap.parse_args()

    fills = load_fills(a.fills)
    if fills.empty:
        print("no venue-priced fills")
        return 1
    start = int(fills["ts"].min()) - 5 * 60_000
    keep = hour_filter(start)
    print(f"venue-priced fills: {len(fills)}; books from {pd.to_datetime(start, unit='ms')}")

    out = []
    for sym, g in fills.groupby("symbol"):
        ts, mid = mid_series(a.raw, a.venue, sym, keep)
        if ts.size == 0:
            print(f"  {sym}: no books in window -> skipped")
            continue
        recs = []
        for r in g.itertuples(index=False):
            px, t = float(r.price), int(r.ts)
            sign = 1.0 if r.side == "buy" else -1.0
            rec = {"ts_epoch_ms": t, "symbol": sym, "side": r.side, "price": px,
                   "size": float(r.size), "order_id": str(getattr(r, "order_id", "")),
                   "mid_at_fill": probe_bracketed(ts, mid, t, a.staleness_ms)}
            for name, ms in HORIZONS:
                m_h = forward_mid(ts, mid, t + ms, a.staleness_ms)
                rec[f"mid_{name}"] = m_h
                rec[f"markout_{name}_bps"] = (sign * (m_h - px) / px * 1e4
                                              if np.isfinite(m_h) else float("nan"))
            recs.append(rec)
        df = pd.DataFrame(recs)
        usable = df["markout_5s_bps"].notna().sum() if "markout_5s_bps" in df else 0
        print(f"  {sym}: {len(df)} fills, {usable} with a bracketed 5 s mid")
        out.append(df)

    allf = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    allf.to_parquet(a.out, index=False)
    print(f"wrote {a.out}: {len(allf)} rows")
    if len(allf):
        cols = [c for c in ("markout_1s_bps", "markout_5s_bps", "markout_30s_bps")
                if c in allf.columns]
        print(allf.groupby("symbol")[cols].agg(["mean", "count"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
