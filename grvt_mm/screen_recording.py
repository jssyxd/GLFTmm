"""Screen the recorded GRVT tape and rank the symbols a maker can actually quote.

The live screener (`screen.py`) grades the venue from a REST snapshot. This one
grades the recording, which is the only way to ask what a symbol looked like
over a session rather than in one instant, and it is what to rerun after the
recorder has captured more.

The verdict rule is the repo's own, imported rather than re-derived:
`05_lighter_mm/screen.py:verdict_for_numbers`.

The numbers are read from the tape:

* the quoted spread, from the frames that carry a whole book (`sn == 1`),
* the top-five depth in USD, from the same frames,
* the print count and the traded notional, from the prints (`rp != 1`), scaled
  from the covered window to a day.

The book files are large, so the frames are sampled: every snapshot frame up
to a cap, which is a measurement of the typical book rather than of every
book. The prints are read in full, because they are small and because the
print count is one of the gates.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GLFTmm" / "05_lighter_mm"))

from screen import verdict_for_numbers  # noqa: E402

# How many snapshot frames to sample per symbol. A few thousand is enough to
# get a stable median spread and depth without reading every book file twice.
MAX_SNAPSHOTS = 6000


@dataclass
class SymbolRecord:
    """What the tape says about one symbol."""

    symbol: str
    snapshots: int = 0
    spread_bps: list[float] = field(default_factory=list)
    depth_usd: list[float] = field(default_factory=list)
    prints: int = 0
    notional: float = 0.0
    first_ts: int = 0
    last_ts: int = 0
    min_ts: int = 0
    max_ts: int = 0

    @property
    def covered_hours(self) -> float:
        if not self.first_ts or not self.last_ts:
            return 0.0
        return max((self.last_ts - self.first_ts) / 3.6e6, 0.0)

    def median_spread_bps(self) -> float:
        return statistics.median(self.spread_bps) if self.spread_bps else 0.0

    def median_depth_usd(self) -> float:
        return statistics.median(self.depth_usd) if self.depth_usd else 0.0

    def prints_per_day(self) -> int:
        hours = self.covered_hours
        if hours <= 0:
            return 0
        return int(round(self.prints / hours * 24.0))

    def notional_per_day(self) -> float:
        hours = self.covered_hours
        if hours <= 0:
            return 0.0
        return self.notional / hours * 24.0


def _read_line(line: str) -> dict | None:
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def read_books(rec: SymbolRecord, path: str, cap: int = MAX_SNAPSHOTS) -> None:
    """Samples whole-book frames and measures the spread and the top-five depth."""
    taken = 0
    step = 1
    try:
        lines = sum(1 for _ in open(path, encoding="utf-8"))
    except OSError:
        return
    if lines > cap:
        step = max(1, lines // cap)

    with open(path, encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            if index % step:
                continue
            row = _read_line(line)
            if row is None or row.get("sn") != 1:
                continue
            bids = row.get("b") or []
            asks = row.get("a") or []
            if not bids or not asks:
                continue
            best_bid = max(p for p, _ in bids)
            best_ask = min(p for p, _ in asks)
            if not (best_bid > 0 and best_ask > best_bid):
                continue
            mid = (best_bid + best_ask) / 2.0
            rec.spread_bps.append((best_ask - best_bid) / mid * 1e4)

            top_bids = sorted(bids, key=lambda l: -l[0])[:5]
            top_asks = sorted(asks, key=lambda l: l[0])[:5]
            depth = sum(p * s for p, s in top_bids) + sum(p * s for p, s in top_asks)
            rec.depth_usd.append(depth)

            ts = int(row.get("ts") or 0)
            if ts:
                rec.min_ts = min(rec.min_ts or ts, ts)
                rec.max_ts = max(rec.max_ts, ts)
            taken += 1
            if taken >= cap:
                break
    rec.snapshots = taken


def read_trades(rec: SymbolRecord, path: str) -> None:
    """Counts the real prints and their notional, skipping the replay lines."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = _read_line(line)
            if row is None:
                continue
            if int(row.get("rp") or 0) == 1:
                continue
            rec.prints += 1
            rec.notional += float(row.get("usd") or 0.0)
            ts = int(row.get("ts") or 0)
            if ts:
                rec.min_ts = min(rec.min_ts or ts, ts)
                rec.max_ts = max(rec.max_ts, ts)


def read_symbol(root: str, symbol: str, book_cap: int = MAX_SNAPSHOTS) -> SymbolRecord:
    rec = SymbolRecord(symbol=symbol)
    for path in sorted(glob.glob(os.path.join(root, symbol, "books-*.jsonl"))):
        read_books(rec, path, book_cap)
    for path in sorted(glob.glob(os.path.join(root, symbol, "trades-*.jsonl"))):
        read_trades(rec, path)
    rec.first_ts, rec.last_ts = rec.min_ts, rec.max_ts
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen the recorded GRVT tape")
    parser.add_argument("--root", default="/opt/grvt-mm/data/raw")
    parser.add_argument("--venue", default="grvt")
    parser.add_argument("--params", required=True)
    parser.add_argument("--matrix", default="", help="the venue matrix index, for usability")
    parser.add_argument("--max-order-usd", type=float, default=5.5)
    parser.add_argument("--symbols", default="all")
    parser.add_argument("--out", default="")
    parser.add_argument("--book-cap", type=int, default=MAX_SNAPSHOTS)
    args = parser.parse_args()

    base = os.path.join(args.root, args.venue)
    symbols = (
        [s.strip() for s in args.symbols.split(",") if s.strip()]
        if args.symbols != "all"
        else sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    )

    params = {}
    if os.path.exists(args.params):
        blob = json.load(open(args.params, encoding="utf-8"))
        for key, value in (blob.get("markets") or {}).items():
            params[key.split(":", 1)[-1]] = value

    usable_cells = Counter()
    if args.matrix and os.path.exists(args.matrix):
        matrix = json.load(open(args.matrix, encoding="utf-8"))
        for symbol, entry in (matrix.get("symbols") or {}).items():
            for cell in entry.get("cells") or []:
                if cell.get("usable"):
                    usable_cells[symbol] += 1

    rows = []
    for symbol in symbols:
        rec = read_symbol(os.path.join(base), symbol, args.book_cap)
        spec = params.get(symbol, {})
        tick_bps = float(spec.get("tick_bps") or 0.0)
        min_quote = float(spec.get("min_quote_usd") or 5.0)

        spread = rec.median_spread_bps()
        depth = rec.median_depth_usd()
        pool = rec.notional_per_day() * spread / 1e4
        verdict, reason, _ = verdict_for_numbers(
            spread, depth, pool, rec.prints_per_day(), tick_bps,
            min_quote, args.max_order_usd,
        )
        rows.append({
            "symbol": symbol,
            "verdict": verdict,
            "reason": reason,
            "usable_cells": usable_cells.get(symbol, 0),
            "spread_bps": round(spread, 2),
            "depth_usd": round(depth, 0),
            "prints_day": rec.prints_per_day(),
            "notional_day": round(rec.notional_per_day(), 0),
            "pool_day": round(pool, 0),
            "snapshots": rec.snapshots,
            "hours": round(rec.covered_hours, 1),
        })

    # A symbol is worth quoting when the venue gates pass AND the model has a
    # cell it may quote on. A gate that passes with no model is not an
    # opportunity, it is an unhedged bet.
    def rank_key(row):
        return (
            0 if row["verdict"] == "TRADEABLE" else 1,
            -row["usable_cells"],
            -row["pool_day"],
            -row["prints_day"],
        )

    rows.sort(key=rank_key)

    header = (
        f"{'symbol':22} {'verdict':10} {'cells':>5} {'spread':>8} {'depth$':>9} "
        f"{'prints/d':>9} {'pool$/d':>8} {'hrs':>5}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['symbol']:22} {row['verdict']:10} {row['usable_cells']:5d} "
            f"{row['spread_bps']:8.2f} {row['depth_usd']:9.0f} {row['prints_day']:9d} "
            f"{row['pool_day']:8.0f} {row['hours']:5.1f}"
        )

    tradeable = [r for r in rows if r["verdict"] == "TRADEABLE"]
    quotable = [r for r in rows if r["usable_cells"] > 0]
    print()
    print(f"symbols screened: {len(rows)}")
    print(f"passing the venue gates: {len(tradeable)}")
    print(f"with at least one usable matrix cell: {len(quotable)}")
    both = [r for r in rows if r["verdict"] == "TRADEABLE" and r["usable_cells"] > 0]
    print(f"both: {len(both)}")
    for row in both[:5]:
        print(f"  BEST {row['symbol']}: cells={row['usable_cells']} spread={row['spread_bps']}bps pool=${row['pool_day']:.0f}/day")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"max_order_usd": args.max_order_usd, "rows": rows}, fh, indent=2)
        print(f"wrote {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
