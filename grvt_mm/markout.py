"""Measure what a passive fill earns on the recorded GRVT tape.

A maker's edge is the markout: the passive fill happens at the touch, and the
price either comes back to the mid or keeps going. This walks the recording,
assumes a resting order at the touch was filled by every print, and measures
the mid at a set of horizons against the fill.

The sign is the maker's, not the taker's:

* a print with side `sell` means the aggressor sold into the bid, so a resting
  bid was filled at the print price. The maker is long, and earns
  `mid(t+h) - price`.
* a print with side `buy` means the aggressor bought from the ask, so a
  resting ask was filled. The maker is short, and earns `price - mid(t+h)`.

The average of that, in basis points of the mid, is the gross edge per fill.
The venue's maker rebate and taker fee are then subtracted to give the net.

A symbol whose markout is negative at every horizon cannot be made profitably
however good the direction model is, because the fills go the wrong way on
average before the model gets a chance to act.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

# The horizons to measure, in seconds. A maker that quotes both sides and
# unwinds with a taker holds the position for a handful of seconds to a minute.
HORIZONS = (1, 5, 15, 60)

# The venue's fees, from the parameter registry: a maker earns 1 bps on the RWA
# book until 2026-12-21, and a taker pays 4.5 bps.
MAKER_REBATE_BPS = 1.0
TAKER_FEE_BPS = 4.5


def read_mid_series(root: str, symbol: str, cap: int = 200_000) -> list[tuple[int, float]]:
    """The mid against time, rebuilt from the frames.

    The recording holds one whole book per subscription and then only the
    levels that changed, with the ABSOLUTE size at each price and a zero size
    meaning the level is gone. Reading only the snapshot frames leaves a
    handful of points across a day, which is too coarse to measure a markout.
    The book is therefore rebuilt from the deltas, and the mid is recorded
    after every frame.
    """
    series: list[tuple[int, float]] = []
    files = sorted(glob.glob(os.path.join(root, symbol, "books-*.jsonl")))
    for path in files:
        bids: dict[float, float] = {}
        asks: dict[float, float] = {}
        try:
            fh = open(path, encoding="utf-8")
        except OSError:
            continue
        with fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if int(row.get("sn") or 0) == 1:
                    bids.clear()
                    asks.clear()
                for price, size in row.get("b") or []:
                    price, size = float(price), float(size)
                    if size <= 0:
                        bids.pop(price, None)
                    else:
                        bids[price] = size
                for price, size in row.get("a") or []:
                    price, size = float(price), float(size)
                    if size <= 0:
                        asks.pop(price, None)
                    else:
                        asks[price] = size
                if not bids or not asks:
                    continue
                best_bid = max(bids)
                best_ask = min(asks)
                if best_bid > 0 and best_ask > best_bid:
                    series.append((int(row.get("ts") or 0), (best_bid + best_ask) / 2.0))
                if cap and len(series) >= cap:
                    break
        if cap and len(series) >= cap:
            break
    series.sort()
    return series


def read_prints(root: str, symbol: str) -> list[tuple[int, float, str]]:
    """The prints as (time, price, side), skipping the replay lines."""
    prints: list[tuple[int, float, str]] = []
    for path in sorted(glob.glob(os.path.join(root, symbol, "trades-*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if int(row.get("rp") or 0) == 1:
                    continue
                price = float(row.get("p") or 0.0)
                side = str(row.get("side") or "")
                ts = int(row.get("ts") or 0)
                if price > 0 and side in ("buy", "sell") and ts:
                    prints.append((ts, price, side))
    prints.sort()
    return prints


def mid_at(series: list[tuple[int, float]], times: list[int], ts: int) -> float | None:
    """The last mid at or before a time."""
    if not series:
        return None
    index = bisect.bisect_right(times, ts) - 1
    if index < 0:
        return None
    return series[index][1]


def markouts(root: str, symbol: str) -> dict:
    series = read_mid_series(root, symbol)
    prints = read_prints(root, symbol)
    times = [t for t, _ in series]

    results: dict[int, list[float]] = {h: [] for h in HORIZONS}
    for ts, price, side in prints:
        mid0 = mid_at(series, times, ts)
        if not mid0 or mid0 <= 0:
            continue
        for horizon in HORIZONS:
            mid_h = mid_at(series, times, ts + horizon * 1000)
            if mid_h is None:
                continue
            # The maker's sign: a bid fill gains when the price rises, an ask
            # fill gains when it falls.
            edge = (mid_h - price) if side == "sell" else (price - mid_h)
            results[horizon].append(edge / mid0 * 1e4)

    out: dict = {"symbol": symbol, "prints": len(prints), "snapshots": len(series)}
    for horizon in HORIZONS:
        values = results[horizon]
        if not values:
            out[f"markout_{horizon}s"] = None
            continue
        out[f"markout_{horizon}s_mean"] = round(statistics.mean(values), 3)
        out[f"markout_{horizon}s"] = round(statistics.median(values), 3)
        out[f"n_{horizon}s"] = len(values)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Markout of passive fills on the recorded tape")
    parser.add_argument("--root", default="/opt/grvt-mm/data/raw")
    parser.add_argument("--venue", default="grvt")
    parser.add_argument("--symbols", default="all")
    parser.add_argument("--out", default="")
    parser.add_argument("--exit-horizon", type=int, default=15,
                        help="the horizon the maker unwinds at, for the net column")
    args = parser.parse_args()

    base = os.path.join(args.root, args.venue)
    symbols = (
        [s.strip() for s in args.symbols.split(",") if s.strip()]
        if args.symbols != "all"
        else sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    )

    rows = []
    for symbol in symbols:
        row = markouts(base, symbol)
        horizon = args.exit_horizon
        gross = row.get(f"markout_{horizon}s")
        if gross is not None:
            # A round trip is one maker fill and one taker unwind.
            row["net_bps"] = round(gross + MAKER_REBATE_BPS - TAKER_FEE_BPS, 3)
        else:
            row["net_bps"] = None
        rows.append(row)

    rows.sort(key=lambda r: -(r["net_bps"] if r["net_bps"] is not None else -1e9))

    print(
        f"{'symbol':22} {'prints':>7} {'mk1':>7} {'mk5':>7} {'mk15':>7} {'mk60':>7} "
        f"{'net15':>7} {'mean15':>7}"
    )
    print("-" * 74)
    for row in rows:
        def show(key):
            value = row.get(key)
            return f"{value:7.2f}" if value is not None else f"{'--':>7}"
        print(
            f"{row['symbol']:22} {row['prints']:7d} {show('markout_1s')} {show('markout_5s')} "
            f"{show('markout_15s')} {show('markout_60s')} {show('net_bps')} "
            f"{show('markout_15s_mean')}"
        )

    positive = [r for r in rows if (r["net_bps"] or -1) > 0]
    print()
    print(f"symbols measured: {len(rows)}")
    print(f"net positive after a maker fill and a taker unwind at {args.exit_horizon}s: {len(positive)}")
    for row in positive[:5]:
        print(
            f"  BEST {row['symbol']}: net {row['net_bps']} bps "
            f"(markout {row['markout_' + str(args.exit_horizon) + 's']} + {MAKER_REBATE_BPS} rebate - {TAKER_FEE_BPS} taker)"
        )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "maker_rebate_bps": MAKER_REBATE_BPS,
                    "taker_fee_bps": TAKER_FEE_BPS,
                    "exit_horizon_s": args.exit_horizon,
                    "rows": rows,
                },
                fh,
                indent=2,
            )
        print(f"wrote {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
