"""Record L2 book + prints from Lighter to JSONL (training data acquisition).

There is no historical order-flow API on either deployment (see lighter_client.py),
so every model in this package is trained on data this recorder produced.  Run it
for days, not minutes: a per-symbol toxicity model needs thousands of label
positives, and the label rate is ~1-5% by construction.

Usage:
  uv run --with websockets python 05_lighter_mm/recorder.py \
      --venue rh --symbols USO,XAG,INTC,NVDA,NVDA/USDG --minutes 30

Output layout (one file per symbol per UTC hour, append-only):
  data/raw/<venue>/<symbol>/books-YYYYMMDD-HH.jsonl   {"ts":ms,"b":[[p,s]...],"a":[[p,s]...],"sn":0|1,"n":nonce,"of":offset}
  data/raw/<venue>/<symbol>/trades-YYYYMMDD-HH.jsonl  {"ts":ms,"p":px,"s":sz,"usd":x,"side":"buy"}

A book row is a **frame, not a book**: the venue pushes a full book on subscribe
(`"sn":1`, hundreds of levels per side) and then only changed levels with absolute
sizes (`"sn":0`, size 0 = removed).  Nothing is truncated here - the first version
clipped every frame to 20 levels, which silently dropped removals and made the rows
unreplayable (see book_replay.py).  Read them back with `book_replay.iter_books`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lighter_client import Rest, load_registry, stream  # noqa: E402


class Writer:
    def __init__(self, root: str, venue: str, symbol: str):
        self.dir = os.path.join(root, venue, symbol.replace("/", "_"))
        os.makedirs(self.dir, exist_ok=True)
        self.venue = venue
        self.symbol = symbol
        self._fh = {}
        self.counts = Counter()

    def _file(self, kind: str) -> "object":
        hour = time.strftime("%Y%m%d-%H", time.gmtime())
        key = (kind, hour)
        if key not in self._fh:
            path = os.path.join(self.dir, f"{kind}-{hour}.jsonl")
            self._fh[key] = open(path, "a", encoding="utf-8", buffering=1)
        return self._fh[key]

    def book(self, snap, snapshot: bool = False) -> None:
        row = {
            "ts": snap.ts_ms or int(time.time() * 1000),
            "b": [[p, s] for p, s in snap.bids],
            "a": [[p, s] for p, s in snap.asks],
            "sn": 1 if (snapshot or snap.is_snapshot) else 0,
        }
        if snap.nonce:
            row["n"] = snap.nonce
        if snap.offset:
            row["of"] = snap.offset
        self._file("books").write(json.dumps(row, separators=(",", ":")) + "\n")
        self.counts["snapshot" if row["sn"] else "book"] += 1

    def trade(self, tr: dict) -> None:
        row = {"ts": tr["ts_ms"], "p": tr["price"], "s": tr["size"], "usd": tr["usd"], "side": tr["taker_side"]}
        self._file("trades").write(json.dumps(row, separators=(",", ":")) + "\n")
        self.counts["trade"] += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh", choices=["rh", "mainnet"])
    ap.add_argument("--symbols", default="", help="comma separated, e.g. USO,XAG,INTC")
    ap.add_argument("--symbols-file", default="", help="file with one symbol per line (or comma separated)")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--registry", default="", help="optional params/markets JSON to avoid REST")
    args = ap.parse_args()
    if args.symbols_file:
        raw = open(args.symbols_file, encoding="utf-8").read().replace(",", "\n")
        args.symbols = ",".join(x.strip() for x in raw.splitlines() if x.strip())
    if not args.symbols:
        print("[FATAL] need --symbols or --symbols-file")
        return 2

    if args.symbols.upper() in ("ALL", "ALL_TRADEABLE"):
        # every market on the venue; with ALL_TRADEABLE restrict to params verdicts
        import json as _json
        cfg = {}
        if args.symbols.upper() == "ALL_TRADEABLE" and os.path.exists("params/params.json"):
            cfg = _json.load(open("params/params.json"))["markets"]
        all_syms = sorted(cfg) if cfg else []
        if all_syms:
            symbols = [k.split(":", 1)[1] for k in all_syms
                       if k.startswith(args.venue + ":") and cfg[k]["verdict"] == "TRADEABLE"]
        else:
            symbols = [m["symbol"] for m in Rest(args.venue).markets()]
    else:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if args.symbols.upper() in ("ALL", "ALL_TRADEABLE"):
        rest = Rest(args.venue)
        ids = {s: rest.market_id_of(s) if hasattr(rest, "market_id_of") else None for s in symbols}
        ids = {k: v for k, v in ids.items() if v}
        if not ids:
            reg_all = load_registry(args.venue, rest)
            ids = {s: reg_all[s].market_id for s in symbols if s in reg_all}
    elif args.registry and os.path.exists(args.registry):
        # params.json keys are "venue:SYMBOL"; accept both that and a bare symbol
        reg = json.load(open(args.registry))["markets"]
        ids = {}
        for s in symbols:
            for key in (f"{args.venue}:{s}", s):
                if key in reg:
                    ids[s] = int(reg[key]["market_id"])
                    break
    else:
        rest = Rest(args.venue)
        registry = load_registry(args.venue, rest)
        ids = {s: registry[s].market_id for s in symbols if s in registry}
    missing = [s for s in symbols if s not in ids]
    if missing:
        print(f"[FATAL] unknown symbols on {args.venue}: {missing}")
        return 2

    by_id = {mid: sym for sym, mid in ids.items()}
    writers = {sym: Writer(args.out, args.venue, sym) for sym in ids}
    print(f"[recorder] venue={args.venue} markets={ids} duration={args.minutes}min out={args.out}")

    def on_book(snap, snapshot=False):
        sym = by_id.get(snap.market_id)
        if sym:
            writers[sym].book(snap, snapshot)

    def on_trade(tr):
        sym = by_id.get(tr.get("market_id"))
        if sym:
            writers[sym].trade(tr)

    started = time.time()
    last_msg = {"ts": time.time()}

    def wrap_book(snap, snapshot=False):
        last_msg["ts"] = time.time()
        on_book(snap, snapshot)

    def wrap_trade(tr):
        last_msg["ts"] = time.time()
        on_trade(tr)

    async def run():
        task = asyncio.create_task(
            stream(args.venue, ids.values(), wrap_book, wrap_trade, stop_after_s=args.minutes * 60)
        )
        while not task.done():
            await asyncio.sleep(20)
            el = (time.time() - started) / 60
            idle = time.time() - last_msg["ts"]
            tot = sum(sum(w.counts.values()) for w in writers.values())
            print(f"[recorder] {el:5.1f}m rows={tot} idle={idle:.1f}s " +
                  " ".join(f"{s}:{w.counts['book']}/{w.counts['trade']}" for s, w in writers.items()))
            if idle > 60:
                print(f"[recorder] WARN no messages for {idle:.0f}s at {time.strftime('%FT%TZ', time.gmtime())} "
                      f"(ws silent: venue pause or connection stalled)")
        await task

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        tot = sum(sum(w.counts.values()) for w in writers.values())
        print(f"[recorder] done rows={tot} in {(time.time()-started)/60:.1f}min")
        for s, w in writers.items():
            for fh in w._fh.values():
                fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
