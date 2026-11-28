"""Build warm-up buffers from recorded data: merged books + prints for the last N s.

run_mm --warmup <dir> seeds its live deques with these so the toxicity gate and the
1 s drift guard are ready at t=0 (no online warm-up wait).

CLI:
  python 05_lighter_mm/make_warmup.py --venue rh --symbols QQQ,NVDA,INTC \
      --seconds 900 --out warmup
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from book_replay import book_files, iter_books  # noqa: E402

MAX_LEVELS = 10


def one_symbol(root: str, venue: str, sym: str, seconds: float, out: str) -> tuple[int, int]:
    bfiles = book_files(root, venue, sym)
    if not bfiles:
        return 0, 0
    # only the newest few hour files can contain the tail
    bfiles = bfiles[-3:]
    books = list(iter_books(bfiles, max_levels=MAX_LEVELS))
    if not books:
        return 0, 0
    end = books[-1]["ts"]
    cut = end - int(seconds * 1000)
    books = [b for b in books if b["ts"] >= cut]

    d = os.path.join(root, venue, sym.replace("/", "_"))
    tfiles = sorted(glob.glob(os.path.join(d, "trades-*.jsonl")))[-3:]
    trades = []
    for f in tfiles:
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["ts"] >= cut:
                trades.append(r)
    trades.sort(key=lambda r: r["ts"])

    os.makedirs(os.path.join(out, venue), exist_ok=True)
    path = os.path.join(out, venue, sym.replace("/", "_") + ".jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for b in books:
            fh.write(json.dumps({"k": "b", "ts": b["ts"], "b": b["b"], "a": b["a"]}) + "\n")
        for r in trades:
            fh.write(json.dumps({"k": "t", "ts": r["ts"], "p": r["p"], "s": r["s"],
                                 "usd": r["usd"], "side": r["side"]}) + "\n")
    print(f"{venue}:{sym} books={len(books)} prints={len(trades)} {os.path.getsize(path)/1e6:.1f}MB -> {path}")
    return len(books), len(trades)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", required=True)
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--seconds", type=float, default=900.0)
    ap.add_argument("--out", default="warmup")
    a = ap.parse_args()
    for sym in [s.strip() for s in a.symbols.split(",") if s.strip()]:
        one_symbol(a.root, a.venue, sym, a.seconds, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
