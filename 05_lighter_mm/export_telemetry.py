"""Export live telemetry (per-print gate decisions, order events, inferred fills) to Parquet,
per symbol, and compute exact post-fill markouts from the local recordings.

Inputs (on the trading host, pulled with tar):
  data/telemetry/tox/<venue>.jsonl       one row per evaluated print (features + p + decision)
  data/telemetry/orders/<venue>.jsonl    place / cancel_all events
  data/telemetry/fills/<venue>.jsonl     inferred fills (2 s position delta) with ts + mid

Markout: mid is looked up in the *recorded* books (data/raw/<venue>/<sym>/books-*.jsonl),
taking the first book update at or after fill_ts + h.  Sign: a positive number means the
fill was profitable for the maker (bought below the later mid / sold above it).

CLI:
  uv run --quiet --with pandas --with numpy --with pyarrow python 05_lighter_mm/export_telemetry.py \
      --telemetry data/pulled/data/telemetry --raw data/raw --out data/pulled/parquet
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from book_replay import book_files, iter_books  # noqa: E402

HORIZONS = (1, 5)


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def mid_at(book_ts: np.ndarray, mid: np.ndarray, q: int) -> float | None:
    i = int(np.searchsorted(book_ts, q, side="left"))
    if i >= len(book_ts):
        return None
    return float(mid[i])


def export(telemetry: str, raw: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    tox_rows = []
    for path in glob.glob(os.path.join(telemetry, "tox", "*.jsonl")):
        tox_rows += _read_jsonl(path)
    ord_rows = []
    for path in glob.glob(os.path.join(telemetry, "orders", "*.jsonl")):
        ord_rows += _read_jsonl(path)
    fill_rows = []
    for path in glob.glob(os.path.join(telemetry, "fills", "*.jsonl")):
        fill_rows += _read_jsonl(path)

    if tox_rows:
        df = pd.DataFrame(tox_rows)
        for (venue, sym), part in df.groupby(["venue", "symbol"]):
            part.to_parquet(os.path.join(out, f"live_decisions_{venue}_{sym}.parquet"), index=False)
            print(f"live_decisions_{venue}_{sym}.parquet: {len(part)} rows, "
                  f"block={int((part['decision'] == 'block').sum())}")
    if ord_rows:
        df = pd.DataFrame(ord_rows)
        for (venue, sym), part in df.groupby(["venue", "symbol"]):
            part.to_parquet(os.path.join(out, f"live_orders_{venue}_{sym}.parquet"), index=False)
            print(f"live_orders_{venue}_{sym}.parquet: {len(part)} rows")
    if not fill_rows:
        print("fills: none yet")
        return

    fdf = pd.DataFrame(fill_rows)
    for (venue, sym), part in fdf.groupby(["venue", "symbol"]):
        d = os.path.join(raw, venue, sym.replace("/", "_"))
        files = sorted(glob.glob(os.path.join(d, "books-*.jsonl")))
        if not files:
            print(f"fills_{venue}_{sym}: no recording -> skip markout")
            continue
        books = list(iter_books(files, max_levels=1))
        bts = np.array([b["ts"] for b in books])
        mid = np.array([(b["b"][0][0] + b["a"][0][0]) / 2 for b in books])
        part = part.copy()
        part["side"] = np.where(part["delta"] > 0, "buy", "sell")
        for h in HORIZONS:
            vals = []
            for _, r in part.iterrows():
                m1 = mid_at(bts, mid, int(r["ts"]) + h * 1000)
                if m1 is None or not r.get("mid"):
                    vals.append(np.nan)
                    continue
                # maker buy: profit = (mid1 - fill)/fill ; we use the recorded mid at fill
                # time as the fill proxy (our quote is within a spread of it)
                sign = 1.0 if r["side"] == "buy" else -1.0
                vals.append(sign * (m1 - float(r["mid"])) / float(r["mid"]) * 1e4)
            part[f"markout_{h}s_bps"] = vals
        part.to_parquet(os.path.join(out, f"live_fills_{venue}_{sym}.parquet"), index=False)
        print(f"live_fills_{venue}_{sym}.parquet: {len(part)} rows")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry", default="data/pulled/data/telemetry")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/pulled/parquet")
    a = ap.parse_args()
    export(a.telemetry, a.raw, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
