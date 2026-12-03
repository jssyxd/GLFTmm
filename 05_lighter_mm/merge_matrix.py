"""Rebuild the venue matrix index from per-symbol matrix.json files.

Sharded runs write one output tree per kernel.  Copy (or download) every shard's
`<out>/<venue>/<SYMBOL>/matrix.json` into one tree and run this script: it
recomputes the venue-level summary without retraining anything, so a shard that
timed out still contributes every symbol it finished.

CLI:
  uv run --with numpy --with pandas python 05_lighter_mm/merge_matrix.py \
      --out artifacts/model_matrix --venue grvt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import model_matrix as M  # noqa: E402


def _summary(cells: list[dict]) -> dict:
    by_state: dict[str, dict] = {}
    for cell in cells:
        state = str(cell.get("state", ""))
        b = by_state.setdefault(state, {"cells": 0, "trained": 0, "usable": 0})
        b["cells"] += 1
        b["trained"] += 1 if cell.get("trained") else 0
        b["usable"] += 1 if cell.get("usable") else 0
    return {"cells": len(cells),
            "trained": sum(1 for c in cells if c.get("trained")),
            "usable": sum(1 for c in cells if c.get("usable")),
            "by_state": by_state}


def merge(out: str, venue: str) -> str:
    base = os.path.join(out, venue)
    if not os.path.isdir(base):
        raise SystemExit(f"no venue directory: {base}")
    symbols: dict[str, dict] = {}
    for name in sorted(os.listdir(base)):
        path = os.path.join(base, name, "matrix.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            blob = json.load(fh)
        symbol = str(blob.get("symbol", name))
        symbols[symbol] = {
            "matrix_path": os.path.relpath(path, os.path.abspath(out)),
            "summary": blob.get("summary") or _summary(blob.get("cells") or []),
            "cells": blob.get("cells") or [],
        }
    cells = [c for entry in symbols.values() for c in entry["cells"]]
    horizons = sorted({int(c["horizon_s"]) for c in cells
                       if c.get("kind") == M.TOXICITY and c.get("horizon_s") is not None})
    path = os.path.join(base, "matrix.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({
            "venue": venue,
            "root": None,
            "generated_at_ms": M._now_ms(),
            "states": M._state_order([c.get("state", "") for c in cells]),
            "horizons": horizons,
            "symbols": symbols,
            "summary": _summary(cells),
            "merged_from": len(symbols),
        }, fh, indent=2, default=M._json_default)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="merge sharded per-symbol matrices")
    ap.add_argument("--out", default="artifacts/model_matrix")
    ap.add_argument("--venue", default="grvt")
    a = ap.parse_args()
    path = merge(a.out, a.venue)
    blob = json.load(open(path, encoding="utf-8"))
    print(f"[merge] {len(blob['symbols'])} symbols, {blob['summary']['cells']} cells, "
          f"{blob['summary']['trained']} trained, {blob['summary']['usable']} usable -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
