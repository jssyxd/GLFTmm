"""Summarise run_mm dry-run outputs: cut ratio, gate triggers, paper PnL per symbol.

Reads data/run/{venue}_*.json (written at shutdown) and prints one row per symbol,
plus a per-symbol aggregate over every run found.

CLI: python 05_lighter_mm/run_report.py [--root data/run] [--venue rh] [--limit 5]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/run")
    ap.add_argument("--venue", default="")
    ap.add_argument("--limit", type=int, default=5, help="most recent run files per venue")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, "*_*.json")), key=os.path.getmtime)
    files = [f for f in files if a.venue in os.path.basename(f)] if a.venue else files
    files = files[-a.limit:]

    agg = defaultdict(lambda: {"runs": 0, "blocked_ms": 0, "elapsed_ms": 0,
                               "triggers": 0, "checks": 0, "equity": 0.0,
                               "fills_buy": 0, "fills_sell": 0, "steps": 0})
    print(f"{'run':32s} {'symbol':10s} {'cut%':>6s} {'trig/checks':>12s} {'steps':>7s} "
          f"{'equity':>9s} {'fills':>8s}")
    for f in files:
        data = json.load(open(f))
        for sym, row in data.items():
            st = row.get("stats", {})
            a_ = agg[sym]
            a_["runs"] += 1
            a_["blocked_ms"] += row.get("blocked_ms", 0) or 0
            a_["elapsed_ms"] += row.get("elapsed_ms", 0) or 0
            a_["triggers"] += row.get("tox_triggers", 0) or 0
            a_["checks"] += row.get("tox_checks", 0) or 0
            a_["equity"] += row.get("equity", 0.0) or 0.0
            a_["fills_buy"] += st.get("fill_buy", 0)
            a_["fills_sell"] += st.get("fill_sell", 0)
            a_["steps"] += st.get("steps", 0)
            print(f"{os.path.basename(f):32s} {sym:10s} {100 * (row.get('cut_ratio') or 0):6.2f} "
                  f"{row.get('tox_triggers', 0):5d}/{row.get('tox_checks', 0):<6d} "
                  f"{st.get('steps', 0):7d} {row.get('equity', 0.0):9.4f} "
                  f"{st.get('fill_buy', 0):4d}/{st.get('fill_sell', 0):<4d}")
    if agg:
        print("\naggregate over the runs above:")
        for sym, a_ in sorted(agg.items()):
            cut = a_["blocked_ms"] / max(a_["elapsed_ms"], 1)
            print(f"  {sym:10s} runs={a_['runs']:2d} cut={100 * cut:6.2f}% "
                  f"trig/checks={a_['triggers']}/{a_['checks']} steps={a_['steps']} "
                  f"equity={a_['equity']:+.4f} fills={a_['fills_buy']}/{a_['fills_sell']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
