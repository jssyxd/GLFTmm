"""Counterfactual maker-markout report from decisions parquet.

For every recorded print we know the taker-side markout (the model label) and the venue
spread at that moment.  A maker who filled on the opposite side at distance h from mid
earns, in bps:

    maker_markout_h = h - taker_markout_h

so the table below answers "what would our policy have earned per fill", split by the
gate's decision (allow/block), by horizon, and with the live quote distance
(touch minus one tick) vs at the touch.

CLI:
  uv run --quiet --with pandas --with numpy --with pyarrow python 05_lighter_mm/markout_report.py \
      --dir data/pulled/parquet --fills 10.5
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

TICK_BPS = {"QQQ": 0.154, "NVDA": 0.068, "INTC": 0.176, "BOT": 0.05}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/pulled/parquet")
    ap.add_argument("--fills", type=float, default=10.5, help="notional per fill (USD)")
    a = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(a.dir, "decisions_*.parquet"))):
        d = pd.read_parquet(path)
        sym, venue = d["symbol"].iloc[0], d["venue"].iloc[0]
        tick = TICK_BPS.get(sym, 0.1)
        for h in sorted(d["horizon_s"].unique()):
            x = d[d["horizon_s"] == h]
            mk = x[f"markout_{h}s"]
            sp = x["spread_bps"]
            allow = x["decision"] == "allow"
            half_live = sp / 2 - tick
            span_h = max((x["ts"].max() - x["ts"].min()) / 3.6e6, 1e-6)
            per_fill_live = float((half_live[allow] - mk[allow]).mean())
            per_fill_touch = float((sp[allow] / 2 - mk[allow]).mean())
            rows.append({
                "market": f"{venue}:{sym}", "h_s": int(h),
                "prints": len(x), "prints_day": round(len(x) / span_h * 24),
                "block%": round(100 * (~allow).mean(), 1),
                "mk_touch_allow": round(per_fill_touch, 3),
                "mk_live_allow": round(per_fill_live, 3),
                "mk_block": round(float((sp[~allow] / 2 - mk[~allow]).mean()), 3),
                "gate_gain": round(per_fill_touch - float((sp[~allow] / 2 - mk[~allow]).mean()), 3),
                "fills_day_UB": round(len(x) * allow.mean() / span_h * 24),
                "pnl_day_usd_UB": round(len(x) * allow.mean() / span_h * 24 * per_fill_live * 1e-4 * a.fills, 2),
            })
    df = pd.DataFrame(rows).sort_values(["market", "h_s"])
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
