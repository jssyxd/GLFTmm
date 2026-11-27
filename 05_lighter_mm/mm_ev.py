"""Cross-sectional EV screen: which of the 347 priced markets could pay a maker?

The question this answers is not "how much does symbol X earn" (we can only backtest the six
symbols we recorded) but "given what is measurable for every market, which ones are worth
recording next, and why". So the output is a ranked *hypothesis list* with the arithmetic
shown, not a PnL forecast.

Model, per quote at the per-symbol floor:

    edge_bps   = half_floor_bps                     (the price we quote, from params.py)
    adverse_bps= k_adv * sigma_1s_bps * sqrt(5 s)   (adverse selection over the hold)
    ev_bps     = edge_bps - adverse_bps

`k_adv` is fitted on the only real evidence we have: the queue-filtered Nautilus net for the
six recorded symbols (post_only, RTH). It is a one-parameter calibration on n=6; the module
prints the fit and its residual so nobody mistakes it for a model.

Gates (all must hold, and they are the same ones screen.py uses):
    prints/day >= 500, depth_top5 >= 5 x order size, spread >= 6 bps or >= 1.5 ticks.

Two structural facts from the backtests are baked into the reading:
  * taker/taker loses the full spread on every round trip (-0.3..-4.3 bps measured), so only
    maker modes are candidates;
  * a maker fills only if the print clears the queue ahead, which the snapshot cannot see -
    a market can pass this screen and still never fill (INTC was exactly that case).

Usage:
  uv run --with numpy --with pandas python 05_lighter_mm/mm_ev.py --top 25
Outputs data/mm_ev.json and prints the ranked table.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import params as P  # noqa: E402

CAL_FILE = "data/nt_results/nt_results.json"
OUT = "data/mm_ev.json"


def load_markets(path: str) -> dict:
    blob = json.load(open(path, encoding="utf-8"))
    return blob["markets"]


def calibration(path: str = CAL_FILE) -> tuple[float, float, list[dict], float]:
    """Two ratio parameters from the six recorded symbols, no regression (n is too small).

      capture_efficiency g = median(realized gross capture / quoted half)
      adverse coefficient k = median(-drift over 5 s / (sigma_1s * sqrt(5)))

    Both come from the queue-filtered Nautilus runs (post_only, RTH, >=5 fills). A least
    squares fit on n=6 with collinear regressors produced a nonsense positive sigma term
    (k_adv clipped to 0, every market "profitable"); the ratio estimator is stable and its
    residuals are printed so the reader sees the error, typically 0.3 bps.
    """
    if not os.path.exists(path):
        return 0.35, 0.41, [], float("nan")
    runs = [r for r in json.load(open(path, encoding="utf-8"))
            if not r.get("error") and r.get("mode") == "post_only" and r.get("session") == "rth"]
    params = P.load("params/params.json")
    rows = []
    for r in runs:
        f = r.get("filtered") or {}
        if not f or (f.get("fills") or 0) < 5:
            continue
        p = params.get(f"rh:{r['symbol']}")
        if p is None:
            continue
        sigma5 = p.sigma_1s_bps * math.sqrt(5.0)
        rows.append({"symbol": r["symbol"], "fills": f["fills"],
                     "net_exit_bps": f["net_exit_bps"],
                     "half": p.half_floor_bps, "sigma5": sigma5,
                     "capture": f.get("gross_capture_bps"), "drift": f.get("markout_avg_bps")})
    if len(rows) < 4:
        return 0.35, 0.41, rows, float("nan")
    g = float(np.median([r["capture"] / r["half"] for r in rows if r["capture"] is not None]))
    k = float(np.median([-r["drift"] / r["sigma5"] for r in rows if r["drift"] is not None]))
    resid = [r["net_exit_bps"] - (g * r["half"] - k * r["sigma5"]) for r in rows]
    return g, k, rows, float(np.sqrt(np.mean(np.square(resid))))


def load_update_rates(path: str = "data/update_rates.json") -> dict:
    """Optional: frames/hour per market, written by post_record_run.sh. A wide spread on a
    book that updates 4 times per 6 minutes is a dead quote, not an opportunity - you cannot
    even cancel into it. Absent file -> this gate is skipped and the output says so."""
    if not os.path.exists(path):
        return {}
    try:
        return json.load(open(path, encoding="utf-8"))
    except ValueError:
        return {}


def gate(m: dict, order_usd: float = 12.0, frames_per_hour: float | None = None) -> tuple[bool, list[str]]:
    reasons = []
    spread = float(m.get("measured_spread_bps") or 0.0)
    tick = float(m.get("tick_bps") or 0.0)
    prints = int(m.get("daily_trades") or 0)
    depth = float(m.get("depth_usd") or 0.0)
    if spread < max(6.0, 1.5 * tick):
        reasons.append(f"spread {spread:.2f}<max(6,1.5xtick)")
    if prints < 500:
        reasons.append(f"prints {prints}<500")
    if depth < 5 * order_usd:
        reasons.append(f"depth {depth:.0f}<{5 * order_usd:.0f}")
    if frames_per_hour is not None and frames_per_hour < 60:
        reasons.append(f"book updates {frames_per_hour:.1f}/h <60 (dead book)")
    if (m.get("reason") or "").startswith("spread"):
        pass
    return (not reasons), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params/params.json")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--order-usd", type=float, default=12.0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    markets = load_markets(a.params)
    rates = load_update_rates()
    g_cap, k_adv, cal_rows, resid = calibration()
    print(f"[ev] calibration from {len(cal_rows)} recorded post_only/RTH runs: "
          f"capture_efficiency g={g_cap:.2f}, adverse k={k_adv:.2f} "
          f"(adverse = k*sigma_1s*sqrt(5s)), residual RMS={resid:.2f} bps")
    for row in cal_rows:
        pred = g_cap * row["half"] - k_adv * row["sigma5"]
        print(f"      {row['symbol']:6s} fills={row['fills']:3d} net={row['net_exit_bps']:+.2f} "
              f"pred={pred:+.2f} half={row['half']:.2f} sigma5={row['sigma5']:.2f}")

    rows = []
    for key, m in markets.items():
        venue, symbol = key.split(":", 1)
        half = float(m.get("half_floor_bps") or 0.0)
        sigma = float(m.get("sigma_1s_bps") or 0.0)
        spread = float(m.get("measured_spread_bps") or 0.0)
        depth = float(m.get("depth_usd") or 0.0)
        prints = int(m.get("daily_trades") or 0)
        tick = float(m.get("tick_bps") or 0.0)
        fph = rates.get(key)
        ok, why = gate(m, a.order_usd, fph)
        adverse = k_adv * sigma * math.sqrt(5.0)
        ev = g_cap * half - adverse
        rows.append({
            "market": key, "venue": venue, "symbol": symbol, "type": m.get("market_type"),
            "verdict_screen": m.get("verdict"), "half_bps": round(half, 2),
            "spread_bps": round(spread, 2), "tick_bps": round(tick, 3),
            "sigma_1s_bps": round(sigma, 2), "adverse_bps": round(adverse, 2),
            "ev_bps": round(ev, 2), "half_over_sigma5": round(half / (sigma * math.sqrt(5.0) + 1e-9), 2),
        "depth_usd": round(depth, 0), "prints_day": prints,
            "pool_usd_day": round(float(m.get("spread_pool_usd_day") or 0.0), 0),
            "gates_pass": ok, "gate_reasons": why,
            "frames_per_hour": None if fph is None else round(float(fph), 1),
            "measured_from": (m.get("extra") or {}).get("measured_from", "snapshot"),
            "recorded": str((m.get("extra") or {}).get("measured_from", "")).startswith("recorded"),
        })
    rows.sort(key=lambda r: -r["ev_bps"])

    cand = [r for r in rows if r["gates_pass"] and r["ev_bps"] > 0 and not r["recorded"]]
    print(f"\n[ev] update-rate gate: {'on' if rates else 'off (no data/update_rates.json)'}")
    print(f"[ev] {len(rows)} markets, {sum(1 for r in rows if r['gates_pass'])} pass the gates; "
          f"{len(cand)} unrecorded markets with ev>0")
    hdr = (f"{'market':22s} {'ev_bps':>7s} {'half':>6s} {'adv':>6s} {'spread':>7s} "
           f"{'sigma1s':>8s} {'depth$':>9s} {'prints':>7s} {'pool$/d':>8s}")
    print(hdr)
    for r in cand[:a.top]:
        print(f"{r['market']:22s} {r['ev_bps']:+7.2f} {r['half_bps']:6.2f} {r['adverse_bps']:6.2f} "
              f"{r['spread_bps']:7.2f} {r['sigma_1s_bps']:8.2f} {r['depth_usd']:9.0f} "
              f"{r['prints_day']:7d} {r['pool_usd_day']:8.0f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"calibration": {"capture_efficiency": g_cap, "k_adv": k_adv,
                               "residual_rms_bps": resid, "rows": cal_rows},
               "markets": rows}, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"\n[ev] wrote {a.out}")

    # the characteristics the negative symbols share, computed, not asserted
    neg = [r for r in rows if r["recorded"] and r["ev_bps"] <= 0]
    pos = [r for r in rows if r["recorded"] and r["ev_bps"] > 0]
    if neg:
        print(f"[ev] recorded & ev<=0: {len(neg)}; their median spread/half ratio "
              f"{np.median([r['spread_bps'] / max(r['half_bps'], 1e-9) for r in neg]):.2f}; "
              f"median adverse/half {np.median([r['adverse_bps'] / max(r['half_bps'], 1e-9) for r in neg]):.2f}")
    if pos:
        print(f"[ev] recorded & ev>0: {[r['market'] for r in pos]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
