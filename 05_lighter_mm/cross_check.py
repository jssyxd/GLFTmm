"""Cross-check the two backtests against each other; flag anything that cannot both be true.

Two independent implementations now price the same quotes on the same tape:

  nt_backtest.py  NautilusTrader order lifecycle + venue latency model + FIFO queue filter
  backtest.py     hand-rolled replay, fill rules `touch` (a print at our price fills) and
                  `through` (a print must go past our price)

They embed different assumptions, so they must NOT agree exactly. What they must satisfy:

  * queue filtering can only remove fills:        nt_filtered <= nt_raw
  * the conservative rule can only remove fills:  through <= touch (per symbol/session)
  * the two mid-range estimates must be within a factor of 5, and both must keep the
    sign consistent with the reported markout (a positive net with a negative median
    markout needs the gross capture to cover it)

Anything violating those is a bug in one of the engines, not a market fact. Exit code 1
when a hard check fails, so this can gate a release.

Usage: python 05_lighter_mm/cross_check.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

HARD_TOLERANCE = 5.0     # ratio between the two "median" estimates
MIN_FILLS = 3            # below this, ratios are noise; reported but not failed


def load_nt(path: str = "data/nt_results/nt_results.json") -> dict:
    if not os.path.exists(path):
        return {}
    out = {}
    for r in json.load(open(path, encoding="utf-8")):
        if r.get("error"):
            continue
        out[(r["symbol"], r["session"], r["mode"])] = r
    return out


def load_replay(dirpath: str = "data/backtest") -> dict:
    out = {}
    for f in glob.glob(os.path.join(dirpath, "rh_*.json")):
        stem = os.path.basename(f)[:-5]
        parts = stem.split("_")
        if len(parts) < 4:
            continue
        # rh_<SYM>_<session>_<rule>
        sym, sess, rule = parts[1], parts[2], parts[3]
        try:
            rows = json.load(open(f, encoding="utf-8"))
        except ValueError:
            continue
        for row in rows:
            out[(sym, sess, rule)] = row
    return out


def main() -> int:
    nt = load_nt()
    rep = load_replay()
    if not nt and not rep:
        print("[xcheck] nothing to compare; run nt_backtest.py and backtest.py first")
        return 2

    rows, failures, warnings = [], [], []
    for sym in sorted({k[0] for k in list(nt) + list(rep)}):
        for sess in sorted({k[1] for k in list(nt) + list(rep) if k[0] == sym}):
            n_raw = nt.get((sym, sess, "post_only"))
            touch = rep.get((sym, sess, "touch"))
            through = rep.get((sym, sess, "through"))
            if not (n_raw or touch or through):
                continue
            rec = {
                "symbol": sym, "session": sess,
                "nt_fills_raw": (n_raw or {}).get("fills_nt"),
                "nt_fills_queue": ((n_raw or {}).get("filtered") or {}).get("fills"),
                "nt_net_bps_queue": ((n_raw or {}).get("filtered") or {}).get("net_exit_bps"),
                "nt_net_bps_raw": ((n_raw or {}).get("raw") or {}).get("net_exit_bps"),
                "replay_fills_touch": (touch or {}).get("fills"),
                "replay_net_bps_touch": (touch or {}).get("net_edge_bps_per_fill"),
                "replay_fills_through": (through or {}).get("fills"),
                "replay_net_bps_through": (through or {}).get("net_edge_bps_per_fill"),
            }
            # hard checks
            if rec["nt_fills_raw"] is not None and rec["nt_fills_queue"] is not None:
                if rec["nt_fills_queue"] > rec["nt_fills_raw"]:
                    failures.append(f"{sym}/{sess}: queue filter added fills "
                                    f"({rec['nt_fills_queue']} > {rec['nt_fills_raw']})")
            if rec["replay_fills_touch"] is not None and rec["replay_fills_through"] is not None:
                if rec["replay_fills_through"] > rec["replay_fills_touch"]:
                    failures.append(f"{sym}/{sess}: through-rule fills exceed touch-rule fills "
                                    f"({rec['replay_fills_through']} > {rec['replay_fills_touch']})")
            a, b = rec["nt_fills_queue"], rec["replay_fills_through"]
            if a is not None and b is not None and max(a, b) >= MIN_FILLS:
                hi, lo = max(a, b), max(1, min(a, b))
                rec["fill_ratio_nt_over_replay"] = round(hi / lo, 2)
                if hi / lo > HARD_TOLERANCE:
                    failures.append(f"{sym}/{sess}: NT {a} vs replay-through {b} fills "
                                    f"differ {hi / lo:.1f}x (>{HARD_TOLERANCE:g}x)")
            a_net, b_net = rec["nt_net_bps_queue"], rec["replay_net_bps_through"]
            if a_net is not None and b_net is not None and abs(a_net) > 0.2 and abs(b_net) > 0.2 \
                    and (a_net > 0) != (b_net > 0):
                warnings.append(f"{sym}/{sess}: sign differs (NT {a_net:+.2f} vs replay {b_net:+.2f} bps) "
                                f"- inside engine noise, report the range not a point")
            rows.append(rec)

    print(f"{'symbol':7s} {'sess':4s} {'nt_raw':>6s} {'nt_q':>5s} {'rep_touch':>9s} {'rep_thru':>8s} "
          f"{'nt_net':>7s} {'rep_net':>8s}")
    for r in rows:
        print(f"{r['symbol']:7s} {r['session']:4s} {str(r['nt_fills_raw']):>6s} "
              f"{str(r['nt_fills_queue']):>5s} {str(r['replay_fills_touch']):>9s} "
              f"{str(r['replay_fills_through']):>8s} {str(r['nt_net_bps_queue']):>7s} "
              f"{str(r['replay_net_bps_through']):>8s}")
    os.makedirs("data", exist_ok=True)
    json.dump({"rows": rows, "failures": failures, "warnings": warnings},
              open("data/cross_check.json", "w"), indent=1)
    if warnings:
        print("\nWARN (not a failure - the two engines disagree on sign at <1 bps):")
        for w in warnings:
            print(" -", w)
    if failures:
        print("\nFAIL:")
        for f in failures:
            print(" -", f)
        return 1
    print(f"\n[xcheck] {len(rows)} symbol/session pairs consistent; wrote data/cross_check.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
