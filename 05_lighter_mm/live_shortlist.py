"""Go-live priority list: toxicity gate (user rule) x economics.

Gate (user rule, 2026-11-28): lift >= 3x AND within-session AUC >= 0.65 at some horizon,
with >= 30 out-of-time positives (otherwise the number is noise).

Economics (from the 1 s readiness sweep): median half-spread >= 0.25 bps, top-5 depth
>= $10k, half-spread >= 1.0x the median 1 s mid move (edge at least covers the typical
tick move), and >= 3000 one-second samples.

Tiers
  A: gate at >= 2 horizons (or at 1 horizon with >= 100 positives) AND economics ok
  B: gate at 1 horizon, 30-99 positives, economics ok  -> paper only
  C: gate ok but economics fail, or near-miss model     -> watch

CLI: python 05_lighter_mm/live_shortlist.py --tox artifacts/toxicity_all/report.json \
        --readiness /tmp/ml_readiness.json
"""
from __future__ import annotations

import argparse
import json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tox", default="artifacts/toxicity_all/report.json")
    ap.add_argument("--readiness", default="/tmp/ml_readiness.json")
    ap.add_argument("--min-positives", type=int, default=30)
    ap.add_argument("--min-hs-bps", type=float, default=0.25)
    ap.add_argument("--min-depth5-usd", type=float, default=10_000.0)
    ap.add_argument("--min-edge-ratio", type=float, default=1.0)
    ap.add_argument("--min-samples", type=int, default=3000)
    ap.add_argument("--out", default="artifacts/live_shortlist.json")
    a = ap.parse_args()

    tox = json.load(open(a.tox))
    ready = json.load(open(a.readiness))
    pivot = tox["pivot"]

    rows = []
    for m, per in pivot.items():
        passes = []
        for h, d in per.items():
            if not d:
                continue
            if (d.get("lift") or 0) >= 3.0 and (d.get("auc_within_session") or 0) >= 0.65:
                passes.append((int(h), d))
        if not passes:
            continue
        passes.sort(key=lambda hd: -hd[1]["auc_within_session"])
        best_h, best = passes[0]
        maxn = max(d.get("positives", 0) for _, d in passes)
        r = ready.get(m, {})
        hs, d5, smp = r.get("med_half_spread_bps"), r.get("med_depth5_usd"), r.get("samples")
        mv = r.get("med_1s_move_bps")
        econ = []
        if hs is None:
            econ.append("no readiness row")
        else:
            if hs < a.min_hs_bps:
                econ.append(f"hs {hs:.3f}<{a.min_hs_bps}")
            if (d5 or 0) < a.min_depth5_usd:
                econ.append(f"depth5 {d5 or 0:.0f}<{a.min_depth5_usd:.0f}")
            if mv and hs / mv < a.min_edge_ratio:
                econ.append(f"hs/1smove {hs / mv:.2f}<{a.min_edge_ratio}")
            if (smp or 0) < a.min_samples:
                econ.append(f"samples {smp or 0}<{a.min_samples}")
        ok_econ = not econ
        n_ok = maxn >= a.min_positives
        if ok_econ and n_ok and (len(passes) >= 2 or maxn >= 100):
            tier = "A"
        elif ok_econ and n_ok:
            tier = "B"
        else:
            tier = "C"
        rows.append({
            "market": m, "tier": tier, "best_h_s": best_h,
            "auc_ws": best["auc_within_session"], "lift": best["lift"], "positives": best["positives"],
            "max_positives": maxn, "pass_horizons": [h for h, _ in passes],
            "hs_bps": hs, "depth5_usd": d5, "move_1s_bps": mv, "samples": smp,
            "trades": r.get("trades"), "econ_fail": econ,
            "score": round(((best["auc_within_session"] - 0.60) * max(best["lift"], 0)
                            * ((d5 or 0) / 10_000) ** 0.5), 3),
        })
    rows.sort(key=lambda x: (x["tier"], -x["score"]))
    print(f"{'tier':4s} {'market':22s} {'H*':>2s} {'auc':>5s} {'lift':>6s} {'pos':>4s} "
          f"{'hs':>6s} {'depth5$':>8s} {'move1s':>6s} {'reason'}")
    for r in rows:
        print(f"{r['tier']:4s} {r['market']:22s} {r['best_h_s']:>2d} {r['auc_ws']:5.3f} {r['lift']:6.1f} "
              f"{r['positives']:4d} {(r['hs_bps'] or 0):6.2f} {(r['depth5_usd'] or 0):8.0f} "
              f"{(r['move_1s_bps'] or 0):6.3f} {'; '.join(r['econ_fail'])}")
    for t in ("A", "B", "C"):
        sel = [r["market"] for r in rows if r["tier"] == t]
        print(f"\n[tier {t}] {len(sel)}: {', '.join(sel)}")
    json.dump({"rows": rows}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
