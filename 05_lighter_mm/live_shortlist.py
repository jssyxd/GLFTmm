"""Turn the toxicity sweep + data readiness into a go-live priority list.

A market is a candidate only if BOTH sides hold:
  * model side: passes lift >= 3x and within-session AUC >= 0.65 at some horizon,
    with >= 30 out-of-time positives (else the number is noise)
  * economics side: median half-spread >= 1.0 bps, top-5 depth >= $5k, and at least
    3000 recorded 1 s samples (so the scoring is not one quiet hour)

Tiers
  A: model passes at >= 2 horizons, or 1 horizon with >= 100 positives, and economics ok
  B: model passes at 1 horizon (30-99 positives) and economics ok
  C: model near miss (auc >= 0.60, lift >= 2) with economics ok -> watch, do not deploy
  reject: everything else, with the reason

CLI: python 05_lighter_mm/live_shortlist.py \
        --tox artifacts/toxicity_all/report.json --readiness /tmp/ml_readiness.json
"""
from __future__ import annotations

import argparse
import json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tox", default="artifacts/toxicity_all/report.json")
    ap.add_argument("--readiness", default="/tmp/ml_readiness.json")
    ap.add_argument("--min-hs-bps", type=float, default=1.0)
    ap.add_argument("--min-depth5-usd", type=float, default=5000.0)
    ap.add_argument("--min-positives", type=int, default=30)
    ap.add_argument("--out", default="artifacts/live_shortlist")
    a = ap.parse_args()

    tox = json.load(open(a.tox))
    ready = json.load(open(a.readiness))
    tiers = tox["tiers"]
    detail = tox["detail"]
    pivot = tox["pivot"]

    rows = []
    reasons = {}
    for key in sorted(set(tiers["A"]) | set(tiers["B"]) | set(tiers["C"]) | set(tiers["reject"])):
        r = ready.get(key) or ready.get(key.replace("rh:", "rh:")) or {}
        hs = r.get("med_half_spread_bps")
        d5 = r.get("med_depth5_usd")
        smp = r.get("samples")
        d = detail.get(key, {})
        best_h, auc, lift, pos = d.get("best_h"), d.get("auc_ws"), d.get("lift"), d.get("positives")
        passes = d.get("pass") or []
        why = []
        if hs is None:
            why.append("no readiness row")
        else:
            if hs < a.min_hs_bps:
                why.append(f"hs {hs:.2f}bps < {a.min_hs_bps}")
            if (d5 or 0) < a.min_depth5_usd:
                why.append(f"depth5 ${d5 or 0:.0f} < ${a.min_depth5_usd:.0f}")
            if (smp or 0) < 3000:
                why.append(f"only {smp or 0} samples")
        if (pos or 0) < a.min_positives:
            why.append(f"positives {pos or 0} < {a.min_positives}")
        tier = "reject"
        if key in tiers["A"]:
            tier = "A"
        elif key in tiers["B"]:
            tier = "B"
        elif key in tiers["C"]:
            tier = "C"
        if why and tier in ("A", "B"):
            tier = "B" if tier == "A" else "C"
        reasons[key] = why
        if tier in ("A", "B", "C"):
            score = ((auc or 0) - 0.60) * max(lift or 0, 0) * ((d5 or 0) / 5000.0) ** 0.5
            rows.append({"market": key, "tier": tier, "best_h_s": best_h, "auc_within_session": auc,
                         "lift": lift, "positives": pos, "pass_horizons": passes,
                         "med_half_spread_bps": hs, "med_depth5_usd": d5, "samples": smp,
                         "trades": r.get("trades"), "score": round(score, 3)})
    rows.sort(key=lambda x: (x["tier"], -x["score"]))
    out = {"tiers": rows, "reasons": reasons}
    print(f"{'tier':4s} {'market':24s} {'H':>3s} {'auc_ws':>6s} {'lift':>6s} {'pos':>4s} "
          f"{'hs_bps':>6s} {'depth5$':>9s} {'trades':>7s}")
    for r in rows:
        print(f"{r['tier']:4s} {r['market']:24s} {str(r['best_h_s']):>3s} {r['auc_within_session'] or 0:6.3f} "
              f"{r['lift'] or 0:6.2f} {r['positives'] or 0:4d} {(r['med_half_spread_bps'] or 0):6.2f} "
              f"{(r['med_depth5_usd'] or 0):9.0f} {(r['trades'] or 0):7d}")
    for t in ("A", "B", "C"):
        sel = [r["market"] for r in rows if r["tier"] == t]
        print(f"\n[tier {t}] {len(sel)}: {', '.join(sel)}")
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
