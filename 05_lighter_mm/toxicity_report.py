"""Summarise toxicity artifacts into the per-market pivot and the go-live priority list.

Reads artifacts/toxicity_all/**/*_<h>s.json (written by toxicity.py --horizons ...) and
prints / writes:
  * a pivot: market x horizon of within-session AUC and lift
  * the gate table at the market's best horizon
  * tiers: A (>=2 passing horizons or >=100 positives), B (1 passing, 30-99 positives),
          C (near miss: within-session AUC >= 0.60 and lift >= 2), reject

CLI:  python 05_lighter_mm/toxicity_report.py [--root artifacts/toxicity_all] [--out ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def load(root: str) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for f in glob.glob(os.path.join(root, "**", "*_*s.json"), recursive=True):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if "horizon_s" not in d:
            continue
        key = f"{d['venue']}:{d['symbol']}"
        out.setdefault(key, {})[int(d["horizon_s"])] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/toxicity_all")
    ap.add_argument("--out", default="artifacts/toxicity_all/report")
    a = ap.parse_args()
    data = load(a.root)
    hs = sorted({h for m in data.values() for h in m})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    lines = []
    lines.append(f"{'market':24s}" + "".join(f" H={h:<3d}s auc/lift/n " for h in hs))
    pivot = {}
    for k, per in sorted(data.items()):
        cells = []
        row = {}
        for h in hs:
            d = per.get(h, {})
            if d.get("skipped"):
                cells.append("     skip      ")
                row[h] = None
            else:
                auc = d.get("auc_within_session")
                cells.append(f" {auc if auc is not None else float('nan'):.3f}/{d.get('lift',0):5.1f}/{d.get('positives',0):4d}")
                row[h] = d
        lines.append(f"{k:24s}" + "".join(cells))
        pivot[k] = row

    # gate per market at its best horizon: prefer horizons with >=30 positives
    tiers = {"A": [], "B": [], "C": [], "reject": []}
    detail = {}
    for k, row in pivot.items():
        cands = [(h, d) for h, d in row.items() if d]
        if not cands:
            tiers["reject"].append(k)
            continue
        passing = [(h, d) for h, d in cands if d.get("usable")]
        pos_ok = [(h, d) for h, d in passing if d.get("positives", 0) >= 30]
        best = max(cands, key=lambda hd: (hd[1].get("auc_within_session") or 0))
        detail[k] = {"best_h": best[0], "best": best[1], "pass": [h for h, _ in passing]}
        if len(passing) >= 2 or (pos_ok and len(passing) == 1 and pos_ok[0][1].get("positives", 0) >= 100):
            tiers["A"].append(k)
        elif pos_ok:
            tiers["B"].append(k)
        elif passing:
            tiers["B"].append(k)          # passing but <30 positives
        elif (best[1].get("auc_within_session") or 0) >= 0.60 and (best[1].get("lift") or 0) >= 2.0:
            tiers["C"].append(k)
        else:
            tiers["reject"].append(k)

    lines.append("")
    for t in ("A", "B", "C"):
        lines.append(f"[tier {t}] {len(tiers[t])}: " + ", ".join(sorted(tiers[t])))
    lines.append(f"[reject] {len(tiers['reject'])}")
    text = "\n".join(lines)
    print(text)
    with open(a.out + ".txt", "w") as fh:
        fh.write(text + "\n")
    json.dump({"pivot": {k: {str(h): v for h, v in row.items()} for k, row in pivot.items()},
               "tiers": tiers, "detail": {k: {"best_h": v["best_h"],
                                              "pass": v["pass"],
                                              "positives": v["best"].get("positives"),
                                              "auc_ws": v["best"].get("auc_within_session"),
                                              "lift": v["best"].get("lift")}
                                          for k, v in detail.items()}},
              open(a.out + ".json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
