#!/usr/bin/env python3
"""Export the pipeline's committed evidence snapshots into docs/measure/ and docs/.

Three products, all reshaped from artifacts the pipeline already produced:

  docs/measure/<venue>-sweep.json   one screening run's full cross-section
                                    (every market, its verdict, its reason)
  docs/candidates.csv                the non-REJECT shortlist of that run
  docs/measure/22-horizon-scan.json  the toxicity H-scan: every market x horizon
                                    (AUC, within-session AUC, lift, positives)

Nothing here re-grades anything; it only reshapes params.json and the toxicity
report, so the committed evidence can never disagree with what the bot trades on.

Regenerate:

  python3 05_lighter_mm/screen.py --venues rh,mainnet --recordings data/raw
  bash 05_lighter_mm/toxicity_all.sh
  python3 scripts/export_measure.py --params params/params.json \
      --tox-report artifacts/toxicity_all/report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))

FIELDS = [
    "venue", "symbol", "market_id", "market_type", "verdict", "reason",
    "measured_spread_bps", "depth_usd", "daily_trades", "spread_pool_usd_day",
    "half_floor_bps", "tick_bps", "measured_from",
]


def row_of(market: str, p: dict) -> dict:
    extra = p.get("extra") or {}
    return {
        "venue": p.get("venue", ""),
        "symbol": p.get("symbol", market.split(":", 1)[-1]),
        "market_id": p.get("market_id"),
        "market_type": p.get("market_type", ""),
        "verdict": p.get("verdict", ""),
        "reason": p.get("reason", ""),
        "measured_spread_bps": p.get("measured_spread_bps"),
        "depth_usd": p.get("depth_usd"),
        "daily_trades": p.get("daily_trades"),
        "spread_pool_usd_day": p.get("spread_pool_usd_day"),
        "half_floor_bps": p.get("half_floor_bps"),
        "tick_bps": round(p.get("tick_bps", 0.0), 4),
        "measured_from": extra.get("measured_from", "snapshot"),
    }


def export_sweep(params_path: str, out_dir: str, candidates_path: str) -> int:
    with open(params_path, encoding="utf-8") as fh:
        blob = json.load(fh)
    markets = blob.get("markets", {})
    meta = blob.get("meta", {})

    os.makedirs(out_dir, exist_ok=True)
    venues = sorted({v.get("venue", "") for v in markets.values()})
    for venue in venues:
        rows = [row_of(k, v) for k, v in sorted(markets.items())
                if v.get("venue") == venue]
        rows.sort(key=lambda r: ({"TRADEABLE": 0, "WATCH": 1}.get(r["verdict"], 2),
                                  -(r["spread_pool_usd_day"] or 0.0)))
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        out = {
            "venue": venue,
            "screened_at": meta.get("screened_at", ""),
            "graded_from_recordings": meta.get("graded_from_recordings", 0),
            "markets": len(rows),
            "verdicts": counts,
            "rows": rows,
        }
        path = os.path.join(out_dir, f"{venue}-sweep.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"[export] {path}: {len(rows)} markets {counts}")

    shortlist = [row_of(k, v) for k, v in sorted(markets.items())
                  if v.get("verdict") != "REJECT"]
    os.makedirs(os.path.dirname(candidates_path), exist_ok=True)
    with open(candidates_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in shortlist:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"[export] {candidates_path}: {len(shortlist)} candidates "
          f"(TRADEABLE {sum(1 for r in shortlist if r['verdict'] == 'TRADEABLE')}, "
          f"WATCH {sum(1 for r in shortlist if r['verdict'] == 'WATCH')})")
    return 0


def export_horizon_scan(report_path: str, out_path: str) -> int:
    """22-horizon-scan.json: market x horizon toxicity metrics."""
    with open(report_path, encoding="utf-8") as fh:
        report = json.load(fh)
    pivot = report.get("pivot", {})
    horizons = ["1", "5", "15", "30"]
    markets = {}
    for key, row in sorted(pivot.items()):
        cells = {}
        for h in horizons:
            cell = row.get(h)
            if not cell:
                cells[h] = None
                continue
            cells[h] = {
                "rows": cell.get("rows"),
                "positives": cell.get("positives"),
                "auc": cell.get("auc"),
                "auc_within_session": cell.get("auc_within_session"),
                "lift": cell.get("lift"),
                "threshold": cell.get("threshold"),
                "pass_rate": cell.get("pass_rate"),
                "min_session_auc": cell.get("min_session_auc"),
                "k_bps": cell.get("k_bps"),
                "usable": cell.get("usable"),
            }
        if any(c for c in cells.values()):
            markets[key] = cells
    out = {
        "source": os.path.relpath(report_path, REPO),
        "horizons_s": [1, 5, 15, 30],
        "markets": len(markets),
        "rows": markets,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"[export] {out_path}: {len(markets)} markets")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--params", default="params/params.json",
                    help="screen output to export")
    ap.add_argument("--tox-report", default="artifacts/toxicity_all/report.json",
                    help="toxicity report to export the H-scan from")
    ap.add_argument("--out-dir", default="docs/measure",
                    help="per-venue sweep + horizon-scan destination")
    ap.add_argument("--candidates", default="docs/candidates.csv",
                    help="shortlist destination")
    a = ap.parse_args()

    def repo(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(REPO, p)

    out_dir = repo(a.out_dir)
    export_sweep(repo(a.params), out_dir, repo(a.candidates))
    if os.path.exists(repo(a.tox_report)):
        export_horizon_scan(repo(a.tox_report),
                            os.path.join(out_dir, "22-horizon-scan.json"))
    else:
        print(f"[export] skip horizon scan: {a.tox_report} not found "
              f"(run bash 05_lighter_mm/toxicity_all.sh first)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
