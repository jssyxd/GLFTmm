"""Export per-symbol datasets to Parquet: model parameters, per-print gate decisions,
and per-leg trading records (as captured on the VPS).

Inputs (after `tar` pull from the trading host):
  artifacts/toxicity_models{,_nonrth}/<venue>_<sym>_<h>s.json   model + meta
  data/raw/<venue>/<sym>/                                       recordings (for decisions)
  data/run/*.json, data/run/tox_events_*.jsonl                  live run summaries/events
  data/live/*.log                                              per-leg live logs

Outputs (one file per symbol wherever possible):
  data/pulled/parquet/models.parquet
  data/pulled/parquet/decisions_<venue>_<sym>.parquet           every recorded print:
      ts, p, thr, decision, the 22 features, markout_h, toxic_h
  data/pulled/parquet/legs_<venue>_<sym>.parquet               每腿的时间序列（来自 [pnl] 行）
  data/pulled/parquet/tox_events_<venue>.parquet               live 闸门触发事件

CLI:
  uv run --quiet --with pandas --with numpy --with pyarrow python 05_lighter_mm/export_decisions.py \
      --models artifacts/toxicity_models_nonrth --raw data/raw \
      --pulled data/pulled --out data/pulled/parquet
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F  # noqa: E402
import gbdt  # noqa: E402
import toxicity as TX  # noqa: E402

PNL = re.compile(
    r"\[pnl\] (\S+)\s+inv=([+-][\d.]+).*?(?:acct_eq=([+-][\d.]+))?.*?ord=(\d+).*?cut=([\d.]+)%.*?"
    r"tox=(\d+)/(\d+).*?stats=(\{.*\})")
TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


def export_models(models_dir: str, out: str) -> None:
    rows = []
    for path in sorted(glob.glob(os.path.join(models_dir, "*.json"))):
        blob = json.load(open(path, encoding="utf-8"))
        meta = blob.get("meta", {})
        rows.append({
            "file": os.path.basename(path),
            "venue": path.split("/")[-1].split("_")[0],
            "symbol": path.split("/")[-1].split("_")[1],
            "horizon_s": meta.get("h"),
            "threshold": meta.get("threshold"),
            "k_bps": meta.get("k_bps"),
            "auc_ws": meta.get("auc_ws"),
            "lift": meta.get("lift"),
            "positives": meta.get("positives"),
            "usable": meta.get("usable"),
            "n_trees": len(blob.get("trees", [])),
            "n_features": len(blob.get("features", [])),
            "features": ",".join(blob.get("features", [])),
            "trained_at_ms": meta.get("trained_at_ms"),
        })
    pd.DataFrame(rows).to_parquet(os.path.join(out, "models.parquet"), index=False)
    print(f"models.parquet: {len(rows)} rows")


def export_decisions(models_dir: str, raw: str, out: str) -> None:
    # group models by market so the recording is loaded once per symbol
    by_sym: dict[tuple[str, str], list[str]] = {}
    for path in sorted(glob.glob(os.path.join(models_dir, "*.json"))):
        name = os.path.basename(path)[:-5]          # strip .json
        venue, sym, hs = name.rsplit("_", 2)
        by_sym.setdefault((venue, sym), []).append(path)

    for (venue, sym), paths in sorted(by_sym.items()):
        rec_dir = os.path.join(raw, venue, sym)
        if not glob.glob(os.path.join(rec_dir, "books-*.jsonl")):
            print(f"skip {venue}:{sym} (no recording)")
            continue
        bdf, tdf = F.load_recording(raw, venue, sym)
        if bdf.empty or tdf.empty:
            print(f"skip {venue}:{sym} (empty recording)")
            continue
        frames = []
        for path in paths:
            blob = json.load(open(path, encoding="utf-8"))
            h = int(blob["meta"]["h"])
            booster = gbdt.StumpBooster.load(path)
            g, _ = TX.build_events(bdf, tdf, sym, [h], None)
            if g.empty:
                continue
            p = booster.predict_proba(g[TX.FEATURES].to_numpy(float))
            df = g[["ts"] + TX.FEATURES + [f"markout_{h}s", f"toxic_{h}s"]].copy()
            df.insert(0, "venue", venue)
            df.insert(1, "symbol", sym)
            df.insert(2, "horizon_s", h)
            df["p"] = p
            df["threshold"] = float(blob["meta"]["threshold"])
            df["decision"] = np.where(df["p"] >= df["threshold"], "block", "allow")
            frames.append(df)
        if not frames:
            continue
        out_df = pd.concat(frames, ignore_index=True)
        path_out = os.path.join(out, f"decisions_{venue}_{sym}.parquet")
        out_df.to_parquet(path_out, index=False)
        blocked = int((out_df["decision"] == "block").sum())
        print(f"decisions_{venue}_{sym}.parquet: {len(out_df)} rows, "
              f"{out_df['horizon_s'].nunique()} horizons, blocked={blocked}")


def export_legs(live_dir: str, out: str) -> None:
    rows = []
    for path in sorted(glob.glob(os.path.join(live_dir, "*.log"))):
        base = os.path.basename(path)
        m = re.match(r"(rh|mainnet)_(\w+?)_", base)
        if not m:
            continue
        venue, sym = m.group(1), m.group(2)
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                mm = PNL.search(line)
                if not mm:
                    continue
                ts = TS.match(line)
                try:
                    stats = eval(mm.group(8), {"__builtins__": {}})  # dict repr
                except Exception:
                    stats = {}
                row = {
                    "venue": venue, "symbol": mm.group(1), "leg_file": base,
                    "log_ts": ts.group(1) if ts else None,
                    "inv": float(mm.group(2)), "acct_eq": float(mm.group(3) or 0),
                    "ord": int(mm.group(4)), "cut_pct": float(mm.group(5)),
                    "tox_triggers": int(mm.group(6)), "tox_checks": int(mm.group(7)),
                }
                for k, v in stats.items():
                    if isinstance(v, (int, float)):
                        row["st_" + k] = v
                rows.append(row)
    if not rows:
        print("legs: no [pnl] lines")
        return
    df = pd.DataFrame(rows)
    for (venue, sym), part in df.groupby(["venue", "symbol"]):
        part.to_parquet(os.path.join(out, f"legs_{venue}_{sym}.parquet"), index=False)
        print(f"legs_{venue}_{sym}.parquet: {len(part)} rows")


def export_tox_events(pulled: str, out: str) -> None:
    rows = []
    for path in glob.glob(os.path.join(pulled, "data", "run", "tox_events_*.jsonl")):
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            r["source"] = os.path.basename(path)
            rows.append(r)
    if not rows:
        print("tox_events: none")
        return
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(out, "tox_events.parquet"), index=False)
    print(f"tox_events.parquet: {len(df)} rows")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="artifacts/toxicity_models_nonrth")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--pulled", default="data/pulled")
    ap.add_argument("--out", default="data/pulled/parquet")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    export_models(a.models, a.out)
    export_decisions(a.models, a.raw, a.out)
    export_legs(os.path.join(a.pulled, "data", "live"), a.out)
    export_tox_events(a.pulled, a.out)
    for f in sorted(glob.glob(os.path.join(a.out, "*.parquet"))):
        print(f"{os.path.basename(f):40s} {os.path.getsize(f)/1024:8.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
