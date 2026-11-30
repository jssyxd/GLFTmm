#!/usr/bin/env python3
"""Verify the live-records parquet export against its raw sources.

Checks:
  1. every telemetry row (fills / orders / tox decisions) is present in the
     per-symbol parquet files, with the same counts
  2. every symbol parquet has a model parquet, and the model parquet carries
     params plus the tree weights of the symbol's model files
  3. timestamps are monotonic within a file and the index agrees with the files
  4. parquet metadata points at the model file that actually exists

Exit code 0 = all checks pass.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/live_records")
PARQUET = ROOT / "parquet"

TELEMETRY_KINDS = {"fills": "fill", "orders": "order", "tox": "tox_gate"}


def main() -> int:
    failures: list[str] = []

    # --- 1. telemetry counts -------------------------------------------------
    raw_counts: collections.Counter = collections.Counter()
    for host_dir in sorted((ROOT / "raw").iterdir()):
        tel = host_dir / "telemetry"
        if not tel.is_dir():
            continue
        for sub, kind in TELEMETRY_KINDS.items():
            d = tel / sub
            if not d.is_dir():
                continue
            for path in sorted(d.glob("*.jsonl")):
                for line in path.open():
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    raw_counts[(rec["venue"], rec["symbol"], kind)] += 1

    out_counts: collections.Counter = collections.Counter()
    files = [p for p in sorted(PARQUET.glob("*.parquet"))
             if p.name != "index.parquet" and not p.name.endswith("_model.parquet")]
    for path in files:
        d = pq.read_table(path).to_pydict()
        for i in range(len(d["ts_epoch_ms"])):
            out_counts[(d["venue"][i], d["symbol"][i], d["record_type"][i])] += 1

    for key in sorted(raw_counts):
        got = out_counts.get(key, 0)
        if got != raw_counts[key]:
            failures.append(f"telemetry count mismatch {key}: raw={raw_counts[key]} parquet={got}")
    print(f"[1] telemetry rows checked: {sum(raw_counts.values())}")

    # --- 2. model parquet completeness --------------------------------------
    for path in files:
        sym = path.stem
        model_path = PARQUET / f"{sym}_model.parquet"
        if not model_path.is_file():
            failures.append(f"missing model parquet for {sym}")
            continue
        m = pq.read_table(model_path).to_pydict()
        kinds = collections.Counter(m["kind"])
        if not kinds.get("param"):
            failures.append(f"{sym}: model parquet has no params rows")
        if not kinds.get("tree"):
            failures.append(f"{sym}: model parquet has no tree weights")
        if not kinds.get("model"):
            failures.append(f"{sym}: model parquet has no model rows")
        if kinds.get("tree") and not kinds.get("feature"):
            failures.append(f"{sym}: tree weights without feature names")
    print(f"[2] model parquets checked: {len(files)}")

    # --- 3. index agreement + monotonic timestamps ---------------------------
    idx = pq.read_table(PARQUET / "index.parquet").to_pydict()
    for i in range(len(idx["symbol"])):
        name = idx["records_parquet"][i]
        path = PARQUET / name
        if not path.is_file():
            failures.append(f"index points at missing file {name}")
            continue
        d = pq.read_table(path).to_pydict()
        n = len(d["ts_epoch_ms"])
        if n != idx["n_records"][i]:
            failures.append(f"{name}: index n_records={idx['n_records'][i]} but file has {n}")
        ts = d["ts_epoch_ms"]
        if any(ts[j] > ts[j + 1] for j in range(len(ts) - 1)):
            failures.append(f"{name}: timestamps not monotonic")
        if idx["first_ts_utc"][i] != d["ts_utc"][0] or idx["last_ts_utc"][i] != d["ts_utc"][-1]:
            failures.append(f"{name}: index time range disagrees with the file")
        model_name = idx["model_parquet"][i]
        if not (PARQUET / model_name).is_file():
            failures.append(f"{name}: index model parquet {model_name} missing")
    print(f"[3] index rows checked: {len(idx['symbol'])}")

    # --- 4. parquet metadata -------------------------------------------------
    for path in files:
        meta = pq.read_schema(path).metadata or {}
        for key in (b"venue", b"symbol", b"model_parquet", b"params_source"):
            if key not in meta:
                failures.append(f"{path.name}: metadata missing {key!r}")
        model_name = (meta.get(b"model_parquet") or b"").decode()
        if model_name and not (PARQUET / model_name).is_file():
            failures.append(f"{path.name}: metadata model parquet {model_name} missing")
    print(f"[4] metadata checked: {len(files)}")

    # --- 5. other live bots (Polymarket maker, HL/OKX arb) -----------------
    other = ROOT / "parquet_other"
    if other.is_dir():
        pmm_rows = 0
        for path in sorted((other / "pmm").glob("*.parquet")):
            if path.name in ("pmm_params.parquet",):
                continue
            d = pq.read_table(path).to_pydict()
            pmm_rows += len(d["ts_epoch_ms"])
            for i in range(len(d["ts_epoch_ms"])):
                if d["ts_utc"][i] is None:
                    failures.append(f"{path.name}: row {i} has no ts_utc")
                    break
        print(f"[5] pmm parquet rows: {pmm_rows}")

        raw_pmm = ROOT / "raw" / "evoxt" / "pmm" / "journal"
        raw_kinds: collections.Counter = collections.Counter()
        for path in sorted(raw_pmm.glob("*.jsonl")):
            for line in path.open():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                raw_kinds[rec.get("kind")] += 1
        out_kinds: collections.Counter = collections.Counter()
        for path in sorted((other / "pmm").glob("*.parquet")):
            if path.name == "pmm_params.parquet":
                continue
            d = pq.read_table(path).to_pydict()
            for rt in d["record_type"]:
                out_kinds[rt] += 1
        for kind, n in raw_kinds.items():
            if out_kinds.get(kind, 0) != n:
                failures.append(f"pmm kind mismatch {kind}: raw={n} parquet={out_kinds.get(kind, 0)}")
        print(f"[5] pmm journal rows checked: {sum(raw_kinds.values())}")

        arb = other / "antarb" / "xyz-ANT.parquet"
        if not arb.is_file():
            failures.append("missing ant-arb parquet")
        else:
            d = pq.read_table(arb).to_pydict()
            n = len(d["ts_epoch_ms"])
            ts = d["ts_epoch_ms"]
            if any(ts[j] > ts[j + 1] for j in range(len(ts) - 1)):
                failures.append("antarb timestamps not monotonic")
            raw_arb = ROOT / "raw" / "vps-trade" / "ant_arb" / "ant_arb" / "ant_arb.err"
            raw_hits = 0
            for line in raw_arb.open(errors="replace"):
                if "Leg 1 成交] HL 成功买入" in line:
                    raw_hits += 1
            out_hits = sum(1 for rt in d["record_type"] if rt == "fill_hl")
            if raw_hits != out_hits:
                failures.append(f"antarb HL fills: log={raw_hits} parquet={out_hits}")
            print(f"[5] ant-arb rows: {n} (HL fills {out_hits})")

    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for f in failures:
            print("  -", f)
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
