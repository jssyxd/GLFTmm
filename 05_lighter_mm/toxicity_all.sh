#!/usr/bin/env bash
# Batch toxicity (lift>=3x, within-session AUC>=0.65) over every recorded market.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=artifacts/toxicity_all
rm -rf "$OUT"; mkdir -p "$OUT"

RH=($(ls -d data/raw/rh/*/ 2>/dev/null | xargs -r -n1 basename))
MN=($(ls -d data/raw/mainnet/*/ 2>/dev/null | xargs -r -n1 basename))
echo "rh=${#RH[@]} mainnet=${#MN[@]}"

CHUNKS=6
i=0
for s in "${RH[@]}"; do
  echo "rh:$s" >> "$OUT/.chunk$((i % CHUNKS))"; i=$((i+1))
done
for s in "${MN[@]}"; do
  echo "mainnet:$s" >> "$OUT/.chunk$((i % CHUNKS))"; i=$((i+1))
done

pids=()
for c in $(seq 0 $((CHUNKS-1))); do
  [[ -f "$OUT/.chunk$c" ]] || continue
  (
    while read -r key; do
      venue=${key%%:*}; sym=${key#*:}
      uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py \
        --venue "$venue" --symbols "$sym" --horizon-s 5 --out "$OUT/c$c" > /dev/null 2>&1
    done < "$OUT/.chunk$c"
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

python3 - <<'PY'
import glob, json, os
rows = {}
for f in glob.glob("artifacts/toxicity_all/c*/summary.json"):
    rows.update(json.load(open(f)))
json.dump(rows, open("artifacts/toxicity_all/summary.json", "w"), indent=1)
def g(r, k, d=None):
    v = r.get(k, d); return v if v is not None else d
print(f"{'market':24s} {'rows':>6s} {'base':>6s} {'auc_ws':>6s} {'min_s':>6s} {'lift':>5s} {'prec':>5s} {'rec':>5s} {'pass':>5s} ok")
for k, r in sorted(rows.items(), key=lambda kv: -(g(kv[1], 'auc_within_session', 0) or 0)):
    if r.get("skipped"):
        print(f"{k:24s} skip: {r['skipped']}"); continue
    print(f"{k:24s} {r.get('rows',0):6d} {g(r,'test_base',0):6.3f} {g(r,'auc_within_session',0):6.3f} "
          f"{g(r,'min_session_auc',0):6.3f} {g(r,'lift',0):5.2f} {g(r,'precision',0):5.3f} "
          f"{g(r,'recall',0):5.2f} {g(r,'pass_rate',0):5.3f} {'YES' if r.get('usable') else ''}")
ok = [k for k, r in rows.items() if r.get("usable")]
print(f"\n[gate] {len(rows)} markets evaluated, {len(ok)} pass: {ok}")
PY
