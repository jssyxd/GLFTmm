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
        --venue "$venue" --symbols "$sym" --horizons 1,5,15,30 --out "$OUT/c$c" > /dev/null 2>&1
    done < "$OUT/.chunk$c"
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

python3 05_lighter_mm/toxicity_report.py --root "$OUT" --out "$OUT/report"
