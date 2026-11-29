#!/usr/bin/env bash
# Round-robin live cycle: one symbol at a time (a $20 account cannot margin three pairs of
# $10.5 quotes). Each leg: N minutes of live quoting, then a hard flat, then the next.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/live

LEG_MIN="${LEG_MIN:-15}"
MAX_ORDER_USD="${MAX_ORDER_USD:-10.5}"
Q_MAX_USD="${Q_MAX_USD:-10.5}"
MAX_LOSS_USD="${MAX_LOSS_USD:-4}"
INSIDE_TICKS="${INSIDE_TICKS:-1}"
REQUOTE_MS="${REQUOTE_MS:-2500}"
TOX="${TOX:-/opt/lighter-mm/artifacts/toxicity_models_nonrth}"
WARMUP="${WARMUP:-/opt/lighter-mm/warmup}"
ENVFILE="${ENVFILE:-/root/.lighter-rh.env}"

UV="${UV:-/root/.local/bin/uv}"
set -a; . "$ENVFILE"; set +a

for sym in QQQ NVDA INTC; do
  log="data/live/cycle_${sym}_$(date +%s).log"
  echo "=== $(date -u +%FT%TZ) cycle leg rh:$sym ${LEG_MIN}m" >> "$log"
  "$UV" run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
    python 05_lighter_mm/run_mm.py --venue rh --symbols "$sym" \
      --minutes "$LEG_MIN" --live \
      --max-order-usd "$MAX_ORDER_USD" --q-max-usd "$Q_MAX_USD" --max-loss-usd "$MAX_LOSS_USD" \
      --simple-requote --inside-ticks "$INSIDE_TICKS" --requote-min-ms "$REQUOTE_MS" \
      --tox-gate-ms 1500 --tox-models "$TOX" --warmup "$WARMUP" \
      --tox-log /opt/lighter-mm/data/telemetry/tox \
      --order-log /opt/lighter-mm/data/telemetry/orders \
      --fill-log /opt/lighter-mm/data/telemetry/fills >> "$log" 2>&1
  # hard flat: cancel-all + reduce-only IOC, whatever the exit reason
  "$UV" run --quiet --with lighter-sdk python 05_lighter_mm/flat.py rh "$sym" >> "$log" 2>&1
done
