#!/usr/bin/env bash
# Live rotation: one market at a time (margin on a ~$20 account only fits one pair of
# $10.5 quotes). Each leg is a separate run_mm process with its own kill switch.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=data/live
mkdir -p "$LOG_DIR"

MIN_PER_LEG="${MIN_PER_LEG:-10}"
MAX_ORDER_USD="${MAX_ORDER_USD:-10.5}"
Q_MAX_USD="${Q_MAX_USD:-10.5}"
MAX_LOSS_USD="${MAX_LOSS_USD:-3}"
GATE_MS="${GATE_MS:-1500}"
INSIDE_TICKS="${INSIDE_TICKS:-1}"
WARMUP="${WARMUP:-/opt/lighter-mm/warmup}"
TOX="${TOX:-/opt/lighter-mm/artifacts/toxicity_models_nonrth}"

run_leg() {
  local venue="$1" syms="$2" envfile="$3"
  local stamp; stamp=$(date +%Y%m%d-%H%M%S)
  local log="$LOG_DIR/${venue}_${syms//,/_}_${stamp}.log"
  echo "=== $(date -u +%FT%TZ) venue=$venue symbols=$syms minutes=$MIN_PER_LEG"
  set -a; . "$envfile"; set +a
  uv run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
    python 05_lighter_mm/run_mm.py --venue "$venue" --symbols "$syms" \
      --minutes "$MIN_PER_LEG" --live --max-order-usd "$MAX_ORDER_USD" \
      --q-max-usd "$Q_MAX_USD" --max-loss-usd "$MAX_LOSS_USD" --simple-requote \
      --tox-gate-ms "$GATE_MS" --tox-models "$TOX" --warmup "$WARMUP" \
      --inside-ticks "$INSIDE_TICKS" \
      > "$log" 2>&1
  echo "=== $(date -u +%FT%TZ) leg done $venue:$syms rc=$?"
  # never leave inventory behind, even if the process died badly
  uv run --quiet --with lighter-sdk python 05_lighter_mm/flat.py "$venue" "$syms" >> "$log" 2>&1
}

run_leg rh QQQ /root/.lighter-rh.env
run_leg rh NVDA /root/.lighter-rh.env
run_leg rh INTC /root/.lighter-rh.env
run_leg mainnet BOT /root/.lighter-mainnet.env
