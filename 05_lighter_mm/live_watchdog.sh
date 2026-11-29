#!/usr/bin/env bash
# External watchdog for a live run_mm leg.
#
# The in-process inventory guard depends on the public account snapshot, which was seen to
# miss an open position (INTC reached 0.85 = 4.6x q_max while st.inv stayed 0).  This runs
# outside the strategy, reads the venue directly, and hard-stops + flattens on:
#   * gross exposure  > MAX_EXPOSURE_USD
#   * collateral drop > MAX_DRAWDOWN_USD from the value at start
#
# Usage:
#   live_watchdog.sh <venue> <symbols_csv> [interval_s]
# Env: MAX_EXPOSURE_USD (default 25), MAX_DRAWDOWN_USD (default 3), MAX_LOOPS (0=forever)
set -uo pipefail
cd "$(dirname "$0")/.."

VENUE="${1:?venue}"
SYMS="${2:?symbols}"
INTERVAL="${3:-30}"
MAX_EXPOSURE_USD="${MAX_EXPOSURE_USD:-25}"
MAX_DRAWDOWN_USD="${MAX_DRAWDOWN_USD:-3}"
MAX_LOOPS="${MAX_LOOPS:-0}"
UV="${UV:-/root/.local/bin/uv}"
LOG="data/live/watchdog_${VENUE}.log"

case "$VENUE" in
  rh)      ENVFILE=/root/.lighter-rh.env;      REST="https://api.rh.lighter.xyz";;
  mainnet) ENVFILE=/root/.lighter-mainnet.env; REST="https://mainnet.zklighter.elliot.ai";;
  *) echo "unknown venue $VENUE"; exit 2;;
esac
set -a; . "$ENVFILE"; set +a
ACC="$LIGHTER_ACCOUNT_INDEX"

read_state() {
  # prints "<gross_exposure> <collateral>"; empty on failure
  curl -s --max-time 8 "$REST/api/v1/account?by=index&value=$ACC" 2>/dev/null | python3 -c '
import json, sys
try:
    a = json.load(sys.stdin)["accounts"][0]
except Exception:
    sys.exit(1)
gross = 0.0
for p in a.get("positions", []):
    try:
        gross += abs(float(p.get("position_value") or 0.0))
    except ValueError:
        pass
print(round(gross, 2), round(float(a.get("collateral") or 0.0), 4))
' 2>/dev/null
}

start_eq=""
loops=0
while :; do
  sleep "$INTERVAL"
  loops=$((loops + 1))
  state=$(read_state) || { echo "$(date -u +%FT%TZ) watchdog: account read failed" >> "$LOG"; continue; }
  [ -z "$state" ] && { echo "$(date -u +%FT%TZ) watchdog: empty state" >> "$LOG"; continue; }
  read -r gross coll <<< "$state"
  [ -z "$start_eq" ] && start_eq="$coll"
  if [ "${WATCHDOG_SAMPLES:-0}" = "1" ]; then
    echo "sample $(date -u +%FT%TZ) gross=$gross coll=$coll" >> "$LOG"
  fi
  if [ "${WATCHDOG_SAMPLES:-0}" = "1" ]; then
    echo "sample $(date -u +%FT%TZ) gross=$gross coll=$coll" >> "$LOG"
  fi
  breach=""
  python3 -c "import sys; sys.exit(0 if float('$gross') > float('$MAX_EXPOSURE_USD') else 1)" && breach="exposure"
  python3 -c "import sys; sys.exit(0 if float('$coll') < float('$start_eq') - float('$MAX_DRAWDOWN_USD') else 1)" && breach="${breach:-drawdown}"
  if [ -n "$breach" ]; then
    echo "$(date -u +%FT%TZ) WATCHDOG $breach gross=$gross coll=$coll start=$start_eq" >> "$LOG"
    pids=$(pgrep -f "^/root/.cache/uv/.*/bin/python 05_lighter_mm/run_mm.py" || true)
    [ -n "$pids" ] && kill $pids
    sleep 2
    "$UV" run --quiet --with lighter-sdk python 05_lighter_mm/flat.py "$VENUE" "$SYMS" >> "$LOG" 2>&1
    echo "$(date -u +%FT%TZ) WATCHDOG flattened $SYMS" >> "$LOG"
    exit 0
  fi
  if [ "$MAX_LOOPS" != "0" ] && [ "$loops" -ge "$MAX_LOOPS" ]; then
    echo "$(date -u +%FT%TZ) watchdog done gross=$gross coll=$coll" >> "$LOG"
    exit 0
  fi
done
