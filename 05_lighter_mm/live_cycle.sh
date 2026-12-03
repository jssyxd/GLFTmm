#!/usr/bin/env bash
# Round-robin live cycle over the markets live_shortlist.py puts in tier A, plus
# INTC.  One symbol at a time: a ~$20 account can only margin one pair of $10.5
# quotes (SOP-04 §1.2), so the legs are serial and each one ends with a hard flat.
#
# Each leg rebuilds its own warm-up from the recorder's last 900 s.  load_warmup
# cuts at now-900 s, so a warm-up built once per cycle would be stale (and
# silently discarded) by the second leg.
#
# Per-leg flags:
#   --inside-ticks 1   join the front of the queue (default policy)
#   --inside-ticks 0 --pad-ticks 1
#                     quote OUTSIDE the touch, one tick back.  INTC's measured
#                     spread (3.51 bps) is below the latency hurdle, so a touch
#                     quote loses to adverse selection; quoting a tick wide
#                     makes the fill require a real move.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/live data/run

LEG_MIN="${LEG_MIN:-15}"
MAX_ORDER_USD="${MAX_ORDER_USD:-10.5}"
Q_MAX_USD="${Q_MAX_USD:-10.5}"
MAX_LOSS_USD="${MAX_LOSS_USD:-4}"
REQUOTE_MS="${REQUOTE_MS:-2500}"
TOX="${TOX:-/opt/lighter-mm/artifacts/toxicity_models}"
# Sessions an operator has taken out of quoting.  CRWV and INTC lost money in
# PRE/POST on the 2026-11-29..12-03 record (CRWV PRE win 35.6%, INTC POST 25%);
# the gate needs real-price evidence before either comes back.
NO_QUOTE_SESSIONS="${NO_QUOTE_SESSIONS:-CRWV:PRE,CRWV:POST,INTC:PRE,INTC:POST}"
WARMUP="${WARMUP:-/opt/lighter-mm/warmup}"
RAW="${RAW:-/opt/lighter-mm/data/raw}"
TELEMETRY="${TELEMETRY:-/opt/lighter-mm/data/telemetry}"
UV="${UV:-/root/.local/bin/uv}"

# venue:symbol:flags:envfile
LEGS=(
  "mainnet:VARIATIONAL:--inside-ticks 1:/root/.lighter-mainnet.env"
)

for leg in "${LEGS[@]}"; do
  IFS=: read -r venue sym flags envfile <<< "$leg"
  log="data/live/cycle_${venue}_${sym//\//_}_$(date +%s).log"
  echo "=== $(date -u +%FT%TZ) cycle leg $venue:$sym ${LEG_MIN}m flags='$flags'" >> "$log"

  # fresh warm-up from the recorder's tail (the recorder must be running)
  "$UV" run --quiet --with numpy --with pandas python 05_lighter_mm/make_warmup.py \
    --root "$RAW" --venue "$venue" --symbols "$sym" --seconds 900 --out "$WARMUP" >> "$log" 2>&1

  set -a; . "$envfile"; set +a
  "$UV" run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
    python 05_lighter_mm/run_mm.py --venue "$venue" --symbols "$sym" \
      --minutes "$LEG_MIN" --live \
      --max-order-usd "$MAX_ORDER_USD" --q-max-usd "$Q_MAX_USD" --max-loss-usd "$MAX_LOSS_USD" \
      --simple-requote --requote-min-ms "$REQUOTE_MS" \
      --tox-gate-ms 1500 --tox-models "$TOX" --warmup "$WARMUP" \
      --tox-log "$TELEMETRY/tox" --order-log "$TELEMETRY/orders" --fill-log "$TELEMETRY/fills" \
      --fills-from-venue --auth-poll --no-quote-sessions "$NO_QUOTE_SESSIONS" \
      $flags >> "$log" 2>&1
  # hard flat: cancel-all + reduce-only IOC, whatever the exit reason
  "$UV" run --quiet --with lighter-sdk python 05_lighter_mm/flat.py "$venue" "$sym" >> "$log" 2>&1
done
