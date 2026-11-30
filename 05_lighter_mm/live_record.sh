#!/usr/bin/env bash
# Record L2 books + prints for the markets the live cycle trades.
#
# The live cycle rebuilds each leg's warm-up from the tail of this recording
# (make_warmup.py --seconds 900), so the recorder has to keep running: without
# it the warm-up goes stale and load_warmup discards it (it cuts at now-900 s).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw data/live

REC_MIN="${REC_MIN:-720}"
UV="${UV:-/root/.local/bin/uv}"

RH_SYMBOLS="${RH_SYMBOLS:-CRWV,NVDA,XAG,INTC}"
MN_SYMBOLS="${MN_SYMBOLS:-CRWV,VARIATIONAL,rhSPY/USDC}"

"$UV" run --quiet --with websockets python 05_lighter_mm/recorder.py \
  --venue rh --symbols "$RH_SYMBOLS" --minutes "$REC_MIN" --out data/raw \
  >> data/live/recorder_rh.log 2>&1 &
RH_PID=$!

"$UV" run --quiet --with websockets python 05_lighter_mm/recorder.py \
  --venue mainnet --symbols "$MN_SYMBOLS" --minutes "$REC_MIN" --out data/raw \
  >> data/live/recorder_mn.log 2>&1 &
MN_PID=$!

trap 'kill $RH_PID $MN_PID 2>/dev/null' TERM INT
wait $RH_PID $MN_PID
