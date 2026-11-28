#!/usr/bin/env bash
# Requested batch: RH QQQ -> NVDA -> INTC, 10 min each, while mainnet BOT trades in
# parallel for 30 min. BOT runs --no-tox (no pandas) to fit in 960 MB next to the RH leg.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/live

START=$(date +%s)

# ---- BOT in parallel -------------------------------------------------------
(
  set -a; . /root/.lighter-mainnet.env; set +a
  uv run --quiet --with websockets --with numpy --with lighter-sdk python 05_lighter_mm/run_mm.py \
    --venue mainnet --symbols BOT --minutes 30 --live \
    --max-order-usd 10.5 --q-max-usd 10.5 --max-loss-usd 3 --simple-requote \
    --inside-ticks 1 --no-tox --warmup /opt/lighter-mm/warmup \
    > "data/live/bot_parallel_$(date +%s).log" 2>&1
  set -a; . /root/.lighter-mainnet.env; set +a
  uv run --quiet --with lighter-sdk python 05_lighter_mm/flat.py mainnet BOT \
    >> "data/live/bot_parallel_flat_$(date +%s).log" 2>&1
) &
BOT_PID=$!

# ---- RH relay --------------------------------------------------------------
for sym in QQQ NVDA INTC; do
  set -a; . /root/.lighter-rh.env; set +a
  log="data/live/rh_${sym}_relay_$(date +%s).log"
  echo "=== $(date -u +%FT%TZ) rh:$sym 10 min" >> "$log"
  uv run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
    python 05_lighter_mm/run_mm.py --venue rh --symbols "$sym" --minutes 10 --live \
      --max-order-usd 10.5 --q-max-usd 10.5 --max-loss-usd 3 --simple-requote \
      --inside-ticks 1 --tox-gate-ms 1500 \
      --tox-models /opt/lighter-mm/artifacts/toxicity_models_nonrth \
      --warmup /opt/lighter-mm/warmup >> "$log" 2>&1
  # never leave inventory behind
  uv run --quiet --with lighter-sdk python 05_lighter_mm/flat.py rh "$sym" >> "$log" 2>&1
done

wait "$BOT_PID"
echo "=== batch done in $(( $(date +%s) - START ))s"
python3 05_lighter_mm/leg_summary.py --dir data/live | tail -20
