#!/usr/bin/env bash
"""Run the whole post-recording pipeline, in the order that keeps each step's inputs honest.

    1. data health    (frames / snapshots / crossed / dropped)     book_replay.py
    2. re-grade       (recorded medians replace snapshot spreads)   screen.py --recordings
    3. EV re-rank     (g/k calibrated, same formula)                mm_ev.py
    4. rolling train  (folds confined to contiguous segments)       walkforward.py
    5. two backtests  (Nautilus + own replay) + cross-check          nt_backtest.py / backtest.py / cross_check.py

Every step appends to `data/post_record.log` and a failure does not stop the rest - a missing
symbol should not cost the other 50 their run. Exit code is the number of failed steps.

Usage:  bash 05_lighter_mm/post_record_run.sh [--no-screen] [--sessions rth,pre,post,off]
Assumes the recordings live under data/raw/<venue>/<SYMBOL>/books-*.jsonl.
"""

set -uo pipefail
cd "$(dirname "$0")/.."
LOG=data/post_record.log
mkdir -p data
exec > >(tee -a "$LOG") 2>&1

SCREEN=1
SESSIONS="rth,off"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-screen) SCREEN=0; shift ;;
    --sessions) SESSIONS="$2"; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done

fails=0
step() { echo; echo "=== $(date -u +%FT%TZ) $* ==="; }
run() { "$@" || { echo "[FAIL rc=$?] $*"; fails=$((fails+1)); }; }

VENUES=$(ls data/raw 2>/dev/null | tr '\n' ' ')
VENUES=${VENUES:-rh}
echo "[post] venues: $VENUES  sessions: $SESSIONS  $(date -u +%FT%TZ)"

step "1/5 data health"
for v in $VENUES; do run python3 05_lighter_mm/book_replay.py --root data/raw --venue "$v"; done

if [[ $SCREEN -eq 1 ]]; then
  step "2/5 re-grade params from recordings (347 REST calls, ~14 min)"
  run uv run --quiet --with numpy python 05_lighter_mm/screen.py --venues rh,mainnet --recordings data/raw
else
  step "2/5 re-grade skipped (--no-screen)"
fi

step "3/5 book update rate per market (a 4-frame-in-6-min book is a dead quote)"
run python3 - <<'PYEOF'
import glob, json, os
rates = {}
for venue in os.listdir("data/raw"):
    for sym in os.listdir(f"data/raw/{venue}"):
        files = sorted(glob.glob(f"data/raw/{venue}/{sym}/books-*.jsonl"))
        if not files:
            continue
        ts = []
        for f in files:
            with open(f) as fh:
                for line in fh:
                    try:
                        ts.append(json.loads(line)["ts"])
                    except ValueError:
                        continue
        if len(ts) < 2:
            continue
        hours = max(1e-6, (max(ts) - min(ts)) / 3.6e6)
        rates[f"{venue}:{sym.replace('_', '/')}" if venue == "rh" else f"{venue}:{sym}"] = round(len(ts) / hours, 1)
json.dump(rates, open("data/update_rates.json", "w"), indent=1)
print(f"[rates] {len(rates)} markets, median {sorted(rates.values())[len(rates)//2]:.1f} frames/h")
PYEOF

step "3b/5 EV re-rank"
run uv run --quiet --with numpy python 05_lighter_mm/mm_ev.py --top 30

step "4/5 walk-forward per venue"
for v in $VENUES; do
  run uv run --quiet --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue "$v" --symbols all
done

step "5/5 backtests"
for v in $VENUES; do
  syms=$(ls "data/raw/$v" 2>/dev/null | sed 's/_/\//g' | paste -sd, -)
  [[ -z "$syms" ]] && continue
  run uv run --quiet --with nautilus_trader python 05_lighter_mm/nt_backtest.py \
      --venue "$v" --symbols "$syms" --modes post_only,maker --sessions "$SESSIONS"
  for rule in touch through; do
    for sym in ${syms//,/ }; do
      run uv run --quiet --with numpy python 05_lighter_mm/backtest.py \
          --venue "$v" --symbol "$sym" --session rth --fill-rule "$rule"
    done
  done
done
run python3 05_lighter_mm/cross_check.py

echo
echo "[post] done with $fails failed step(s); log: $LOG"
exit "$fails"
