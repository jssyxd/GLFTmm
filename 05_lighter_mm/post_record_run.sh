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
TOP=${TOP:-0}          # 0 = every recorded symbol; N = top-N by EV among gated markets
JOBS=${JOBS:-4}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-screen) SCREEN=0; shift ;;
    --sessions) SESSIONS="$2"; shift 2 ;;
    --top) TOP="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
export TOP JOBS SESSIONS

fails=0
step() { echo; echo "=== $(date -u +%FT%TZ) $* ==="; }
run() { "$@" || { echo "[FAIL rc=$?] $*"; fails=$((fails+1)); }; }

VENUES=$(ls data/raw 2>/dev/null | tr '\n' ' ')
VENUES=${VENUES:-rh}
echo "[post] venues: $VENUES  sessions: $SESSIONS  $(date -u +%FT%TZ)"

step "1/5 data health"
for v in $VENUES; do run python3 05_lighter_mm/book_replay.py --root data/raw --venue "$v"; done

step "1b/5 coverage and holes per market (recorder restarts / host suspend show up here)"
run python3 - <<'PYEOF'
import glob, json, os
GAP_MS = 300_000
out = {}
for venue in os.listdir("data/raw"):
    base = f"data/raw/{venue}"
    if not os.path.isdir(base):
        continue
    for sym in sorted(os.listdir(base)):
        files = sorted(glob.glob(f"{base}/{sym}/books-*.jsonl"))
        if not files:
            continue
        ts = []
        for f in files:
            with open(f) as fh:
                for line in fh:
                    try:                       # ts is the first field: cheap parse
                        ts.append(int(line[6:line.index(",", 6)]))
                    except ValueError:
                        continue
        if not ts:
            continue
        ts.sort()
        cov = 0; gaps = []; seg = ts[0]
        for a, b in zip(ts, ts[1:]):
            if b - a > GAP_MS:
                cov += a - seg
                gaps.append({"from": a, "to": b, "minutes": round((b - a) / 60000.0, 1)})
                seg = b
        cov += ts[-1] - seg
        key = f"{venue}:{sym.replace('_', '/')}" if venue == "rh" else f"{venue}:{sym}"
        out[key] = {"rows": len(ts), "coverage_h": round(cov / 3.6e6, 2),
                    "wall_h": round((ts[-1] - ts[0]) / 3.6e6, 2),
                    "gaps_over_5min": len(gaps), "gaps": gaps[:10]}
json.dump(out, open("data/coverage.json", "w"), indent=1)
holes = {k: v["gaps_over_5min"] for k, v in out.items() if v["gaps_over_5min"]}
print(f"[coverage] {len(out)} markets; median coverage "
      f"{sorted(v['coverage_h'] for v in out.values())[len(out)//2]:.2f}h; "
      f"markets with holes: {len(holes)}")
for k, v in sorted(out.items(), key=lambda kv: kv[1]["coverage_h"])[:8]:
    print(f"  {k:24s} coverage={v['coverage_h']:6.2f}h rows={v['rows']:8d} gaps={v['gaps_over_5min']}")
PYEOF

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

# choose the working set: every recorded symbol, or the top-N by EV among gated markets
SYMS=$(python3 - <<'PYEOF'
import glob, json, os
want = int(os.environ.get("TOP", "0"))
rec = set()
for venue in os.listdir("data/raw"):
    base = f"data/raw/{venue}"
    if not os.path.isdir(base):
        continue
    for sym in os.listdir(base):
        if glob.glob(f"{base}/{sym}/books-*.jsonl"):
            rec.add(f"{venue}:{sym.replace('_', '/')}" if venue == "rh" else f"{venue}:{sym}")
out = sorted(rec)
if want > 0 and os.path.exists("data/mm_ev.json"):
    ev = {r["market"]: r["ev_bps"] for r in json.load(open("data/mm_ev.json"))["markets"]
          if r["gates_pass"]}
    out = sorted([m for m in rec if m in ev], key=lambda m: -ev[m])[:want]
print(" ".join(out))
PYEOF
)
echo "[post] working set: $(echo "$SYMS" | wc -w) symbols, TOP=$TOP JOBS=$JOBS"
if [[ -z "$SYMS" ]]; then echo "[post] nothing recorded"; exit 1; fi

step "4/5 walk-forward per symbol (JOBS=$JOBS)"
echo "$SYMS" | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c '
  v=${1%%:*}; s=${1#*:}
  uv run --quiet --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue "$v" --symbols "$s" \
    || echo "[FAIL wf $1]"
' _ {} || true

step "4b/5 toxicity on taker flow (adverse markout at t+H, time-split + purge)"
run uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py \
    --venue rh --symbols "${TOX_SYMS:-SPY,QQQ,NVDA,XAG}" --horizons 1,5 \
    --save-models artifacts/toxicity_models

step "5/5 backtests"
echo "$SYMS" | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c '
  v=${1%%:*}; s=${1#*:}
  uv run --quiet --with nautilus_trader python 05_lighter_mm/nt_backtest.py \
      --venue "$v" --symbols "$s" --modes post_only,maker --sessions "'"$SESSIONS"'" \
    || echo "[FAIL nt $1]"
  for rule in touch through; do
    uv run --quiet --with numpy python 05_lighter_mm/backtest.py --venue "$v" --symbol "$s" --session rth --fill-rule "$rule" \
      || echo "[FAIL bt $1 $rule]"
  done
' _ {} || true
run python3 05_lighter_mm/cross_check.py

echo
echo "[post] done with $fails failed step(s); log: $LOG"
exit "$fails"
