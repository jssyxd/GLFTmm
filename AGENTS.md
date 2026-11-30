# Repository Guidelines

## Project Overview

GLFTmm is a single-operator market-making research repo: record L2/tick data from Lighter venues, screen markets, train per-symbol toxicity gates, quote both sides of a thin book, survive adverse selection. It is **research plus one live daemon**, not a library.

Two mostly independent stacks:

- **05_lighter_mm** (current live track). Lighter mainnet and Lighter-on-Robinhood Chain. `rh` = chain 466324, quoted in USDG; `mainnet` = chain 304, quoted in USDC.
- **02_rwa_tokenized_equity_mm** (legacy live track). Hyperliquid HIP-3 `xyz:SNDK`, live daemon `02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py`.

`01_crypto_altcoin_perp_mm` (VPIN fuse only) and `03_dex_concentrated_lp_mm` (LP math, unwired) are research fragments.

Verify claims against code before trusting `README.md`. It overstates the repo: `01_*/core/`, `01_*/backtest/`, `03_*/core/`, `03_*/backtest/`, `shared/data_lake_client/`, and `04_preipo_cross_arb/` do not exist. Tests live in the repo-root `tests/` (there is no `05_lighter_mm/tests/`). Branches are `main` (all tracks), `okx` (01), `hyperliquid` (02), `lighter` and `lrh` (05); file sets differ per branch, so verify a path exists on the branch you are on.

## Architecture & Data Flow

```
WS frames ─► recorder.py ─► data/raw/<venue>/<SYM>/{books,trades}-*.jsonl
                                   │
        book_replay.iter_books()   │  BookKeeper merge: sn=1 replaces the book,
                                   ▼  sn=0 delta carries ABSOLUTE size (0 removes)
        features.build / toxicity.build_events   (26 FEATURES, labels y_up/y_down)
                                   ▼
        trainer.fit_symbol / toxicity.train_one ─► gbdt.StumpBooster
                                   ▼
        artifacts/toxicity_models*/ , artifacts/<venue>/<SYM>/{y_up,y_down,metrics}.json
                                   ▼
        walkforward.py (folds + purge) ─► params/ml_params.json   (written, never read back)
        screen.py ─► params/params.json ─► run_mm.py ─► signer.py
        screen.py ─► docs/measure/<venue>-sweep.json + docs/candidates.csv  (committed snapshot)
                                                 (DryRunSigner | LighterSdkSigner)
```

Live loop gates inside `run_mm.MarketMaker.step`, in order: stale feed (3 s) → drift kill (8.5 bps) → VPIN cut (0.70) → session gate (`regime.session_of`) → toxicity block (`tox_until_ms`) → inventory box (`q_max_usd`) plus one-sided cooldown.

The 02 track is separate: two daemon threads, each running its own `asyncio.run()` over a public and a private WS channel, `threading.Lock` around shared state, a synchronous 1 s decision loop with blocking REST, `Alo` post-only orders, LightGBM toxicity gate, and `RWARegimeClassifier` session widening.

**There is no shared pricing kernel.** `05_lighter_mm/params.py` (`glft_half_bps`, `latency_half_bps`, `half_spread_bps`, `quote_pair`) is the pricing truth for the live 05 path. `shared/glft_engine/glft_solver.py` is a different implementation used only by `experiments/matrix_backtest/` and tests; the 02 daemon carries a third copy inside `02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py`. Do not assume a change to one propagates.

## Key Directories

| Path | Purpose |
|---|---|
| `05_lighter_mm/lighter_client.py` | Venue registry `VENUES`, REST/WS client, `BookKeeper`, `BookSnapshot`, `parse_book`/`parse_trades`. The venue abstraction seam. |
| `05_lighter_mm/params.py` | `SymbolParams` dataclass, GLFT/latency/fee pricing, `quote_pair`. Config load/save for `params/params.json`. |
| `05_lighter_mm/features.py` | `FEATURES` list, `build`, `live_features`, recording loader. |
| `05_lighter_mm/trainer.py`, `05_lighter_mm/gbdt.py`, `05_lighter_mm/toxicity.py`, `05_lighter_mm/walkforward.py` | Direction models (y_up/y_down), the bundled numpy `StumpBooster`, toxicity gate training, rolling folds with purge. |
| `05_lighter_mm/screen.py`, `05_lighter_mm/mm_ev.py`, `05_lighter_mm/readiness.py`, `05_lighter_mm/live_shortlist.py` | Market screening, EV ranking, recording health, A/B/C grading. |
| `05_lighter_mm/backtest.py`, `05_lighter_mm/nt_backtest.py`, `05_lighter_mm/cross_check.py` | Fill-model backtest, NautilusTrader-based backtest, cross-engine agreement check. |
| `05_lighter_mm/run_mm.py`, `05_lighter_mm/signer.py`, `05_lighter_mm/flat.py` | Live/dry loop, order signing and cancelling, emergency flatten. |
| `05_lighter_mm/recorder.py`, `05_lighter_mm/book_replay.py`, `05_lighter_mm/make_warmup.py`, `05_lighter_mm/latency_probe.py`, `05_lighter_mm/orders_probe.py`, `05_lighter_mm/tail_probe.py` | Recorder, frame merge, warmup buffer, latency/order/tail probes. |
| `shared/` | `glft_engine`, `toxic_gate` (causal features + label), `sentinel` (regime states), `aggregator`. Imported only by `experiments/` and `tests/`. |
| `02_rwa_tokenized_equity_mm/core/` | Hyperliquid live daemon (`02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py`), offline observer, `02_rwa_tokenized_equity_mm/core/hyperliquid_quota_guard.py`, systemd units. |
| `experiments/matrix_backtest/` | 4-strategy OOS matrix; committed `results*/` are golden evidence. |
| `audit_reports/` | Signed inspector reports (causality, fee stress, overfitting) plus the backtest and walk-forward review notes. The project's QA gate. |
| `docs/sop/01-data-recording.md` … `docs/sop/05-regime-walkforward.md` | Canonical operational pipeline: record → screen → train → deploy → walkforward. |
| `artifacts/verify/` | Local scratch for audit probes and their raw output. Not in git; safe to regenerate or prune. The written reviews themselves are tracked in `audit_reports/`. |

## Development Commands

```bash
# tests (see Testing & QA for the numpy variant)
cd GLFTmm && python -m pytest -q

# record (read-only, no credentials needed)
uv run --quiet --with websockets python 05_lighter_mm/recorder.py \
  --venue rh --symbols-file 05_lighter_mm/candidates/rh.txt --minutes 1440

# replay health: frames, snapshots, crossed books, dropped frames
python3 05_lighter_mm/book_replay.py --root data/raw --venue rh

# screen → readiness → toxicity → shortlist
python3 05_lighter_mm/screen.py --venues rh --recordings data/raw   # writes params/params.json
python3 05_lighter_mm/readiness.py                      # writes /tmp/ml_readiness.json
bash 05_lighter_mm/toxicity_all.sh
python3 05_lighter_mm/live_shortlist.py --tox artifacts/toxicity_all/report.json --readiness /tmp/ml_readiness.json

# committed evidence snapshot (reshapes params.json + the toxicity report; never re-grades)
python3 scripts/export_measure.py --params params/params.json \
  --tox-report artifacts/toxicity_all/report.json

# feature ablation (writes docs/measure/25-ablation-h1s.json)
uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py \
  --venue rh --symbols QQQ,NVDA,INTC --horizons 1 --ablate \
  --ablate-out docs/measure/25-ablation-h1s.json

# train
uv run --quiet --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue rh --symbols INTC
uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py --venue rh \
  --symbols INTC --horizons 1,5,15,30 --sessions "OVERNIGHT,PRE,POST,WEEKEND" \
  --save-models artifacts/toxicity_models_nonrth

# dry run, then live
uv run --quiet --with websockets --with numpy --with pandas python 05_lighter_mm/run_mm.py \
  --venue rh --symbols INTC --minutes 2 --tox-models artifacts/toxicity_models_nonrth --warmup warmup
uv run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
  python 05_lighter_mm/run_mm.py --venue rh --symbols INTC --live --max-order-usd 10.5

# systemd (host layout /opt/lighter-mm, creds /root/.lighter-rh.env)
install -m 644 05_lighter_mm/deploy/lighter-mm-intc.service /etc/systemd/system/
systemctl enable --now lighter-mm-intc.service

# research lake (Windows/WSL only, hardcodes W:\database)
python scripts/ingest_90d_deep_lake.py
python scripts/verify_lake_governance.py
python experiments/matrix_backtest/run_all_assets_benchmark.py
```

`uv run --with <pkg>` is the only dependency mechanism. There is no `requirements.txt`, `pyproject.toml`, lockfile, Makefile, linter/formatter config, or CI.

## Code Conventions & Common Patterns

- **Style split.** `05_lighter_mm/` is English-only, `from __future__ import annotations`, PEP-604 hints, flat modules with no `__init__.py`, and `sys.path.insert(0, os.path.dirname(...))` plus `# noqa: E402` for local imports. `shared/`, `02_*`, `03_*`, `experiments/` use Chinese comments and docstrings with English identifiers.
- **Naming.** `snake_case` modules and functions, `CapWords` classes, `UPPER_SNAKE` module constants, dataclasses for config and payloads (`SymbolParams`, `Order`, `Market`, `BookSnapshot`), `Enum` only for state machines.
- **Units.** bps everywhere in strategy code, converted to price with `* 1e-4`. Exchange order math uses `Decimal` (`02_rwa_tokenized_equity_mm/core/hyperliquid_quota_guard.py`); signal math uses `float`/`numpy`.
- **Entry points.** Every script exposes `main() -> int` and ends with `raise SystemExit(main())`. Flags over env vars for configuration; env vars are reserved for credentials.
- **Error handling.** Per-iteration `try/except Exception` with `logger.error` and a neutral default; the hot path never raises. REST retries 4x with backoff, WS reconnects with backoff, cancel falls back to `cancel_all`, a missing model logs a warning and quotes without it. **Degrade, never crash** — which means silent gate failure is the default failure mode. Read logs when a gate misbehaves.
- **Async.** 05 track is `asyncio` (one WS task plus an account task, blocking REST pushed through `asyncio.to_thread`). 02 track is threads with one `asyncio.run()` per channel. There is no event bus or actor framework.
- **State.** Instance attributes on the bot object. Config arrives as `SymbolParams` objects loaded from `params/params.json` via `params.load()`; there is no dependency-injection container.
- **Model artifacts** are diffable plain text/JSON (numpy booster JSON, LightGBM text dumps), not pickles.

## Important Files

| File | Why it matters |
|---|---|
| `05_lighter_mm/params.py` | Pricing truth for the live path: `glft_half_bps`, `latency_half_bps`, `half_spread_bps`, `quote_pair`, `SymbolParams`. |
| `05_lighter_mm/run_mm.py` | The live/dry loop and every gate. Constants at the top (`DRIFT_KILL_BPS`, `STALE_FEED_MS`, `VPIN_CUT`). |
| `05_lighter_mm/lighter_client.py` | `VENUES` registry and the only correct place to parse venue frames. |
| `05_lighter_mm/features.py` | `FEATURES` and the label definition. Changing features invalidates every trained model. |
| `05_lighter_mm/book_replay.py` | The single sanctioned way to turn recorded frames into a book. |
| `05_lighter_mm/deploy/lighter-mm-intc.service` | The live rh:INTC unit: flags, credentials path, restart policy, `ExecStopPost` flatten. |
| `params/params.json`, `params/ml_params.json` | Generated config, gitignored. `params/params.json` is read by `05_lighter_mm/run_mm.py`, `05_lighter_mm/backtest.py`, `05_lighter_mm/mm_ev.py`, `05_lighter_mm/nt_backtest.py`, `05_lighter_mm/trainer.py`. `params/ml_params.json` is written by `05_lighter_mm/walkforward.py` and read by nobody. |
| `shared/toxic_gate/causal_features.py` | The anti-lookahead contract: rolling OFI, rolling vol, label `\|fwd 10-tick return\| > 5 bps`. |
| `shared/sentinel/market_regime_sentinel.py` | Four-state regime gate and dynamic spread hurdle. |
| `experiments/matrix_backtest/matrix_engine.py` | Fill semantics every audit depends on: quote at tick `i`, fill only at tick `i+1`. |
| `audit_reports/*.md` | What the project claims to have proven: three OMP inspector reports (causality, fee stress, overfitting) plus the backtest and walk-forward review notes. Cite these instead of re-deriving. |
| `docs/sop/01-data-recording.md` … `docs/sop/05-regime-walkforward.md` | The canonical operational pipeline, with the pitfalls hit on the way. |
| `05_lighter_mm/measurements/` | Committed evidence snapshots (latency, tail cancel, NT results, walkforward summary). |
| `docs/measure/` | Committed measurement snapshots: `docs/measure/22-horizon-scan.json` (market x horizon toxicity), `docs/measure/25-ablation-h1s.json` (feature ablation), `docs/measure/26-vps-dryrun.md` (VPS dry-run), `docs/measure/<venue>-sweep.json` (screen cross-section). Regenerate with `scripts/export_measure.py`. |
| `docs/candidates.csv` | The non-REJECT shortlist of the last screening run. |
| `docs/SECURITY-RUNBOOK.md` | Credential rotation procedure for every credential the repo touches. |

## Runtime/Tooling Preferences

- **uv only.** Dependencies are injected per invocation: `uv run --quiet --with numpy --with pandas ...`. Python 3.11+ expected (`README.md`), local interpreter is 3.14.8, uv-managed 3.12.15 in use. Nothing is pinned, so each `uv run` resolves the latest release.
- Third-party imports actually in use: `numpy`, `pandas`, `pyarrow`, `lightgbm`, `websockets`, `lighter-sdk`, `nautilus_trader`, `pytz`, `eth_account`, `hyperliquid`, `pytest`. The 05 track ships its own numpy GBDT (`gbdt.StumpBooster`) to avoid the scipy dependency; `lightgbm` is optional there and required only by the 02 gate.
- **Two host environments.** Windows/WSL is the research environment (`W:\database` hardcoded in `scripts/ingest_90d_deep_lake.py` and `shared/toxic_gate/causal_features.py`). Linux/systemd is the trading environment (`/opt/lighter-mm`, `/opt/nautilus_cluster`). There is no config indirection, so a host change means editing constants.
- The live host runs a **copy** of the repo at `/opt/lighter-mm`. Editing the repo does not change the running bot until the copy is refreshed and the unit restarted.
- **Credentials are env-only.** `LIGHTER_ACCOUNT_INDEX`, `LIGHTER_API_KEY_INDEX`, `LIGHTER_API_PRIVATE_KEY` live in `/root/.lighter-rh.env` (mode 600) and are injected via `EnvironmentFile=`. Probes use `LH_ACCOUNT`, `LH_KEY_IDX`, `LH_KEY`. Never commit keys, mnemonics, account indexes, or VPS public IPs. The rotation procedure for every credential in the repo is `docs/SECURITY-RUNBOOK.md`.
- Live trading flags are tuned in the systemd unit, not in code: `--max-order-usd 10.5 --q-max-usd 10.5 --max-loss-usd 4 --simple-requote --inside-ticks 1 --requote-min-ms 2500 --tox-gate-ms 1500`.

## Testing & QA

- **Framework:** plain pytest. 8 files in `tests/`, 43 test functions, no `conftest.py`, no `parametrize`, only `tmp_path` as a fixture. All tests are synthetic and self-contained: no network, no API keys, no `data/`, `artifacts/`, or `params/` reads, under two seconds.
- **Run from the repo root.** `python -m pytest` (not the bare `pytest` script) so the `shared` and `kaggle_pipeline` namespace imports resolve.
  - `cd GLFTmm && python -m pytest -q` → 30 passed, 1 skipped (`tests/test_lighter_walkforward.py` skips without numpy).
  - `uv run --quiet --with numpy --with pandas --with pytest python -m pytest -q` → 43 passed.
- Per-file coverage: `tests/test_lighter_book_replay.py` (frame merge semantics), `tests/test_lighter_regime.py` (session boundaries), `tests/test_lighter_stats.py` (quantile, sigma, VPIN bucket, latency), `tests/test_lighter_walkforward.py` (fold/purge construction plus `nt_backtest.queue_filter`), `tests/test_regime_sentinel.py` (sentinel states, aggregator), `tests/test_toxicity_features.py` (toxicity feature frame: timestamp units, non-degenerate volatility columns), `tests/test_kaggle_bridge.py` (bridge metadata and offline calibration), `tests/test_dialogue_masking.py` (secret masking in the export scripts).
- **Untested:** the live loop and signer, `05_lighter_mm/screen.py`/`05_lighter_mm/readiness.py`, `matrix_engine` fill numerics, and the `shared/glft_engine` output. Changes to pricing or the live loop have no safety net: validate against the backtest matrix or a dry run.
- **Standing QA gates.** Anti-lookahead: quote at `i`, fill at `i+1`, no `bfill`, no same-bar reuse (`audit_reports/OMP_INSPECTOR_01_CAUSALITY_REPORT.md`). Fee endogeneity: the quote must clear the round-trip fee hurdle (`OMP_INSPECTOR_02`). Overfitting: per-symbol params, 500x block bootstrap, and the `usable` gate (at least 75% of folds with precision >= 0.45, cut rate <= 0.35, AUC >= 0.55). A change that cannot beat OOS is recorded as no improvement and rejected, not shipped.

## Caveats for Automated Edits

1. **A Lighter WS frame is not a book.** `subscribed/order_book` is the full book; `update/order_book` carries only changed levels with absolute sizes (`0` removes a level). Always merge through `BookKeeper` or `book_replay.iter_books()`. Reading `b[0][0]` off a delta frame inflates the measured spread 2-4x, which invalidated the first batch of models.
2. **Fees are 0 on both Lighter deployments**, so the fee term collapses and the spread floor degenerates to `half_floor_bps` or the tick. Adding a venue means adding an explicit latency-risk term, not reusing the existing floor.
3. **The toxicity gate is only as good as the last retrain.** After the 2026-11-29 fix of the GK/Parkinson timestamp-unit bug (`05_lighter_mm/toxicity.py`, `vol_terms`), 20 of the 100 model cells in `artifacts/toxicity_all/report.json` report `usable=true` (rh:NVDA, rh:INTC, rh:XAG and others). Before the fix every cell was `usable=false` because three volatility features were identically zero. `artifacts/toxicity_models_nonrth` was retrained with the fix and re-uploaded to `vps-trade` on 2026-11-29 (`/opt/lighter-mm/artifacts/toxicity_models_nonrth`, previous copy kept as `toxicity_models_nonrth.bak-20261129-204500`). The sibling `artifacts/toxicity_models` (RTH-inclusive) is still pre-fix and is **not** what the deployed scripts use.
4. **`params/ml_params.json` is write-only.** `05_lighter_mm/walkforward.py` produces it and nothing reads it. Do not wire the live loop to it without deciding the schema first.
5. **`05_lighter_mm/run_mm.py` defaults `--tox-models` to `artifacts/toxicity_models`** while the deployed unit points at `artifacts/toxicity_models_nonrth`. They are different training runs; pick deliberately.
6. **Two credentials were committed on `main` and the code half is now fixed.** `kaggle_pipeline/kaggle_trainer_bridge.py` and `scripts/ingest_90d_deep_lake.py` read `KAGGLE_KEY` and `CRYPTOHFTDATA_API_KEY` from the environment with no default, and `.env.example` lists the variable names. **The keys themselves are still in the git history and the repository is public, so they must be revoked at the vendor before they are used.** See `docs/SECURITY-RUNBOOK.md` §3. Do not "fix" this by adding paths to `.gitignore`.
7. **`.gitignore` covers `data/`, `params/`, `artifacts/`, `*.log`, `.env`.** So `params/params.json` and all artifacts are local only and regenerate from `05_lighter_mm/screen.py` and the training pipeline. Committed evidence lives in `05_lighter_mm/measurements/`, `docs/measure/`, `docs/candidates.csv`, `experiments/matrix_backtest/results*/`, `warmup/`, and `docs/dialogue/`.
8. **The trading host is `vps-evoxt`, not `vps-trade`.** `vps-trade` answers `20558 restricted jurisdiction` on every order (it is the machine the 11-28 incident moved away from); `vps-evoxt` trades. The two SSH hosts live in `~/.ssh/config`. The deployed copy at `/opt/lighter-mm` on `vps-evoxt` is **ahead of this repo**: its `run_mm.py` has `--tox-log/--order-log/--fill-log` telemetry that the repo's copy lacks, so diff the host's file before syncing and never overwrite it wholesale.
9. **The 02 live path is not wired to `shared/`.** `02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py` defines its own solver, its own regime classifier, and its own feature vector, and the hand-built inference vector does not match the trained booster's feature list. Do not "fix" that silently.
