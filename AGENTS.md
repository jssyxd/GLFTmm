# Repository Guidelines

Single-operator HFT market-making repo (Chinese comments, English identifiers). It is **research + one live daemon**, not a library: the hot path is `02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py`, everything else feeds it (features, pricing math, regime classification) or evaluates it (backtest matrix, audit reports).

Branch layout matters: `main` = all venue lines together (01/02/03/05 + shared). Each venue also has its own branch that carries **only** that venue's code: `hyperliquid` (02), `okx` (01 + experiments), `lrh` (Lighter-on-Robinhood), `lighter` (Lighter mainnet). Do not assume files exist on all branches.

## Project Overview

- **Purpose**: quote both sides of a thin order book, earn half-spread, survive adverse selection. Three theoretical pillars:
  1. Stationary GLFT (Guéant–Tapia–Manziadi) pricing instead of Avellaneda–Stoikov, because perps have no expiry (an `(T-t)` term decays to zero at the position limit and stops defending).
  2. Fee-endogenous spread hurdle — fees enter the quote as a hard lower bound, never as a post-hoc deduction.
  3. Toxicity defense in layers: LightGBM adverse-selection gate (pre-event) → VPIN fuse (in-event) → 5 s one-sided fill cooldown → inventory hard box.
- **Business lines**: `01_crypto_altcoin_perp_mm` (CEX perps: OKX WOO/CORE/CHZ/LTC), `02_rwa_tokenized_equity_mm` (tokenized-equity perps: Hyperliquid HIP-3 `xyz:SNDK`, `xyz:NVDA`, `xyz:MU`, `xyz:SKHY`), `03_dex_concentrated_lp_mm` (Uniswap-V3-style range LP + delta hedge, math only), `05_lighter_mm` (Lighter + Lighter-on-Robinhood: recorder, market screen, per-symbol toxicity models, 300 ms-latency backtest, dry-run loop).
- **Reality check before trusting README.md**: README describes far more than the repo contains. `01_*/core/`, `01_*/backtest/`, `03_*/core/`, `03_*/backtest/`, `shared/data_lake_client/` do **not** exist. The only *live-verified* daemon is the Hyperliquid one; `05_lighter_mm/run_mm.py` is dry-run only (its `LighterSdkSigner` path is unverified, and production execution should use the official Nautilus `LIGHTER`/`LIGHTER_ROBINHOOD` adapter).

## Architecture & Data Flow

```
market data ──► features ──► pricing ──► gates ──► orders ──► inventory
 (WS l2Book)   (OFI, vol)   (GLFT)     (regime/   (ALO      (polled
                                        toxic/     post-only) REST)
                                        cooldown)
```

Layers, in dependency order:

1. **Data lake** (`scripts/ingest_*.py` → `W:\database\01_raw_lake\<exchange>\<symbol>\<dtype>\YYYY-MM\*.parquet`, audited by `scripts/verify_lake_governance.py` into `manifest_governance.json`). Governance contract: Left-Open/Right-Close timestamps, monotonic time, `APPROVED_FOR_RESEARCH` tag required before a dataset may be backtested.
2. **Causal features** — `shared/toxic_gate/causal_features.py`: rolling OFI over 50 trades, rolling log-return vol, and the label `is_toxic_flow = |fwd 10-tick return| > 5 bps`. Forbidden here: `bfill()`, any use of the current/future row.
3. **Pricing kernel** — `shared/glft_engine/glft_solver.py::StationaryGLFTEngine`: reservation price `micro - q·γ·σ²·λ_inv·P` with `λ_inv` stepping 1→3→8 at 60%/80% of `q_max`; optimal half-spreads; fee hurdle `max(min_spread_bps/2, fee_maker_bps*2.0)`.
4. **Defense** — `shared/sentinel/market_regime_sentinel.py` (returns `HEALTHY_MM` / `EXPAND_SPREAD` / `HALT_TOXIC` / `DEPTH_INSUFFICIENT` plus a dynamic `recommended_min_spread_bps`), `01_*/models/vpin_gate.py` (`VPINCalculator`, 50 buckets, 0.70 fuse; `DefensiveCooldownManager`, 5 s), `02_*/regime/regime_classifier.py` (ET session → regime 0/1/2, Monday 09:15–09:30 gap-defence window).
5. **Execution** — `hyperliquid_sndk_live.py`: two daemon threads each running their own `asyncio.run()` (channel 1 public `l2Book fast=True`, channel 2 private `userFills`), shared state behind `threading.Lock`, synchronous 1 s main loop that re-reads account state and open orders through REST (`urllib`), places 100 % post-only `Alo` orders, cancels on `>= 8.5 bps` mid jump, cuts the toxic side, keeps 1-tick queue priority.
6. **Research** — `experiments/matrix_backtest/`: `matrix_engine.py` runs 4 strategies (`PURE_AS`, `PURE_GLFT`, `AS_GLFT_HYBRID`, `DEFENSIVE_GLFT_MATRIX`) with a strict rule: quote at tick `i`, fill only against tick `i+1`. `run_all_assets_benchmark.py` does 60/40 IS/OOS and writes `results_all_assets/*.csv` + `all_assets_matrix_summary.json`.

## Key Directories

| Path | Purpose |
|---|---|
| `01_crypto_altcoin_perp_mm/models/` | `vpin_gate.py` only — VPIN fuse + 5 s cooldown. No engine, no backtest. |
| `02_rwa_tokenized_equity_mm/core/` | The live daemon (`hyperliquid_sndk_live.py`), the offline observer (`micro_optimizer.py`), the API-quota guard (`hyperliquid_quota_guard.py`), systemd units. |
| `02_rwa_tokenized_equity_mm/models/` | `lgbm_toxicity_gate_SNDK.txt` (LightGBM text dump, real artifact). |
| `02_rwa_tokenized_equity_mm/regime/` | US-session state machine used by the live loop. |
| `02_rwa_tokenized_equity_mm/backtest/` | `sndk_real_fills_20261102.csv` — 247 real fills, 159 minutes, the only real accounting evidence in the repo. |
| `03_dex_concentrated_lp_mm/hedging/` | Tick-range + delta-hedge math. Not wired to anything. |
| `shared/` | `glft_engine`, `toxic_gate`, `sentinel`, `aggregator` (1 s snapshot compression for retraining exports). |
| `experiments/matrix_backtest/` | Backtest engine, benchmark runners, committed OOS outputs. |
| `audit_reports/` | 3 signed inspector reports (causality, fee stress, overfitting) — the project's QA gate. |
| `kaggle_pipeline/` | Kaggle CPU kernel bridge + offline `A`/`k` calibration. |
| `scripts/` | Data-lake ingestion and governance audit. |
| `05_lighter_mm/` | Lighter research/execution skeleton: `lighter_client` (REST+WS, `BookKeeper` frame merge), `book_replay` (offline frame merge + data health), `recorder`, `screen`, `features`, `trainer`, `backtest`, `run_mm`, `signer`. |

## Development Commands

```bash
# tests (only requirement: pytest; stdlib only inside the tested modules)
python -m pytest -q                 # 16 passed, ~1 s

# live daemon (VPS shape: /opt/nautilus_cluster/venv/bin/python)
export HL_AGENT_PRIVATE_KEY=...     # never inline a key
python 02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py

# systemd
systemctl restart hyperliquid-sndk.service hyperliquid-optimizer.service

# Lighter pipeline (data/ and params/ are gitignored scratch; uv injects deps, no requirements.txt)
uv run --with websockets python 05_lighter_mm/recorder.py --venue rh --symbols INTC,USO --minutes 60
python 05_lighter_mm/book_replay.py --root data/raw --venue rh     # frames/snapshots/crossed/dropped
uv run --with numpy python 05_lighter_mm/screen.py --venues rh,mainnet --recordings data/raw

# research (Windows/WSL only: hardcodes W:\database and W:\GLFTmm)
python scripts/ingest_90d_deep_lake.py
python scripts/verify_lake_governance.py
python experiments/matrix_backtest/run_all_assets_benchmark.py
```

There is **no** `requirements.txt`, `pyproject.toml`, Dockerfile, Makefile, linter config, formatter config, or CI. Third-party imports actually used: `numpy`, `pandas`, `pyarrow` (via pandas), `lightgbm`, `websockets`, `pytz`, `eth_account`, `hyperliquid`, `pytest`. Verified local Python is 3.14.8; README claims 3.10+.

## Code Conventions & Common Patterns

- **Names**: `snake_case` functions/modules, `CapWords` classes, `UPPER_SNAKE` module constants, dataclasses for config (`GuardConfig`), `Enum` for state machines (`RefillState`).
- **Units**: bps everywhere in strategy code; convert to price with `* 1e-4`. Exchange order math uses `Decimal` (`hyperliquid_quota_guard.py`); signal math uses `numpy`/`float`.
- **Layout per business line**: `core/` live engines, `models/` gates + artifacts, `regime/` session machines, `backtest/` evidence. Shared math lives in `shared/<component>/`.
- **Error handling**: per-iteration `try/except Exception` with `logger.error` and a neutral default (`return 0.0`, `return []`, `return False`); loops continue; sockets reconnect after `await asyncio.sleep(2)`. Nothing raises to the caller on the hot path. Failures degrade, never crash — which means **silent gate failure is the default failure mode** (e.g. model load except → `lgb_model = None` → toxicity always 0.0).
- **Async pattern**: `asyncio.run()` inside `threading.Thread(daemon=True)`, one thread per data channel, shared state guarded by `threading.Lock`; the decision loop itself is sync with `time.sleep(1)` and blocking REST calls. Do not mix new `async` code into the sync loop without restructuring.
- **State**: instance attributes on the bot object; no event bus, no actor framework (NautilusTrader is aspirational — not imported anywhere).
- **Paths**: `/opt/nautilus_cluster/...` for runtime artifacts, `W:\...` for the lake. Both are deployment-specific; keep them out of `shared/`.
- **Secrets**: env-only (`HL_AGENT_PRIVATE_KEY`, `OKX_API_KEY`, `OKX_SECRET_KEY`, `OKX_PASSPHRASE`) per `SECURITY.md`. Two live keys are still committed in `main` — see caveats below.

## Important Files

| File | Why it matters |
|---|---|
| `02_rwa_tokenized_equity_mm/core/hyperliquid_sndk_live.py` | The only executable strategy. All live tuning (`MAKER_FEE_BPS=1.5`, `MIN_SPREAD_BPS=8.0`, `Q_MAX=0.05`, `ORDER_NOTIONAL_USD=11.8`, 8.5 bps kill, 0.60 toxic threshold) lives in module constants at lines 45–57. |
| `shared/glft_engine/glft_solver.py` | Pricing truth. `compute_reservation_price`, `compute_optimal_spreads`. |
| `shared/toxic_gate/causal_features.py` | Feature + label definition; the anti-lookahead contract. |
| `shared/sentinel/market_regime_sentinel.py` | Dynamic spread hurdle formula `max(base, 2.5·fees + α·vol + β·toxic)` and the 4-state gate. |
| `02_rwa_tokenized_equity_mm/models/lgbm_toxicity_gate_SNDK.txt` | 30 trees × 7 leaves, 4 features `px_rel sz vol_10 side_buy`, `binary sigmoid`. |
| `experiments/matrix_backtest/matrix_engine.py` | Fill semantics (i quotes / i+1 fills) that every audit depends on. |
| `audit_reports/*.md` | What the project claims to have proven; cite these rather than re-deriving. |
| `CHANGELOG.md` | P0–P4 history incl. the "model was online but not loaded" incident. |

## Runtime/Tooling Preferences

- Python 3.10+ (venv per host); `lightgbm` needed only for the live gate, `pandas`/`numpy` for research, `pytest` for everything.
- Model artifacts are plain-text LightGBM boosters loaded with `lgb.Booster(model_file=...)`, not pickled — keep them diffable.
- Windows/WSL is the research environment (`W:\database`, `sys.path.insert(0, r"W:\GLFTmm")` in both benchmark entry points); Linux/systemd is the trading environment. Porting to Linux research requires replacing those two path constants — there is no config indirection.
- Live host layout is duplicated from repo to `/opt/nautilus_cluster/` and **not** synced automatically: the repo copy of the model is `02_.../models/`, the live path is `/opt/nautilus_cluster/models_v2/`. Editing the repo model does nothing until copied.

## Testing & QA

- Framework: `pytest`, 8 tests, no fixtures/deps beyond stdlib + pytest. Coverage: fee floor computation, 4 regime states, depth/toxicity halts, 1 s aggregator, Kaggle bridge metadata + offline calibration.
- **Untested**: `glft_solver` numeric output, `vpin_gate`, `matrix_engine` fills, `hyperliquid_sndk_live` inference path, `hyperliquid_quota_guard` watchdogs. Changing pricing math or the live loop has no safety net — validate with the backtest matrix or a paper run.
- QA gates that do exist:
  - Anti-lookahead: quote at `i`, fill at `i+1`; no `bfill`; enforced by `audit_reports/OMP_INSPECTOR_01_CAUSALITY_REPORT.md`.
  - Fee endogeneity: quote must clear `2.5 ×` round-trip fee or it is not placed (`OMP_INSPECTOR_02`).
  - Overfitting: 500× block bootstrap on CORE before accepting a parameter; a change that cannot beat OOS is recorded as "没有改进/过拟合" and **rejected**, not shipped.
- Backtest result directories are committed intentionally (`experiments/matrix_backtest/results*`); treat them as golden evidence, not scratch output.

## Caveats for Automated Edits

1. **Verify the claim against code.** README/CHANGELOG describe features that are absent (no Lighter adapter, no VPIN in the live loop, no trainer that produces `lgbm_toxicity_gate_SNDK.txt`, no NautilusTrader).
2. **Live model feature vector is hand-built and out of distribution**: `predict_toxicity()` feeds `[px_rel, 0.010, sigma, side_buy]` while the booster was trained with `sz` constant (`feature_infos` = `none`). Any change to features must be mirrored in the trained artifact.
3. **The label is direction-agnostic** (`|future_ret| > 5 bps`) although the live loop treats the output as `P(toxic_down)` / `P(toxic_up)` per side. Do not assume the sign of the prediction means direction.
4. **Committed live credentials** still exist on `main`: `kaggle_pipeline/kaggle_trainer_bridge.py` (Kaggle key) and `scripts/ingest_90d_deep_lake.py` (CryptoHFTData key). Rotate, then replace with env reads — do not "fix" by adding them to `.gitignore`.
5. **A Lighter WS book frame is not a book.** `subscribed/order_book` is the full book; `update/order_book` carries only changed levels with ABSOLUTE sizes (`0` = removed). Always merge through `lighter_client.BookKeeper` / `book_replay.iter_books()`; reading `b[0][0]` off a delta frame inflates the measured spread 2-4x (that mistake invalidated the first ANALYSIS numbers and its 21 models).
6. **Fees are 0 on Lighter venues**, so `fee_maker_bps*2.0` collapses to 0 and the spread floor degenerates to `min_spread_bps/2`; adding a venue means adding an explicit latency-risk term, not just reusing `MIN_SPREAD_BPS`.
