# The GRVT market maker on the VPS: what has to be true before it trades

The account is ready. The software is not. This is the gap, the plan to close it,
and the two places where the economics say something the operator should hear
before the code is written.

The evidence is in
`.herd-dispatch/jobs/mm-deploy-readiness/report.md` (read-only assessment of
`/opt/grvt-mm` on `vps-grvt` against this repository, 2026-12-01) and in
`docs/grvt-live-calibration.md` (the venue's measured behaviour).

## The state of the account

The operator moved the funds from the funding account to the trading sub
account `1412642921960760`. It holds 9.9765 USDC. A full order round trip was
run against prod with both API keys: a post-only limit order rested and was
cancelled by its venue order id, a marketable order filled, the position it
opened was closed, and the account ended flat with no open orders. The round
trip cost 0.014 USDC.

So the venue, the credentials and the signing all work. What does not exist is
the program.

## Three gaps, each fatal on its own

**There is no GRVT market maker.** `05_lighter_mm/run_mm.py` is the live maker
loop, and it is hard-wired to Lighter: its venue table has exactly two entries,
`rh` and `mainnet`, both Lighter, and `--venue` is `choices=list(VENUES)`, so
`--venue grvt` is rejected by argparse before anything runs.

**Nothing reads the matrix.** The loop reads `artifacts/<venue>/<SYM>/metrics.json`,
one pooled model per symbol, with no market-state dimension. The matrix
produces cells keyed by (symbol, market state, kind, horizon), and nothing in
the repository consumed them. `docs/grvt-model-matrix-design.md` says so
outright.

**No Python code can place a GRVT order.** The only component that can is the
Rust NautilusTrader adapter, which is an `rlib` with no Python bindings and no
pyo3 registration. The official Python SDK is in
`grvt-refs/grvt-sdk-python` and has the signer, the REST calls and the streams.

## The trap that decides how the consumer must behave

The existing loop's fallback is the unsafe one. A missing model makes
`predict()` return `(0, 0)`, `0 < 0.9` passes, and the symbol is quoted with
no gate at all. A symbol with no evidence would be quoted.

`GLFTmm/05_lighter_mm/matrix_gate.py` is the opposite, and is the piece that
has to sit between the matrix and the quoting loop. It answers, for a symbol at
a moment, whether it may be quoted and why. The reasons are always named: the
symbol is not in the matrix, it has no cell for this market state, the cell was
not trained, or the cell was trained and does not clear its own gate.

A trained cell and a usable cell are different things. Only a usable one may
quote.

## The plan

Path A. The box is a 2-core Python machine with `uv` and Python 3.12 already
installed, and the recorder, the screener and the trainer all run there. The
Rust path would mean building the NautilusTrader workspace on that box and
writing the strategy in Rust.

| # | step | state |
|---|---|---|
| 1 | `grvt_mm/grvt_live.py`: a GRVT client with the signer, the instrument registry, the book and print streams, the post-only order path, cancel by the real venue order id, and the venue's dead man's switch | building |
| 2 | `GLFTmm/05_lighter_mm/matrix_gate.py`: the gate above | done, 11 tests pass |
| 3 | A GRVT quoting loop that reads the gate, sizes to the venue's minimum notional, and never quotes when the gate says no | not started |
| 4 | The matrix trained over the 109 recorded symbols, with the cells' `usable` flags | running |
| 5 | A unit plus a watchdog that cancels resting orders and flattens on exit | not started |
| 6 | The credentials installed on the VPS as a mode-600 file, never on a command line | operator action |
| 7 | A dry run against the live venue for one full session, no orders | not started |
| 8 | Live, one symbol, one order, post-only, with a human watching | not started |

The two venue traps that the Rust adapter found, and that the Python path must
not repeat, are in `docs/grvt-live-calibration.md`: the create-order answer
carries the placeholder order id `0x00`, and the book selector takes a rate
and nothing else.

## What the economics say

Two facts, both measured, both uncomfortable.

**The account is smaller than the strategy.** The venue's minimum legal order
on `PAYP_USDT_Perp` is 5.13 USDT of notional. The parameters the loop ships
with quote 12.02 USDT per side, so 24 USDT two-sided, against 9.98 USDT of
equity, with `q_max_usd` set to 200. One fill puts 120% of the account into
one position. The hard 10.0 USDT notional floor in `params.quote_pair` has to
go, and the sizing has to be re-derived from the real balance.

**The edge is thinner than the noise at this size.** A maker earns -1 bps on
the RWA book until 2026-12-21, a taker pays 4.5 bps, and the quote
half-spread is 14.8 bps on `PAYP`, so roughly 0.018 USDT per 12 USDT fill,
before adverse selection and before the 0.0054 USDT a single taker cross
costs. On 10 USDT of equity one bad fill is a material fraction of the
account.

That does not argue against building it. It argues for the order of steps
above: dry run first, then one symbol, one order, post-only, with a kill
switch and a human watching. The operator has said they accept the total loss
of the account. The loss is bounded by 9.98 USDT either way; what the care
buys is that the program is not losing it to a gate that is silently off.

## The state of the VPS tree

The code on the VPS is an unmanaged file copy. There is no `git` binary on the
box, the deployed `run_mm.py` is an older revision than the local one, the
deployed recorder unit carries an edit (`--shards 3`) that is tracked nowhere,
the deployed `grvt_mm/README.md` documents a trade selector the shipped code
does not use, and `candidates.txt` and `paid_mode_universe.txt` are the same
file, which the repo's own deploy README warns against.

Before the program trades, the VPS tree needs to become reproducible from the
repository. Otherwise the next drift is invisible, and this time it is
trading real money.
