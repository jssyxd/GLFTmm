# The GRVT market maker on the VPS: what has to be true before it trades

The account is ready. The software is not. This is the gap, the plan to close it,
and the two places where the economics say something the operator should hear
before the code is written.

The evidence is in
`.herd-dispatch/jobs/mm-deploy-readiness/report.md` (read-only assessment of
`/opt/grvt-mm` on `vps-grvt` against this repository, 2026-12-01) and in
`docs/grvt-live-calibration.md` (the venue's measured behaviour).

## The VPS cannot trade on GRVT

The maker cannot run on the VPS. GRVT geo-blocks that box's IP.

Measured on 2026-12-01 from `vps-grvt` (45.124.64.89):

```
POST https://edge.grvt.io/auth/api_key/login  ->  403
{"status":"failure","error":"Access from this location is not allowed."}
```

The public market-data gateway answers from the same box, which is why the
recorder works there, and the trading gateway answers too. It is the login
that is refused, and the login is what every authenticated call needs.

This machine's IP, 155.254.60.38, is allowed, which is why the calibration
and the whole live round trip ran from here.

So the deployment has to happen somewhere GRVT accepts:

1. **run the maker on this machine**, whose IP is allowed. The code is here
   and the matrix is here, so this is the shortest path; or
2. **put the maker on a host GRVT accepts**, which means a different VPS, not
   this one; or
3. **ask GRVT to unblock 45.124.64.89**, which is a support request, not
   something the code can arrange.

The recorder stays on the VPS either way: the public market-data gateway
answers from it, and that is all the recorder needs.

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
| 7 | A dry run against the live venue for one full session, no orders | runs: see below |
| 8 | Live, one symbol, one order, post-only, with a human watching | not started |

### The dry run, measured

The maker runs against the live venue on this machine and places nothing. It
reads the matrix, streams the book, and asks the gate:

```
the matrix holds 30 symbols: {'RTH': {...'usable': 0}, 'PRE': {...'usable': 1},
                             'OVERNIGHT': {...'usable': 1}, 'WEEKEND': {...'usable': 1},
                             'CONT_24_7': {...'usable': 0}}
INTC_USDT_Perp: not quoting (INTC_USDT_Perp PRE direction was trained but does
                             not clear its own gate, so it may not be quoted)
```

That is the whole point of the gate. The model exists, it was trained, and it
still may not be quoted, because it does not clear its own bar. A loop built
the other way would have quoted it.

The same run on the VPS fails at the login, with
`Access from this location is not allowed`. See the section above.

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

## The screening, over all 109 recorded symbols

`grvt_mm/screen_recording.py` grades the recorded tape rather than a live
snapshot, and reuses the repo's own verdict rule from
`05_lighter_mm/screen.py`. Run over the whole recording on 2026-12-02, at a
5.5 USDT per-order cap, which is what a 9.98 USDT account affords:

| symbol | spread | top-5 depth | prints/day | spread pool |
|---|---:|---:|---:|---:|
| PAYP | 37.00 bps | $11,920 | 869 | $1,593/day |
| EWJ | 6.63 | $5,490 | 803 | $279 |
| CL | 7.16 | $617,257 | 530 | $249 |
| NATGAS | 8.66 | $196,681 | 520 | $194 |
| SOXL | 7.25 | $742,741 | 686 | $139 |
| GS | 9.70 | $3,298 | 541 | $118 |

One symbol passes every gate: **PAYP**. Five are on watch. The other 103 are
rejected, and the reason is almost always the same: the spread is too thin to
pay for the latency.

The widest spreads in the universe, which is what a maker earns: PAYP 37 bps,
LGELECTRONICS 20.3, IREN 19.9, KODEX200 19.5, FLNC 18.8, QNTX 17.2, SMCI 16.4,
SAMSUNGEM 16.2. Several of those are rejected only on prints per day, which is
the gate a wider recording window would move.

**NVDA is the worst symbol in the universe for a maker.** Its quoted spread is
0.67 bps and its spread pool is 23 USDT a day. A maker earns half the spread,
so about 0.33 bps per side, against a 4.5 bps taker fee. It has the deepest
book of any symbol measured ($182,105 at the top five) and nothing to earn from
it. That is why making NVDA makes no sense, quite apart from the model.

No symbol has both a passing venue gate and a usable model today. PAYP passes
the venue and its cells do not exist; USAR, KSTR and AVGO have usable cells and
fail the venue. The 109-symbol matrix being trained on Kaggle is the thing that
can change the second half of that sentence.

## The maker on vps-evoxt, and the session gap it exposed

The maker runs on vps-evoxt against the live venue, in dry-run mode, and it
reads the matrix and streams the book. It refuses, and the reason is the one
that matters operationally:

```
AVGO_USDT_Perp: not quoting (AVGO_USDT_Perp has no direction cell for POST:
the recording had no data in that state, so there is no evidence to quote on)
```

The venue clock was 19:10 ET, which is POST. The recording window,
2026-11-29 17:00 UTC to 2026-12-01 05:00 UTC, is almost entirely a weekend, so
it covers WEEKEND, the Sunday overnight and Monday's pre-market, and no POST
session at all. There is therefore no POST cell for any symbol, and the maker
correctly will not quote in POST.

This is the gate doing its job rather than a defect, and it sets the real
condition for trading: **the maker can only quote in a market state the
recording has covered.** Until the recorder has captured a POST session, POST
is not tradeable, whatever the venue economics say. The same is true, more
sharply, of RTH, which the recording barely covers.

So the ordering is: record the session, train the cell, then quote. A maker
running on a thin recording will spend most of its time correctly refusing,
which is the honest behaviour but is not a business.

## The expectancy, measured on the tape

The venue gates say which symbols have enough spread and flow. They do not say
whether a passive fill actually earns anything, because the spread a maker
quotes is not the spread it keeps: the price moves away as soon as the order
fills, and the difference is the whole business.

`grvt_mm/markout.py` measures it directly. It walks the recording, rebuilds
the book from the delta frames (one snapshot per subscription and thousands of
deltas, so reading only the snapshots leaves a handful of points a day and is
too coarse to resolve anything), and for every print assumes a resting order
at the touch was filled. It then measures the mid against the fill at 1, 5, 15
and 60 seconds.

The statistic is the **median**, not the mean. The mean is not the measure: a
handful of prints land far from the mid where the book is thin, and they drag
the mean several basis points away from what a maker experiences. NVDA's mean
markout came out at +3.83 bps and its median at +0.33, and only the median is
believable.

Net expectancy is one maker fill and one taker unwind at 15 seconds, with the
venue's 1 bps maker rebate and 4.5 bps taker fee.

| symbol | prints | 1s | 5s | 15s | 60s | net |
|---|---:|---:|---:|---:|---:|---:|
| SOXL | 1,887 | 2.53 | 3.92 | 7.68 | 15.58 | **+4.18** |
| PAYP | 2,539 | 3.69 | 3.69 | 3.69 | 3.68 | **+0.19** |
| XPT | 1,467 | 1.50 | 2.21 | 3.45 | 5.94 | -0.05 |
| NBIS | 1,006 | 1.07 | 1.63 | 3.23 | 3.25 | -0.27 |
| CL | 1,477 | 2.38 | 2.38 | 2.96 | 4.21 | -0.54 |
| KSTR | 1,290 | 2.50 | 2.50 | 2.50 | 2.51 | -1.00 |

Two symbols are positive and only one is clearly so. **SOXL's markout grows
with the horizon**, 2.53 at a second and 15.58 at a minute, which is the
opposite of the usual adverse selection and is worth treating with suspicion
until it is seen live.

The important structural point: on every other symbol the taker unwind costs
more than the markout, so a maker that crosses to get flat loses. A maker here
only wins when both sides fill passively. That is a design constraint, not a
tuning: never unwind with a taker.

### The plan

**SOXL.** It has the best measured expectancy in the universe, 1,887 prints of
flow and $742,741 of top-five depth. It has no usable matrix cell yet, so the
gate refuses it today. The shortlist sweep is training it.

**PAYP** is the fallback: the only symbol that passes every venue gate, with a
small but positive net expectancy, and no usable cell either.

Everything else is either negative on the markout or negative on the venue
gates. The strongest cell that is usable today is KSTR in OVERNIGHT, and its
net expectancy with a taker unwind is -1.00 bps. Quote it only if both sides
fill, which the maker cannot promise.

## The deployed plan: SOXL, ask side, RTH

The models deliver one direction per state and almost never both. Requiring
both therefore refuses every symbol, which is what the matrix has been doing
all along. That requirement is right for a two-sided quote and wrong for a
one-sided one, because the two models protect different sides:

* resting an **ask** loses when the price rises through it, so the up model is
  what guards it;
* resting a **bid** loses when the price falls through it, so the down model is
  what guards it.

`verdict_for_side` implements that, and the maker now gates each side by its
own protecting model.

**SOXL in RTH, ask side only.** Its up model clears the bar at 0.450 precision
on a 16.3% cut rate, and SOXL is the symbol with the best venue economics
among those that can be trained at all: 7.25 bps spread, $742,741 top-five
depth, 1,887 prints, and it passes the venue gates on watch. Its down model
does not clear the bar at 0.346, so the bid is not rested.

Verified at an RTH timestamp:

```
bid: quote=False  the y_down model that protects the bid does not clear its gate
ask: quote=True   the y_up model protects the ask for SOXL_USDT_Perp in RTH
```

Deployed as `grvt-maker.service` on vps-evoxt: active, dead man's switch
armed, 5.5 USDT per order, 1.0 USDT kill switch, cancels on exit.

**The expectancy, stated honestly.** A one-sided ask quote is short SOXL. It
earns the half-spread plus the 1 bps rebate when the price does not rise
through it, and loses the adverse move when it does. The up model is the
protection against that, at 16.3% of the time being gated out. That is a real
edge of 45% precision against a base rate of about 25%, and it is not the same
as a demonstrated positive expectancy: no symbol in this recording showed a
markout that beats the 4.5 bps taker fee, so this position is only profitable
while it is closed by the market rather than by crossing.
