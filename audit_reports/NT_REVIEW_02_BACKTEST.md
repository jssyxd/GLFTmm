# Adversarial re-audit — `05_lighter_mm/nt_backtest.py` (post-rewrite)

> **归档说明（2026-11-29）**：本报告是一份**审计记录**，不是可复现脚本的说明书。
> 它引用的探针脚本 `artifacts/verify/probe_v2_f1.py`、`probe_v2_latency.py`、
> 快照 `artifacts/verify/nt_backtest_audited_cd9c.py` 与结果目录 `nt_results_final/`、
> `nt_catalog_final/` 是一次性产物，已从工作树删除（结论已并入本文件）。
> 仍然保留的探针：`artifacts/verify/probe_v2_run.py`、`artifacts/verify/probe_v2_metrics.py`、
> `artifacts/verify/probe_exec.py`。
> 下文引用这些脚本名时，指的是**当时的运行**，不是当前仓库里可执行的文件。

Audited revision: `05_lighter_mm/nt_backtest.py`, **863 lines**,
`sha256 cd9c231ce8bc331391afb81987789ffbb83cd9fe9ba3cf1baf761678d158be4b`,
mtime `2026-11-27 11:07:06 +0800`. Snapshot kept at
`artifacts/verify/nt_backtest_audited_cd9c.py`. All line numbers below refer to it.

The file was edited twice while this audit ran (797 lines → 863 at 11:01:38, then a
`fill_metrics` signature cleanup at 11:07:06). Every experiment that produced a verdict
was re-run on `cd9c…`; the mandated run was re-executed on it and reproduced the earlier
numbers exactly, so the edits in flight were cosmetic.

Engine: NautilusTrader 1.231.0. Params: `/tmp/params_frozen_1021.json` (`rh:INTC`,
`q_max_usd 200`, `half_floor_bps 2.89`). Recordings: `data/raw/rh/INTC/`.

### Commands

```
uv run --with nautilus_trader python 05_lighter_mm/nt_backtest.py --self-test
uv run --with nautilus_trader --with pandas --with pyarrow python 05_lighter_mm/nt_backtest.py \
    --symbol INTC --modes post_only,taker --sessions rth --params /tmp/params_frozen_1021.json \
    --catalog artifacts/verify/nt_catalog_final --out artifacts/verify/nt_results_final
uv run --with nautilus_trader --with pandas --with pyarrow python artifacts/verify/probe_v2_run.py --mode post_only
uv run --with nautilus_trader --with pandas --with pyarrow python artifacts/verify/probe_v2_run.py --mode taker
uv run --with nautilus_trader python artifacts/verify/probe_v2_f1.py
uv run --with nautilus_trader python artifacts/verify/probe_v2_latency.py
python artifacts/verify/probe_v2_metrics.py
```

All writes are inside `artifacts/verify/` (`nt_results_final/`, `*_v2*.out`, `*.log`).
`probe_v2_run.py` subclasses the class returned by the product's own `make_strategy()` and
wraps `fill_metrics`/`queue_filter`; the base handlers still run, nothing in product code is
replaced.

### Headline of the mandated run (post_only, rth)

```
placed 1620  cancels 1521  rejects 3  fills_nt 549  fill_taker 0
queue_dropped 527  queue_resized 0  queue_unknown_level 40  kept 22
raw      fills 549  gross -0.80  markout5 -1.85 (n=545)  net -2.66  total_usd -1.6342
filtered fills  22  gross  1.31  markout5 -2.18 (n=22)   net -0.87  total_usd  0.1444
taker    fills 274  gross -2.48  markout5 -2.64 (n=271)  net -5.12  total_usd -0.4170
```

The engine's own account PnL for post_only is **−1.6318 USD**, matching the raw
(unfiltered) `total_usd` −1.6342 to 0.0024 USD. The old "+0.80 USD / 12.8 bps" headline is
gone; the honest per-fill number for the queue-filtered set is negative.

---

## Verdict table

| Item | Old | Verdict | Note |
|---|---|---|---|
| F1 order orphaning | P0 | **FIXED** | max 2 open over 175,772 frames; 0 untracked accepted orders |
| F2 residual-mark PnL | P0 | **FIXED** | `total_usd` now coherent accounting of the kept fills, and no longer the headline |
| F3 self-test "queue-aware" | P1 | **FIXED** | docstring and assertion now state NT has *no* queue |
| F4 latency quantisation | P1 | **FIXED** | 250/250 ms on a 50 ms tape (242/242 real); documented; loop race gone |
| F5 queue-filter logic | P1 | **FIXED** (specified 3 defects) / P2 residual | aggressor, strict-through, per-order all pass; queue still measured at placement |
| F6 markout truncation | P1 | **FIXED** | fills without a book ≥ ts+3.5 s excluded (count implicit) |
| F7 per-fill net decomposition | P2 | **NOT FIXED — now P1** | `net = gross + markout` double counts the spread capture |
| F8 stale-book fills | P2 | **FIXED** | >25 bps fills dropped and counted |
| F9 catalog reuse | P2 | **FIXED** (in practice) | engine never reads the catalog; it is write-only |
| F10 dead `--mode/--session` | P3 | **FIXED** | `--mode taker --session rth` produced exactly 1 run |
| F11 fees | P3 | **FIXED** | fees applied (1e-6/order) and subtracted in `total_usd` |
| F12 not the repo kernel | P2 | **FIXED** | now `P.quote_pair` (skew + session + touch clamp), same as `backtest.py` |
| F13 cancel rejections | P3 | **NOT FIXED** | 112 `OrderCancelRejected` events unreported; `cancels` overcounts |
| F14 look-ahead | — | **FIXED/unchanged** | no future data in the decision path; two known evaluation caveats remain |

No REGRESSED items. New P3 defects introduced by the rewrite are listed after the F-items.

---

## P1 that remains (repro first)

### P1 — `net_after_markout_bps` double counts the spread capture (F7)

`nt_backtest.py:468-470,487`:

```
gross = sign*(m0 - px)        # capture at the fill instant, vs OUR price
mark  = sign*(m1 - px)        # 5 s mid, also vs OUR price
net   = mean(gross) + mean(mark)
```

Both terms are measured from the fill price, so the sum is
`2*(m0-px) + (m1-m0)`, not the edge of a fill held to the horizon. The docstring's
"the honest per-fill edge" (`:17`) is therefore wrong by exactly `mean(gross)`.

Repro (no NT needed; crafted set from `probe_v2_metrics.py`):

```
[F2 arithmetic] fills=2  gross=11.0  markout=11.0  net=22.0
     buy 99.99 / sell 100.21 at mid 100, mid 101 at +5 s
     exit-at-mark edge per fill = +11.0 bps; reported net = 22.0 bps
```

Real runs (instrumented, exact means, `artifacts/verify/probe_v2_run.out`):

```
post_only: mean gross  1.314513 + mean markout -2.184920 = -0.870408   (reported -0.87)
           per-fill exit-at-horizon edge  mean(m1-px) = -2.1849 bps
taker:     mean gross -2.477639 + mean markout -2.639373 = -5.117012   (reported -5.12)
           per-fill exit-at-horizon edge  mean(m1-px) = -2.6394 bps (271 fills) / -2.6533 (274)
```

So the maker headline (−0.87) is 1.3 bps too favourable, and the taker cost baseline
(−5.12) is 2.5 bps too expensive. Fix: either store `mark = sign*(m1-m0)` (drift from the
fill-time mid) and keep the sum, or set `net = mean(mark)` with the current definitions.
Also, when `markout_n < fills` the two means have different denominators (taker: 274 vs
271), so `net` is not the mean over any one fill set.

---

## F1 (was P0) — order orphaning: **FIXED**

`_manage` (`:251-278`) now returns whenever the leg's order is not `is_closed` (`:255-263`)
and only places after the old order is closed (`:264-278`). `is_closed` is True for
CANCELED/EXPIRED/FILLED/REJECTED/DENIED, so SUBMITTED and PENDING_CANCEL can never be
replaced.

Evidence 1 — real post_only run, event-instrumented (`probe_v2_run.out`):

```
submitted=1620 accepted=1617 rejected=3 denied=0
canceled_events_orders=1114 filled_orders=520 cancel_rejected_orders=112
accepted_without_terminal_event=1
tracked_open_at_end={'buy': 'O-…-1620', 'sell': None}  untracked_accepted_open=[]
max_open_orders(per frame)=2  frames=175772  open_hist={0: 8323, 1: 37496, 2: 129953}
max_abs_inventory_units=2.0051  max_inv_usd=104.43  (q_max_usd=200)
```

Accounting: 1096 cancel-only + 502 fill-only + 18 partial-fill-then-cancel + 1 resting
tracked order = 1617 accepted. **Every accepted order was cancelled or filled, except the
single order still resting (tracked) at the end.** Max simultaneous open = **2**.

Evidence 2 — the old F1 repro, real strategy class, constant 100.00/100.10, 6 s, 50 ms
frames, no trades (`probe_v2_f1.py`):

```
[constant book, no trades, 6 s] books=120 deltas=241 frames_observed=241
  placed=2 cancel_requests=2 rejects=0 fills=0
  max_simultaneous_open=2 open_hist={0: 12, 2: 229}
  status_counts={'PENDING_CANCEL': 2}
  open_at_end=[…-1, …-2] tracked_at_end=[…-1, …-2]
  accepted=2 accepted_not_closed_at_stop=2 untracked_accepted_open=[]
```

Old behaviour on the same construction: 20 placements in 3 s, 18 open, duplicate prices.
The `cancel_requests=2` are the `on_stop()` cancels; no in-run cancels are correct for a
book that never moves.

Evidence 3 — drifting book (2 ticks / 300 ms, 8 s): `placed=4`, `max_simultaneous_open=2`,
`status_counts={'CANCELED': 2, 'PENDING_CANCEL': 2}`, `untracked_accepted_open=[]`.

Knock-on risk limit: resting exposure ≤ 2 orders × ~12 USD; peak |inventory| 104.43 USD
against `q_max_usd = 200`. The old 22 % overrun is gone for this run (no forced unwind
exists — a fill can still push inventory past `q_max` until the next relative quote; it did
not happen here).

Residual P3: no cancel on session close (see "New defects").

## F2 (was P0) — PnL construction: **FIXED**

`fill_metrics` (`:449-498`) computes cash/inventory/fees from the **kept** fills and marks
the residual at the last mid (`:472-481`, `:495`). This is coherent, and the module
docstring now says explicitly that `total_usd` is accounting, not edge (`:12-16`).

Exact arithmetic on the real post_only run (recomputed from the 22 kept fills,
`probe_v2_run.out`):

```
fills=22  cash=8.820856  inv=-0.166200  last_mid=52.2050
inv*last_mid=-8.676471  fees=0.00002200 (= 22 orders × 1e-6)
cash + inv*mid - fees = 0.144363      reported total_usd = 0.1444  (rounded from the unrounded expr)
reported: cash 8.8209, mtm -8.6765, fees 2.2e-05  -> 0.144378 (component rounding only)
mean gross (n=22)=1.314513  mean markout (n=22)=-2.184920  sum=-0.870408  reported net=-0.87
```

Taker (`probe_v2_run_taker.log`): `cash -72.757191 + inv 1.3857×52.205 (72.340469) −
fees 0.000266 = -0.416988`, reported `-0.417`. Fees are 266 µUSDG for 266 filled orders
(NT's `FixedFeeModel` defaults to `charge_commission_once=True` — per order, not per
fill), and the engine's own report agrees (`Commissions: -0.00052` = 520 filled orders).

The residual short (−0.1662 units) is still marked in `total_usd` — that is the old F2
quantity — but it is no longer the headline and the docstring warns against quoting it
alone. Zero-fill runs return `{"fills": 0}` (`:451-452`), not a fake 0.0 total.

Caveat carried into F6/F7: the gross and markout means can have different denominators
when the 5 s horizon is missing (taker 274 vs 271).

## F3 (was P1) — self-test and "queue-aware fills": **FIXED**

The docstring now states the opposite of the old claim: "What NautilusTrader does NOT
model: the FIFO queue … Its fill rule is 'a print at or through our price fills us'"
(`:6-10`). `self_test()` pins exactly that: the assertion is named
`nt_fills_at_touch_with_no_queue` (`:720,731`), plus `no_fill_one_tick_lower` (`:721`).

```
$ uv run --with nautilus_trader python 05_lighter_mm/nt_backtest.py --self-test
  ('book', 100.0, 100.1)
  ('reject', 'cross', 298)
  ('accepted', 'touch', 298)
  ('accepted', 'deep', 298)
  ('fill', 'touch', 100.0, 'maker')
  ('canceled', 'deep', 600)
book=True post_only_reject=True nt_fills_at_touch_with_no_queue=True
no_fill_one_tick_lower=True insert_delay_ms=298 cancel_delay_ms=600 latency_ok=True
EXIT=0
```

The test now runs with a 200 ms insert, so the post-only rejection happens at **arrival**
(t+298 ms) and the fill is at t+298 ms — the arrival-after-delay path is exercised, unlike
the old 0-latency self-test.

Residual P3: `ok_latency` accepts 190–600 ms insert and 190–800 ms cancel (`:727-728`), so
298/600 passes; it does not pin the 200 ms + frame behaviour.

## F4 (was P1) — latency: **FIXED** (behaviour unchanged, now measured and documented)

`LatencyModel(base_latency_nanos=1_000_000, insert=ins, update=cancel=can)` (`:556-559`).
A 50 ms-frame synthetic tape (`probe_v2_latency.py`):

| insert / cancel setting | decision→accepted | cancel sent→canceled |
|---|---|---|
| 200 / 200 ms | **250 ms** | **250 ms** |
| 200 / 0 ms | 250 ms | 50 ms |
| 0 / 200 ms | 50 ms | 250 ms |
| 0 / 0 ms | 50 ms | 50 ms |

That is setting + 1 ms base + up to one frame, as expected. Real INTC tape, event
timestamps (`probe_v2_run.out`):

```
insert decision->accepted ms: n=1617 min=201 p50=242 p90=299 max=645
cancel request->canceled ms:  n=1114 min=201 p50=242 p90=295 max=656
```

Same 242 ms median as the old audit, but the self-test comment now explains the
quantisation (`:724-726`) and the loop/acceptance race that produced F1 is gone (max open
2). Residual P3: a latency sweep is still quantised by the tape cadence, and the 645/656 ms
tail is 3× the nominal setting on rare frames.

## F5 (was P1) — queue filter: **FIXED** for the three specified defects, P2 residual

`queue_filter` (`:378-447`). Unit probes (`probe_v2_metrics.out`), all PASS:

```
Q1a bid, only BUY-aggressor at our price   kept=0      (was: consumed=200)
Q1b bid, only SELL-aggressor at our price  kept=50
Q1c ask, only SELL-aggressor at our ask    kept=0
Q1d ask, only BUY-aggressor at our ask     kept=250→5
Q2a one order, 120 printed, two fills of 40 -> kept=1 qtys=[20.0] resized=1 (second dropped)
Q2b same tape, two independent orders      -> kept=2 qtys=[20.0, 20.0]
Q3a price absent from book, print AT price -> kept=0, queue_unknown_level=1
Q3b price absent, print THROUGH price      -> kept=4.0, queue_ahead=0.0
```

* aggressor side: `:425-426` filters on recorded taker side; Q1a/c prove non-consuming
  prints no longer count.
* unknown level: strict through only (`:431-433`); Q3a/b prove no invented queue.
* per-order consumption: `consumed_by_cid` (`:401,434-442`) is cumulative per cid; Q2a
  keeps only the 20 lots that actually cleared the 100-lot queue.
* real run: 549 engine fills → 22 kept, 527 dropped, 0 resized, 40 fills at a price
  missing from the placement book. 26 orders had 2–3 partial fills; the filter accounted
  for them without double counting (no multi-kept order).

**Residual P2 — queue is measured at placement, not arrival** (`:386`, `:409-417`). The
order joins the book ~242 ms later, and the filter counts prints from `t0=placement`
onwards. Measured on the real run:

```
queue_at_placement -> queue_at_arrival: changed 5/22 fills, median delta 0
aggressor volume counted inside the insert window: 30.2 of 2548 lots (1.2 %)
counterfactual (queue at arrival, no pre-arrival credit):
    kept 19/22 fills, total qty 3.5010 vs 4.0798  (-14.2 %)
```

Direction is optimistic (a fill can be credited with volume traded before the order
existed), magnitude ~14 % of kept quantity on a 22-fill sample. This is disclosed in the
docstring (`:386`) but not fixed; moving the window to `t0 + insert_ms` and using the
arrival book would be a small change.

## F6 (was P1) — markout horizon: **FIXED**

`:465-470`: `j` is the last book at or before `ts+5000`, and `has_horizon` requires
`ts[j] >= ts+3500`; fills without it are not appended to `mark`. Unit probe:

```
F6a book ends at fill ts+0 ms      fills=1 markout_n=0 markout=0.0
F6b book only at fill ts+1000 ms   fills=1 markout_n=0 markout=0.0
F6c book at fill ts+3600 ms        fills=1 markout_n=1 (3.6 s horizon admitted)
F6d book at fill ts+5000 ms        fills=1 markout_n=1
```

Real runs: post_only `markout_n=22 = fills`; taker `markout_n=271 < fills=274` — 3 fills
excluded, and the exclusion count is recoverable as `fills - markout_n`. Residual P3: there
is no explicit `markout_short` counter/field (a zero-horizon run reports `markout_5s_bps =
0.0` and `toxic_share = 0.0`, indistinguishable from a real zero), and the 1.5 s slack
means 21/22 post_only and 265/274 taker "5 s" markouts are actually 4.45–5.0 s.

## F7 (was P2) — per-fill decomposition: **NOT FIXED** (now P1, see top)

The docstring no longer claims `gross − markout`; it now says `+` (`:17`) and the code does
`+` (`:487`). But because `mark` is measured against **our fill price** (`:470`), the sum
double counts `gross`. This is the P1 at the top of this report; the naming error is fixed,
the metric is not.

## F8 (was P2) — stale fills: **FIXED**

`:461-464` drops any fill whose price is >25 bps from the last book mid at the fill
timestamp and counts it. Unit probe (`probe_v2_metrics.out`):

```
F8a fill 1000 bps from contemporaneous mid -> fills=0 fills_dropped_stale=1
F8b fill    5 bps from mid                 -> fills=1 fills_dropped_stale=0
```

Real post_only run: `fills_dropped_stale=0` (no contamination in this tape). Residual: the
guard compares against the last book ≤ fill ts; a 19 s hole with a price that moved less
than 25 bps still passes. That is an inherent limit of a 25 bps test, not a regression.

## F9 (was P2) — catalog reuse: **FIXED** in practice

The fingerprint now includes the data span, `half_floor_bps` and both latencies (`:539`).
More importantly, **the catalog is never read**: it is only written (`:541-547`) and the
engine is fed the in-memory deltas/trades (`:562-564`). `ParquetDataCatalog` appears only
in the import and the write block. A stale catalog directory therefore cannot change a
result.

Residual P3: the parquet write is dead weight (175,772 deltas per new fingerprint) and the
default path writes under `data/nt_catalog`; the key omits `price_decimals` and data-file
identity (count + first/last ts only).

## F10 (was P3) — dead `--mode/--session`: **FIXED**

`--modes`/`--sessions` default to `""` (`:800,802`) and fall back to `[a.mode]`/`[a.session]`
(`:825-826`). Proof:

```
$ … --symbol INTC --mode taker --session rth … --out artifacts/verify/nt_results_f10
[nt] INTC       taker     rth  nt= 274 …
[nt] wrote … (1 runs)
$ jq -r 'length, .[0].mode, .[0].session' …   →   1 / taker / rth
```

The old `engine.run(...) if False else engine.run()` dead expression is gone.

## F11 (was P3) — fees: **FIXED**

The venue still uses `FixedFeeModel(1e-6 USDG)` (`:555`), but `total_usd` now subtracts
`fees_usd`, summed from each kept fill's `commission` (`:472-481,495`). Verified: post_only
22 kept fills on 22 distinct orders → 22 µUSDG; taker 266 µUSDG for 266 filled orders.
NT's model charges once per order by default (`charge_commission_once=True`), so the
per-fill assumption in the old audit was itself slightly off; the file now uses the
engine's reported numbers rather than an assumption. The "fees are 0 on RH" claim is gone.

## F12 (was P2) — pricing kernel: **FIXED**

`on_order_book_deltas` now calls `P.quote_pair(p, mid, inv_usd, p.sigma_1s_bps,
0.0, 0.0, sess.spread_mult, bb, ba)` (`:243-244`): inventory skew, GLFT/tick/latency floor,
session spread multiplier and the post-only touch clamp all come from `params.py`, the same
call shape as `05_lighter_mm/backtest.py:103`. The old fixed `half_floor_bps` quote is gone.

Residual P3: `p_up/p_down` are hard-coded 0 (as in `backtest.py`), so the live `run_mm.py`
path's toxic-flow widening and asymmetric halves are not exercised; `sigma_1s_bps` is the
static param, not a rolling estimate. A `half_bps_used` field no longer exists, so the
regression that field represented cannot recur.

## F13 (was P3) — cancel rejections: **NOT FIXED**

`on_order_denied` is now counted (`:340`), but `OrderCancelRejected` is still unhandled —
the strategy defines no such handler. The real post_only run produced **112**
`OrderCancelRejected` events, all `ClientOrderId(...) not found`, and the output has no
field for them:

```
canceled_events_orders=1114  cancel_rejected_orders=112
cancel_requests_total=1521   orders_with_>1_cancel_req=295  extra_requests=295
```

The 295 extra requests come from re-cancelling an order that is already PENDING_CANCEL:
`_manage` (`:259-262`) only checks `is_open`, which is true for PENDING_CANCEL, and the
requote gate is measured from placement, so every loop past 1.2 s issues another
`cancel_order`. NT refuses most locally with `Cannot cancel order: state is PENDING_CANCEL`
(warning spam in `run_final_intc.log`); 112 became venue "not found" rejections. No PnL
impact (the order was already closed or closing), but `cancels` is request count, not
cancel count, and failed cancels are invisible — the old F13 is only half fixed.

## F14 — look-ahead: **FIXED / unchanged**

The decision path still reads only `self.cache.order_book(iid)` inside
`on_order_book_deltas` (`:213-247`) and the engine releases commands after the latency
delay. No post-hoc object (`books`, `raw_trades`, `fills`) is touched before `engine.run()`
returns. For the 22 kept fills, the age from decision to fill is min 221 ms, p50 1005 ms,
max 6020 ms, so no fill precedes the insert delay.

The two old evaluation caveats remain: `queue_ahead` is measured at decision time
(F5 residual), and book/trade timestamps are millisecond-truncated. Not future leakage.

---

## New defects / behaviour changes introduced by the rewrite (all P3)

1. **Duplicate cancel requests** (`:259-262`): 295 extra requests, 112 "not found"
   rejections, WARN log spam, `cancels` reports 1521 instead of 1114 actual cancels.
2. **`cancels` field semantics**: it counts attempts, not cancellations; not documented in
   the output.
3. **Taker placements use wall-clock time** (`:303`, `int(time.time()*1000)`): placement
   timestamps for MARKET orders are ~36 h away from the tape's event time. Harmless today
   because `queue_filter` bypasses non-maker fills (`:405`) and `fill_metrics` never reads a
   placement timestamp — but any future use of `placements["ts"]` would silently corrupt
   taker (and any maker order that ever got mislabelled) analysis.
4. **No time-based cancel**: an order that never moves ≥2 ticks rests indefinitely. In
   `--sessions rth` this is bounded by the single-day slice, but in `--sessions all` a quote
   can rest across the 32 h recording hole. `regime.session_of` returns `allow=True` for
   every equity session, so the `not allowed -> _cancel_all()` branch (`:221-226`) and
   `session_blocked_frames` are structurally dead code; a close-time cancel policy is not
   simulated.
5. **`--requote-ms 1200` freeze**: a quote cannot be cancelled in the first 1.2 s after
   placement even if the book runs through it (cancel gate uses placement time). Kept-fill
   age p50 is 1005 ms, so a large share of fills happen during the freeze; this is a
   parameter, but it is stricter than the 200 ms cancel capability the model implements.
6. **Walk-forward (new code, `:738-792`)**: uses only `sessions[0]` (`:750`), silently
   ignoring additional sessions; and it reuses `run_one`'s catalog path (fine, since the
   catalog is write-only).
7. **Self-test latency tolerance** (`:727-728`) is too wide to pin the 200 ms behaviour.

## What passes

* The run is now a two-sided quoter: 1620 placements / 45 min, ≤2 open at any frame, every
  accepted order accounted for; the old 20–46-order lattice is gone.
* Replay/session slicing: 40,972 RTH books, 175,772 deltas, 793 trades, 45.0 min; RTH slice
  matches the old audit exactly.
* `post_only` cannot become a taker (0/549 taker fills); `maker` taker labels are real.
* `total_usd`/`cash_usd`/`mtm_usd`/`fees_usd` arithmetic is exact modulo 4-dp rounding, and
  the filtered run's cash+mark agrees with the engine account to ~0.002 USD on post_only.
* Per-fill gross/markout **signs** are correct for both sides; the double-count is a
  definition error, not a sign error.
* Queue filter's aggressor, strict-through and per-order rules are correct under
  adversarial unit tapes; 96 % of NT's zero-queue fills are removed.
* Stale fills and short markout horizons are dropped rather than silently used.

## Bottom line

The two P0s are genuinely fixed: there is no order orphaning and no residual-mark headline
(verified on 175,772 frames and with unit tapes). F3/F4/F6/F8/F9/F10/F11/F12 are fixed;
F5 is fixed for the three logic defects with a ~14 % optimism left from placement-time
queue measurement; F13 is half fixed (cancel rejections still invisible). One P1 remains:
`net_after_markout_bps` adds two metrics that are both measured from the fill price, so it
reports −0.87 bps for a post_only set whose exit-at-horizon edge is −2.18 bps, and −5.12
instead of −2.64 for taker. Fix the definition (or the mark reference) before using this
field for any go/no-go decision.
