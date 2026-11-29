# Adversarial audit — `05_lighter_mm/nt_backtest.py`

> **归档说明（2026-11-29）**：本报告是一份**审计记录**，不是可复现脚本的说明书。
> 它引用的探针脚本 `artifacts/verify/probe_queue.py`、`probe_lifecycle.py`、
> `probe_real_strategy.py` 与结果目录 `nt_results_maker/`、`nt_catalog/` 是一次性产物，
> 已从工作树删除（结论已并入本文件）。仍然保留的探针：`artifacts/verify/probe_exec.py`
> （A–F 组）、`artifacts/verify/lifecycle_stats.py`。
> 下文引用这些脚本名时，指的是**当时的运行**，不是当前仓库里可执行的文件。

Audited revision: `05_lighter_mm/nt_backtest.py`, 761 lines,
`sha256 d92e444ad4b2895f85acec1ce23fde394de5c96a58e5b19df2b7454b15c5fad0`.
Engine: NautilusTrader 1.231.0 (compiled wheel; its `.pyx` sources were read from
`~/.cache/uv/archive-v0/vwaaLjioCMj9Ard9/.../nautilus_trader`).

Commands that produce the quoted evidence:

```
uv run --with nautilus_trader python 05_lighter_mm/nt_backtest.py --self-test
uv run --with nautilus_trader --with pandas --with pyarrow python 05_lighter_mm/nt_backtest.py \
    --symbol INTC --modes post_only --sessions rth \
    --catalog artifacts/verify/nt_catalog --out artifacts/verify/nt_results
uv run --with nautilus_trader --with pandas --with pyarrow python 05_lighter_mm/nt_backtest.py \
    --symbol INTC --modes maker --sessions rth \
    --catalog artifacts/verify/nt_catalog --out artifacts/verify/nt_results_maker
uv run --with nautilus_trader python artifacts/verify/probe_exec.py          # A–F
uv run --with nautilus_trader python artifacts/verify/probe_lifecycle.py
uv run --with nautilus_trader python artifacts/verify/probe_real_strategy.py
python artifacts/verify/probe_queue.py
python artifacts/verify/lifecycle_stats.py
```

Artifacts: `run_intc_postonly_rth.log`, `run_intc_maker_rth.log`, `nt_results/`,
`nt_results_maker/`, `probe_*.out`, `lifecycle_stats.txt`, all under `artifacts/verify/`.
The `--catalog/--out` redirection keeps every write of the audit inside `artifacts/verify/`.

Quoted output of the two mandated commands (verbatim, tail):

```
$ uv run --with nautilus_trader python 05_lighter_mm/nt_backtest.py --self-test
book=True post_only_reject=True single_maker_fill_at_touch=True fills=[('fill', 99.9, 'maker')]
EXIT=0

$ uv run --with nautilus_trader ... --symbol INTC --modes post_only --sessions rth
[nt] INTC       post_only rth  -> fills=57 net=0.8049
[nt] wrote artifacts/verify/nt_results/nt_results.json (1 runs)
EXIT=0
```

The self-test's `ok_reject` comes from
`POST_ONLY LIMIT BUY order limit px of 101.00 would have been a TAKER: bid=100.00, ask=100.10`,
and its `ok_fill` is the single fill at 99.90 discussed in F3.

Headline result of the required run (`post_only, rth`):

```
books 40972  deltas 175772  trades 793  span/coverage 45.0 min
placed 2565  rejects 15  fills_nt 1503  fills 57  fill_maker 1503  fill_taker 0
notional_usd 628.34  net_pnl_usd 0.8049  net_bps_per_notional 12.811
net_pnl_usd_nt_unfiltered -3.4585
gross_capture_bps 3.19  net_after_markout_bps 1.46  inventory_final -0.8111
queue_dropped 1446  queue_resized 12  queue_kept 57
markout_5s_median_bps -1.92  markout_5s_mean_bps -1.75  toxic_fill_share 0.58
```

Every finding below is ordered by how much of those numbers it invalidates.

---

## F1 (P0) `_quote` silently orphans in-flight orders; the simulated strategy is a 20–46 order lattice, not a two-sided quoter

**Where** `nt_backtest.py:254-262` (the `not live.is_open` branch) and `:277-285`
(`self._live[leg] = order` + `submit_order`).

**Why it is wrong.** NautilusTrader's `Order.is_open` is False for `INITIALIZED` and
`SUBMITTED`; it is True only for ACCEPTED / TRIGGERED / PENDING_UPDATE / PENDING_CANCEL /
PARTIALLY_FILLED (`nautilus_trader/model/orders/base.pyx:789-799`). Between
`submit_order()` and `OrderAccepted` the order is SUBMITTED, so the code's comment
"filled or cancelled: nothing resting on that side any more" is false. The branch pops
the only reference to the order, and the next statement submits a replacement. When the
first order is finally accepted it is no longer in `_live`, so it can never be cancelled;
it rests (and can fill) until the end of the run. With `--loop-ms 250` and a 201 ms insert
latency, the acceptance is released at the first frame at or after `t0+201 ms`; if no frame
falls in the ~50 ms between that deadline and the next loop (`t0+250 ms`), the loop event
is also the release event and the strategy handler runs before the `OrderAccepted` is
dispatched. That happened for 2174 of 2565 submissions (85 %) in the real run.

**Evidence.**

* Product code, not an imitation: `artifacts/verify/probe_real_strategy.py` drives
  `nt_backtest.make_strategy` on a *constant* 100.00/100.10 book with **no trades** and a
  100 ms frame cadence:

  ```
  tape_ms 100: placed 20, rejects 0, fills 0, open_at_end 18
               placements_are_distinct_prices [100.0, 100.1]
  tape_ms  10: placed 2, fills 0
  ```

  Twenty orders over 3 s at two prices, with no fills and no price movement. The only
  thing they can be is one abandoned order per leg per loop.
* Real run (`artifacts/verify/lifecycle_stats.txt`):

  ```
  submitted 2565, accepted 2550
  submissions landing while a previous same-side insert was in flight: 2174
  accepted orders that never received a cancel: 1544 of 2550
  fills on never-cancelled orders: 1503 of 1503
  fill age s: median 2.5  p90 24.7  max 1083.0
  max simultaneously open: 46   time-average open: 20.0
  ```

  All 1503 fills come from orders the strategy never cancelled; one filled 18 minutes
  after placement.
* Three identical SELL orders at the same price resting at once and filling at the same
  millisecond (log, `post_only rth`):

  ```
  18:03:43.509  Submit 2562 SELL 0.2299 @ 52.20
  18:03:43.759  Submit 2563 SELL 0.2299 @ 52.20     (no cancel of 2562)
  18:03:44.055  Submit 2564 SELL 0.2299 @ 52.20     (no cancel of 2563)
  18:03:46.109  OrderFilled 2562, 2563, 2564 @ 52.20  (three fills, one timestamp)
  ```

**Affected result fields.** `placed` (a duplicate count), `fills_nt`, `fills`,
`fill_maker`, `fill_taker`, `notional_usd`, every PnL field, every markout field, and
`queue_*`. The run is not a backtest of the strategy in the docstring; it is a backtest of
a machine that sprays 12-USD orders at two prices and abandons them.

**Knock-on: the risk limit is not enforced.** `inventory_blocks` (`:292-296`) checks only
the *net position*, never resting orders. Measured: 41 orders still open at the end
≈ 41 × 12 USD ≈ 492 USD of resting exposure against `q_max_usd = 200`, and the position
report shows `peak_qty 4.6794` units × ≈52.17 = 244 USD, 22 % over `q_max`.

---

## F2 (P0) The headline PnL is the mark of a residual position created by the queue filter, not a trading result

**Where** `:518-524` (`net_pnl_usd`, `net_bps_per_notional`), `:550-580`
(`_decompose`), `:582-594` (`_net_pnl`).

**Why it is wrong.** `queue_filter` runs *after* the engine and deletes 1446 of 1503
fills (96.2 %), but the engine's position, `q_max` accounting and cash flows were built
from all 1503. The surviving 57 fills are not a matched round-trip set: they leave a
net short of −0.8111 units even though the engine's own net position ended at −3.5284
units. `_net_pnl` then marks
that filtered residual at the final mid:

```
net_pnl_usd = cash + inv * last_mid = 0.8049
last mid (last RTH book) = 52.205
inv * last_mid = -0.8111 * 52.205 = -42.34
implied cash = +43.15
```

So the "+0.80 USD / 12.8 bps" is the gap between the proceeds of selling 0.81 units and
the terminal mark on that unmatched short. It is not a realized or closed PnL.

**Evidence of internal contradiction.** The same 57 fills produce
`net_after_markout_bps = 1.46` (≈ `gross_capture_bps 3.19` + `markout_5s_mean -1.75`),
while `net_bps_per_notional = 12.811` — an 8.8× discrepancy on the same fill set. The
only portfolio-consistent PnL in the output is `net_pnl_usd_nt_unfiltered = -3.4585`
(and the account report ending at 9996.6486, i.e. −3.35 including 0.0015 fees).

**Affected fields.** `net_pnl_usd`, `net_bps_per_notional`, `inventory_final`,
`gross_capture_bps`, `net_after_markout_bps`, and any comparison between `post_only`,
`maker` and `taker` (maker: −0.9529 with the same construction). Note the sign flip:
the filtered post_only number is +0.80 while the engine and account say −3.46.

---

## F3 (P1) NT has no queue model and fills at the touch; `--self-test` "proves" the opposite and passes for the wrong reason

**Where** `:665-668` (the tape comment), `:691-694` (`ok_fill`), and the module docstring
"queue-aware fills" (`:7-10`).

**Why it is wrong.** `BacktestEngine.add_venue` is called without
`liquidity_consumption` / `queue_position`; both default to False
(`nautilus_trader/backtest/engine.pyx:4044-4045`). `SizeAwareFillModel` returns a
*synthetic* book — for orders ≤ 10 units, 50 units at the best bid and ask; for larger
orders, 10 units at the best and the remainder one tick away (`models/fill.pyx:431-524`).
A resting maker order fills when a trade prints at or through its price, quantity
`min(leaves, trade_size)`, with zero size ahead of it. There is no FIFO queue in NT at
all, so the self-test cannot demonstrate "queue-aware" behaviour.

**Evidence.** Running the self-test's exact tape through a probe that keeps the event
timestamps (`artifacts/verify/probe_exec.py`, scenario D):

```
qty 1.0: OrderAccepted t+0, FILL t+5ms px=99.90 qty=1.0000 liq=1
qty 2.0: OrderAccepted t+0, FILL t+5ms px=99.90 qty=2.0000 liq=1
```

`t+5ms` is the `2.0 @ 99.90` print — the one the comment says must **not** fill because
5.0 rests ahead of it. With quantity 2.0 that print fills 2.0. The `8.0 @ 99.80` print at
`t+6ms` never matters. So `ok_fill=True` is satisfied by a fill at the touch with no
queue, not by the claimed through-print rule. The self-test also runs with zero insert
latency, so its `post_only` rejection happens at submit time; it never exercises the
arrival-after-delay path that the real 200 ms run depends on (probe B does, see F4).
It is therefore not a regression test for either of the properties it names.

**Affected fields.** The entire fill set before `queue_filter`; the claim in the module
docstring that NT provides "queue-aware fills" is unsupported. `queue_filter` is the only
depth model, and it is applied after the fact (F2, F5).

---

## F4 (P1) Latency: inserts/cancels are delayed, but by ~242 ms at the median, not 200, and by the next market-data frame

**Where** `:466-474`. `LatencyModel(base_latency_nanos=1_000_000, insert=200 ms,
cancel=200 ms)` also sets `update_latency_nanos=can` — unused here because the strategy
never modifies.

**Measured** (synthetic book+trade tape, event timestamps; `probe_exec.out` scenario A):

| configured insert/cancel | tape cadence | insert submit→accepted | cancel pending→canceled |
|---|---|---|---|
| 200 / 200 ms | 10 ms | **210 ms** | **210 ms** |
| 200 / 200 ms | 100 ms | **300 ms** | **300 ms** |
| 0 / 0 ms | 10 ms | **10 ms** | **10 ms** |

The model adds the documented amount *plus* the 1 ms `base_latency_nanos` and then waits
for the next book frame; the delay is quantised to the tape, so "200 ms" is a lower bound,
not the simulated delay. The real tape (`lifecycle_stats.txt`):

```
insert submit->accepted ms: median 242  p10 203  p90 297  max 997
cancel pending->canceled ms: median 242  p90 295  max 559  min 201
fills timestamped after their own cancel request: 58 of 1503
OrderCancelRejected "ClientOrderId(...) not found": 94
```

**Why it matters.** (a) `half_floor_bps` and `exposure_s` in `params.py` are calibrated
on a 200 ms cancel plus 50 ms jitter; the simulation delivers 242 ms median and up to
559 ms, so the latency hurdle is understated. (b) `loop_ms = 250` is only ~8 ms above
the median insert; the loop/acceptance race is what triggers F1. (c) Any `--insert-ms`
sweep is confounded by the tape's frame cadence: 0 ms and 200 ms are measured on the same
quantisation grid, and sparse frames inflate both. (d) 58 of 1503 fills arrived *after*
the strategy asked to cancel, which is realistic — but the code has already popped the
order from `_live`, so those fills are invisible to requoting logic.

**Affected fields.** `insert_ms` / `cancel_ms` in the output are nominal, not measured.
`rejects` for `post_only` is *caused* by this delay (a quote clamped to the old touch
arrives after the book moved and is rejected), so the 15 rejects cannot be compared with
a 0-latency run.

---

## F5 (P1) `queue_filter` is optimistic and mis-specified in four ways

**Where** `:343-393`.

1. **Aggressor side ignored** (`:379-382`). For a resting BID, only SELL-aggressor prints
   can consume its queue, but the filter counts every print at/through the price.
   Proof (`probe_queue.py` Q1): identical 200-lot volume with `side="buy"` and with
   `side="sell"` both yield `consumed=200, queue_kept=1`. Recorded `side` is the taker side
   (`recorder.py:70`, `lighter_client.py:311`), so the distinction is available.
   Empirically on this tape the error is small — of 793 INTC RTH prints, 0 were
   buy-aggressor at the bid and 2 were sell-aggressor at the ask — but the logic is wrong
   and it inflates `consumed` whenever odd/inside-spread prints exist.
2. **Partial fills double-count the tape** (`:375-386`). Each fill restarts the
   `[placement, fill]` window, so volume already credited to an earlier fill is credited
   again. Proof (Q2): queue_ahead 100, prints 150 then 150, two fills of 40 → both kept
   (`consumed` 150 and 300, total 80) although only 50 was ever available. This run has
   no partial fills, so zero current impact, but the code supports them.
3. **Queue measured at placement, not at arrival** (`:375`). The order joins the book
   ~242 ms later, but `queue_ahead` is the size at the decision frame. On this tape the
   best-bid size changes by a median 20.5 % (p90 884 %) over 200 ms, and the best-bid
   *price* changes in 34.2 % of 200 ms windows. The filter is therefore neither the queue
   ahead at arrival nor the queue that existed when the print happened.
4. **Missing level defaults to zero queue** (`:375`, `.get(..., 0.0)`). With a 40-level
   capture a price below the last level is absent from the book; the filter treats us as
   first in queue. Proof (Q3): a bid 90 ticks below the touch, absent from the book, with a
   5-lot print at its price is kept with `queue_ahead=0`. For a print *through* the price
   this is benign (a sweep), but it is an assumption, not a measurement.

**Affected fields.** `queue_dropped`, `queue_resized`, `queue_kept`, and every metric
computed on `qfills` (F2). The 96.2 % drop rate is a symptom of NT's zero-queue fills, not
independent corroboration of a realistic fill process.

---

## F6 (P1) `markouts` silently truncates the 5 s horizon

**Where** `:395-412`, and `:566-570` in `_decompose`.

`i` / `j` are `bisect_right(...)-1`, so when the book ends (or a gap begins) before
`fill_ts + 5000`, `m1` is simply the last available book; nothing records that the horizon
was shortened. Probe Q4: a fill with 50 ms of data left reports `markout_bps = 99.9` as a
"5 s" markout. In the real run 3 fills have a window past the last book; additionally
1141 of 1503 fills have a book row at exactly the same millisecond as the fill, and both
book and trade timestamps are truncated to milliseconds (`iter_frames` uses `us // 1000`,
trades have only `ts`), so the pre-trade mid at `m0` is ambiguous at that resolution.

**Affected fields.** `markout_5s_median_bps`, `markout_5s_mean_bps`, `toxic_fill_share`,
`net_after_markout_bps`. The sign convention itself is correct (see "What passes").

---

## F7 (P2) `_decompose` does not do what its docstring says, and averages per fill as if each fill were closed at the 5 s mid

**Where** `:550-580`.

Algebraically `net = gross + markout`, not `gross − markout` as the docstring states.
Probe Q6 on a rising tape: BUY → `gross=10.0`, `net=110.0`, `markout=+99.9 bps`; SELL →
`(-10.0, -110.0)`. The signs are right for both sides, so this is a naming/documentation
error, not a sign error. The real problem is that `net` treats every fill as independently
closed at `m1`; with an asymmetric filtered fill set (F2), that is neither the strategy's
PnL nor an inventory-independent capture. `inventory_final` is the sum of filtered fill
quantities (−0.8111), not the engine position (−3.5284).

**Affected fields.** `gross_capture_bps`, `net_after_markout_bps`, `inventory_final`.

---

## F8 (P2) Trades execute against a stale book across recording holes

**Where** `:447` builds trades over `[books[0].ts, books[-1].ts]` with no staleness guard.
`iter_books` drops crossed/invalid rows until the next snapshot, but the trades in those
holes are still fed to the engine; NT only skips stale trades for `L1_MBP`
(`engine.pyx:4621-4630`), not for `L2_MBP`.

**Evidence.** Probe F: book 99.90/100.10, a resting maker bid at 99.90, a 20 s data hole,
then a single trade at 90.00 — the bid **fills at 90.00 as maker**:

```
('FILL', 1700000020000000000, 'px=90.00 liq=1')
```

Real data: the INTC RTH slice has 4 book gaps >1 s (max 19.105 s) and 16 prints fall inside them
(including 116.1 and 65.0 lots); none happened to hit a resting order in this run, so the
current numbers are not contaminated by this specific path. `session=all` spans the 32 h
recording hole; no trades are recorded inside it, so that instance is latent too.

**Affected fields.** Tail of `fills`, and therefore PnL; one impossible fill can dominate
a 45-minute run.

---

## F9 (P2) The Parquet catalog is reused by venue+symbol only

**Where** `:449-456`. The catalog is written only when the directory is absent;
`--rebuild` is opt-in, and the key does not include the data files, session, params or
`price_decimals`. A later run silently replays the old catalog while `queue_filter` and
`markouts` re-read the *current* recordings, so engine data and evaluation data can be
different histories. (In this audit both modes reused the catalog created by the first
run; the data was identical, so the numbers are unaffected.)

---

## F10 (P3) `--mode` and `--session` are dead options

**Where** `:730-731` and `:734-735`. `--modes` defaults to `"post_only,maker,taker"` and
`--sessions` to `"all,rth,off"`, both non-empty, so `[a.mode]` / `[a.session]` can never
be selected. The module docstring's usage line `--mode post_only --session rth` actually
runs three modes × three session slices. Also `:490`
(`engine.run(...) if False else engine.run()`) is dead code.

---

## F11 (P3) Fees are not zero, and `_net_pnl` never subtracts them

**Where** `:469`, `_net_pnl` docstring `:583`. The venue charges `FixedFeeModel(1e-6 USDG)`
per fill; the run reports `Commissions: -0.00150300 USDG`, and the self-test's account PnL
is −0.100001 for a 1-unit fill. Magnitude is negligible, but the claim "fees are 0 on RH"
is not what the engine applies, and `_net_pnl` ignores the charge.

---

## F12 (P2) The quoted prices are not the repo's pricing kernel, so "the two engines disagreeing is information" is not yet true

**Where** `:483` (`"half_bps": float(p.half_floor_bps)`) and `:241-243`. The live/other
backtest path uses `params.half_spread_bps(...)` and `params.quote_pair(...)`, which take
`max(half_floor, tick, latency, GLFT)` and then apply inventory skew (up to ~8·σ·√5 ≈ 48
bps), session multipliers and toxic-flow widening. The NT strategy uses a fixed
`half_floor_bps` (INTC 2.89) and nothing else. On INTC the floor currently binds
(latency term 2.255, tick 1.92), but the inventory skew and session terms are absent, and
in `post_only` mode the price is clamped to the touch anyway (`:242-243`), so the
configured half-spread frequently does not decide the quote at all. `half_bps_used` in the
output is therefore not the half-spread that was quoted.

---

## F13 (P3) Rejects are counted, but cancel rejections and denials are not

**Where** `:326-331`. `on_order_rejected` increments `rejects` (15 in the run, correct and
plausibly all post-only). `OrderCancelRejected` is not handled (94 events, all
`ClientOrderId(...) not found`), and `OrderDenied` is not handled (0 in this run). The
count in the output is therefore "post-only/venue rejects", not "all failed actions".

---

## F14 Look-ahead: none found in the decision path

`TouchQuoter` reads only `self.cache.order_book(iid)` inside `on_order_book_deltas`
(`:216-249`), i.e. the book as of the current delta's `ts_event`; it never touches
`books`, `raw_trades`, fills or any post-hoc object. The engine releases commands after
the latency delay, so a decision cannot use a price that has not happened yet. The
`self_test` / probe A logs confirm the submit time equals the triggering delta's
`ts_event`.

Two caveats that are *not* future leakage but do bias the offline evaluation:

* `queue_ahead` is measured at decision time while the order arrives ~242 ms later
  (F5.3; touch size moves 20.5 % and the touch price moves 34 % in that window).
* `markouts` uses a book row at the same millisecond as the fill, and book/trade
  timestamps are both truncated to ms; whether that row is pre- or post-trade is
  unknowable from the recordings (F6).

I found no path where a trading decision or a fill uses a book/trade event with a later
timestamp than the event that triggered it.

---

## What actually passes

* **`post_only` cannot become a taker.** Probe B: an order at 100.00, with the ask
  collapsing from 100.20 to 99.95 during the 201 ms insert, is rejected at arrival with
  `due_post_only=True` (`would have been a TAKER: bid=99.90, ask=99.95`). Real run:
  0 taker fills out of 1503. The docstring's arrival-time semantics are correct here.
* **`maker` mode can cross, and the taker fill is labelled.** Probe C: same tape, non-post-
  only → `OrderAccepted` then `FILL px=99.95 liq=TAKER` at the same timestamp. Real run:
  18 taker fills out of 1557. This claim in the docstring is supported.
* **Rejects are counted.** `rejects=15` for post_only, `0` for maker; probe B's rejection
  is one of them.
* **A *tracked* fill is re-quoted.** `probe_real_strategy.py`, 10 ms frames + one 5-lot
  sell print at the touch: `placed 3, fills 1` — the bid is replaced after the fill.
  The caveat is F1: 85 % of real fills are on orders that are not tracked.
* **Signs are right.** Probe Q6: BUY gains and SELL loses on a rising tape in both
  `markouts` and `_net_pnl`; `_decompose` gross is `sign·(m0−px)`.
* **The data replay is sound.** 0 zero-size levels in 40972 emitted books; the book keeper
  invalidates crossed states; the RTH slice is 40972 of 54078 books over exactly 45.0 min;
  0 non-RTH trades fall inside the RTH span for INTC, NVDA, QQQ, SPY and USO.

---

## Verdict

**Can be trusted**

* `rejects` — counted, and the post_only rejections are real arrival-time rejections
  (probe B). But they are a function of the simulated 242 ms delay (F4).
* `fill_taker` / `fill_maker` as Nautilus *liquidity labels* — 0 vs 18 is a real
  consequence of `post_only=True` vs False (probes B/C).
* `books`, `deltas`, `trades`, `span_min`, `coverage_min` — the replay and the session
  slice are correct.
* Per-fill markout **sign**, and the magnitude for fills in the interior of a session with
  a genuine ≥5 s window (F6 is a truncation/alignment caveat, not a sign error).
* The direction of the unfiltered portfolio PnL: both modes lose money after adverse
  selection (−3.46 and −4.13 USD). The unfiltered `_net_pnl` (−3.4585) is within 0.11 USD
  of the account-balance change (9996.6486 − 10000 = −3.3514) and agrees in sign; the
  filtered +0.8049 agrees with neither.
* Latency is non-zero and rises with the configured value — but the numbers are the
  measured 242/297 ms, not the nominal 200 ms (F4).

**Cannot be trusted**

* `placed`, `fills_nt`, `fills`, `fill_maker`, `fill_taker` as *strategy* statistics, and
  `notional_usd` — they are the output of the order lattice in F1.
* `net_pnl_usd`, `net_bps_per_notional`, `inventory_final`, `gross_capture_bps`,
  `net_after_markout_bps` — F2 and F7. The 12.8 bps headline is a residual-short mark;
  the portfolio-consistent number is the unfiltered −3.46 USD, which is itself from the
  broken lattice.
* `queue_dropped`, `queue_resized`, `queue_kept` and every filtered metric — F5 and F2.
  The filter is neither aggressor-aware, nor arrival-time, nor protected against partial
  fills; it is the sole reason the post_only run flips from −3.46 to +0.80 USD.
* `markout_5s_median_bps`, `markout_5s_mean_bps`, `toxic_fill_share` — F6 plus the
  non-random 57-fill subset.
* `half_bps_used` as a description of what was quoted — F12 (touch clamping).
* Any `post_only` vs `maker` vs `taker` comparison, any latency sweep, and any per-symbol
  ranking. The modes differ mainly in how many duplicate orders survive, not in their
  quoting rule.
* The module docstring's claims of "queue-aware fills", "two-sided touch quoting",
  "200 ms insert" and "fees 0". `--self-test` exit 0 is **not** evidence of the fill
  semantics it asserts (F3).

**Smallest fix set that would make the numbers meaningful** (not applied — audit only):
key live orders by `client_order_id` and treat SUBMITTED/PENDING_CANCEL as live; cancel or
await every order before replacing it; make `queue_filter` aggressor-aware and
per-accumulation (or, better, move the queue into a custom fill model so inventory and
`q_max` are recomputed on the fills you actually keep); cap and flag the markout horizon;
reject trades when the book is stale; key the catalog by data hash; and implement
`--mode`/`--session`.
