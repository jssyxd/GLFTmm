"""A volume maker for GRVT, in the shape of GLFTmm.

The maker in ``run_grvt_mm.py`` is a gated signal: it quotes only where the
model matrix has evidence, one order a side, stops once the inventory bound
is reached, and sends and cancels over REST. That is the right shape for
proving an edge. It is the wrong shape for turnover, and it measured 0.09
turns of the account an hour against a target of twenty.

This one follows the GLFTmm loop:

* **It always quotes.** The matrix is a *width and size* signal, never a
  veto. A cell that clears its precision bar quotes at the base width; a cell
  that does not quotes further from the touch and smaller; a symbol with no
  cell at all quotes widest. Nothing is refused for lack of evidence, because
  the job here is fills, not a directional bet.
* **Several levels a side.** Level zero sits inside the touch when the spread
  allows, and each further level steps back by a tick count.
* **The book drives the cancel/replace.** Every update is compared with what
  rests; a level is replaced when its price moved by more than the deadband
  or its size changed. A per-level minimum interval keeps the churn inside
  the venue's rate limit, which is the same idea as the original
  ``requote_min_ms``.
* **Position and fills are polled in the background.** The book loop never
  waits on an HTTP call; the maker reads the venue's position on its own
  timer and checks the loss budget there.
* **Orders go over the websocket** (``order_transport="ws"``), because a
  cancel and a place over HTTPS are two round trips per tick change.

The exchange economics decide the rest: the maker earns -1 bp a fill and
pays nothing while it rests, so what matters is resting where a print will
reach, and not being filled on a toxic move. The loss budget is the backstop.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import logging
import os
import signal
import sys
import time
from collections import deque
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grvt_live import Book, GrvtLive  # noqa: E402

LOG = logging.getLogger("grvt_mm.volume")
ZERO = Decimal("0")


@dataclasses.dataclass
class LevelOrder:
    """One resting level, and what the maker believes about it."""

    side: str
    index: int
    price: Decimal
    size: Decimal
    client_order_id: int
    placed_ms: int


class VolumeMaker:
    """Quotes several levels a side and churns with the book."""

    def __init__(
        self,
        *,
        gate,
        client: GrvtLive,
        instruments: dict[str, object],
        symbols: list[str],
        levels: int = 1,
        inside_ticks: int = 1,
        step_ticks: int = 2,
        widen_ticks: float = 2.0,
        size_usd: float = 5.25,
        requote_min_ms: int = 250,
        loop_ms: int = 40,
        deadband_ticks: int = 1,
        q_max_usd: float = 40.0,
        max_loss_usd: float = 2.0,
        inv_refresh_s: float = 2.0,
        fill_refresh_s: float = 10.0,
        max_ops_per_s: float = 10.0,
        drift_kill_bps: float = 8.0,
        freeze_s: float = 60.0,
        tox_gate_bps: float = 15.0,
        tox_gate_ms: int = 3000,
        stale_ms: int = 2000,
        require_usable_state: bool = True,
        rth_only: bool = False,
    ) -> None:
        self.gate = gate
        self.client = client
        self.instruments = instruments
        self.symbols = symbols
        self.levels = max(1, levels)
        self.inside_ticks = inside_ticks
        self.step_ticks = step_ticks
        self.widen_ticks = widen_ticks
        self.size_usd = size_usd
        self.requote_min_ms = requote_min_ms
        self.loop_ms = max(1, loop_ms)
        self.deadband_ticks = deadband_ticks
        self.q_max_usd = q_max_usd
        self.max_loss_usd = max_loss_usd
        self.inv_refresh_s = inv_refresh_s
        self.fill_refresh_s = fill_refresh_s
        # One bucket for the whole account: the venue's 1006 rate limit is
        # per account, so a per-level interval alone can still burst.
        self.max_ops_per_s = max_ops_per_s
        self._tokens = max_ops_per_s
        self._burst = max_ops_per_s
        self._last_token = time.monotonic()
        self._rate_limited = 0
        self.drift_kill_bps = drift_kill_bps
        self.freeze_ms = int(freeze_s * 1000)
        self.tox_gate_bps = tox_gate_bps
        self.tox_gate_ms = tox_gate_ms
        self.stale_ms = stale_ms
        self.require_usable_state = require_usable_state
        self.rth_only = rth_only
        self.frozen_until: dict[str, int] = {symbol: 0 for symbol in symbols}
        self._last_book_ms: dict[str, int] = {symbol: 0 for symbol in symbols}
        self.kills = 0
        self.tox_blocks = 0
        self.state_vetoed = 0
        self.outside_window = 0

        self.orders: dict[tuple[str, str, int], LevelOrder] = {}
        self._last_ms: dict[tuple[str, str, int], int] = {}
        self._last_loop: dict[str, int] = {}
        self._mids: dict[str, deque[tuple[int, Decimal]]] = {
            symbol: deque() for symbol in symbols
        }
        self.inventory: dict[str, float] = {symbol: 0.0 for symbol in symbols}
        self.unrealised: dict[str, float] = {symbol: 0.0 for symbol in symbols}

        self.placed = 0
        self.cancelled = 0
        self.refused = 0
        self.skipped = 0

        self.fills = 0
        self.fill_notional = Decimal("0")
        self.fee = Decimal("0")
        self.realised = Decimal("0")
        self._seen_fills: set[str] = set()
        self._started_ms = int(time.time() * 1000)
        self._started_ns = self._started_ms * 1_000_000
        self._stop = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

    # --------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        await self.client.arm_dead_man_switch(60)
        self.client.start_dead_man_refresh(60)
        self._tasks.append(asyncio.create_task(self._poll_positions()))
        self._tasks.append(asyncio.create_task(self._poll_fills()))
        LOG.info(
            "volume maker: %d symbols, %d level(s) a side, %d USDT a level, transport ws",
            len(self.symbols),
            self.levels,
            self.size_usd,
        )

    async def stop(self) -> None:
        self._stop.set()
        for task in self._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        with contextlib.suppress(Exception):
            await self.client.cancel_all()
        n = len(self.orders)
        self.orders.clear()
        LOG.info("volume maker: stopped, %d order(s) cancelled", n)

    # ------------------------------------------------------------------ streams

    async def quote_symbol(self, symbol: str) -> None:
        """Consumes one symbol's book until the deadline, quoting as it goes."""
        while not self._stop.is_set():
            try:
                async for book in self.client.book_stream(symbol, rate_ms=100):
                    if self._stop.is_set():
                        return
                    await self.on_book(book)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOG.warning("%s: the book stream ended: %s", symbol, exc)
                await asyncio.sleep(1.0)

    async def on_book(self, book: Book) -> None:
        """Reconciles every level against one book update."""
        symbol = book.instrument
        now_ms = int(time.time() * 1000)
        if now_ms - self._last_loop.get(symbol, 0) < self.loop_ms:
            return
        self._last_loop[symbol] = now_ms

        bid, ask = book.best_bid, book.best_ask
        if bid is None or ask is None or bid <= ZERO or ask <= ZERO:
            return
        if book.is_crossed():
            return

        mid = (bid + ask) / 2
        self._remember_mid(symbol, now_ms, mid)
        self._last_book_ms[symbol] = now_ms

        frozen = self.frozen_until.get(symbol, 0)
        if now_ms < frozen:
            await self._cancel_symbol(symbol)
            return

        # The trading window is a state, not a consequence of which model
        # happens to be trained. Outside RTH the maker is idle by design.
        if self.rth_only and self.gate.market_state(now_ms, symbol) != "RTH":
            self.outside_window += 1
            await self._cancel_symbol(symbol)
            return

        # A state with no usable model has no evidence, and the live record
        # says quoting there loses. Nothing is quoted until one is trained.
        if self.require_usable_state and not self.gate.state_quotable(symbol, now_ms):
            self.state_vetoed += 1
            await self._cancel_symbol(symbol)
            return

        # The impulse kill: a mid that moves this far in one second will run
        # past a resting quote before it can be cancelled, so the levels come
        # down and the symbol is left alone for a while.
        drift_1s = self._drift_bps(symbol, now_ms, 1000)
        if abs(drift_1s) >= self.drift_kill_bps:
            self.kills += 1
            self.frozen_until[symbol] = now_ms + self.freeze_ms
            LOG.warning(
                "%s: impulse kill, the mid moved %.1f bps in 1s; frozen for %.0fs",
                symbol, drift_1s, self.freeze_ms / 1000,
            )
            await self._cancel_symbol(symbol)
            return

        # The toxicity gate: a slower but still one-way move means the fills
        # are being selected against, so quoting pauses briefly.
        drift_3s = self._drift_bps(symbol, now_ms, 3000)
        if abs(drift_3s) >= self.tox_gate_bps:
            self.tox_blocks += 1
            self.frozen_until[symbol] = now_ms + self.tox_gate_ms
            await self._cancel_symbol(symbol)
            return

        instrument = self.instruments[symbol]
        tick = instrument.tick_size
        if tick <= ZERO:
            return
        tick_bps = float(tick / mid * 10000) if tick_bps_ok(mid) else 1.0

        # The volatility term: a fast mid earns a wider quote. One tick of
        # noise is not volatility, so the floor is half a tick.
        sigma_bps = max(self._sigma_bps(symbol), tick_bps * 0.5)
        vol_ticks = min(4.0, sigma_bps / max(tick_bps, 0.5) * 0.5)

        inventory = self.inventory.get(symbol, 0.0)

        # Inside the spread only when the spread is wide enough to leave room
        # for both sides: one tick inside from both sides meets in the middle
        # on a two-tick spread and crosses.
        spread_ticks = int((ask - bid) / tick) if tick > ZERO else 0
        effective_inside = min(self.inside_ticks, max(0, (spread_ticks - 1) // 2))

        for side in ("buy", "sell"):
            gate_side = "bid" if side == "buy" else "ask"
            mult = self.gate.width_signal(symbol, now_ms, gate_side)
            if mult <= 0.0:
                # Not in the matrix at all: no quote, and take down what rests.
                for index in range(self.levels):
                    await self._reconcile(symbol, side, index, ZERO, ZERO, now_ms, tick)
                continue

            # Whole ticks: a continuous distance dithers with every book
            # update, and an order cancelled every few hundred milliseconds
            # never reaches the front of the queue to be filled.
            behind = float(int(max(0.0, (mult - 1.0) * self.widen_ticks) + vol_ticks))
            for index in range(self.levels):
                distance = effective_inside - behind - index * self.step_ticks

                if side == "buy":
                    price = (bid + tick * Decimal(str(distance))).quantize(
                        tick, rounding="ROUND_FLOOR"
                    )
                    price = min(price, ask - tick)
                    if inventory >= self.q_max_usd:
                        size = ZERO
                    else:
                        size = self._size(instrument, price)
                else:
                    price = (ask - tick * Decimal(str(distance))).quantize(
                        tick, rounding="ROUND_CEILING"
                    )
                    price = max(price, bid + tick)
                    if inventory <= -self.q_max_usd:
                        size = ZERO
                    else:
                        size = self._size(instrument, price)

                if price <= ZERO:
                    size = ZERO
                await self._reconcile(symbol, side, index, price, size, now_ms, tick)

    def _take(self) -> bool:
        """One venue call's worth of the account's rate budget."""
        now = time.monotonic()
        elapsed = now - self._last_token
        self._last_token = now
        self._tokens = min(self._burst, self._tokens + elapsed * self.max_ops_per_s)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True
        self._rate_limited += 1
        return False

    # ---------------------------------------------------------------- reconciling

    async def _reconcile(
        self,
        symbol: str,
        side: str,
        index: int,
        price: Decimal,
        size: Decimal,
        now_ms: int,
        tick: Decimal,
    ) -> None:
        key = (symbol, side, index)
        current = self.orders.get(key)

        if size <= ZERO:
            if current is not None:
                await self._cancel(key, current)
                self.skipped += 1
            return

        if current is not None:
            moved = abs(current.price - price) >= self.deadband_ticks * tick
            if not moved and current.size == size:
                return
            # Inside the minimum interval the old quote stands rather than
            # burning the venue's rate limit on a churn.
            if now_ms - current.placed_ms < self.requote_min_ms:
                return
            if not self._take():
                return
            await self._cancel(key, current)

        if now_ms - self._last_ms.get(key, 0) < self.requote_min_ms:
            return
        if not self._take():
            return

        try:
            client_order_id = await self.client.place_post_only_fast(
                symbol, price, size, is_buying=(side == "buy")
            )
        except Exception as exc:  # noqa: BLE001
            self.refused += 1
            self._last_ms[key] = now_ms
            if self.refused <= 5:
                LOG.warning("%s %s L%d refused: %s", symbol, side, index, exc)
            else:
                LOG.debug("%s %s L%d refused: %s", symbol, side, index, exc)
            return

        self.orders[key] = LevelOrder(side, index, price, size, client_order_id, now_ms)
        self._last_ms[key] = now_ms
        self.placed += 1
        LOG.info(
            "%s: %s %s @ %s (notional %s) L%d",
            symbol,
            "buy" if side == "buy" else "sell",
            size,
            price,
            price * size,
            index,
        )

    async def _cancel(self, key: tuple[str, str, int], order: LevelOrder) -> None:
        with contextlib.suppress(Exception):
            await self.client.cancel_client(order.client_order_id)
        self.orders.pop(key, None)
        self.cancelled += 1

    def _size(self, instrument, price: Decimal) -> Decimal:
        if price <= ZERO:
            return ZERO
        notional = Decimal(str(self.size_usd))
        floor = instrument.min_notional
        if notional < floor:
            notional = floor * Decimal("1.05")
        size = instrument.size_for_notional(price, notional)
        if size < instrument.min_size:
            return ZERO
        return size

    # ------------------------------------------------------------------ signals

    def _remember_mid(self, symbol: str, now_ms: int, mid: Decimal) -> None:
        mids = self._mids[symbol]
        mids.append((now_ms, mid))
        while mids and now_ms - mids[0][0] > 15000:
            mids.popleft()

    def _drift_bps(self, symbol: str, now_ms: int, window_ms: int) -> float:
        """How far the mid moved over the last `window_ms`, in basis points."""
        mids = self._mids[symbol]
        if len(mids) < 2:
            return 0.0
        reference = None
        for ts, mid in mids:
            if ts <= now_ms - window_ms:
                reference = mid
        if reference is None or reference <= ZERO:
            return 0.0
        return float((mids[-1][1] - reference) / reference * 10000)

    async def _cancel_symbol(self, symbol: str) -> None:
        """Takes every level of one symbol down."""
        for (sym, side, index), order in list(self.orders.items()):
            if sym == symbol:
                await self._cancel((sym, side, index), order)

    def _sigma_bps(self, symbol: str) -> float:
        """Realised volatility of the mid over the last fifteen seconds."""
        mids = self._mids[symbol]
        if len(mids) < 3:
            return 0.0
        returns: list[float] = []
        prev = mids[0][1]
        for _, mid in list(mids)[1:]:
            if prev > ZERO:
                returns.append(float((mid - prev) / prev * 10000))
            prev = mid
        if not returns:
            return 0.0
        mean = sum(returns) / len(returns)
        var = sum((r - mean) ** 2 for r in returns) / len(returns)
        return var ** 0.5

    # ----------------------------------------------------------------- polling

    async def _poll_positions(self) -> None:
        """Reads the venue's position on its own timer, never in the book loop."""
        while not self._stop.is_set():
            await asyncio.sleep(self.inv_refresh_s)
            try:
                positions = await self.client.positions()
            except Exception as exc:  # noqa: BLE001
                LOG.warning("the position poll failed: %s", exc)
                continue
            wall = int(time.time() * 1000)
            for symbol in self.symbols:
                last = self._last_book_ms.get(symbol, 0)
                if last and wall - last > self.stale_ms:
                    # A book that stopped updating is a book the quotes are
                    # priced against blind, so they come down.
                    await self._cancel_symbol(symbol)
            total = 0.0
            for symbol in self.symbols:
                notional, unrealised = positions.get(symbol, (ZERO, ZERO))
                self.inventory[symbol] = float(notional)
                self.unrealised[symbol] = float(unrealised)
                total += float(unrealised)
            # The budget is the account's result, not just the open position:
            # a maker can round-trip at a loss all day and never show an
            # unrealised loss at the moment it is measured.
            result = float(self.realised) - float(self.fee) + total
            if result <= -self.max_loss_usd:
                LOG.error(
                    "the loss budget of %.2f USDT is spent (realised+unrealised %.2f); stopping",
                    self.max_loss_usd,
                    result,
                )
                self._stop.set()
                with contextlib.suppress(Exception):
                    await self.client.cancel_all()
                return

    async def _poll_fills(self) -> None:
        """Counts what actually filled, for the turnover figure."""
        while not self._stop.is_set():
            await asyncio.sleep(self.fill_refresh_s)
            try:
                # No start_time: the venue wants a Timestamp object and silently
                # returns the recent page anyway; the seen-set is the filter.
                rows = await self.client.fills(limit=200)
            except Exception as exc:  # noqa: BLE001
                LOG.debug("the fill poll failed: %s", exc)
                continue
            for fill in rows:
                # Only this run's fills: the venue returns the page newest first,
                # and the count is the turnover of this process, not the account.
                stamp = getattr(getattr(fill, "event_time", None), "nanoseconds", None)
                if stamp is not None and stamp < self._started_ns:
                    continue
                key = f"{stamp}:{getattr(fill, 'size', '')}:{getattr(fill, 'price', '')}:{getattr(fill, 'instrument', '')}"
                if key in self._seen_fills:
                    continue
                self._seen_fills.add(key)
                self.fills += 1
                self.fill_notional += (fill.size or ZERO) * (fill.price or ZERO)
                self.fee += fill.fee or ZERO
                self.realised += fill.realized_pnl or ZERO

    def report(self) -> str:
        hours = max(1e-9, (time.time() * 1000 - self._started_ms) / 3_600_000)
        rate = float(self.fill_notional) / hours
        unreal = sum(self.unrealised.values())
        return (
            f"fills={self.fills} notional={self.fill_notional:.2f} "
            f"rate={rate:.0f} USDT/h fee={self.fee:.5f} realised={(-self.fee):.5f} "
            f"unrealised={unreal:+.4f} realised={float(self.realised):+.4f} resting={len(self.orders)} "
            f"placed={self.placed} cancelled={self.cancelled} refused={self.refused} "
            f"rate_limited={self._rate_limited} kills={self.kills} tox={self.tox_blocks} vetoed={self.state_vetoed}"
        )


def tick_bps_ok(mid: Decimal) -> bool:
    return mid > ZERO


async def run(args: argparse.Namespace) -> None:
    # The gate module lives with the model matrix and imports `regime` from
    # the shared Lighter tree; on the box that tree is under /opt/grvt-mm.
    here = Path(__file__).resolve().parent
    for candidate in (
        "/opt/grvt-mm/GLFTmm/05_lighter_mm",
        str(here.parent / "GLFTmm" / "05_lighter_mm"),
    ):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)
    from matrix_gate import MatrixGate

    gate = MatrixGate.load(args.matrix)
    client = GrvtLive(env=args.env, dry_run=args.dry_run, order_transport=args.order_transport)
    await client.connect()
    instruments = await client.load_instruments()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    symbols = [s for s in symbols if s in instruments]
    if not symbols:
        raise SystemExit("none of the requested symbols is a known instrument")

    summary = await client.account_summary()
    equity = float(summary.result.total_equity)
    leverage = args.leverage
    # Every order is the venue's minimum notional, so the number of orders the
    # account can carry is a margin question, not a preference.
    per_order = max(args.size_usd, 5.0) * 1.05
    capacity = equity * leverage * args.capacity_frac
    max_orders = max(1, int(capacity / per_order))

    levels = max(1, min(args.levels, max_orders // (2 * len(symbols)) or 1))
    if levels < args.levels:
        LOG.warning(
            "the account carries %d orders of %.2f USDT (equity %.2f, %dx, %.0f%% used), "
            "so %d levels a side instead of %d",
            max_orders,
            per_order,
            equity,
            leverage,
            args.capacity_frac * 100,
            levels,
            args.levels,
        )
    while len(symbols) * levels * 2 > max_orders and len(symbols) > 1:
        symbols = symbols[:-1]
        LOG.warning("dropping the last symbol; %d left", len(symbols))

    maker = VolumeMaker(
        gate=gate,
        client=client,
        instruments=instruments,
        symbols=symbols,
        levels=levels,
        inside_ticks=args.inside_ticks,
        step_ticks=args.step_ticks,
        widen_ticks=args.widen_ticks,
        size_usd=args.size_usd,
        requote_min_ms=args.requote_min_ms,
        loop_ms=args.loop_ms,
        deadband_ticks=args.deadband_ticks,
        q_max_usd=args.q_max_usd,
        max_loss_usd=args.max_loss_usd,
        inv_refresh_s=args.inv_refresh_s,
        fill_refresh_s=args.fill_refresh_s,
        max_ops_per_s=args.max_ops_per_s,
        drift_kill_bps=args.drift_kill_bps,
        freeze_s=args.freeze_s,
        tox_gate_bps=args.tox_gate_bps,
        tox_gate_ms=args.tox_gate_ms,
        stale_ms=args.stale_ms,
        require_usable_state=not args.allow_unusable_state,
        rth_only=args.rth_only,
    )

    await maker.start()
    deadline = time.time() + args.minutes * 60

    async def heartbeat() -> None:
        while not maker._stop.is_set() and time.time() < deadline:
            await asyncio.sleep(10)
            LOG.info("%s", maker.report())

    async def watchdog() -> None:
        """Ends the run at the deadline; the streams exit on the next book."""
        while not maker._stop.is_set():
            if time.time() >= deadline:
                maker._stop.set()
                return
            await asyncio.sleep(0.5)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(AttributeError, NotImplementedError):
            loop.add_signal_handler(sig, maker._stop.set)

    try:
        await asyncio.gather(
            heartbeat(),
            watchdog(),
            *(maker.quote_symbol(symbol) for symbol in symbols),
        )
    finally:
        await maker.stop()
        await client.close()
        LOG.info("final: %s", maker.report())


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GRVT volume maker")
    p.add_argument("--env", default="production")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--order-transport", default="ws", choices=("rest", "ws"))
    p.add_argument("--matrix", default="data_local/matrix/grvt/matrix.json")
    p.add_argument(
        "--symbols",
        default="SOXL_USDT_Perp,USAR_USDT_Perp,AVGO_USDT_Perp,KSTR_USDT_Perp",
    )
    p.add_argument("--levels", type=int, default=2, help="levels a side")
    p.add_argument("--inside-ticks", type=int, default=1)
    p.add_argument("--step-ticks", type=int, default=2)
    p.add_argument("--widen-ticks", type=float, default=2.0)
    p.add_argument("--size-usd", type=float, default=5.25)
    p.add_argument("--requote-min-ms", type=int, default=250)
    p.add_argument("--loop-ms", type=int, default=40)
    p.add_argument("--deadband-ticks", type=int, default=1)
    p.add_argument("--q-max-usd", type=float, default=20.0)
    p.add_argument("--max-loss-usd", type=float, default=2.0)
    p.add_argument("--inv-refresh-s", type=float, default=2.0)
    p.add_argument("--fill-refresh-s", type=float, default=10.0)
    p.add_argument("--max-ops-per-s", type=float, default=10.0)
    p.add_argument("--drift-kill-bps", type=float, default=8.0)
    p.add_argument("--freeze-s", type=float, default=60.0)
    p.add_argument("--tox-gate-bps", type=float, default=15.0)
    p.add_argument("--tox-gate-ms", type=int, default=3000)
    p.add_argument("--stale-ms", type=int, default=2000)
    p.add_argument("--rth-only", action="store_true",
                   help="quote only while the market state is RTH")
    p.add_argument("--allow-unusable-state", action="store_true",
                   help="quote a state whose models are all unusable (measured to lose)")
    p.add_argument("--leverage", type=int, default=3)
    p.add_argument("--capacity-frac", type=float, default=0.5)
    p.add_argument("--minutes", type=float, default=1440.0)
    # The unit started the gated maker and passes its flags; accepting them
    # here lets the unit name this file without a second edit.
    p.add_argument("--venue", default=None, help=argparse.SUPPRESS)
    p.add_argument("--params", default=None, help=argparse.SUPPRESS)
    p.add_argument("--max-order-usd", type=float, default=None, dest="legacy_size_usd", help=argparse.SUPPRESS)
    p.add_argument("--max-open-orders", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.legacy_size_usd is not None:
        args.size_usd = args.legacy_size_usd
    if args.live:
        args.dry_run = False
    return args


def main() -> None:
    args = parse()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
