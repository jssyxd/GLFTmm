"""The GRVT market maker: quote post-only, and only where the matrix says so.

The loop is deliberately small. The decisions that matter are:

* **The matrix gate decides whether a symbol may be quoted at all.** A cell
  that is missing, untrained, or trained but not usable means no quote. The
  existing Lighter loop treats a missing model as a prediction of zero, which
  passes its threshold, so a symbol with no model is quoted with no gate on
  it. That is the opposite of the rule, and it fails silently.
* **The per-state threshold replaces the flat one.** The parameters carry one
  `toxic_up_thr` for every market state; the matrix carries one per state, so
  the threshold that applies is the one for the state the market is in now.
* **The order size respects the account.** The venue's minimum notional and
  the money in the account are both hard bounds, and on a small account the
  money is the binding one.

The program starts in dry-run mode. It places no order until it is told to.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import os
import sys
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grvt_live import Book, GrvtLive, VenueOrder  # noqa: E402

LOG = logging.getLogger("grvt_mm.run")


@dataclasses.dataclass
class Quote:
    """One side of a quote."""

    side: str
    price: Decimal
    size: Decimal
    notional: Decimal


@dataclasses.dataclass
class SymbolState:
    """What the loop remembers about one symbol."""

    symbol: str
    params: object
    resting: dict[str, VenueOrder] = dataclasses.field(default_factory=dict)
    inventory_usd: float = 0.0
    filled_usd: float = 0.0
    quotes: int = 0
    skips: int = 0


class GrvtMarketMaker:
    """Quotes a set of GRVT symbols, gated by the model matrix."""

    def __init__(
        self,
        *,
        gate,
        params: dict[str, object],
        client: GrvtLive,
        max_order_usd: float,
        q_max_usd: float,
        max_open_orders: int,
        max_loss_usd: float,
        inside_ticks: int = 1,
    ) -> None:
        self.gate = gate
        self.params = params
        self.client = client
        self.max_order_usd = max_order_usd
        self.q_max_usd = q_max_usd
        self.max_open_orders = max_open_orders
        self.max_loss_usd = max_loss_usd
        self.inside_ticks = inside_ticks
        self._last_inventory_ms = 0
        self.states: dict[str, SymbolState] = {
            symbol: SymbolState(symbol=symbol, params=params[symbol])
            for symbol in params
            if symbol in params
        }

    # ------------------------------------------------------------------ sizing

    def order_notional(self, state: SymbolState, side: str) -> float:
        """The notional of one order.

        The venue's minimum notional is a floor. The account's money is a
        ceiling, and on a small account it is the binding one: an order that
        is a large fraction of the account is one fill away from the account
        being gone.

        The shared Lighter sizing carries a hard 10.0 USDT floor, which is
        right for a Lighter account and wrong for this one, so the sizing
        here is the venue's own.
        """
        params = state.params
        minimum = float(getattr(params, "min_quote_usd", 5.0)) * 1.05

        # The room left on this side, which depends on the direction: a
        # long inventory has to be sellable, so the sell side's room grows with
        # it while the buy side's shrinks.
        room = self.q_max_usd - state.inventory_usd if side == "buy" else self.q_max_usd + state.inventory_usd
        budget = min(self.max_order_usd, max(0.0, room))

        if budget < minimum:
            # The venue's minimum does not fit in what is left, so nothing is
            # sent. This is the case that matters on a small account.
            return 0.0
        return max(minimum, budget)

    def size_for(self, state: SymbolState, price: Decimal, notional: float) -> Decimal:
        """The size for a notional, as a whole number of the venue's steps."""
        params = state.params
        min_base = Decimal(str(getattr(params, "min_base", 0.01)))
        size = (Decimal(str(notional)) / price / min_base).to_integral_value(rounding="ROUND_CEILING")
        size *= min_base
        return size

    def quote_pair(self, state: SymbolState, book: Book) -> tuple[Quote | None, Quote | None]:
        """The two sides to quote, or None where a side may not be quoted."""
        params = state.params
        bid = book.best_bid
        ask = book.best_ask
        if bid is None or ask is None or book.is_crossed():
            return None, None

        mid = (bid + ask) / 2

        # The price has to sit on the venue's own tick. The parameter's tick in
        # basis points is a starting point, not the venue's grid, and a price
        # off the grid is refused.
        try:
            tick = self.client.instrument(state.symbol).tick_size
        except Exception:  # noqa: BLE001
            tick = Decimal(str(getattr(params, "tick_bps", 2.0))) / 10000 * mid
        if tick <= 0:
            return None, None

        # The half-spread floor, plus one tick of edge against the touch, so the
        # order rests rather than crossing.
        half_floor_bps = float(getattr(params, "half_floor_bps", 2.0))
        half = mid * Decimal(str(half_floor_bps)) / 10000

        bid_px = (bid - half).quantize(tick, rounding="ROUND_FLOOR")
        ask_px = (ask + half).quantize(tick, rounding="ROUND_CEILING")

        # Never cross the touch: a post-only order that crosses is rejected.
        bid_px = min(bid_px, bid)
        ask_px = max(ask_px, ask)
        if self.inside_ticks:
            bid_px = min(bid_px + self.inside_ticks * tick, ask - tick)
            ask_px = max(ask_px - self.inside_ticks * tick, bid + tick)
        if bid_px >= ask_px or bid_px <= 0:
            return None, None

        # The inventory bound: do not buy more than the cap, do not sell more
        # than the cap.
        if state.inventory_usd >= self.q_max_usd:
            return None, self._side(state, "sell", ask_px)
        if state.inventory_usd <= -self.q_max_usd:
            return self._side(state, "buy", bid_px), None

        return self._side(state, "buy", bid_px), self._side(state, "sell", ask_px)

    def _side(self, state: SymbolState, side: str, price: Decimal) -> Quote | None:
        notional = self.order_notional(state, side)
        if notional <= 0:
            return None
        size = self.size_for(state, price, notional)
        if size <= 0:
            return None
        return Quote(side=side, price=price, size=size, notional=Decimal(str(notional)))

    # ------------------------------------------------------------------- quoting

    async def refresh_inventory(self) -> None:
        """Reads the venue's net position into the maker's state.

        A maker that decides on its own accounting will drift: a fill arrives
        asynchronously, and an unfilled or partially filled order is not the
        position. The venue knows, so the venue is asked.
        """
        try:
            positions = await self.client.positions()
        except Exception as exc:  # noqa: BLE001
            LOG.warning("the positions could not be read: %s", exc)
            return
        for symbol, state in self.states.items():
            notional, unrealised = positions.get(symbol, (0, 0))
            state.inventory_usd = float(notional)
            state.filled_usd = float(unrealised)

        # The loss budget is checked against the venue's own unrealised figure
        # rather than the program's accounting, because the program's
        # accounting is wrong the moment a fill arrives.
        if abs(self.total_unrealised()) >= self.max_loss_usd:
            LOG.error(
                "the loss budget of %.2f USDT is spent (unrealised %.2f); flattening and stopping",
                self.max_loss_usd,
                self.total_unrealised(),
            )
            await self.cancel_everything()
            raise SystemExit(0)

    async def on_book(self, state: SymbolState, book: Book) -> None:
        """Decides and places for one book update."""
        now_ms = int(time.time() * 1000)
        symbol = state.symbol

        # At most every five seconds, because the venue is a network call and
        # the book updates many times a second.
        if now_ms - self._last_inventory_ms >= 5000:
            self._last_inventory_ms = now_ms
            await self.refresh_inventory()

        if abs(state.filled_usd) >= self.max_loss_usd:
            # The kill switch: the loss budget is spent, so nothing new is sent.
            state.skips += 1
            await self.cancel_all(state)
            return

        # Each side is gated by the model that protects it: an ask by the up
        # model, a bid by the down model. A cell whose other direction failed
        # does not veto a side that has its own protection.
        allow = {
            side: self.gate.verdict_for_side(symbol, now_ms, side)
            for side in ("bid", "ask")
        }
        for side, verdict in allow.items():
            if not verdict.quote:
                LOG.debug("%s: the %s is not quoted (%s)", symbol, side, verdict.reason)

        if not allow["bid"].quote and not allow["ask"].quote:
            state.skips += 1
            await self.cancel_all(state)
            return

        bid_quote, ask_quote = self.quote_pair(state, book)
        if not allow["bid"].quote:
            bid_quote = None
        if not allow["ask"].quote:
            ask_quote = None
        if bid_quote is None and ask_quote is None:
            state.skips += 1
            await self.cancel_all(state)
            return

        for quote in (bid_quote, ask_quote):
            if quote is None:
                continue
            if self.open_order_count() >= self.max_open_orders:
                break
            await self.requote(state, quote)

    async def requote(self, state: SymbolState, quote: Quote) -> None:
        """Places the order, replacing one that is already resting on that side."""
        resting = state.resting.get(quote.side)
        if resting is not None:
            if resting.limit_price == quote.price and resting.size == quote.size:
                return
            await self.client.cancel(resting.order_id)
            state.resting.pop(quote.side, None)

        try:
            order_id = await self.client.place_post_only(
                state.symbol,
                quote.price,
                quote.size,
                is_buying=quote.side == "buy",
            )
        except Exception as exc:  # noqa: BLE001
            LOG.error("%s: the %s order was refused: %s", state.symbol, quote.side, exc)
            return

        state.resting[quote.side] = VenueOrder(
            order_id=order_id,
            client_order_id=0,
            instrument=state.symbol,
            size=quote.size,
            limit_price=quote.price,
            is_buying=quote.side == "buy",
        )
        state.quotes += 1
        LOG.info(
            "%s: %s %s @ %s (notional %s)%s",
            state.symbol,
            quote.side,
            quote.size,
            quote.price,
            quote.notional,
            " [dry run]" if self.client.dry_run else "",
        )

    async def cancel_all(self, state: SymbolState) -> None:
        """Takes down everything resting on a symbol."""
        for side in list(state.resting):
            order = state.resting.pop(side)
            try:
                await self.client.cancel(order.order_id)
            except Exception as exc:  # noqa: BLE001
                LOG.error("%s: the %s order was not cancelled: %s", state.symbol, side, exc)

    def total_unrealised(self) -> float:
        return sum(state.filled_usd for state in self.states.values())

    def open_order_count(self) -> int:
        return sum(len(state.resting) for state in self.states.values())

    async def cancel_everything(self) -> None:
        """Takes down every resting order, on the way out."""
        for state in self.states.values():
            await self.cancel_all(state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The GRVT market maker")
    parser.add_argument("--venue", default="grvt")
    parser.add_argument("--symbols", required=True, help="comma list, or a path to a file")
    parser.add_argument("--matrix", required=True, help="the venue matrix index")
    parser.add_argument("--params", required=True, help="the parameter registry")
    parser.add_argument("--max-order-usd", type=float, default=6.0)
    parser.add_argument("--q-max-usd", type=float, default=6.0)
    parser.add_argument("--max-open-orders", type=int, default=2)
    parser.add_argument("--max-loss-usd", type=float, default=1.0)
    parser.add_argument("--inside-ticks", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=10.0, help="how long to run")
    parser.add_argument(
        "--live",
        action="store_true",
        help="place real orders. Without it the program only counts what it would do.",
    )
    return parser


async def run(args: argparse.Namespace) -> int:
    sys.path.insert(0, "/opt/grvt-mm/GLFTmm/05_lighter_mm")
    from matrix_gate import MatrixGate  # noqa: E402
    from params import load as load_params  # noqa: E402

    gate = MatrixGate.load(args.matrix)
    params = load_params(args.params)
    LOG.info("the matrix holds %d symbols: %s", len(gate.symbols), gate.summary())

    if os.path.exists(args.symbols):
        wanted = [
            line.strip()
            for line in open(args.symbols, encoding="utf-8")
            if line.strip() and not line.startswith("#")
        ]
    else:
        wanted = [s.strip() for s in args.symbols.split(",") if s.strip()]

    # The registry keys its markets by "<venue>:<symbol>", so a symbol may be
    # under either key.
    def _lookup(symbol: str):
        for key in (symbol, f"{args.venue}:{symbol}"):
            if key in params:
                return params[key]
        return None

    selected = {}
    missing = []
    for symbol in wanted:
        found = _lookup(symbol)
        if found is None:
            missing.append(symbol)
        else:
            selected[symbol] = found
    if missing:
        LOG.warning("no parameters for: %s", ", ".join(missing))
    if not selected:
        LOG.error("nothing to quote")
        return 1

    client = GrvtLive(env="production", dry_run=not args.live)
    await client.connect()
    await client.load_instruments()
    await client.arm_dead_man_switch(60)
    client.start_dead_man_refresh(60)

    maker = GrvtMarketMaker(
        gate=gate,
        params=selected,
        client=client,
        max_order_usd=args.max_order_usd,
        q_max_usd=args.q_max_usd,
        max_open_orders=args.max_open_orders,
        max_loss_usd=args.max_loss_usd,
        inside_ticks=args.inside_ticks,
    )

    deadline = time.time() + args.minutes * 60

    async def quote_symbol(symbol: str) -> None:
        """Streams one symbol until the deadline.

        Every symbol runs concurrently. A loop that awaited one symbol's book
        until the deadline would only ever quote the first one in the list,
        which is what a roster is for avoiding.
        """
        state = maker.states[symbol]
        try:
            async for book in client.book_stream(symbol, rate_ms=100):
                if time.time() >= deadline:
                    break
                await maker.on_book(state, book)
        except Exception as exc:  # noqa: BLE001
            LOG.error("%s: the book stream failed: %s", symbol, exc)

    try:
        await asyncio.gather(*(quote_symbol(s) for s in selected))
    finally:
        await maker.cancel_everything()
        await client.close()

    return 0


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("GRVT_MM_LOG", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = build_parser().parse_args()
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
