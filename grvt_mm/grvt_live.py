"""The GRVT live client: a session, the market data, and the order path.

GRVT is a hybrid exchange. An API key buys a session cookie and a hex private
key signs the mutating calls; either alone is refused. Three gateways carry the
traffic, and the SDK routes them.

Two venue behaviours cost real money if they are not handled, and both were
found by running against prod:

* **The create-order answer carries a placeholder order id.** It answers with
  ``0x00`` for every order. The real id is on the venue's order feed and in
  the venue's list of open orders, and nowhere else, so an order is found by
  matching its client order id against the open orders.
* **The book selector takes one secondary field, the rate.** ``<instrument>[@<rate>]``.
  A second field is refused with "Wrong number of secondary selectors", and
  the refusal happens on the subscription, so it is silent: no error is
  reported and no frame ever arrives.

The credentials come from the environment and are never accepted as arguments,
so they cannot end up in a command line or a log.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import time
from collections.abc import AsyncIterator, Iterable
from decimal import Decimal
from typing import Any

from grvt import enums, models as m
from grvt._generated.client import AsyncGrvt
from grvt._runtime.signing.signer import PrivateKeySigner

LOG = logging.getLogger("grvt_mm.grvt_live")

# The venue's own range for the dead man's switch countdown, in seconds.
DEAD_MAN_MIN_SECONDS = 1
DEAD_MAN_MAX_SECONDS = 300


class GrvtError(RuntimeError):
    """Base class for the errors this module raises."""


class GrvtConfigError(GrvtError):
    """The configuration is wrong, and no request will fix it."""


@dataclasses.dataclass(frozen=True)
class Instrument:
    """What the venue says about one instrument."""

    name: str
    tick_size: Decimal
    min_size: Decimal
    min_notional: Decimal
    price_decimals: int
    size_decimals: int

    def size_for_notional(self, price: Decimal, notional: Decimal) -> Decimal:
        """The smallest size whose notional covers `notional`, as a whole step count.

        The venue's minimum is a notional, and the size has to be a whole
        number of steps of the minimum size. Rounding the notional up to a
        whole integer is wrong, because the step is usually smaller than one
        contract, so the step count is computed and then multiplied by the
        step.
        """
        if price <= 0:
            raise GrvtError(f"{self.name}: the price {price} is not positive")
        if self.min_size <= 0:
            raise GrvtError(f"{self.name}: the minimum size {self.min_size} is not positive")

        steps = (notional / price / self.min_size).to_integral_value(rounding="ROUND_CEILING")
        size = steps * self.min_size
        if size <= 0:
            size = self.min_size
        return size

    def min_size_for_price(self, price: Decimal) -> Decimal:
        """The smallest size the venue accepts at this price."""
        return self.size_for_notional(price, self.min_notional)


@dataclasses.dataclass
class Book:
    """A merged book for one instrument.

    The venue sends a full snapshot first and then only the levels that
    changed, with the ABSOLUTE size at each price, where a size of zero means
    the level is gone. A snapshot replaces the book.
    """

    instrument: str
    bids: dict[Decimal, Decimal] = dataclasses.field(default_factory=dict)
    asks: dict[Decimal, Decimal] = dataclasses.field(default_factory=dict)
    sequence_number: int = 0
    ts_ms: int = 0
    is_snapshot: bool = False

    def apply(
        self,
        bids: Iterable[tuple[Decimal, Decimal]],
        asks: Iterable[tuple[Decimal, Decimal]],
        sequence_number: int,
        ts_ms: int,
        is_snapshot: bool,
    ) -> "Book":
        """Applies one frame. A snapshot replaces the book, a delta changes levels."""
        if is_snapshot:
            self.bids = {}
            self.asks = {}

        for side, levels in ((self.bids, bids), (self.asks, asks)):
            for price, size in levels:
                if size <= 0:
                    side.pop(price, None)
                else:
                    side[price] = size

        self.sequence_number = sequence_number
        self.ts_ms = ts_ms
        # Whether the last frame applied was a snapshot, so a consumer can tell
        # a whole book from a change to one.
        self.is_snapshot = is_snapshot
        return self

    @property
    def best_bid(self) -> Decimal | None:
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return min(self.asks) if self.asks else None

    @property
    def mid(self) -> Decimal | None:
        bid, ask = self.best_bid, self.best_ask
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2

    def is_crossed(self) -> bool:
        bid, ask = self.best_bid, self.best_ask
        return bid is not None and ask is not None and bid > ask


@dataclasses.dataclass
class VenueOrder:
    """One order as the venue reports it."""

    order_id: str
    client_order_id: int
    instrument: str
    size: Decimal
    limit_price: Decimal | None
    is_buying: bool
    status: str = ""

    @classmethod
    def from_venue(cls, order: Any) -> "VenueOrder | None":
        """Reads a venue order, or None when it carries no usable order id."""
        order_id = getattr(order, "order_id", None)
        if not order_id:
            return None
        legs = getattr(order, "legs", None) or []
        if not legs:
            return None
        leg = legs[0]
        state = getattr(order, "state", None)
        return cls(
            order_id=str(order_id),
            client_order_id=int(getattr(order.metadata, "client_order_id", 0) or 0),
            instrument=str(getattr(leg, "instrument", "")),
            size=Decimal(str(getattr(leg, "size", 0) or 0)),
            limit_price=(
                Decimal(str(leg.limit_price)) if getattr(leg, "limit_price", None) is not None else None
            ),
            is_buying=bool(getattr(leg, "is_buying_asset", False)),
            status=str(getattr(state, "status", "") or ""),
        )


def _credentials() -> tuple[str, str, int]:
    """The credentials, from the environment.

    Nothing is accepted as an argument, so a credential cannot reach a command
    line or a log.
    """
    api_key = os.environ.get("GRVT_API_KEY", "").strip()
    private_key = os.environ.get("GRVT_PRIVATE_KEY", "").strip()
    sub_account = os.environ.get("GRVT_SUB_ACCOUNT_ID", "").strip()

    missing = [
        name
        for name, value in (
            ("GRVT_API_KEY", api_key),
            ("GRVT_PRIVATE_KEY", private_key),
            ("GRVT_SUB_ACCOUNT_ID", sub_account),
        )
        if not value
    ]
    if missing:
        raise GrvtConfigError(f"missing credentials in the environment: {', '.join(missing)}")

    try:
        sub_account_id = int(sub_account)
    except ValueError as exc:
        raise GrvtConfigError("GRVT_SUB_ACCOUNT_ID must be a number") from exc

    if sub_account_id == 0:
        raise GrvtConfigError(
            "GRVT_SUB_ACCOUNT_ID 0 is the funding account: it holds the balance but cannot take orders"
        )

    return api_key, private_key, sub_account_id


class GrvtLive:
    """A live client for GRVT.

    With `dry_run` set, every order that would be sent is counted and logged
    and nothing reaches the venue.
    """

    def __init__(
        self,
        *,
        env: str = "production",
        dry_run: bool = True,
        order_transport: str = "rest",
    ) -> None:
        """`order_transport` is "rest" or "ws".

        A maker that cancels and replaces on every book update pays a full
        HTTPS round trip per order over "rest". The venue accepts the same
        order over the websocket, which is what a churning maker needs.
        """
        api_key, private_key, sub_account_id = _credentials()
        self.sub_account_id = sub_account_id
        self.dry_run = dry_run
        self._instruments: dict[str, Instrument] = {}
        self._client = AsyncGrvt(
            env,
            api_key=api_key,
            signer=PrivateKeySigner(private_key),
            order_transport=order_transport,
        )
        self.orders_sent = 0
        self.orders_cancelled = 0
        self._order_counter = 0
        self._dead_man_task: asyncio.Task | None = None

    async def close(self) -> None:
        """Stops the dead man's switch refresh and closes the session."""
        if self._dead_man_task is not None:
            self._dead_man_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dead_man_task
            self._dead_man_task = None
        await self._client.close()

    # ------------------------------------------------------------------ session

    async def connect(self) -> None:
        """Proves the session. A refused login surfaces here, not on the first order."""
        try:
            await self._client.get_all_instruments()
        except Exception as exc:
            raise GrvtError(f"the GRVT session could not be established: {exc}") from exc

    # -------------------------------------------------------------- instruments

    async def load_instruments(self) -> dict[str, Instrument]:
        """Reads the venue's instrument list."""
        response = await self._client.get_all_instruments()
        instruments: dict[str, Instrument] = {}
        for display in response.result or []:
            name = str(display.instrument)
            instruments[name] = Instrument(
                name=name,
                tick_size=Decimal(str(display.tick_size)),
                min_size=Decimal(str(display.min_size)),
                min_notional=Decimal(str(display.min_notional or 0)),
                price_decimals=int(display.quote_decimals),
                size_decimals=int(display.base_decimals),
            )
        self._instruments = instruments
        return instruments

    def instrument(self, name: str) -> Instrument:
        """One instrument's spec, from the registry."""
        try:
            return self._instruments[name]
        except KeyError as exc:
            raise GrvtError(f"unknown GRVT instrument: {name}") from exc

    # ----------------------------------------------------------------- streams

    async def book_stream(self, instrument: str, rate_ms: int = 100) -> AsyncIterator[Book]:
        """The venue's book for one instrument, merged.

        The selector carries the rate and nothing else. The venue refuses a
        second secondary field with "Wrong number of secondary selectors", and
        the refusal is on the subscription, so it is silent.
        """
        # The depth is deliberately left unset: the venue's selector takes one
        # secondary field, and a second one is refused on the subscription.
        subscription = self._client.orderbook_delta_stream(instrument=instrument, rate=rate_ms)
        book = Book(instrument=instrument)
        async for message in subscription:
            frame = getattr(message, "feed", None)
            if frame is None:
                continue
            sequence = int(getattr(message, "sequence_number", 0) or 0)
            is_snapshot = sequence == 0
            bids = [
                (Decimal(str(level.price)), Decimal(str(level.size)))
                for level in (getattr(frame, "bids", None) or [])
            ]
            asks = [
                (Decimal(str(level.price)), Decimal(str(level.size)))
                for level in (getattr(frame, "asks", None) or [])
            ]
            ts_ms = int(getattr(getattr(frame, "event_time", None), "nanoseconds", 0) or 0) // 1_000_000
            book.apply(bids, asks, sequence, ts_ms, is_snapshot)
            yield book

    async def trade_stream(self, instrument: str, limit: int = 50) -> AsyncIterator[Any]:
        """The venue's prints for one instrument."""
        subscription = self._client.trade_stream(instrument=instrument, limit=limit)
        async for message in subscription:
            yield message

    # ------------------------------------------------------------------ orders

    async def open_orders(self) -> list[VenueOrder]:
        """The venue's open orders for the trading sub account."""
        response = await self._client.open_orders(sub_account_id=self.sub_account_id)
        orders = []
        for order in response.result or []:
            parsed = VenueOrder.from_venue(order)
            if parsed is not None:
                orders.append(parsed)
        return orders

    async def positions(self) -> dict[str, tuple[Decimal, Decimal]]:
        """The venue's net position per instrument, as (notional, unrealised).

        The maker's own inventory has to be the venue's, not what the process
        thinks it sent: a fill arrives asynchronously, and a maker that
        decides on a stale zero will keep selling into the same bound. The
        unrealised profit travels with it so the loss budget can be checked
        against what the venue says the position is worth now.
        """
        response = await self._client.positions(sub_account_id=self.sub_account_id)
        out: dict[str, tuple[Decimal, Decimal]] = {}
        for position in response.result or []:
            instrument = str(getattr(position, "instrument", ""))
            if not instrument:
                continue
            try:
                notional = Decimal(str(getattr(position, "notional", None) or 0))
                unrealised = Decimal(str(getattr(position, "unrealized_pnl", None) or 0))
            except Exception:  # noqa: BLE001
                notional, unrealised = Decimal(0), Decimal(0)
            out[instrument] = (notional, unrealised)
        return out

    async def account_summary(self) -> Any:
        """The trading sub account's equity and free balance."""
        return await self._client.sub_account_summary(sub_account_id=self.sub_account_id)

    async def fills(self, start_time: Any = None, limit: int = 200) -> list[Any]:
        """The fills since `start_time`, for the turnover count."""
        response = await self._client.fill_history(
            sub_account_id=self.sub_account_id,
            start_time=start_time,
            limit=limit,
        )
        return list(getattr(response, "result", None) or [])

    async def find_order(self, client_order_id: int) -> VenueOrder | None:
        """The open order with this client order id.

        This is how the real venue order id is found, because the create-order
        answer carries a placeholder.
        """
        for order in await self.open_orders():
            if order.client_order_id == client_order_id:
                return order
        return None

    def _next_client_order_id(self) -> int:
        """A client order id, unique within the process.

        A timestamp alone collides when two orders are made in the same
        millisecond, and the venue refuses a second order carrying a client
        order id that is still active. The counter is what makes it unique.
        """
        self._order_counter += 1
        return (1 << 63) | ((int(time.time() * 1000) & 0x3FFF_FFFF) << 20) | (self._order_counter & 0xFFFFF)

    async def place_post_only(
        self,
        instrument: str,
        price: Decimal,
        size: Decimal,
        *,
        is_buying: bool,
        client_order_id: int | None = None,
    ) -> str:
        """Places a post-only limit order and returns the venue's real order id.

        The order is sized by the caller, because only the caller knows the
        minimum notional it is trying to reach.
        """
        spec = self.instrument(instrument)
        if price <= 0:
            raise GrvtError(f"{instrument}: the price {price} is not positive")
        if size <= 0:
            raise GrvtError(f"{instrument}: the size {size} is not positive")
        if price * size < spec.min_notional:
            raise GrvtError(
                f"{instrument}: the order's notional {price * size} is below the minimum {spec.min_notional}"
            )

        if client_order_id is None:
            client_order_id = self._next_client_order_id()

        if self.dry_run:
            self.orders_sent += 1
            LOG.info(
                "dry run: would place %s %s %s @ %s (client order id %s)",
                "buy" if is_buying else "sell",
                size,
                instrument,
                price,
                client_order_id,
            )
            return f"dry-run-{client_order_id}"

        leg = m.OrderLeg(
            instrument=instrument,
            size=size,
            limit_price=price,
            is_buying_asset=is_buying,
        )
        order = m.OrderInput(
            sub_account_id=str(self.sub_account_id),
            time_in_force=enums.TimeInForce.GOOD_TILL_TIME,
            post_only=True,
            legs=[leg],
            metadata=m.OrderMetadataInput(client_order_id=str(client_order_id)),
        )

        await self._client.create_order(order=order)

        # The answer's order id is a placeholder, so the real one is looked up.
        deadline = time.time() + 10.0
        while time.time() < deadline:
            found = await self.find_order(client_order_id)
            if found is not None:
                return found.order_id
            await asyncio.sleep(0.25)

        raise GrvtError(
            f"the order {client_order_id} was accepted but its venue order id did not appear"
        )

    async def place_post_only_fast(
        self,
        instrument: str,
        price: Decimal,
        size: Decimal,
        *,
        is_buying: bool,
        client_order_id: int | None = None,
    ) -> int:
        """Places the order and returns the client order id, without a lookup.

        The answer to create carries a placeholder order id, so
        `place_post_only` polls `open_orders` until the real one appears. That
        polls an endpoint the venue rate limits, once a place, and a maker that
        churns cannot afford it. The venue accepts a cancel by client order id
        (``ApiCancelOrderRequest.client_order_id``), so the client id is the
        handle and the venue id is never needed.
        """
        spec = self.instrument(instrument)
        if price <= 0 or size <= 0:
            raise GrvtError(f"{instrument}: the price {price} and the size {size} must be positive")
        if price * size < spec.min_notional:
            raise GrvtError(
                f"{instrument}: the order's notional {price * size} is below the minimum {spec.min_notional}"
            )
        if client_order_id is None:
            client_order_id = self._next_client_order_id()

        if self.dry_run:
            self.orders_sent += 1
            LOG.info(
                "dry run: would place %s %s %s @ %s (client order id %s)",
                "buy" if is_buying else "sell",
                size,
                instrument,
                price,
                client_order_id,
            )
            return client_order_id

        order = m.OrderInput(
            sub_account_id=str(self.sub_account_id),
            time_in_force=enums.TimeInForce.GOOD_TILL_TIME,
            post_only=True,
            legs=[
                m.OrderLeg(
                    instrument=instrument,
                    size=size,
                    limit_price=price,
                    is_buying_asset=is_buying,
                )
            ],
            metadata=m.OrderMetadataInput(client_order_id=str(client_order_id)),
        )
        await self._client.create_order(order=order)
        self.orders_sent += 1
        return client_order_id

    async def cancel_client(self, client_order_id: int) -> None:
        """Cancels an order by its client order id, the venue's own handle."""
        if self.dry_run:
            LOG.info("dry run: would cancel client order %s", client_order_id)
            return
        await self._client.cancel_order(
            sub_account_id=self.sub_account_id,
            client_order_id=str(client_order_id),
        )

    async def cancel_by_client_order_id(self, client_order_id: int) -> str | None:
        """Cancels an order by its client order id, and returns the venue order id."""
        found = await self.find_order(client_order_id)
        if found is None:
            return None
        return await self.cancel(found.order_id)

    async def cancel(self, venue_order_id: str) -> str:
        """Cancels an order by its venue order id."""
        if self.dry_run:
            self.orders_cancelled += 1
            LOG.info("dry run: would cancel %s", venue_order_id)
            return venue_order_id

        await self._client.cancel_order(
            sub_account_id=self.sub_account_id,
            order_id=venue_order_id,
        )
        self.orders_cancelled += 1
        return venue_order_id

    async def cancel_all(self) -> int:
        """Cancels every open order of the trading sub account."""
        if self.dry_run:
            orders = await self.open_orders()
            for order in orders:
                await self.cancel(order.order_id)
            return len(orders)
        response = await self._client.cancel_all_orders(sub_account_id=self.sub_account_id)
        return len(getattr(response.result, "cancelled", []) or [])

    # ----------------------------------------------------------- dead man's switch

    async def arm_dead_man_switch(self, countdown_seconds: int = 60) -> None:
        """Arms the venue's dead man's switch.

        If the countdown reaches zero without being refreshed, the venue
        cancels every open order of the sub account. It is the venue's own
        mechanism for the case where the process dies and nothing is left to
        cancel the orders.
        """
        if not DEAD_MAN_MIN_SECONDS <= countdown_seconds <= DEAD_MAN_MAX_SECONDS:
            raise GrvtConfigError(
                f"the countdown must be between {DEAD_MAN_MIN_SECONDS} and {DEAD_MAN_MAX_SECONDS} seconds"
            )
        if self.dry_run:
            LOG.info("dry run: would arm the dead man's switch for %ds", countdown_seconds)
            return

        await self._client.cancel_on_disconnect(
            sub_account_id=self.sub_account_id,
            countdown_time=countdown_seconds * 1000,
        )
        LOG.info("armed the dead man's switch for %ds", countdown_seconds)

    async def refresh_dead_man_switch(self, countdown_seconds: int = 60) -> None:
        """Refreshes the countdown. The switch only fires if this stops happening."""
        if self.dry_run:
            return
        await self._client.cancel_on_disconnect(
            sub_account_id=self.sub_account_id,
            countdown_time=countdown_seconds * 1000,
        )

    def start_dead_man_refresh(self, countdown_seconds: int = 60) -> None:
        """Refreshes the countdown on a timer, at a third of the countdown.

        One missed refresh does not fire the switch.
        """
        if self.dry_run:
            return

        async def loop() -> None:
            while True:
                try:
                    await self.refresh_dead_man_switch(countdown_seconds)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    LOG.error("the dead man's switch could not be refreshed: %s", exc)
                await asyncio.sleep(max(1, countdown_seconds // 3))

        self._dead_man_task = asyncio.create_task(loop())
