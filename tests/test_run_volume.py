"""The volume maker's behaviour: it quotes, it churns, and it widens.

The point of this maker is turnover, so the tests assert what a consumer of
it would observe: orders resting on both sides, a moved touch producing a
replacement, and a weaker model signal pushing the quote away from the touch
instead of silencing it.
"""

from __future__ import annotations

import asyncio
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "grvt_mm"))

import run_volume  # noqa: E402
from grvt_live import Book, Instrument  # noqa: E402
from run_volume import VolumeMaker  # noqa: E402


class FakeGate:
    def __init__(self, width: float = 1.0, quotable: bool = True, state: str = "RTH") -> None:
        self.width = width
        self.quotable = quotable
        self.state = state

    def width_signal(self, symbol: str, ts_ms: int, side: str) -> float:
        return self.width

    def state_quotable(self, symbol: str, ts_ms: int) -> bool:
        return self.quotable

    def market_state(self, ts_ms: int, symbol: str) -> str:
        return self.state


class FakeClient:
    def __init__(self) -> None:
        self.placed: list[tuple[str, Decimal, Decimal, bool]] = []
        self.cancelled: list[str] = []
        self._next = 0

    async def place_post_only_fast(self, symbol, price, size, *, is_buying):
        self._next += 1
        self.placed.append((symbol, price, size, is_buying))
        return self._next

    async def cancel_client(self, client_order_id: int) -> None:
        self.cancelled.append(str(client_order_id))

    async def cancel_all(self) -> int:
        return 0

    async def arm_dead_man_switch(self, countdown_seconds: int = 60) -> None:
        return None

    def start_dead_man_refresh(self, countdown_seconds: int = 60) -> None:
        return None


INSTRUMENT = Instrument(
    name="T",
    tick_size=Decimal("0.01"),
    min_size=Decimal("0.01"),
    min_notional=Decimal("5"),
    price_decimals=2,
    size_decimals=2,
)


def make(width: float = 1.0, levels: int = 2, quotable: bool = True,
         state: str = "RTH") -> tuple[VolumeMaker, FakeClient]:
    client = FakeClient()
    maker = VolumeMaker(
        gate=FakeGate(width, quotable, state),
        client=client,
        instruments={"T": INSTRUMENT},
        symbols=["T"],
        levels=levels,
        size_usd=5.25,
        requote_min_ms=0,
        loop_ms=1,
    )
    return maker, client


def book(bid: str, ask: str) -> Book:
    b = Book(instrument="T")
    b.bids[Decimal(bid)] = Decimal("10")
    b.asks[Decimal(ask)] = Decimal("10")
    return b


def test_places_a_level_each_side_at_the_touch(monkeypatch):
    monkeypatch.setattr("run_volume.time.time", lambda: 1_000_000.0)
    maker, client = make()

    asyncio.run(maker.on_book(book("100.00", "100.02")))

    assert len(client.placed) == 4, "two levels a side should rest"
    buys = [p for p in client.placed if p[3]]
    sells = [p for p in client.placed if not p[3]]
    assert len(buys) == 2 and len(sells) == 2
    assert max(p[1] for p in buys) < min(p[1] for p in sells), "the book must not cross"


def test_an_unchanged_book_does_not_churn(monkeypatch):
    monkeypatch.setattr("run_volume.time.time", lambda: 1_000_000.0)
    maker, client = make()

    asyncio.run(maker.on_book(book("100.00", "100.02")))
    first = len(client.placed)
    asyncio.run(maker.on_book(book("100.00", "100.02")))

    assert len(client.placed) == first
    assert not client.cancelled


def test_a_moved_touch_replaces_the_level(monkeypatch):
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr("run_volume.time.time", lambda: clock["now"])
    maker, client = make()

    asyncio.run(maker.on_book(book("100.00", "100.02")))
    first = len(client.placed)

    clock["now"] += 1.0
    asyncio.run(maker.on_book(book("100.02", "100.04")))

    assert len(client.placed) > first, "a moved touch should replace the quote"
    assert client.cancelled, "the old levels should be cancelled, not left behind"


def test_a_sharp_move_cancels_and_freezes(monkeypatch):
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr("run_volume.time.time", lambda: clock["now"])
    maker, client = make()

    asyncio.run(maker.on_book(book("100.00", "100.02")))
    placed = len(client.placed)

    clock["now"] += 1.0
    asyncio.run(maker.on_book(book("100.60", "100.62")))

    assert len(client.placed) == placed, "the kill must not place into the move"
    assert client.cancelled, "the resting levels must come down"
    assert maker.frozen_until["T"] > clock["now"]


def test_a_weaker_signal_quotes_further_out(monkeypatch):
    monkeypatch.setattr("run_volume.time.time", lambda: 1_000_000.0)
    strong, strong_client = make(width=1.0)
    weak, weak_client = make(width=2.0)

    asyncio.run(strong.on_book(book("100.00", "100.02")))
    asyncio.run(weak.on_book(book("100.00", "100.02")))

    strong_buy = max(p[1] for p in strong_client.placed if p[3])
    weak_buy = max(p[1] for p in weak_client.placed if p[3])
    assert weak_buy < strong_buy, "a weaker model should quote further from the touch"


def test_a_symbol_outside_the_matrix_takes_its_orders_down(monkeypatch):
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr("run_volume.time.time", lambda: clock["now"])
    maker, client = make()

    asyncio.run(maker.on_book(book("100.00", "100.02")))
    assert client.placed

    maker.gate = FakeGate(0.0)
    clock["now"] += 1.0
    asyncio.run(maker.on_book(book("100.00", "100.02")))

    assert client.cancelled, "a symbol with no cell must not leave orders resting"


def test_a_state_without_a_usable_model_is_not_quoted(monkeypatch):
    monkeypatch.setattr("run_volume.time.time", lambda: 1_000_000.0)
    maker, client = make(quotable=False)

    asyncio.run(maker.on_book(book("100.00", "100.02")))

    assert not client.placed, "a state with no usable model must not be quoted"
    assert maker.state_vetoed == 1


def test_rth_only_does_not_quote_outside_rth(monkeypatch):
    monkeypatch.setattr("run_volume.time.time", lambda: 1_000_000.0)
    maker, client = make(state="PRE")
    maker.rth_only = True

    asyncio.run(maker.on_book(book("100.00", "100.02")))

    assert not client.placed, "outside RTH the maker must be idle"
    assert maker.outside_window == 1
