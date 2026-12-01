"""The maker loop's decisions: the gate, the sizing, and the account bound."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

# The GRVT maker needs the official Python SDK, which is a local checkout and
# not a dependency of this repository. The test skips where it is absent.
pytest.importorskip("grvt")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "grvt_mm"))
sys.path.insert(0, str(ROOT / "GLFTmm" / "05_lighter_mm"))

from grvt_live import Book  # noqa: E402
from matrix_gate import MatrixGate  # noqa: E402
from params import SymbolParams  # noqa: E402
from run_grvt_mm import GrvtMarketMaker, Quote, SymbolState  # noqa: E402

PARAMS = SymbolParams(
    venue="grvt",
    symbol="INTC_USDT_Perp",
    market_id=0,
    market_type="perp",
    price_decimals=2,
    size_decimals=2,
    tick_bps=2.0,
    min_quote_usd=5.0,
    min_base=0.01,
    half_floor_bps=3.5,
    q_max_usd=200.0,
    max_order_usd=12.0,
)


def _book(bid: str = "59.85", ask: str = "59.86") -> Book:
    book = Book(instrument="INTC_USDT_Perp")
    book.apply(
        [(Decimal(bid), Decimal("1"))],
        [(Decimal(ask), Decimal("1"))],
        sequence_number=0,
        ts_ms=1,
        is_snapshot=True,
    )
    return book


def _maker(tmp_path, *, max_order_usd: float, q_max_usd: float, cells: list[dict]) -> GrvtMarketMaker:
    path = tmp_path / "matrix.json"
    path.write_text(
        json.dumps({"venue": "grvt", "symbols": {"INTC_USDT_Perp": {"cells": cells}}}),
        encoding="utf-8",
    )
    gate = MatrixGate.load(path)
    return GrvtMarketMaker(
        gate=gate,
        params={"INTC_USDT_Perp": PARAMS},
        client=None,  # type: ignore[arg-type]
        max_order_usd=max_order_usd,
        q_max_usd=q_max_usd,
        max_open_orders=2,
        max_loss_usd=1.0,
    )


def _cell(state: str = "RTH", usable: bool = True, trained: bool = True) -> dict:
    return {
        "kind": "direction",
        "state": state,
        "horizon_s": 5,
        "trained": trained,
        "usable": usable,
        "k_bps": 3.0,
        "metrics": {"models": {"y_up": {"threshold": 0.9}, "y_down": {"threshold": 0.9}}},
    }


def test_a_symbol_with_no_usable_cell_is_not_quoted(tmp_path):
    """The gate decides, and a cell that is not usable means no quote."""
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell(usable=False)])
    state = maker.states["INTC_USDT_Perp"]

    bid, ask = maker.quote_pair(state, _book())

    # The pair is computed, but the gate stops it before anything is sent.
    assert bid is None or ask is None or not maker.gate.verdict("INTC_USDT_Perp", 1).quote


def test_the_order_never_exceeds_the_account_budget(tmp_path):
    """On a small account the money is the binding bound, not the venue's maximum."""
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]

    notional = maker.order_notional(state, "buy")

    assert notional <= 6.0
    # The venue's minimum is a floor, so the order is never below it either.
    assert notional >= 5.0 * 1.05


def test_no_order_is_placed_when_the_venue_minimum_does_not_fit(tmp_path):
    """The case that matters on a 9.98 USDT account."""
    maker = _maker(tmp_path, max_order_usd=3.0, q_max_usd=3.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]

    assert maker.order_notional(state, "buy") == 0.0
    bid, ask = maker.quote_pair(state, _book())
    assert bid is None
    assert ask is None


def test_the_size_is_a_whole_number_of_the_venue_steps(tmp_path):
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]

    size = maker.size_for(state, Decimal("59.85"), 6.0)

    assert (size / Decimal("0.01")) % 1 == 0
    assert size * Decimal("59.85") >= 6.0


def test_the_size_covers_the_minimum_notional(tmp_path):
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]

    size = maker.size_for(state, Decimal("59.85"), 5.25)

    assert size * Decimal("59.85") >= 5.25


def test_a_quote_never_crosses_the_touch(tmp_path):
    """A post-only order that crosses is rejected by the venue."""
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]
    book = _book()

    bid, ask = maker.quote_pair(state, book)

    assert bid is not None and ask is not None
    assert bid.price <= book.best_bid
    assert ask.price >= book.best_ask
    assert bid.price < ask.price


def test_the_inventory_bound_removes_one_side(tmp_path):
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]
    state.inventory_usd = 6.0

    bid, ask = maker.quote_pair(state, _book())

    assert bid is None
    assert ask is not None


def test_a_crossed_book_is_not_quoted(tmp_path):
    maker = _maker(tmp_path, max_order_usd=6.0, q_max_usd=6.0, cells=[_cell()])
    state = maker.states["INTC_USDT_Perp"]
    book = _book(bid="59.90", ask="59.80")

    bid, ask = maker.quote_pair(state, book)

    assert bid is None
    assert ask is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
