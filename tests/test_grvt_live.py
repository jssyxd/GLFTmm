"""The GRVT live client's behaviour that can be checked without the venue."""

from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import pytest

# The GRVT maker needs the official Python SDK, which is a local checkout and
# not a dependency of this repository. The test skips where it is absent.
pytest.importorskip("grvt")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grvt_mm"))

from grvt_live import (  # noqa: E402
    Book,
    GrvtConfigError,
    Instrument,
    VenueOrder,
    _credentials,
)

# The venue's own values for INTC_USDT_Perp, read from its instrument list.
INTC = Instrument(
    name="INTC_USDT_Perp",
    tick_size=Decimal("0.01"),
    min_size=Decimal("0.01"),
    min_notional=Decimal("5.0"),
    price_decimals=6,
    size_decimals=9,
)


def test_the_size_covers_the_minimum_notional_as_a_whole_number_of_steps():
    """The minimum is a notional, and the size has to be a whole step count."""
    size = INTC.size_for_notional(Decimal("59.85"), Decimal("5.0"))

    assert size == Decimal("0.09")
    assert size * Decimal("59.85") >= INTC.min_notional
    # A whole number of the minimum size.
    assert (size / INTC.min_size) % 1 == 0


def test_the_size_rounds_up_rather_than_down():
    """A size that lands just under the minimum is refused by the venue."""
    size = INTC.size_for_notional(Decimal("59.99"), Decimal("5.0"))

    assert size * Decimal("59.99") >= Decimal("5.0")


def test_a_minimum_size_larger_than_one_is_respected():
    """The step can be larger than one contract, and the size still has to be whole."""
    spec = Instrument(
        name="X_USDT_Perp",
        tick_size=Decimal("0.01"),
        min_size=Decimal("3"),
        min_notional=Decimal("5.0"),
        price_decimals=6,
        size_decimals=9,
    )

    size = spec.size_for_notional(Decimal("2"), Decimal("5.0"))

    assert size == Decimal("3")
    assert size * Decimal("2") >= Decimal("5.0")


def test_a_price_that_is_not_positive_is_refused():
    with pytest.raises(Exception):
        INTC.size_for_notional(Decimal("0"), Decimal("5.0"))


def test_a_snapshot_replaces_the_book():
    """A snapshot is the whole book, so the levels of the previous one are gone."""
    book = Book(instrument="INTC_USDT_Perp")
    book.apply(
        [(Decimal("59.80"), Decimal("1"))],
        [(Decimal("59.90"), Decimal("2"))],
        sequence_number=0,
        ts_ms=1,
        is_snapshot=True,
    )

    book.apply(
        [(Decimal("59.70"), Decimal("3"))],
        [(Decimal("59.95"), Decimal("4"))],
        sequence_number=1,
        ts_ms=2,
        is_snapshot=True,
    )

    assert Decimal("59.80") not in book.bids
    assert Decimal("59.90") not in book.asks
    assert book.bids[Decimal("59.70")] == Decimal("3")


def test_a_delta_leaves_the_levels_it_does_not_carry():
    """A delta carries only the levels that changed, so the rest stay."""
    book = Book(instrument="INTC_USDT_Perp")
    book.apply(
        [(Decimal("59.80"), Decimal("1"))],
        [(Decimal("59.90"), Decimal("2"))],
        sequence_number=0,
        ts_ms=1,
        is_snapshot=True,
    )

    book.apply(
        [(Decimal("59.70"), Decimal("3"))],
        [],
        sequence_number=1,
        ts_ms=2,
        is_snapshot=False,
    )

    assert book.bids[Decimal("59.80")] == Decimal("1")
    assert book.bids[Decimal("59.70")] == Decimal("3")
    assert book.asks[Decimal("59.90")] == Decimal("2")
    assert not book.is_snapshot


def test_a_delta_changes_only_the_levels_it_carries():
    book = Book(instrument="INTC_USDT_Perp")
    book.apply(
        [(Decimal("59.80"), Decimal("1"))],
        [(Decimal("59.90"), Decimal("2"))],
        sequence_number=0,
        ts_ms=1,
        is_snapshot=True,
    )

    book.apply(
        [(Decimal("59.80"), Decimal("5"))],
        [],
        sequence_number=1,
        ts_ms=2,
        is_snapshot=False,
    )

    assert book.bids[Decimal("59.80")] == Decimal("5")
    assert book.asks[Decimal("59.90")] == Decimal("2")


def test_a_zero_size_level_is_removed():
    book = Book(instrument="INTC_USDT_Perp")
    book.apply(
        [(Decimal("59.80"), Decimal("1"))],
        [(Decimal("59.90"), Decimal("2"))],
        sequence_number=0,
        ts_ms=1,
        is_snapshot=True,
    )

    book.apply(
        [(Decimal("59.80"), Decimal("0"))],
        [],
        sequence_number=1,
        ts_ms=2,
        is_snapshot=False,
    )

    assert Decimal("59.80") not in book.bids


def test_the_book_reports_a_crossed_market():
    book = Book(instrument="INTC_USDT_Perp")
    book.apply(
        [(Decimal("59.95"), Decimal("1"))],
        [(Decimal("59.80"), Decimal("1"))],
        sequence_number=0,
        ts_ms=1,
        is_snapshot=True,
    )

    assert book.is_crossed()


def test_a_venue_order_without_an_order_id_is_not_parsed():
    """The create-order answer's placeholder has no legs, so it parses to nothing."""

    class _Leg:
        instrument = "INTC_USDT_Perp"
        size = Decimal("0.09")
        limit_price = Decimal("59.85")
        is_buying_asset = True

    class _Metadata:
        client_order_id = 123

    class _Order:
        order_id = None
        legs = [_Leg()]
        metadata = _Metadata()
        state = None

    assert VenueOrder.from_venue(_Order()) is None


def test_a_venue_order_is_parsed_with_its_client_order_id():
    class _Leg:
        instrument = "INTC_USDT_Perp"
        size = Decimal("0.09")
        limit_price = Decimal("59.85")
        is_buying_asset = True

    class _Metadata:
        client_order_id = 123

    class _State:
        status = "Open"

    class _Order:
        order_id = "0x01010162032185fe000000000ceb3357"
        legs = [_Leg()]
        metadata = _Metadata()
        state = _State()

    order = VenueOrder.from_venue(_Order())

    assert order is not None
    assert order.order_id == "0x01010162032185fe000000000ceb3357"
    assert order.client_order_id == 123
    assert order.instrument == "INTC_USDT_Perp"
    assert order.limit_price == Decimal("59.85")
    assert order.is_buying
    assert order.status == "Open"


def test_a_missing_credential_names_the_variable():
    """The message names what is missing, and never a credential."""
    import os

    saved = {k: os.environ.pop(k, None) for k in ("GRVT_API_KEY", "GRVT_PRIVATE_KEY", "GRVT_SUB_ACCOUNT_ID")}
    try:
        with pytest.raises(GrvtConfigError) as excinfo:
            _credentials()
        message = str(excinfo.value)
        assert "GRVT_API_KEY" in message
        assert "GRVT_PRIVATE_KEY" in message
        assert "GRVT_SUB_ACCOUNT_ID" in message
    finally:
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


def test_the_funding_account_is_refused():
    """Sub account 0 holds the balance and cannot take orders."""
    import os

    saved = {k: os.environ.get(k) for k in ("GRVT_API_KEY", "GRVT_PRIVATE_KEY", "GRVT_SUB_ACCOUNT_ID")}
    os.environ["GRVT_API_KEY"] = "key"
    os.environ["GRVT_PRIVATE_KEY"] = "0xprivate"
    os.environ["GRVT_SUB_ACCOUNT_ID"] = "0"
    try:
        with pytest.raises(GrvtConfigError) as excinfo:
            _credentials()
        assert "funding account" in str(excinfo.value)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
