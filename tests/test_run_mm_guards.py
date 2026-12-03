"""Contract tests for the live loop's order guards (run_mm.py).

The margin pre-check is the one guard that can deadlock the bot: if it also
blocks the order that *reduces* the position, then a position whose margin
eats the available balance leaves the bot unable to quote AND unable to
shrink the position.  That happened on rh:INTC (stuck for hours with +0.4455
INTC and zero orders on the book).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

from run_mm import order_adds_inventory  # noqa: E402


def test_adding_side_is_the_one_that_needs_collateral():
    # flat book: both directions add
    assert order_adds_inventory("buy", 0.0) is True
    assert order_adds_inventory("sell", 0.0) is True
    # long: buying adds, selling reduces
    assert order_adds_inventory("buy", 0.4455) is True
    assert order_adds_inventory("sell", 0.4455) is False
    # short: selling adds, buying reduces
    assert order_adds_inventory("sell", -0.4455) is True
    assert order_adds_inventory("buy", -0.4455) is False


def test_reducing_order_is_never_margin_blocked():
    """A long position must always be able to place the sell that shrinks it."""
    for inv in (0.4455, 1.0, 100.0):
        assert order_adds_inventory("sell", inv) is False
    for inv in (-0.4455, -1.0, -100.0):
        assert order_adds_inventory("buy", inv) is False


class _VenueRejects:
    """Signer that rejects every place() the way Lighter's margin check does."""

    def __init__(self, msg):
        self.msg = msg
        self.placed = 0

    async def place(self, order):
        self.placed += 1
        raise RuntimeError(f"place failed: exchange rejected: {self.msg}")


def _reconcile_self(signer):
    import types
    from collections import Counter

    self = types.SimpleNamespace()
    self.signer = signer
    self.args = types.SimpleNamespace(simple_requote=False, max_open_orders=0,
                                      requote_min_ms=2500, live=True)
    self.live_available = 0.0          # local guard passes; the venue is the judge
    self._dirty_markets = set()
    self._dirty_at = {}
    self._log_order = lambda *a, **k: None
    return self


def _state():
    import types
    from collections import Counter

    st = types.SimpleNamespace()
    st.p = types.SimpleNamespace(market_id=15, symbol="NVDA", price_decimals=2,
                                 size_decimals=4)
    st.orders, st.pending_free_at, st.last_requote_ms = {}, {}, {}
    st.stats, st.inv, st.books = Counter(), 0.0, []
    return st


def test_venue_margin_rejection_is_a_counted_skip_not_a_step_failure():
    """Lighter answers 21739 when its own margin check disagrees with the local
    estimate; that must not abort the step (each abort loses a requote)."""
    import asyncio
    import run_mm

    signer = _VenueRejects("code=21739 message='not enough margin to create the order'")
    st = _state()
    asyncio.run(run_mm.MarketMaker.reconcile(_reconcile_self(signer), st, "sell", 148.0, 0.0709,
                                    1_000_000))
    assert signer.placed == 1
    assert st.stats["venue_margin_rejects"] == 1
    assert st.orders == {}


def test_other_venue_rejections_still_raise():
    import asyncio
    import pytest
    import run_mm

    signer = _VenueRejects("code=21706 message='invalid order base or quote amount'")
    st = _state()
    with pytest.raises(RuntimeError):
        asyncio.run(run_mm.MarketMaker.reconcile(_reconcile_self(signer), st, "sell", 148.0, 0.05,
                                        1_000_000))
