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
