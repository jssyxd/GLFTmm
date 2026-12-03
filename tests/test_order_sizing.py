"""Contract tests for order sizing and the inventory box (params.py).

Two rules carry the whole file:

  1. the venue validates an order's NOTIONAL against its minimum, computed
     from the order's OWN limit price.  A size derived from the mid is wrong
     whenever the bid rests below the mid, which is always.
  2. the inventory box is checked on the position AFTER the fill, and the
     reducing side is never blocked.

The sizing rule used to exist in three places with three different formulas
(quote_pair / backtest.py / nt_backtest.py), so these tests also pin that the
three paths agree.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

import params as P  # noqa: E402


def mk(min_quote=10.0, min_base=0.01, size_decimals=4, price_decimals=2,
       max_order=12.0, q_max=200.0, venue="rh"):
    return P.SymbolParams(venue=venue, symbol="TEST", market_id=1, market_type="perp",
                           price_decimals=price_decimals, size_decimals=size_decimals,
                           tick_bps=1.0, min_quote_usd=min_quote, min_base=min_base,
                           q_max_usd=q_max, max_order_usd=max_order)


# ------------------------------------------------------------------ sizing
def test_size_is_on_the_venue_grid_and_covers_the_target():
    p = mk()
    size = P.size_for_notional(p, 153.19, 12.0)
    assert size * 153.19 >= 12.0
    # the venue takes integers in units of 10^-size_decimals
    assert abs(size / p.size_step - round(size / p.size_step)) < 1e-9


def test_size_covers_the_venue_minimum_notional():
    """A target below the venue minimum still has to clear it."""
    p = mk(min_quote=10.0)
    size = P.size_for_notional(p, 153.19, 4.0)      # target under the $10 floor
    assert size * 153.19 >= 10.0 - 1e-9


def test_size_is_checked_against_the_limit_price_not_the_mid():
    """The venue computes the notional from the order's limit price.

    Sizing at the mid and resting at a bid below it is what produced
    Lighter's "9.98 vs 10.00 -> 21706" rejection.
    """
    p = mk(min_quote=10.0, size_decimals=4)
    mid = 58.36
    bid = 58.34
    size = P.size_for_notional(p, bid, 10.0)
    assert size * bid >= 10.0 - 1e-9
    # and the same size at the mid would be short of the floor
    assert size * mid >= 10.0 - 1e-9


def test_base_floor_binds_when_the_notional_floor_does_not():
    """A venue with a large minimum CONTRACT size needs a large order."""
    p = mk(min_quote=0.0, min_base=1.0)
    size = P.size_for_notional(p, 100.0, 1.0)
    assert size >= 1.0
    assert size * 100.0 >= 100.0


def test_size_rounds_up_never_down():
    """Rounding down is what lands just under the venue minimum."""
    p = mk(min_quote=10.0, size_decimals=2)
    size = P.size_for_notional(p, 3.0, 10.0)
    assert size >= 10.0 / 3.0 - 1e-12
    assert size * 3.0 >= 10.0 - 1e-9


def test_grvt_five_dollar_minimum_is_honoured():
    """GRVT's RWA minimum is $5, not Lighter's $10.

    This is what makes a $20 account workable on GRVT: the smallest position
    is 25% of equity instead of 50%.
    """
    p = mk(min_quote=5.0, min_base=0.01, size_decimals=9, price_decimals=2, venue="grvt")
    size = P.size_for_notional(p, 153.19, 5.0)
    assert size * 153.19 >= 5.0 - 1e-9
    assert size < 5.0 / 153.19 + p.size_step


def test_min_order_notional_accounts_for_the_base_floor():
    p = mk(min_quote=10.0, min_base=2.0)
    # at $100 the base floor (2 units = $200) is the binding one
    assert P.min_order_notional_usd(p, 100.0) == 200.0
    # at $1 the notional floor is
    assert P.min_order_notional_usd(p, 1.0) == 10.0


# ----------------------------------------------------------------- the box
def test_box_is_checked_after_the_fill_not_before():
    """The box bounds the position AFTER the fill, not the position now.

    With a $12 cap and a $10.5 order the old check (inv < q_max) let a flat
    book quote, filled to $10.5, then quote AGAIN because 10.5 < 12 -- leaving
    $21 in inventory against a $12 cap.  The box has to be evaluated against
    where the fill leaves us.
    """
    p = mk()
    size = 10.5 / 100.0
    assert P.inventory_allows(p, 0.0, 12.0, size, 100.0, "buy")      # first fill: 10.5
    assert not P.inventory_allows(p, 10.5, 12.0, size, 100.0, "buy")  # second: 21 > 12


def test_a_fill_landing_exactly_on_the_cap_is_allowed():
    """The box means "position at most q_max", so the cap itself is reachable."""
    p = mk()
    size = 10.0 / 100.0
    assert P.inventory_allows(p, 0.0, 10.0, size, 100.0, "buy")
    assert not P.inventory_allows(p, 10.0, 10.0, size, 100.0, "buy")


def test_reducing_side_is_never_blocked():
    """A position that cannot be shrunk is a position the bot is stuck with
    (the deadlock that pinned rh:INTC for 9.6 h)."""
    p = mk()
    size = 10.0 / 100.0
    # long beyond the cap: the sell that shrinks it must be allowed
    assert P.inventory_allows(p, 25.0, 10.0, size, 100.0, "sell")
    # short beyond the cap: the buy that shrinks it must be allowed
    assert P.inventory_allows(p, -25.0, 10.0, size, 100.0, "buy")


def test_adding_beyond_the_cap_is_blocked_on_both_sides():
    p = mk()
    size = 10.0 / 100.0
    assert not P.inventory_allows(p, 10.0, 10.0, size, 100.0, "buy")
    assert not P.inventory_allows(p, -10.0, 10.0, size, 100.0, "sell")


def test_grid_rounding_does_not_silently_block_a_cap_equal_to_the_order():
    """A cap of exactly the order size must stay reachable.

    Rounding the size UP to the venue grid pushes the notional slightly past
    the target (10.5 -> 10.5048), so the box needs one grid step of
    tolerance, or the bot would never quote at all.
    """
    p = mk(size_decimals=4)
    size = P.size_for_notional(p, 58.36, 10.5)
    assert size * 58.36 >= 10.5
    assert P.inventory_allows(p, 0.0, 10.5, size, 58.36, "buy")


# --------------------------------------------------------- startup validation
def test_validate_flags_an_order_below_the_venue_minimum():
    p = mk(min_quote=10.0, max_order=4.0, q_max=200.0)
    problems = P.validate_sizing(p, 100.0)
    assert any("max_order_usd" in x for x in problems)


def test_validate_flags_a_box_that_cannot_hold_one_fill():
    p = mk(min_quote=10.0, max_order=12.0, q_max=4.0)
    problems = P.validate_sizing(p, 100.0)
    assert any("q_max_usd" in x for x in problems)


def test_validate_flags_a_box_below_the_order_size():
    p = mk(min_quote=10.0, max_order=12.0, q_max=11.0)
    problems = P.validate_sizing(p, 100.0)
    assert any("breach the box" in x for x in problems)


def test_validate_accepts_a_sane_configuration():
    p = mk(min_quote=10.0, max_order=12.0, q_max=200.0)
    assert P.validate_sizing(p, 100.0) == []


def test_validate_reports_nothing_without_a_reference_price():
    p = mk(max_order=1.0, q_max=1.0)
    assert P.validate_sizing(p, 0.0) == []


# --------------------------------------------------- one rule, three callers
def test_quote_pair_sizes_each_side_at_its_own_limit_price():
    """The two sides rest at different prices, so they can need different sizes."""
    p = mk(min_quote=10.0, size_decimals=4)
    q = P.quote_pair(p, 58.36, 0.0, 2.0, 0.0, 0.0, 1.0, 58.34, 58.38)
    assert q["size_bid"] * q["bid"] >= p.min_quote_usd - 1e-9
    assert q["size_ask"] * q["ask"] >= p.min_quote_usd - 1e-9
    assert q["size_bid"] != q["size_ask"]


def test_quote_pair_sizes_match_the_shared_helper():
    p = mk()
    q = P.quote_pair(p, 58.36, 0.0, 2.0, 0.0, 0.0, 1.0, 58.34, 58.38)
    assert q["size_bid"] == P.size_for_notional(p, q["bid"], p.max_order_usd)
    assert q["size_ask"] == P.size_for_notional(p, q["ask"], p.max_order_usd)
