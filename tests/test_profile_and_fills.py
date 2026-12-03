"""Contract tests for the account-tier profile switch and the venue fill source.

Two things are protected here:

  * `--profile` must reach EVERY consumer of the latency table, and it must not
    silently fall back to a profile the account does not actually have -- a
    wrong tier would price quotes against a latency the venue does not offer.
  * the venue fill source must record every fill the venue reports, including a
    round trip that opened and closed inside one account poll (the case the
    position-delta method cannot see), and must not double-count.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

import fill_collector as FC  # noqa: E402
import params as P  # noqa: E402


def test_profile_override_reaches_the_pricing_kernel():
    """The half-spread must be computed with the overridden cancel delay."""
    P.set_profile_override(None)
    try:
        std = P.exposure_s("rh-standard")
        prem = P.exposure_s("rh-premium")
        assert std > prem, "premium must have a shorter exposure window"

        # the pricing kernel asks profile_of(venue); with an override it must
        # follow the override, not the venue default
        P.set_profile_override("rh-premium")
        assert P.profile_of("rh") == "rh-premium"
        assert P.profile_of("mainnet") == "rh-premium"
        assert P.exposure_s(P.profile_of("rh")) == prem
    finally:
        P.set_profile_override(None)
    assert P.profile_of("rh") == "rh-standard"
    assert P.profile_of("mainnet") == "mainnet-standard"


def test_unknown_profile_is_rejected():
    """A typo must fail loudly, not fall back to the default tier."""
    try:
        P.set_profile_override("rh-premium-plus")
    except ValueError as e:
        assert "rh-premium-plus" in str(e)
    else:
        raise AssertionError("unknown profile must raise")


def test_order_to_fill_keeps_only_traded_orders():
    """Cancelled orders are not fills; filled and partially filled ones are."""
    filled = {
        "market_symbol": "NVDA", "is_ask": True, "price": "150.00",
        "filled_base_amount": "0.0701", "filled_quote_amount": "10.515000",
        "status": "filled", "timestamp": 1796056845,
        "order_id": "4503599703663925", "client_order_id": "760490881",
        "transaction_time": 1796056845123456,
    }
    f = FC.order_to_fill(filled, "rh")
    assert f is not None
    assert f["side"] == "sell"
    assert f["price"] == 150.0
    assert f["size"] == 0.0701
    assert f["symbol"] == "NVDA"
    assert f["source"] == "venue_order"
    # transaction_time is microseconds, timestamp is seconds; both must land in ms
    assert 1796056845000 <= f["ts"] <= 1796056846000, f["ts"]

    canceled = dict(filled, status="canceled", filled_base_amount="0.0000")
    assert FC.order_to_fill(canceled, "rh") is None

    # an order that traded and was then cancelled for the remainder: the venue
    # keeps status="canceled" but a non-zero filled amount (observed live)
    canceled_after_fill = dict(filled, status="canceled")
    assert FC.order_to_fill(canceled_after_fill, "rh") is not None

    partial = dict(filled, status="partially_filled", filled_base_amount="0.0300")
    assert FC.order_to_fill(partial, "rh") is not None


def test_a_round_trip_inside_one_poll_window_is_visible():
    """The case the position-delta method misses: two orders, same window.

    They are two separate orders, so the venue reports both, and both must
    become fill records.
    """
    buy = {
        "market_symbol": "INTC", "is_ask": False, "price": "58.00",
        "filled_base_amount": "0.18", "filled_quote_amount": "10.44",
        "status": "filled", "timestamp": 1796056840, "order_id": "o1",
    }
    sell = {
        "market_symbol": "INTC", "is_ask": True, "price": "58.02",
        "filled_base_amount": "0.18", "filled_quote_amount": "10.4436",
        "status": "filled", "timestamp": 1796056841, "order_id": "o2",
    }
    fills = FC.fills_from_orders([buy, sell], "rh")
    assert len(fills) == 2, "both sides of the round trip must be recorded"
    assert {f["side"] for f in fills} == {"buy", "sell"}


def test_collector_does_not_double_count():
    """The venue list overlaps between polls; each order must be recorded once."""
    order = {
        "market_symbol": "NVDA", "is_ask": True, "price": "150.00",
        "filled_base_amount": "0.0701", "filled_quote_amount": "10.515",
        "status": "filled", "timestamp": 1796056845, "order_id": "o1",
    }

    class FakeRest:
        def __init__(self):
            self.calls = 0

        def account_orders(self, account_index, auth, limit=100, active=False):
            self.calls += 1
            return [order] if self.calls <= 2 else []

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        rest = FakeRest()
        c = FC.FillCollector("rh", tmp, rest, 1)
        first = c.poll("tok")
        second = c.poll("tok")
        assert len(first) == 1
        assert second == [], "the same order must not be recorded twice"
        assert c.n_fills == 1
        path = os.path.join(tmp, "rh.jsonl")
        assert os.path.exists(path)
        lines = [l for l in open(path) if l.strip()]
        assert len(lines) == 1


def test_collector_writes_the_documented_schema():
    """The record must carry the fields the analysis needs (price and size)."""
    import json
    import tempfile

    order = {
        "market_symbol": "XAG", "is_ask": False, "price": "16.28",
        "filled_base_amount": "0.64", "filled_quote_amount": "10.4192",
        "status": "filled", "timestamp": 1796056845, "order_id": "o9",
        "client_order_id": "77",
    }

    class FakeRest:
        def account_orders(self, account_index, auth, limit=100, active=False):
            return [order]

    with tempfile.TemporaryDirectory() as tmp:
        c = FC.FillCollector("rh", tmp, FakeRest(), 1)
        c.poll("tok")
        rec = json.loads(open(os.path.join(tmp, "rh.jsonl")).readline())
        for key in ("ts", "venue", "symbol", "side", "price", "size", "order_id", "source"):
            assert key in rec, key
        assert rec["price"] == 16.28
        assert rec["size"] == 0.64
        assert rec["side"] == "buy"
        assert rec["source"] == "venue_order"
