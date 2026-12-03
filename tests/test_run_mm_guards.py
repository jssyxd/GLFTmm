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


# ------------------------------------------------------------------ gate准入

def test_gate_is_deny_by_default():
    import run_mm

    leaky = {"usable": False, "lift": 18.3, "auc_ws": 0.926, "positives": 234}
    assert run_mm.gate_accepts(leaky) is False
    assert run_mm.gate_accepts(leaky, allow_unusable=True) is True
    assert run_mm.gate_accepts({**leaky, "usable": True}) is True


def test_gate_needs_thirty_positives_and_the_metrics():
    import run_mm

    good = {"usable": True, "lift": 3.0, "auc_ws": 0.65, "positives": 30}
    assert run_mm.gate_accepts(good) is True
    assert run_mm.gate_accepts({**good, "positives": 29}) is False
    assert run_mm.gate_accepts({**good, "lift": 2.9}) is False
    assert run_mm.gate_accepts({**good, "auc_ws": 0.64}) is False


# ------------------------------------------------------------------ sessions

def _sess(name, allow=True):
    import types
    return types.SimpleNamespace(name=name, allow=allow)


def test_operator_can_remove_a_session_from_quoting():
    import run_mm

    deny = {"PRE", "POST"}
    assert run_mm.session_block_reason(_sess("PRE"), deny) == "session_denied_PRE"
    assert run_mm.session_block_reason(_sess("RTH"), deny) is None
    assert run_mm.session_block_reason(_sess("RTH"), set()) is None
    # the venue clock is a separate reason and wins the wording
    assert run_mm.session_block_reason(_sess("WEEKEND", allow=False), deny) == "session_WEEKEND"


def test_no_quote_session_spec_parsing():
    import run_mm

    got = run_mm.parse_no_quote_sessions("CRWV:PRE, CRWV:POST,INTC:PRE")
    assert got == {"CRWV": {"PRE", "POST"}, "INTC": {"PRE"}}
    assert run_mm.parse_no_quote_sessions("") == {}
    assert run_mm.parse_no_quote_sessions("garbage") == {}


def test_account_index_zero_is_an_account_not_a_missing_value():
    import run_mm

    assert run_mm.parse_account_index("0") == 0
    assert run_mm.parse_account_index("56320") == 56320
    assert run_mm.parse_account_index(None) is None
    assert run_mm.parse_account_index("") is None


def test_loader_refuses_an_unusable_model_end_to_end(tmp_path):
    """The real loader path, not just the predicate: a model that says
    usable=false must leave the gate off, and the flag must override it."""
    import types
    import numpy as np
    import run_mm
    import gbdt

    def make_model(usable):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 1))
        y = (X[:, 0] > 0).astype(float)
        b = gbdt.StumpBooster().fit(X, y, None, None, ["a"])
        b.save(tmp_path / "rh_TEST_1s.json",
               meta={"usable": usable, "lift": 9.0, "auc_ws": 0.9,
                     "positives": 100, "threshold": 0.5, "h": 1,
                     "venue": "rh", "symbol": "TEST"})

    def load(usable, allow):
        make_model(usable)
        st = types.SimpleNamespace(
            tox_dir=str(tmp_path), tox_dir_override=str(tmp_path), no_tox=False,
            tox_allow_unusable=allow, tox_model=None, tox_thr=None,
            tox_feats=[], tox_by_state={}, models={}, thresholds={},
            p=types.SimpleNamespace(venue="rh", symbol="TEST"))
        st._load_state_models = lambda: None      # no artifact tree in this fixture
        run_mm.SymbolState.load_models(st, str(tmp_path))
        return st.tox_model

    assert load(usable=False, allow=False) is None
    assert load(usable=True, allow=False) is not None
    assert load(usable=False, allow=True) is not None
