"""The order kwargs the venue actually receives.

`time_in_force` is the venue's own enum and Lighter's IMMEDIATE_OR_CANCEL is 0,
so a truthiness fallback silently downgrades every close to POST_ONLY, which is
a maker order and therefore carries the venue's minimum notional.  That is the
exact shape of a live rejection that leaves inventory behind, so it is pinned
here: a stub client records the kwargs instead of touching a venue.
"""
import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "05_lighter_mm"))

import signer as S  # noqa: E402

IOC, GTT, POST_ONLY = 0, 1, 2


class _StubClient:
    ORDER_TYPE_LIMIT = 0
    ORDER_TIME_IN_FORCE_IMMEDIATE_OR_CANCEL = IOC
    ORDER_TIME_IN_FORCE_GOOD_TILL_TIME = GTT
    ORDER_TIME_IN_FORCE_POST_ONLY = POST_ONLY

    def __init__(self):
        self.calls = []

    async def create_order(self, **kw):
        self.calls.append(kw)
        return "tx", "hash", None


def _signer():
    # place() lives on the SDK-backed signer; build one without touching a venue
    s = S.LighterSdkSigner.__new__(S.LighterSdkSigner)
    s.client = _StubClient()
    s.sdk = None
    return s


def _order(tif):
    meta = {"price_decimals": 2, "size_decimals": 4, "reduce_only": True}
    if tif is not None:
        meta["tif"] = tif
    return S.Order(market_id=15, symbol="NVDA", side="sell", price=148.12,
                   size=0.05, client_id=1, meta=meta)


def test_zero_tif_is_sent_as_ioc_not_downgraded_to_post_only():
    s = _signer()
    asyncio.run(s.place(_order(IOC)))
    kw = s.client.calls[0]
    assert kw["time_in_force"] == IOC
    assert kw["order_expiry"] == 0
    assert kw["reduce_only"] is True


def test_missing_tif_stays_post_only_for_quotes():
    s = _signer()
    asyncio.run(s.place(_order(None)))
    kw = s.client.calls[0]
    assert kw["time_in_force"] == POST_ONLY
    assert kw["order_expiry"] == -1


def test_explicit_gtt_keeps_its_value():
    s = _signer()
    asyncio.run(s.place(_order(GTT)))
    assert s.client.calls[0]["time_in_force"] == GTT
