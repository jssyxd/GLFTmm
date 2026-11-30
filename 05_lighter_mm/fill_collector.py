"""True per-fill collection from the venue's own order records.

Why this exists
---------------
The live loop discovers fills by polling the account endpoint and comparing the
position against the previous poll.  That method is structurally lossy: a round
trip that opens and closes inside one poll window has zero net position change
and is never seen.  Measured on 2026-11-28..30 (rh):

    bot fill_events   polled fills   missed
    INTC      99           42        57  (58%)
    QQQ       16            2        14  (88%)
    NVDA     236          220        16  ( 7%)
    CRWV      81           81         0  ( 0%)
    TOTAL    543          435       108  (20%)

Every missed fill is a round trip that earned or lost money and is invisible to
the analysis, so the measured per-fill economics are wrong in an unknown
direction.

The fix is to ask the venue.  `GET /api/v1/accountInactiveOrders` returns our own
orders with `price`, `filled_base_amount`, `filled_quote_amount`, `status` and
`timestamp` -- the authoritative record of every fill (verified 2026-12-01 on the
RH chain; see `lighter_client.Rest.account_orders`).

Fills are recognised by an order that is `filled` (or `partially_filled`) with a
non-zero `filled_base_amount`.  Each such order is one fill event, so a round
trip that opened and closed inside a poll window appears as TWO fill records --
exactly what the position-delta method cannot see.

The collector is a pure function of the venue's order list, so it is testable
without a network, and the recording format matches the existing
`telemetry/fills/*.jsonl` schema (plus the fields the old method never had).
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable

# An order that traded.  The venue reports the fill in `filled_base_amount`,
# NOT in the status: a partially filled order that is then cancelled for its
# remainder keeps status="canceled" with a non-zero filled amount (observed on
# the RH chain 2026-12-01: 1 of 50 cancelled orders had filled_base_amount
# 0.0070).  Deciding on the status name alone would drop that fill, so the
# decision is made on the traded volume and the status is only used to reject
# orders that never traded at all.
FILLED_STATUSES = {"filled", "partially_filled", "canceled-filled"}


def _f(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def order_to_fill(order: dict, venue: str, mid: float = 0.0) -> dict | None:
    """Turn one venue order record into a fill record, or None if it never traded.

    The returned dict uses the same keys as the position-delta fill log plus the
    ones only the venue knows: the exact fill price, the filled size, and the
    venue's own order timestamp.
    """
    filled_base = _f(order.get("filled_base_amount"))
    if filled_base <= 0.0:
        return None
    status = str(order.get("status") or "").lower()
    price = _f(order.get("price"))
    quote = _f(order.get("filled_quote_amount"))
    ts = order.get("transaction_time") or order.get("timestamp") or order.get("created_at")
    try:
        ts_ms = int(ts) if ts is not None else 0
    except (TypeError, ValueError):
        ts_ms = 0
    # transaction_time is in microseconds, timestamp/created_at in seconds
    if ts_ms > 10**12:
        ts_ms //= 1000
    elif ts_ms > 0:
        ts_ms *= 1000
    return {
        "ts": ts_ms,
        "venue": venue,
        "symbol": order.get("market_symbol") or "",
        "side": "sell" if order.get("is_ask") else "buy",
        "price": price,
        "size": filled_base,
        "quote": quote,
        "mid": mid,
        "order_id": str(order.get("order_id") or ""),
        "client_order_id": str(order.get("client_order_id") or ""),
        "status": status,
        "source": "venue_order",
    }


def fills_from_orders(orders: Iterable[dict], venue: str,
                       mids: dict | None = None) -> list[dict]:
    """All fills contained in a batch of venue order records."""
    mids = mids or {}
    out = []
    for o in orders:
        f = order_to_fill(o, venue, mids.get(o.get("market_symbol"), 0.0))
        if f is not None:
            out.append(f)
    return out


def dedupe_fills(fills: Iterable[dict]) -> list[dict]:
    """Drop repeated records of the same order (the venue list can overlap
    between polls), keeping the most advanced fill state per order."""
    best: dict[str, dict] = {}
    for f in fills:
        key = f.get("order_id") or f"{f.get('ts')}:{f.get('symbol')}:{f.get('side')}:{f.get('price')}"
        cur = best.get(key)
        if cur is None or f.get("size", 0.0) >= cur.get("size", 0.0):
            best[key] = f
    return list(best.values())


class FillCollector:
    """Polls the venue's order history and records every fill exactly once."""

    def __init__(self, venue: str, out_dir: str, rest, account_index: int,
                 limit: int = 100):
        self.venue = venue
        self.out_dir = out_dir
        self.rest = rest
        self.account_index = account_index
        self.limit = limit
        self.seen: set[str] = set()
        self.n_fills = 0

    def _path(self) -> str:
        return os.path.join(self.out_dir, f"{self.venue}.jsonl")

    def poll(self, auth: str, mids: dict | None = None) -> list[dict]:
        """Fetch the venue's recent orders and return the new fills."""
        orders = self.rest.account_orders(self.account_index, auth, limit=self.limit)
        fills = dedupe_fills(fills_from_orders(orders, self.venue, mids))
        new = []
        for f in fills:
            key = f.get("order_id") or f"{f.get('ts')}:{f.get('symbol')}"
            if key in self.seen:
                continue
            self.seen.add(key)
            new.append(f)
        if new:
            self.write(new)
            self.n_fills += len(new)
        return new

    def write(self, fills: list[dict]) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        with open(self._path(), "a", encoding="utf-8") as fh:
            for f in fills:
                fh.write(json.dumps(f) + "\n")
