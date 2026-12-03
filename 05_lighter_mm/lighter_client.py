"""Lighter venue client: REST + WebSocket, market registry, rate limiting.

Verified against live endpoints on 2026-11-25:

  RH chain      REST  https://api.rh.lighter.xyz/api/v1      WS  wss://api.rh.lighter.xyz/stream?readonly=true
  Mainnet       REST  https://mainnet.zklighter.elliot.ai/api/v1  WS  wss://mainnet.zklighter.elliot.ai/stream?readonly=true

Verified endpoints (params and shapes confirmed by probing):
  GET /api/v1/markets               [{symbol, market_index}]              RH only; mainnet returns 403
  GET /api/v1/orderBooks            {order_books:[{symbol, market_id, market_type, ...}]}   (use on mainnet)
  GET /api/v1/orderBookDetails?market_id=N  {order_book_details:[...], spot_order_book_details:[...]}
  GET /api/v1/orderBookOrders?market_id=N&limit=K  {asks:[{price,remaining_base_amount}], bids:[...]}
  GET /api/v1/recentTrades?market_id=N&limit=100   {trades:[{price,size,is_maker_ask,timestamp,...}]}
  GET /api/v1/exchangeStats         {order_book_stats:[{symbol, last_trade_price, daily_*}]}

Endpoints that return HTTP 400 "invalid param" on BOTH venues and must not be relied on:
  /api/v1/candles, /api/v1/trades, /api/v1/fundings.  Consequence: there is NO
  historical order-flow API. Training data must be self-recorded (see recorder.py).

WS channels verified: "order_book/{market_id}" and "trade/{market_id}" (type
`subscribed/trade`, field `trades`).  "trades/{id}" and "market_stats/{id}" do NOT exist.

Book frames are NOT books (probed live 2026-11-26): `subscribed/order_book` carries the
FULL book once per (re)connect (INTC: 248 bids / 627 asks); every `update/order_book`
carries only the changed levels, with the ABSOLUTE size at that price and `size == 0`
meaning "removed".  `BookKeeper.apply()` merges them; reading `bids[0]` off an update
frame is the bug that made every measured spread 2-4x too wide (see book_replay.py).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable
from urllib.parse import quote

VENUES = {
    "rh": {
        "rest": "https://api.rh.lighter.xyz",
        "ws": "wss://api.rh.lighter.xyz/stream?readonly=true",
        "chain_id": 466324,
        "quote": "USDG",
    },
    "mainnet": {
        "rest": "https://mainnet.zklighter.elliot.ai",
        "ws": "wss://mainnet.zklighter.elliot.ai/stream?readonly=true",
        "chain_id": 304,
        "quote": "USDC",
    },
}

_UA = "glftmm-lighter/1.0"


class VenueError(RuntimeError):
    pass


class Forbidden(VenueError):
    """HTTP 403 - endpoint blocked for this IP/UA (seen on /markets and /orderBook)."""


@dataclass
class Market:
    venue: str
    symbol: str
    market_id: int
    market_type: str            # "perp" | "spot"
    price_decimals: int
    size_decimals: int
    min_base_amount: float
    min_quote_amount: float
    maker_fee: float
    taker_fee: float
    multiplier: float = 1.0
    status: str = "active"
    tick_bps_hint: float = 0.0
    daily_ntl: float = 0.0
    daily_trades: int = 0
    last_price: float = 0.0
    daily_change_pct: float = 0.0

    @property
    def tick(self) -> float:
        return 10.0 ** (-self.price_decimals)

    def tick_bps(self, price: float | None = None) -> float:
        px = price or self.last_price
        return self.tick / px * 1e4 if px else 0.0

    def round_price(self, px: float, side: str) -> float:
        """Round to the venue's price grid, away from the touch for post-only safety."""
        q = round(px, self.price_decimals)
        if side == "bid":
            q = min(q, px) if abs(q - px) > 1e-12 else q
        else:
            q = max(q, px) if abs(q - px) > 1e-12 else q
        return round(q, self.price_decimals)

    def round_size(self, sz: float) -> float:
        return round(sz, self.size_decimals)


class Rest:
    """Minimal rate-limited REST client. 1 req/s global, 429 backoff, 403 -> Forbidden."""

    def __init__(self, venue: str, min_interval: float = 1.05, timeout: float = 20.0):
        if venue not in VENUES:
            raise ValueError(f"unknown venue {venue!r}")
        self.venue = venue
        self.base = VENUES[venue]["rest"]
        self.min_interval = min_interval
        self.timeout = timeout
        self._last = 0.0
        self.requests = 0
        self.retries = 0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def get(self, path: str, **params: Any) -> Any:
        url = f"{self.base}/api/v1/{path}"
        if params:
            # quote() every value: the signed auth token is base64url-ish and
            # contains '+', '/' and '=', which would otherwise corrupt the URL.
            qs = "&".join(f"{k}={quote(str(v), safe='')}"
                          for k, v in params.items() if v is not None)
            url = f"{url}?{qs}"
        last = None
        for attempt in range(4):
            self._throttle()
            req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read()
                    self.requests += 1
                    data = json.loads(body)
                    if isinstance(data, dict) and data.get("code") not in (None, 200):
                        raise VenueError(f"{path}: {data}")
                    return data
            except urllib.error.HTTPError as e:
                self.requests += 1
                if e.code == 403:
                    raise Forbidden(f"{self.venue} {path} -> 403 (IP/UA restricted)") from e
                if e.code == 429:
                    self.retries += 1
                    time.sleep(5 * (attempt + 1))
                    last = e
                    continue
                if e.code == 400:
                    raise VenueError(f"{path} -> 400 invalid param: {e.read()[:200]!r}") from e
                last = e
                time.sleep(1.5 * (attempt + 1))
            except Exception as e:  # network flake
                last = e
                time.sleep(1.5 * (attempt + 1))
        raise VenueError(f"{path} failed after retries: {last}")

    # ---- typed helpers -------------------------------------------------
    def markets(self) -> list[dict]:
        try:
            raw = self.get("markets")
            if isinstance(raw, dict):
                raw = raw.get("markets") or raw.get("order_books") or []
            return [{"symbol": m.get("symbol"), "market_id": m.get("market_index", m.get("market_id"))} for m in raw]
        except Forbidden:
            books = self.get("orderBooks").get("order_books", [])
            return [{"symbol": b["symbol"], "market_id": b["market_id"]} for b in books]

    def book_rows(self) -> list[dict]:
        return self.get("orderBooks").get("order_books", [])

    def stats_by_symbol(self) -> dict[str, dict]:
        out = {}
        for s in self.get("exchangeStats").get("order_book_stats", []):
            out[s["symbol"]] = s
        return out

    def details(self, market_id: int) -> dict:
        d = self.get("orderBookDetails", market_id=market_id)
        rows = (d.get("order_book_details") or []) + (d.get("spot_order_book_details") or [])
        if not rows:
            raise VenueError(f"no details for market {market_id}")
        return rows[0]

    def book(self, market_id: int, limit: int = 10) -> dict:
        d = self.get("orderBookOrders", market_id=market_id, limit=limit)
        return {"bids": d.get("bids") or [], "asks": d.get("asks") or []}

    def recent_trades(self, market_id: int, limit: int = 100) -> list[dict]:
        if limit > 100:
            raise ValueError("recentTrades caps at limit=100 (verified)")
        return self.get("recentTrades", market_id=market_id, limit=limit).get("trades", [])

    # ---- authenticated account order history ---------------------------
    # The venue's own order records are the only source of TRUE per-fill
    # economics: the account endpoint returns positions, and inferring fills from
    # net position changes loses every round trip that opened and closed inside
    # one poll window (measured: 20% of all fills, 58% on INTC).
    #
    # Probe results (2026-12-01, RH chain, signed auth token):
    #   GET /api/v1/accountActiveOrders?account_index=N   -> 200, orders[]
    #   GET /api/v1/accountInactiveOrders?account_index=N&limit=100 -> 200
    #       (the last 1K inactive orders, i.e. the last 24 h)
    #   GET /api/v1/accountOrders   -> 400 invalid param
    # The parameter is `account_index`; `by=index&value=` is not accepted.
    # Each order carries price, filled_base_amount, filled_quote_amount,
    # status and timestamp, which is everything a fill record needs.

    def account_orders(self, account_index: int, auth: str, limit: int = 100,
                       active: bool = False) -> list[dict]:
        """Our own order records (active or recently inactive), newest first."""
        path = "accountActiveOrders" if active else "accountInactiveOrders"
        data = self.get(path, account_index=account_index, limit=limit, auth=auth)
        return data.get("orders") or []


def load_registry(venue: str, rest: Rest | None = None) -> dict[str, Market]:
    """symbol -> Market, merged from /markets (or /orderBooks) + /exchangeStats."""
    r = rest or Rest(venue)
    stats = r.stats_by_symbol()
    rows = r.book_rows()
    if not rows:
        rows = [{"symbol": m["symbol"], "market_id": m["market_id"]} for m in r.markets()]
    out: dict[str, Market] = {}
    for b in rows:
        sym = b["symbol"]
        s = stats.get(sym, {})
        out[sym] = Market(
            venue=venue,
            symbol=sym,
            market_id=int(b["market_id"]),
            market_type=b.get("market_type") or ("spot" if "/" in sym else "perp"),
            price_decimals=int(b.get("supported_price_decimals", 2)),
            size_decimals=int(b.get("supported_size_decimals", 4)),
            min_base_amount=float(b.get("min_base_amount", 0) or 0),
            min_quote_amount=float(b.get("min_quote_amount", 0) or 0),
            maker_fee=float(b.get("maker_fee", 0) or 0),
            taker_fee=float(b.get("taker_fee", 0) or 0),
            multiplier=float(b.get("multiplier", 1) or 1),
            status=b.get("status", "active"),
            daily_ntl=float(s.get("daily_quote_token_volume", 0) or 0),
            daily_trades=int(s.get("daily_trades_count", 0) or 0),
            last_price=float(s.get("last_trade_price", 0) or 0),
            daily_change_pct=float(s.get("daily_price_change", 0) or 0),
        )
    for m in out.values():
        if m.last_price:
            m.tick_bps_hint = m.tick_bps()
    return out


@dataclass
class BookSnapshot:
    """One WS frame.  `bids`/`asks` are the levels carried by the frame, which is a
    FULL book only for `subscribed/order_book` (is_snapshot); an `update/order_book`
    frame carries the changed levels with absolute sizes (0 = removed).  Never read
    `bids[0]` off an update frame - feed it to BookKeeper first."""

    market_id: int
    ts_ms: int
    bids: list[tuple[float, float]] = field(default_factory=list)   # (price, size) desc
    asks: list[tuple[float, float]] = field(default_factory=list)   # (price, size) asc
    is_snapshot: bool = False
    nonce: int = 0
    offset: int = 0

    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def mid(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        return (bb + ba) / 2.0 if bb and ba else 0.0

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return (self.best_ask - self.best_bid) / m * 1e4 if m else 0.0

    def depth_usd(self, levels: int = 5) -> tuple[float, float]:
        b = sum(p * s for p, s in self.bids[:levels])
        a = sum(p * s for p, s in self.asks[:levels])
        return b, a


def market_id_from_msg(msg: dict) -> int:
    """WS payloads identify the market only via channel: 'order_book:2054' / 'trade:15'."""
    ch = str(msg.get("channel") or "")
    for sep in (":", "/"):
        if sep in ch:
            try:
                return int(ch.split(sep)[-1])
            except ValueError:
                continue
    return 0


def parse_book(msg: dict) -> BookSnapshot:
    ob = msg["order_book"]
    bids = sorted(((float(x["price"]), float(x["size"])) for x in ob.get("bids", [])), reverse=True)
    asks = sorted(((float(x["price"]), float(x["size"])) for x in ob.get("asks", [])))
    mid = int(ob.get("market_id") or 0) or market_id_from_msg(msg)
    return BookSnapshot(
        market_id=mid,
        ts_ms=int(msg.get("timestamp") or ob.get("last_updated_at") or 0),
        bids=bids,
        asks=asks,
        is_snapshot=str(msg.get("type") or "").startswith("subscribed"),
        nonce=int(ob.get("nonce") or 0),
        offset=int(ob.get("offset") or 0),
    )


def parse_trades(msg: dict) -> list[dict]:
    out = []
    for t in msg.get("trades", []):
        out.append(
            {
                "ts_ms": int(t["timestamp"]),
                "price": float(t["price"]),
                "size": float(t["size"]),
                "usd": float(t.get("usd_amount") or float(t["price"]) * float(t["size"])),
                # is_maker_ask=True means the maker was the ask -> taker bought
                "taker_side": "buy" if t.get("is_maker_ask") else "sell",
                "trade_id": t.get("trade_id_str") or str(t.get("trade_id")),
                "market_id": int(t.get("market_id") or 0),
            }
        )
    return out


async def stream(venue: str, market_ids: Iterable[int], on_book, on_trade, stop_after_s: float | None = None):
    """Single-connection WS consumer for N markets. Reconnects with backoff."""
    import asyncio
    import inspect

    import websockets

    ids = list(market_ids)
    deadline = time.time() + stop_after_s if stop_after_s else None
    backoff = 1.0
    while True:
        if deadline and time.time() > deadline:
            return
        got_data = False
        try:
            async with websockets.connect(VENUES[venue]["ws"], open_timeout=15, ping_interval=20) as ws:
                for mid in ids:
                    await ws.send(json.dumps({"type": "subscribe", "channel": f"order_book/{mid}"}))
                    await ws.send(json.dumps({"type": "subscribe", "channel": f"trade/{mid}"}))
                while True:
                    if deadline and time.time() > deadline:
                        return
                    # 30 s without a frame is not normal for these markets: treat it as a
                    # dead connection and back off. Resetting the backoff on connect (the
                    # old behaviour) reconnected every ~31 s during a venue-side pause and
                    # produced 28-minute holes with ~50 reconnect cycles inside them.
                    raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    msg = json.loads(raw)
                    if not got_data:
                        got_data = True
                        backoff = 1.0
                    t = msg.get("type")
                    if t == "subscribed/order_book":
                        r = on_book(parse_book(msg), snapshot=True)
                        if inspect.isawaitable(r):
                            await r
                    elif t == "update/order_book":
                        r = on_book(parse_book(msg), snapshot=False)
                        if inspect.isawaitable(r):
                            await r
                    elif t in ("subscribed/trade", "update/trade"):
                        # the venue's `trades` array is newest-first; emit oldest-first so
                        # every recorded/derived series stays monotonic in ts
                        for tr in sorted(parse_trades(msg), key=lambda x: x["ts_ms"]):
                            r = on_trade(tr)
                            if inspect.isawaitable(r):
                                await r
                    elif msg.get("error"):
                        raise VenueError(f"ws error: {msg['error']}")
        except Exception:
            if deadline and time.time() > deadline:
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)


class BookKeeper:
    """Merges the venue's partial frames into the current book, per market.

    Lighter sends a full book on subscribe and then only the changed levels, with the
    ABSOLUTE size at each price (0 = level removed).  A frame's first level is
    therefore not the touch: `apply()` is the only supported way to get a book out.

    A merged book that is strictly crossed means updates were lost (the cancel
    path cannot be trusted on a stale book), so the market is marked invalid and its
    frames are dropped until the next snapshot.
    """

    def __init__(self, max_levels: int = 50):
        self.max_levels = max_levels
        self.books: dict[int, BookSnapshot] = {}
        self._bids: dict[int, dict[float, float]] = {}
        self._asks: dict[int, dict[float, float]] = {}
        self.invalid: set[int] = set()
        self.stats: Counter = Counter()

    @staticmethod
    def _load(side: dict[float, float], levels) -> None:
        side.clear()
        BookKeeper._apply(side, levels)

    @staticmethod
    def _apply(side: dict[float, float], levels) -> None:
        for p, s in levels:
            p, s = float(p), float(s)
            if s <= 0:
                side.pop(p, None)
            else:
                side[p] = s

    def apply(self, snap: BookSnapshot, snapshot: bool = False) -> BookSnapshot | None:
        """Apply one frame; return the merged top-`max_levels` book, or None if unusable."""
        mid = snap.market_id
        snapshot = snapshot or snap.is_snapshot
        if snapshot:
            b: dict[float, float] = {}
            a: dict[float, float] = {}
            self._load(b, snap.bids)
            self._load(a, snap.asks)
            self._bids[mid], self._asks[mid] = b, a
            self.invalid.discard(mid)
            self.stats["snapshot"] += 1
        else:
            if mid in self.invalid or mid not in self._bids:
                self.stats["dropped_invalid"] += 1
                return None
            b, a = self._bids[mid], self._asks[mid]
            self._apply(b, snap.bids)
            self._apply(a, snap.asks)
            self.stats["delta"] += 1

        bids = sorted(b.items(), reverse=True)[: self.max_levels] if b else []
        asks = sorted(a.items())[: self.max_levels] if a else []
        merged = BookSnapshot(market_id=mid, ts_ms=snap.ts_ms, bids=list(bids),
                              asks=list(asks), is_snapshot=snapshot,
                              nonce=snap.nonce, offset=snap.offset)
        if merged.bids and merged.asks and merged.best_bid > merged.best_ask + 1e-12:
            self.invalid.add(mid)
            self.books.pop(mid, None)
            self.stats["crossed"] += 1
            return None
        self.books[mid] = merged
        return merged

    def update(self, snap: BookSnapshot, snapshot: bool = False) -> BookSnapshot | None:
        return self.apply(snap, snapshot)

    def get(self, market_id: int) -> BookSnapshot | None:
        return self.books.get(market_id)
