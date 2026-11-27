"""Measure Lighter's real order-path latency instead of trusting the docs.

Two modes:

  --mode net     (no credentials) Everything observable from outside:
                 REST round-trip, WS subscribe->snapshot, update cadence, and the
                 venue-vs-local clock offset from `last_updated_at`. These are the
                 *floor* under any order round-trip, not the round-trip itself.

  --mode orders  (needs an API key AND --i-know-this-places-orders)
                 Places a post-only order far below the touch, cancels it, and measures:
                   place_ack_ms        send -> exchange ack (create_order returns)
                   cancel_ack_ms       send -> exchange ack of the cancel
                   cancel_visible_ms   send -> the level disappears from the public book
                 The last number is the one that matters for a 200/300 ms budget: an ack
                 is not a cancellation.

Documented values (docs.lighter.xyz, read 2026-11-27) for the venues this repo trades:
  Lighter-on-RH Standard : taker insert 300 ms, maker insert 200 ms, cancel 200 ms
  Lighter-on-RH Premium  : taker 200 ms (150 above $500M/14d), maker 0, cancel 0
  Lighter mainnet Std    : taker insert 300 ms, maker insert 0, cancel 300 ms
The doc table is what the backtests assume until `--mode orders` produces numbers.

Usage:
  python 05_lighter_mm/latency_probe.py --mode net --venue rh --rounds 5
  LIGHTER_ACCOUNT_INDEX=... LIGHTER_API_KEY_INDEX=... LIGHTER_API_PRIVATE_KEY=... \
  uv run --with lighter-sdk --with websockets python 05_lighter_mm/latency_probe.py \
      --mode orders --venue rh --symbol INTC --rounds 10 --i-know-this-places-orders
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lighter_client import VENUES, BookKeeper, Rest, parse_book  # noqa: E402


def q(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = min(len(s) - 1, int(p * (len(s) - 1)))
    return round(s[i], 2)


def rest_rtt(venue: str, rounds: int, path: str = "orderBookDetails?market_id=30") -> list[float]:
    """Raw urllib timing: the Rest client sleeps on purpose (1 req/s), which would
    otherwise show up as a 1 s round-trip."""
    url = f"{VENUES[venue]['rest']}/api/v1/{path}"
    out = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:      # anonymous REST budget is per-IP and shared
                time.sleep(6.0)
                continue
            raise
        out.append((time.perf_counter() - t0) * 1000.0)
        time.sleep(1.2)
    return out


async def ws_net(venue: str, market_id: int, seconds: float) -> dict:
    import websockets

    url = VENUES[venue]["ws"]
    gaps: list[float] = []
    offsets: list[float] = []
    t_conn = time.perf_counter()
    first = None
    n = 0
    async with websockets.connect(url, open_timeout=15, ping_interval=15) as ws:
        t_sub = time.perf_counter()
        await ws.send(json.dumps({"type": "subscribe", "channel": f"order_book/{market_id}"}))
        deadline = time.time() + seconds
        last_local_us = None
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=5)
            except asyncio.TimeoutError:
                continue
            now_us = time.time() * 1e6
            msg = json.loads(raw)
            ob = msg.get("order_book") or {}
            if not ob:
                continue
            n += 1
            if first is None:
                first = (time.perf_counter() - t_sub) * 1000.0
            if last_local_us is not None:
                gaps.append((now_us - last_local_us) / 1000.0)
            last_local_us = now_us
            vu = ob.get("last_updated_at")
            if vu:
                # positive => our clock reads later than the venue's event time
                offsets.append((now_us - float(vu)) / 1000.0)
    return {
        "messages": n,
        "connect_ms": round((t_sub - t_conn) * 1000.0, 1),
        "subscribe_to_snapshot_ms": round(first, 1) if first else None,
        "update_gap_ms_p50": q(gaps, 0.5),
        "update_gap_ms_p90": q(gaps, 0.9),
        "venue_minus_local_ms_p50": q(offsets, 0.5),
        "venue_minus_local_ms_p10": q(offsets, 0.1),
    }


async def order_mode(a) -> int:
    """Place/cancel a post-only order away from the touch and time every step."""
    import lighter  # noqa: F401  (fail loudly if the SDK is missing)
    from signer import LighterSdkSigner, Order

    rest = Rest(a.venue)
    market_id = a.market_id or _market_id(rest, a.symbol)
    details = rest.details(market_id)
    tick = 10.0 ** -int(details.get("supported_price_decimals", 2))
    min_qty = float(details.get("min_base_amount") or 0.0001)
    book = rest.book(market_id, limit=5)
    bids = [(float(x["price"]), float(x["remaining_base_amount"])) for x in book["bids"]]
    if not bids:
        print("[orders] no bids to anchor against")
        return 2
    best_bid = max(p for p, _ in bids)
    px = round(best_bid - a.away_ticks * tick, int(details.get("supported_price_decimals", 2)))

    signer = LighterSdkSigner(a.venue, VENUES[a.venue]["rest"])
    keeper = BookKeeper(max_levels=60)

    import websockets
    ws = await websockets.connect(VENUES[a.venue]["ws"], open_timeout=15, ping_interval=15)
    stop = asyncio.Event()

    async def pump():
        while not stop.is_set():
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.05))
            except (asyncio.TimeoutError, Exception):
                continue
            if "order_book" in msg and int((msg.get("order_book") or {}).get("market_id") or 0) in (0, market_id):
                keeper.apply(parse_book(msg), snapshot=True)

    pump_task = asyncio.create_task(pump())
    await asyncio.sleep(1.0)
    rows = []
    try:
        for i in range(a.rounds):
            order = Order(market_id=market_id, symbol=a.symbol, side="buy", price=px,
                          size=max(min_qty, a.size), client_id=int(time.time() * 1000) % 2**31 + i)
            t0 = time.perf_counter()
            order = await asyncio.to_thread(signer.place, order)
            place_ack = (time.perf_counter() - t0) * 1000.0
            # wait until the level shows up publicly (best effort, capped)
            t_vis0 = time.perf_counter()
            visible_ms = None
            while time.perf_counter() - t_vis0 < a.timeout_s:
                book_now = keeper.get(market_id)
                if book_now and any(abs(p - px) < tick / 2 for p, _ in book_now.bids):
                    visible_ms = (time.perf_counter() - t_vis0) * 1000.0
                    break
                await asyncio.sleep(0.01)
            t1 = time.perf_counter()
            await asyncio.to_thread(signer.cancel, order)
            cancel_ack = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            gone_ms = None
            while time.perf_counter() - t2 < a.timeout_s:
                book_now = keeper.get(market_id)
                if book_now and not any(abs(p - px) < tick / 2 for p, _ in book_now.bids):
                    gone_ms = (time.perf_counter() - t2) * 1000.0
                    break
                await asyncio.sleep(0.01)
            rows.append({"round": i + 1, "place_ack_ms": round(place_ack, 1),
                         "visible_ms": None if visible_ms is None else round(visible_ms, 1),
                         "cancel_ack_ms": round(cancel_ack, 1),
                         "cancel_visible_ms": None if gone_ms is None else round(gone_ms, 1)})
            print(f"[orders] {rows[-1]}")
            await asyncio.sleep(a.interval_s)
    finally:
        stop.set()
        pump_task.cancel()
        try:
            await signer.__class__.cancel_all(signer, market_id)
        except Exception as exc:  # noqa: BLE001
            print(f"[orders] cancel_all failed: {exc}")
        await ws.close()

    out = {"venue": a.venue, "market_id": market_id, "price": px, "rounds": rows,
           "median": {k: q([float(r[k]) for r in rows if r[k] is not None], 0.5)
                      for k in ("place_ack_ms", "visible_ms", "cancel_ack_ms", "cancel_visible_ms")},
           "p90": {k: q([float(r[k]) for r in rows if r[k] is not None], 0.9)
                   for k in ("place_ack_ms", "visible_ms", "cancel_ack_ms", "cancel_visible_ms")}}
    path = "data/latency_orders.json"
    os.makedirs("data", exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print(f"[orders] wrote {path}")
    print(json.dumps(out["median"], indent=1))
    return 0


def _market_id(rest: Rest, symbol: str) -> int:
    from lighter_client import load_registry
    reg = load_registry(rest.venue, rest)
    if symbol not in reg:
        raise SystemExit(f"unknown symbol {symbol}; have {sorted(reg)[:20]}")
    return reg[symbol].market_id


async def net_mode(a) -> dict:
    out = {}
    for venue in a.venues.split(","):
        mid = a.market_id or (30 if venue == "rh" else 0)
        rtt = await asyncio.to_thread(rest_rtt, venue, a.rounds)
        ws = await ws_net(venue, mid, a.seconds)
        out[venue] = {"market_id": mid,
                      "rest_rtt_ms_p50": q(rtt, 0.5), "rest_rtt_ms_p90": q(rtt, 0.9),
                      "rest_rounds": len(rtt), **ws}
        print(f"[net] {venue}: {json.dumps(out[venue])}")
    os.makedirs("data", exist_ok=True)
    json.dump(out, open("data/latency_net.json", "w"), indent=1)
    print("[net] wrote data/latency_net.json")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="net", choices=["net", "orders"])
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--venues", default="rh,mainnet")
    ap.add_argument("--symbol", default="INTC")
    ap.add_argument("--market-id", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=20.0, help="net mode WS observation window")
    ap.add_argument("--size", type=float, default=0.05)
    ap.add_argument("--away-ticks", type=int, default=20)
    ap.add_argument("--interval-s", type=float, default=1.0)
    ap.add_argument("--timeout-s", type=float, default=3.0)
    ap.add_argument("--i-know-this-places-orders", action="store_true",
                    help="required for --mode orders: places a real post-only order and cancels it")
    a = ap.parse_args()

    if a.mode == "orders":
        if not a.i_know_this_places_orders:
            print("refusing to place orders without --i-know-this-places-orders")
            return 2
        missing = [k for k in ("LIGHTER_ACCOUNT_INDEX", "LIGHTER_API_PRIVATE_KEY") if not os.environ.get(k)]
        if missing:
            print(f"[orders] missing env {missing}; cannot measure the order path without credentials")
            return 2
        return asyncio.run(order_mode(a))
    asyncio.run(net_mode(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
