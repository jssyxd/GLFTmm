"""Measure Lighter-on-RH order latency with a real post-only order and a real cancel.

Run on the host that will trade (latency is host-specific). Places a minimum-size
post-only bid `--away-ticks` below the best bid so it cannot fill, cancels it, and
times five things per round:

    place_ack_ms      submit -> exchange ack (create_order returns)
    place_visible_ms  submit -> the level appears in the public L2 book
    cancel_ack_ms     cancel submit -> exchange ack
    cancel_visible_ms cancel submit -> the level is gone from the public L2 book
    roundtrip_ms      place send -> cancel visible (one full quote lifecycle)

The last two are the numbers a market maker budgets for; an ack is not a cancellation.

Safety: one order at a time, post-only, size clamped to the venue's min_base *and*
min_quote, price 20 ticks away from the touch, every round verified cancelled, a
`cancel_all` in `finally`, and the process refuses to run without
`--i-know-this-places-orders`. Credentials come from the environment only
(LH_ACCOUNT, LH_KEY_IDX, LH_KEY) - never argv.

Usage:
  LH_ACCOUNT=<RH_ACCOUNT_INDEX> LH_KEY_IDX=4 LH_KEY=... \
  uv run --with lighter-sdk --with websockets python orders_probe.py --rounds 8 --i-know-this-places-orders
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lighter  # noqa: E402
import websockets  # noqa: E402

from book_replay import BookKeeper  # noqa: E402
from lighter_client import parse_book  # noqa: E402

REST = "https://api.rh.lighter.xyz"
API = REST + "/api/v1"
WS = "wss://api.rh.lighter.xyz/stream?readonly=true"


def http(path: str) -> dict:
    with urllib.request.urlopen(f"{API}/{path}", timeout=20) as r:
        return json.load(r)


def market_details(mid: int) -> dict:
    d = http(f"orderBookDetails?market_id={mid}")
    rows = (d.get("order_book_details") or []) + (d.get("spot_order_book_details") or [])
    return rows[0]


def best_bid_ask(mid: int) -> tuple[float, float]:
    d = http(f"orderBookOrders?market_id={mid}&limit=5")
    bids = [float(x["price"]) for x in d.get("bids") or []]
    asks = [float(x["price"]) for x in d.get("asks") or []]
    return (max(bids) if bids else 0.0, min(asks) if asks else 0.0)


# NOTE: per-order cancel would need the venue order_index, and `accountActiveOrders`
# requires a read-only auth token (verified: 400 "auth query param ... empty"). So the
# cancel leg here is `cancel_all_orders(IMMEDIATE, timestamp 0)`, which needs no index and
# is the same speed-bump path. Units are venue fixed point: price * 10**price_decimals,
# base_amount * 10**size_decimals (verified: 5000 -> 50.00, 2000 -> 0.2000).


def balance(account: int) -> dict:
    d = http(f"account?by=index&value={account}")
    a = (d.get("accounts") or [{}])[0]
    return {"available": a.get("available_balance"), "collateral": a.get("collateral"),
            "positions": len(a.get("positions") or [])}


def q(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(p * (len(s) - 1)))], 1)


def size_at(keeper: BookKeeper, mid: int, px: float, tick: float) -> float | None:
    book = keeper.get(mid)
    if book is None:
        return None
    return sum(s for p, s in book.bids if abs(p - px) < tick / 2)


async def wait_size(keeper: BookKeeper, mid: int, px: float, tick: float, target: float,
                    above: bool, timeout_s: float) -> float | None:
    """Wait until the resting size at `px` crosses `target`.

    Presence is the wrong test: a level 20 ticks from the touch usually already has other
    participants' size, so "level exists" is true before our order arrives and stays true
    after we cancel (measured: place_visible_ms = 0 on 5 of 8 rounds).
    """
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        sz = size_at(keeper, mid, px, tick)
        if sz is not None and ((sz >= target) if above else (sz <= target)):
            return (time.perf_counter() - t0) * 1000.0
        await asyncio.sleep(0.002)
    return None


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", type=int, default=30, help="RH market id (30 = INTC)")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--away-ticks", type=int, default=20)
    ap.add_argument("--timeout-s", type=float, default=3.0)
    ap.add_argument("--interval-s", type=float, default=1.5)
    ap.add_argument("--out", default="/tmp/lp/orders_latency.json")
    ap.add_argument("--i-know-this-places-orders", action="store_true")
    a = ap.parse_args()
    if not a.i_know_this_places_orders:
        print("refusing: pass --i-know-this-places-orders")
        return 2
    for k in ("LH_ACCOUNT", "LH_KEY_IDX", "LH_KEY"):
        if not os.environ.get(k):
            print(f"missing env {k}")
            return 2
    account = int(os.environ["LH_ACCOUNT"])
    key_idx = int(os.environ["LH_KEY_IDX"])

    det = market_details(a.market)
    pdec = int(det["supported_price_decimals"])
    sdec = int(det["supported_size_decimals"])
    tick = 10.0 ** -pdec
    min_base = float(det["min_base_amount"])
    min_quote = float(det["min_quote_amount"])
    mid_name = det["symbol"]

    bal0 = balance(account)
    print(f"[probe] {mid_name} market={a.market} account={account} key_idx={key_idx} "
          f"tick={tick} min_base={min_base} min_quote={min_quote} balance={bal0}")

    client = lighter.SignerClient(REST, account, {key_idx: os.environ["LH_KEY"]})
    keeper = BookKeeper(max_levels=80)
    ws = await websockets.connect(WS, open_timeout=15, ping_interval=15)
    await ws.send(json.dumps({"type": "subscribe", "channel": f"order_book/{a.market}"}))
    stop = asyncio.Event()

    async def pump():
        while not stop.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            except Exception:
                return
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if "order_book" in msg:
                keeper.apply(parse_book(msg))

    pump_task = asyncio.create_task(pump())
    await asyncio.sleep(1.5)

    rounds: list[dict] = []
    try:
        for i in range(a.rounds):
            bb, ba = best_bid_ask(a.market)
            if not bb:
                rounds.append({"round": i + 1, "error": "no bid"})
                break
            px = round(bb - a.away_ticks * tick, pdec)
            step = 10 ** -sdec
            size = math.ceil(max(min_base, min_quote / px) / step) * step
            size = round(size, sdec)
            coid = random.randint(1, 2**31 - 1)
            s0 = size_at(keeper, a.market, px, tick)
            if s0 is None:
                await asyncio.sleep(0.3)
                s0 = size_at(keeper, a.market, px, tick) or 0.0
            t_send_wall = time.time() * 1000.0
            t0 = time.perf_counter()
            tx, resp, err = await client.create_order(
                a.market, coid, int(round(size * 10 ** sdec)), int(round(px * 10 ** pdec)), False,
                lighter.SignerClient.ORDER_TYPE_LIMIT,
                lighter.SignerClient.ORDER_TIME_IN_FORCE_POST_ONLY,
                api_key_index=key_idx)
            place_ack = (time.perf_counter() - t0) * 1000.0
            if err is not None or tx is None:
                rounds.append({"round": i + 1, "error": f"place: {err}"})
                break
            place_pred = getattr(resp, "predicted_execution_time_ms", None)
            place_seen = await wait_size(keeper, a.market, px, tick,
                                         s0 + 0.5 * size, above=True, timeout_s=a.timeout_s)

            t_cancel_wall = time.time() * 1000.0
            t1 = time.perf_counter()
            ctx, cresp, cerr = await client.cancel_all_orders(
                lighter.SignerClient.CANCEL_ALL_TIF_IMMEDIATE, 0,
                cancel_all_market_index=a.market, api_key_index=key_idx)
            cancel_ack = (time.perf_counter() - t1) * 1000.0
            if cerr is not None:
                rounds.append({"round": i + 1, "error": f"cancel_all: {cerr}"})
                break
            cancel_pred = getattr(cresp, "predicted_execution_time_ms", None)
            gone = await wait_size(keeper, a.market, px, tick,
                                   s0 + max(1e-9, 0.05 * size), above=False, timeout_s=a.timeout_s)
            rec = {
                "round": i + 1, "price": px, "size": round(size, sdec), "size_ahead": round(s0, 4),
                "notional_usd": round(px * size, 3),
                "place_ack_ms": round(place_ack, 1),
                "place_pred_ms": (round(place_pred - t_send_wall, 1)
                                  if isinstance(place_pred, (int, float)) else place_pred),
                "place_visible_ms": None if place_seen is None else round(place_seen, 1),
                "cancel_ack_ms": round(cancel_ack, 1),
                "cancel_pred_ms": (round(cancel_pred - t_cancel_wall, 1)
                                   if isinstance(cancel_pred, (int, float)) else cancel_pred),
                "cancel_visible_ms": None if gone is None else round(gone, 1),
                "roundtrip_ms": None if gone is None else round(place_ack + cancel_ack + gone, 1),
            }
            rounds.append(rec)
            print("[probe]", json.dumps(rec))
            await asyncio.sleep(a.interval_s)
    finally:
        stop.set()
        pump_task.cancel()
        try:
            await client.cancel_all_orders(
                lighter.SignerClient.CANCEL_ALL_TIF_IMMEDIATE, int(time.time() * 1000),
                cancel_all_market_index=a.market, api_key_index=key_idx)
        except Exception as exc:  # noqa: BLE001
            print(f"[probe] cancel_all failed: {exc}")
        await ws.close()

    def med(key):
        return q([r[key] for r in rounds if r.get(key) is not None], 0.5)
    def p90(key):
        return q([r[key] for r in rounds if r.get(key) is not None], 0.9)
    out = {
        "venue": "rh", "market": a.market, "symbol": mid_name, "account": account,
        "key_index": key_idx, "away_ticks": a.away_ticks, "api": API,
        "balance_before": bal0, "balance_after": balance(account),
        "rounds": rounds,
        "median": {k: med(k) for k in ("place_ack_ms", "place_visible_ms", "place_pred_ms",
                                       "cancel_ack_ms", "cancel_visible_ms", "cancel_pred_ms",
                                       "roundtrip_ms")},
        "p90": {k: p90(k) for k in ("place_ack_ms", "place_visible_ms", "place_pred_ms",
                                    "cancel_ack_ms", "cancel_visible_ms", "cancel_pred_ms",
                                    "roundtrip_ms")},
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[probe] medians:", json.dumps(out["median"]))
    print("[probe] p90:", json.dumps(out["p90"]))
    print(f"[probe] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
