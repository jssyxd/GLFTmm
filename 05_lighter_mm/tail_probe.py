"""Tail latency of a real cancel: p90/p99 from send to the level actually disappearing.

Why this exists on top of `orders_probe.py`: that probe cancels with
`cancel_all_orders(IMMEDIATE)`, which needs no order id. To time a *single* cancel and to
avoid the "somebody else's size at my price" noise, we need the venue `order_index`, and
`accountActiveOrders` requires an auth token.

Read-only token (docs.lighter.xyz, verified 2026-11-27):
  1. `SignerClient.create_auth_token_with_expiry(deadline)` signs a standard token (<=8 h)
     with the API key - no on-chain transaction, nothing to register.
  2. `POST /api/v1/tokens/create` with `Authorization: <standard token>` and form fields
     name / account_index / expiry / sub_account_access (scopes=read.*) returns
     `api_token` = `ro:{account}:{single|all}:{expiry}:{hex}`.
  3. Send that token in the `Authorization` header of `/api/v1/accountActiveOrders`.
The token is created inside this process and never written to disk or printed in full.

Per round we place a post-only bid at a price where the book is EMPTY (8-20 ticks below the
best bid), so "our size is gone" is unambiguous, then:
    place send -> level size becomes > 0        (place_visible)
    cancel send -> order_index -> cancel_order   (cancel_ack)
    cancel send -> level size becomes 0 again    (cancel_visible  <- the number that matters)

Usage (on the trading host):
  LH_ACCOUNT=... LH_KEY_IDX=... LH_KEY=... \
  uv run --with lighter-sdk --with websockets python 05_lighter_mm/tail_probe.py \
      --rounds 40 --i-know-this-places-orders --out /tmp/lp/tail.json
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
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lighter  # noqa: E402
import websockets  # noqa: E402

from book_replay import BookKeeper  # noqa: E402
from lighter_client import parse_book  # noqa: E402

REST = "https://api.rh.lighter.xyz"
API = REST + "/api/v1"
WS = "wss://api.rh.lighter.xyz/stream?readonly=true"


def http_json(path: str, headers: dict | None = None, data: bytes | None = None,
              method: str | None = None) -> dict:
    """Retry on 429: the anonymous RH budget is 60 req/min and shared with every probe."""
    last = None
    for attempt in range(5):
        req = urllib.request.Request(f"{API}/{path}", data=data, method=method,
                                     headers={**(headers or {})})
        if data is not None:
            req.add_header("Content-Type", "application/x-www-form-urlencoded")
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                last = e
                time.sleep(8 * (attempt + 1))
                continue
            raise
    raise last


def make_auth_token(signer, key_idx: int, hours: int = 2) -> str:
    """Standard auth token (<=8 h), signed by the API key. Verified 2026-11-27: it is
    accepted directly by `accountActiveOrders` in the Authorization header, so no
    registration and no `tokens/create` round-trip is needed for a measurement run.
    (A long-lived read-only token is minted with POST /api/v1/tokens/create and comes back
    as `ro:{account}:{single|all}:{expiry}:{hex}`; its form field names differ from the
    obvious ones - our attempt returned 400 - but nothing here depends on it.)"""
    auth, err = signer.create_auth_token_with_expiry(hours * 3600, api_key_index=key_idx)
    if err:
        raise RuntimeError(f"auth token failed: {err}")
    return auth


def make_readonly_token(signer, account: int, key_idx: int, hours: int = 2) -> str:
    auth = make_auth_token(signer, key_idx, hours)
    # verified 2026-11-27: sub_account_access is a BOOLEAN ("false" = single account);
    # sending "single" returns 400 "invalid param".
    body = urllib.parse.urlencode({
        "name": "glft-latency-probe",
        "account_index": account,
        "expiry": int(time.time()) + hours * 3600,
        "sub_account_access": "false",
        "scopes": "read.*",
    }).encode()
    resp = http_json("tokens/create", headers={"Authorization": auth}, data=body, method="POST")
    tok = resp.get("api_token") or (resp.get("token") or {}).get("api_token")
    if not tok:
        raise RuntimeError(f"tokens/create returned {str(resp)[:300]}")
    return tok


def active_order_index(account: int, mid: int, client_order_index: int, token: str) -> int | None:
    d = http_json(f"accountActiveOrders?account_index={account}&market_id={mid}",
                  headers={"Authorization": token})
    for o in d.get("orders") or []:
        if int(o.get("client_order_index", -1)) == client_order_index:
            return int(o["order_index"])
    return None


def size_at(keeper: BookKeeper, mid: int, px: float, tick: float) -> float | None:
    book = keeper.get(mid)
    if book is None:
        return None
    return sum(s for p, s in book.bids if abs(p - px) < tick / 2)


async def wait_size(keeper, mid, px, tick, pred, timeout_s) -> float | None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        sz = size_at(keeper, mid, px, tick)
        if sz is not None and pred(sz):
            return (time.perf_counter() - t0) * 1000.0
        await asyncio.sleep(0.001)
    return None


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(p * (len(s) - 1))))], 1)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--away-ticks", type=int, default=10)
    ap.add_argument("--timeout-s", type=float, default=4.0)
    ap.add_argument("--interval-s", type=float, default=1.2)
    ap.add_argument("--out", default="/tmp/lp/tail.json")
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

    det = http_json(f"orderBookDetails?market_id={a.market}")
    row = ((det.get("order_book_details") or []) + (det.get("spot_order_book_details") or []))[0]
    pdec = int(row["supported_price_decimals"])
    sdec = int(row["supported_size_decimals"])
    tick = 10.0 ** -pdec
    min_base = float(row["min_base_amount"])
    min_quote = float(row["min_quote_amount"])

    signer = lighter.SignerClient(REST, account, {key_idx: os.environ["LH_KEY"]})
    token = os.environ.get("LH_READONLY_TOKEN") or make_auth_token(signer, key_idx)
    probe = active_order_index(account, a.market, -1, token)   # must answer 200 (None is fine)
    print(f"[tail] auth ok ({token[:6]}…{len(token)} chars), accountActiveOrders reachable "
          f"(probe_index={probe})")

    keeper = BookKeeper(max_levels=120)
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

    rows: list[dict] = []
    try:
        for i in range(a.rounds):
            book = keeper.get(a.market)
            if book is None or not book.bids or not book.asks:
                await asyncio.sleep(0.2)
                continue
            best_bid = book.best_bid
            # pick a price 8..away_ticks below the touch where the book is empty
            px = None
            for k in range(6, a.away_ticks + 6):
                cand = round(best_bid - k * tick, pdec)
                if (size_at(keeper, a.market, cand, tick) or 0.0) == 0.0:
                    px = cand
                    break
            if px is None:
                continue
            step = 10 ** -sdec
            size = round(math.ceil(max(min_base, min_quote / px) / step) * step, sdec)
            coid = random.randint(1, 2**31 - 1)
            t_send = time.perf_counter()
            tx, resp, err = await signer.create_order(
                a.market, coid, int(round(size * 10 ** sdec)), int(round(px * 10 ** pdec)), False,
                lighter.SignerClient.ORDER_TYPE_LIMIT,
                lighter.SignerClient.ORDER_TIME_IN_FORCE_POST_ONLY, api_key_index=key_idx)
            place_ack = (time.perf_counter() - t_send) * 1000.0
            if err or tx is None:
                rows.append({"round": i + 1, "error": f"place: {err}"})
                break
            place_vis = await wait_size(keeper, a.market, px, tick, lambda s: s > 0, a.timeout_s)
            idx = None
            for _ in range(20):
                idx = await asyncio.to_thread(active_order_index, account, a.market, coid, token)
                if idx is not None:
                    break
                await asyncio.sleep(0.02)
            if idx is None:
                rows.append({"round": i + 1, "error": "order_index not found"})
                break
            t_cancel = time.perf_counter()
            ctx, cresp, cerr = await signer.cancel_order(a.market, idx, api_key_index=key_idx)
            cancel_ack = (time.perf_counter() - t_cancel) * 1000.0
            if cerr:
                rows.append({"round": i + 1, "error": f"cancel: {cerr}"})
                break
            cancel_vis = await wait_size(keeper, a.market, px, tick, lambda s: s == 0.0, a.timeout_s)
            rec = {"round": i + 1, "price": px, "size": size, "order_index": idx,
                   "place_ack_ms": round(place_ack, 1),
                   "place_visible_ms": None if place_vis is None else round(place_vis, 1),
                   "cancel_ack_ms": round(cancel_ack, 1),
                   "cancel_visible_ms": None if cancel_vis is None else round(cancel_vis, 1)}
            rows.append(rec)
            if (i + 1) % 5 == 0 or i == 0:
                print("[tail]", json.dumps(rec))
            await asyncio.sleep(a.interval_s)
    finally:
        stop.set()
        pump_task.cancel()
        try:
            await signer.cancel_all_orders(lighter.SignerClient.CANCEL_ALL_TIF_IMMEDIATE, 0,
                                           cancel_all_market_index=a.market, api_key_index=key_idx)
        except Exception as exc:  # noqa: BLE001
            print(f"[tail] cancel_all failed: {exc}")
        await ws.close()

    ok = [r for r in rows if r.get("cancel_visible_ms") is not None]
    cv = [r["cancel_visible_ms"] for r in ok]
    ca = [r["cancel_ack_ms"] for r in ok]
    out = {
        "venue": "rh", "account": account, "market": a.market, "symbol": row["symbol"],
        "rounds_requested": a.rounds, "rounds_measured": len(ok),
        "errors": [r for r in rows if r.get("error")],
        "cancel_visible_ms": {"p50": pct(cv, 0.50), "p90": pct(cv, 0.90), "p99": pct(cv, 0.99),
                              "min": min(cv) if cv else None, "max": max(cv) if cv else None,
                              "mean": round(sum(cv) / len(cv), 1) if cv else None},
        "cancel_ack_ms": {"p50": pct(ca, 0.50), "p90": pct(ca, 0.90), "p99": pct(ca, 0.99)},
        "rounds": rows,
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("rounds_measured", "cancel_visible_ms", "cancel_ack_ms")},
                     indent=1))
    print(f"[tail] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
