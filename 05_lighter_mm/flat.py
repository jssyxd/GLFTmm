"""Emergency/flat helper: close any open position on a venue with a reduce-only IOC.

Used by the operator when a run leaves inventory behind. Does not need the full MM.
"""
import asyncio
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lighter_client import VENUES, load_registry  # noqa: E402


async def main() -> int:
    venue = sys.argv[1] if len(sys.argv) > 1 else "rh"
    symbols = [s for s in (sys.argv[2] if len(sys.argv) > 2 else "QQQ").split(",") if s]
    import lighter

    reg = load_registry(venue)
    url = f"{VENUES[venue]['rest']}/api/v1/account?by=index&value={int(os.environ['LIGHTER_ACCOUNT_INDEX'])}"
    acc = json.loads(urllib.request.urlopen(url, timeout=5).read())["accounts"][0]
    positions = {}
    for p in acc.get("positions") or []:
        sz = float(p.get("position") or 0.0) * (1 if int(p.get("sign", 1)) >= 0 else -1)
        if abs(sz) > 0:
            positions[int(p["market_id"])] = sz
    c = lighter.SignerClient(VENUES[venue]["rest"], int(os.environ["LIGHTER_ACCOUNT_INDEX"]),
                             {int(os.environ.get("LIGHTER_API_KEY_INDEX", "0")): os.environ["LIGHTER_API_PRIVATE_KEY"]})
    tif_ioc = getattr(c, "ORDER_TIME_IN_FORCE_IMMEDIATE_OR_CANCEL", 0)
    # cancel first: orders left from a previous run would otherwise stack up across restarts
    for sym in symbols:
        m = reg[sym]
        try:
            r = await c.cancel_all_orders(getattr(c, "CANCEL_ALL_TIF_IMMEDIATE", 0), 0,
                                          cancel_all_market_index=m.market_id)
            print(sym, "cancel_all", r[2] if isinstance(r, tuple) else r)
        except Exception as e:
            print(sym, "cancel_all failed", e)
    for sym in symbols:
        m = reg[sym]
        sz = positions.get(m.market_id, 0.0)
        print(sym, "position", sz)
        if abs(sz) < 1e-12:
            continue
        side_ask = sz > 0
        det = json.loads(urllib.request.urlopen(
            f"{VENUES[venue]['rest']}/api/v1/orderBookDetails?market_id={m.market_id}",
            timeout=5).read())["order_book_details"][0]
        ref = float(det.get("last_trade_price") or det.get("mark_price") or 0.0)
        px = m.round_price(ref * (0.98 if side_ask else 1.02), "ask" if side_ask else "bid")
        tx, resp, err = await c.create_order(
            m.market_id, int(time.time() * 1000) % 2 ** 31,
            int(round(abs(sz) * 10 ** m.size_decimals)),
            int(round(px * 10 ** m.price_decimals)),
            1 if side_ask else 0, c.ORDER_TYPE_LIMIT, tif_ioc,
            reduce_only=True, trigger_price=0, order_expiry=0)
        print(" close", "ask" if side_ask else "bid", px, "err", err)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
