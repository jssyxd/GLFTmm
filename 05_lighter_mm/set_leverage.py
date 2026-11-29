"""Set per-market leverage (cross margin) via the Lighter SDK.

RH equities default to 50 % initial margin (2x); the venue allows more:
NVDA min IMF 5 % (20x), INTC 10 % (10x), QQQ 2 % (50x).  Raising leverage is how the
order notional can grow without depositing more collateral.

CLI: python 05_lighter_mm/set_leverage.py --venue rh --symbols NVDA --leverage 5
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lighter_client import VENUES, load_registry  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--leverage", type=int, required=True)
    a = ap.parse_args()

    import lighter
    reg = load_registry(a.venue)
    c = lighter.SignerClient(VENUES[a.venue]["rest"], int(os.environ["LIGHTER_ACCOUNT_INDEX"]),
                             {int(os.environ.get("LIGHTER_API_KEY_INDEX", "0")): os.environ["LIGHTER_API_PRIVATE_KEY"]})
    mode = getattr(c, "CROSS_MARGIN_MODE", 0)
    for sym in [s.strip() for s in a.symbols.split(",") if s.strip()]:
        m = reg[sym]
        tx, resp, err = await c.update_leverage(m.market_id, mode, a.leverage)
        print(f"{a.venue}:{sym} market={m.market_id} leverage={a.leverage}x err={err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
