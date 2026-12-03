"""Measured trading of the sub account over a UTC window.

The venue's fill history is the only record of what traded: the maker's log
says what it sent, and an order that was sent is not an order that filled.

    python rth_report.py --start 2026-12-03T14:30 --end 2026-12-03T16:30

Times are UTC. The fee is negative when the fill earned the maker rebate, and
the report separates the realised result of the window from the unrealised
state of the position at the end, because a maker that is still holding has
not finished the trade.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import os
from collections import defaultdict
from decimal import Decimal

from grvt._generated.client import AsyncGrvt
from grvt._runtime.signing.signer import PrivateKeySigner

ZERO = Decimal("0")


def stamp(fill) -> dt.datetime:
    return dt.datetime.fromtimestamp(
        fill.event_time.nanoseconds / 1e9, dt.timezone.utc
    )


async def run(args: argparse.Namespace) -> None:
    start = dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc)
    end = dt.datetime.fromisoformat(args.end).replace(tzinfo=dt.timezone.utc)
    sub = os.environ["GRVT_SUB_ACCOUNT_ID"]

    async with AsyncGrvt(
        "production",
        api_key=os.environ["GRVT_API_KEY"],
        signer=PrivateKeySigner(os.environ["GRVT_PRIVATE_KEY"]),
        order_transport="rest",
    ) as client:
        fills = list((await client.fill_history(sub_account_id=sub, limit=200)).result or [])
        positions = list((await client.positions(sub_account_id=sub)).result or [])
        summary = (await client.sub_account_summary(sub_account_id=sub)).result

    rows = [f for f in fills if start <= stamp(f) < end]
    rows.sort(key=stamp)

    count = len(rows)
    notional = sum((f.size or ZERO) * (f.price or ZERO) for f in rows)
    fee = sum(f.fee or ZERO for f in rows)
    realised = sum(f.realized_pnl or ZERO for f in rows)
    by_symbol: dict[str, list] = defaultdict(lambda: [0, ZERO, ZERO, ZERO])
    for f in rows:
        bucket = by_symbol[f.instrument]
        bucket[0] += 1
        bucket[1] += (f.size or ZERO) * (f.price or ZERO)
        bucket[2] += f.fee or ZERO
        bucket[3] += f.realized_pnl or ZERO

    hours = max((end - start).total_seconds() / 3600, 1e-9)
    print(f"window {start:%F %T} .. {end:%T} UTC ({hours:.2f} h)")
    print(f"fills        {count}")
    print(f"notional     {notional:.2f} USDT")
    print(f"turnover     {float(notional) / hours:.0f} USDT/h")
    print(f"fee          {fee:.6f}  (negative is the rebate earned)")
    print(f"realised     {realised:.6f}")
    print(f"realised-fee {realised - fee:.6f}")
    print()
    print(f"{'symbol':24} {'fills':>6} {'notional':>10} {'fee':>10} {'realised':>10}")
    for symbol, (n, value, f, r) in sorted(by_symbol.items(), key=lambda kv: -kv[1][0]):
        print(f"{symbol:24} {n:6d} {value:10.2f} {f:10.6f} {r:10.6f}")
    print()
    print("open positions now:")
    for p in positions:
        print(
            f"  {p.instrument:24} size={p.size} notional={p.notional} "
            f"entry={p.entry_price} unrealised={p.unrealized_pnl}"
        )
    if not positions:
        print("  none")
    print()
    print(
        f"equity now   {summary.total_equity}  available {summary.available_balance} "
        f"unrealised {summary.unrealized_pnl}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Measured fills over a UTC window")
    p.add_argument("--start", required=True, help="ISO time, UTC")
    p.add_argument("--end", required=True, help="ISO time, UTC")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
