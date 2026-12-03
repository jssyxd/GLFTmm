"""Exports the live record: fills, the decision behind each, and the parameters.

Three tables, so the record can be checked without reading the maker's log:

* **fills** - one row per venue fill, joined to the last quote the maker sent
  before it and to the state and gate width the matrix would have given.
* **symbols** - the per-symbol aggregate: fills, notional, fees, realised, and
  the win rate over the fills that closed a position.
* **params** - the model parameters each symbol and state actually used.

The venue's fill history is the source of truth for what traded. The log is
the source for what the maker was thinking when it did.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, "/opt/grvt-maker/grvt_mm")
sys.path.insert(0, "/opt/grvt-mm/GLFTmm/05_lighter_mm")

from grvt._generated.client import AsyncGrvt  # noqa: E402
from grvt._runtime.signing.signer import PrivateKeySigner  # noqa: E402

QUOTE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ \w+ \S+ (?P<symbol>\S+): "
    r"(?P<side>buy|sell) (?P<size>[0-9.]+) @ (?P<price>[0-9.]+) \(notional (?P<notional>[0-9.]+)\) L(?P<level>\d+)"
)
KILL_RE = re.compile(r"impulse kill, the mid moved (?P<drift>-?[0-9.]+) bps")


def ts_ms(stamp: str) -> int:
    import datetime as dt
    return int(dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def parse_log(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = QUOTE_RE.search(line)
            if m:
                rows.append({
                    "ts": ts_ms(m.group("ts")),
                    "symbol": m.group("symbol"),
                    "side": m.group("side"),
                    "price": float(m.group("price")),
                    "notional": float(m.group("notional")),
                    "level": int(m.group("level")),
                })
    rows.sort(key=lambda r: r["ts"])
    return rows


def last_quote(quotes: list[dict], symbol: str, ts: int) -> dict | None:
    best = None
    for q in quotes:
        if q["ts"] > ts:
            break
        if q["symbol"] == symbol:
            best = q
    return best


async def fetch_fills() -> list[dict]:
    sub = os.environ["GRVT_SUB_ACCOUNT_ID"]
    async with AsyncGrvt(
        "production",
        api_key=os.environ["GRVT_API_KEY"],
        signer=PrivateKeySigner(os.environ["GRVT_PRIVATE_KEY"]),
        order_transport="rest",
    ) as client:
        result = await client.fill_history(sub_account_id=sub, limit=500)
        fills = list(getattr(result, "result", None) or [])
    rows = []
    for f in fills:
        rows.append({
            "ts": int(f.event_time.nanoseconds // 1_000_000),
            "symbol": f.instrument,
            "side": "buy" if f.is_buyer else "sell",
            "size": float(f.size or 0),
            "price": float(f.price or 0),
            "notional": float((f.size or 0) * (f.price or 0)),
            "fee": float(f.fee or 0),
            "realized": float(f.realized_pnl or 0),
        })
    rows.sort(key=lambda r: r["ts"])
    return rows


def main() -> None:
    import regime
    from matrix_gate import MatrixGate

    log_path = os.environ.get("MAKER_LOG", "/var/log/grvt-maker.log")
    matrix_path = os.environ.get("MAKER_MATRIX", "/opt/grvt-maker/matrix.json")
    out_dir = os.environ.get("EXPORT_DIR", "/root/live_export")
    os.makedirs(out_dir, exist_ok=True)

    quotes = parse_log(log_path)
    fills = asyncio.run(fetch_fills())
    gate = MatrixGate.load(matrix_path)

    for f in fills:
        state = regime.session_of(f["ts"], f["symbol"]).name
        f["state"] = state
        f["width_bid"] = gate.width_signal(f["symbol"], f["ts"], "bid")
        f["width_ask"] = gate.width_signal(f["symbol"], f["ts"], "ask")
        q = last_quote(quotes, f["symbol"], f["ts"])
        f["quote_side"] = q["side"] if q else None
        f["quote_price"] = q["price"] if q else None
        f["quote_age_ms"] = (f["ts"] - q["ts"]) if q else None
        f["maker"] = f["fee"] <= 0

    fills_df = pd.DataFrame(fills)
    fills_df.to_parquet(os.path.join(out_dir, "live_fills.parquet"), index=False)

    rows = []
    for symbol, group in fills_df.groupby("symbol"):
        closing = group[group["realized"] != 0]
        wins = int((closing["realized"] - closing["fee"] > 0).sum())
        rows.append({
            "symbol": symbol,
            "fills": int(len(group)),
            "notional": round(float(group["notional"].sum()), 4),
            "fees": round(float(group["fee"].sum()), 6),
            "realized": round(float(group["realized"].sum()), 6),
            "closing_fills": int(len(closing)),
            "wins": wins,
            "win_rate": round(wins / len(closing), 3) if len(closing) else None,
            "net": round(float((group["realized"] - group["fee"]).sum()), 6),
            "maker_share": round(float(group["maker"].mean()), 3),
        })
    symbols_df = pd.DataFrame(rows).sort_values("net")
    symbols_df.to_parquet(os.path.join(out_dir, "live_symbols.parquet"), index=False)

    params = []
    for symbol, matrix in gate.symbols.items():
        for cell in matrix.cells:
            if cell.kind != "direction":
                continue
            models = (cell.metrics or {}).get("models") or {}
            for target, model in models.items():
                at = model.get("at_threshold") or {}
                params.append({
                    "symbol": symbol,
                    "state": cell.state,
                    "horizon_s": cell.horizon_s,
                    "target": target,
                    "trained": bool(cell.trained),
                    "usable": bool(model.get("usable")),
                    "k_bps": cell.k_bps,
                    "threshold": model.get("threshold"),
                    "precision": at.get("precision"),
                    "cut_rate": model.get("cut_rate"),
                })
    params_df = pd.DataFrame(params).sort_values(["symbol", "state"])
    params_df.to_parquet(os.path.join(out_dir, "model_params.parquet"), index=False)

    print("fills", len(fills_df), "symbols", len(symbols_df), "params", len(params_df))
    print()
    print(symbols_df.to_string(index=False))
    print()
    print("state coverage of the fills")
    print(fills_df.groupby(["symbol", "state"]).size().to_string())


if __name__ == "__main__":
    main()
