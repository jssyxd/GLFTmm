"""Runs the replay backtest on GRVT recordings, without the Lighter registry."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, "/opt/grvt-mm/GLFTmm/05_lighter_mm")
import backtest as B  # noqa: E402
import params as P  # noqa: E402
from book_replay import load_books  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--root", default="/opt/grvt-mm/data/raw")
    ap.add_argument("--venue", default="grvt")
    ap.add_argument("--half-bps", type=float, default=2.0)
    ap.add_argument("--requote-ms", type=int, default=300)
    ap.add_argument("--latency-ms", type=int, default=200)
    ap.add_argument("--fill-rule", default="through", choices=["through", "touch"])
    ap.add_argument("--q-max-usd", type=float, default=20.0)
    a = ap.parse_args()

    p = P.SymbolParams(
        venue=a.venue, symbol=a.symbol, market_id=0, market_type="perp",
        price_decimals=2, size_decimals=2, tick_bps=2.0,
        min_quote_usd=5.0, min_base=0.01,
    )
    book = load_books(a.root, a.venue, a.symbol)
    trades = []
    d = os.path.join(a.root, a.venue, a.symbol)
    for f in sorted(glob.glob(os.path.join(d, "trades-*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                trades.append({"ts": r["ts"], "p": r["p"], "s": r["s"], "usd": r["usd"], "side": r["side"]})
    if not book or not trades:
        print(json.dumps({"symbol": a.symbol, "error": "no data"}))
        return
    book.sort(key=lambda r: r["ts"])
    trades.sort(key=lambda r: r["ts"])
    res = B.run(book, trades, p, a.half_bps, a.requote_ms, a.latency_ms,
                a.fill_rule, a.q_max_usd, False)
    res = {k: v for k, v in res.items() if not k.startswith("_")}
    res["half_bps"] = a.half_bps
    res["fill_rule"] = a.fill_rule
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
