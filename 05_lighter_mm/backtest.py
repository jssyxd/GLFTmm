"""Latency-aware replay backtest on recorded Lighter data.

The model that matters here and is missing from the inherited engine:

  A quote cannot be withdrawn for the account tier's cancel/modify delay
  (200 ms RH standard, 300 ms mainnet standard).  So the replay
  simulates cancels as *effective latency ms after the decision*, and a fill is only
  possible while a quote is live.  A symbol can look profitable in a naive replay
  (quote, cancel instantly on drift) and be a guaranteed loser once the delay is
  enforced; this is the tool that separates the two.

Fill model (conservative by default):
  * `through`: a print must go strictly through your price to fill you
    (print < bid, or print > ask).  This assumes you are behind the queue at the
    touch and therefore only get filled when the market trades past you.
  * `touch`: a print at your price fills you (assumes full price priority).
  * size = min(remaining quote size, print size); one quote is not refilled.

Accounting: 0 fees (verified), cash + inventory marked at the last mid, plus a
decomposition into spread capture, adverse selection (5 s markout) and residual
inventory P&L.

CLI:
  uv run --with numpy python 05_lighter_mm/backtest.py --venue rh --symbol USO \
      --params params/params.json --sweep 1,2,4,8 --fill-rule through
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import params as P  # noqa: E402
import regime as R  # noqa: E402
from book_replay import load_books, load_trades  # noqa: E402


def mid_at(book_ts: list[int], book_mid: list[float], t: int) -> float:
    i = bisect.bisect_right(book_ts, t) - 1
    if i < 0:
        return 0.0
    return book_mid[i]


def regime_mult(ts: int, symbol: str) -> tuple[float, bool]:
    s = R.session_of(ts, symbol)
    return s.spread_mult, s.allow


def run(book: list[dict], trades: list[dict], p: P.SymbolParams, half_bps_override: float | None,
        requote_ms: int, latency_ms: int, fill_rule: str, q_max_usd: float,
        session_scaling: bool, verbose: bool = False) -> dict:
    book_ts = [b["ts"] for b in book]
    book_mid = [(b["b"][0][0] + b["a"][0][0]) / 2.0 for b in book]
    book_bb = [b["b"][0][0] for b in book]
    book_ba = [b["a"][0][0] for b in book]
    if not book_ts or not trades:
        return {"error": "no data"}

    inv = 0.0
    cash = 0.0
    fills = []
    live_bid = live_ask = 0.0
    live_bid_ts = live_ask_ts = -10**15
    pending_bid_at = pending_ask_at = None       # cancel effective time
    quote_size_bid = 0.0
    quote_size_ask = 0.0
    next_requote = book_ts[0]
    tidx = 0
    session_blocks = 0

    events = sorted([("b", b["ts"], b) for b in book] + [("t", t["ts"], t) for t in trades], key=lambda x: x[1])

    for kind, ts, ev in events:
        # --- expire cancels (300ms after decision) -> quote becomes live again
        if pending_bid_at is not None and ts >= pending_bid_at:
            live_bid, pending_bid_at = 0.0, None
        if pending_ask_at is not None and ts >= pending_ask_at:
            live_ask, pending_ask_at = 0.0, None

        if kind == "b":
            if ts < next_requote:
                continue
            next_requote = ts + requote_ms
            i = bisect.bisect_right(book_ts, ts) - 1
            if i < 0:
                continue
            mid = book_mid[i]
            bb, ba = book_bb[i], book_ba[i]
            if not mid or not bb or not ba:
                continue
            smult, allow = regime_mult(ts, p.symbol)
            if not allow:
                session_blocks += 1
                continue
            smult = smult if session_scaling else 1.0
            sigma = max(p.sigma_1s_bps, (ba - bb) / mid * 1e4 * 0.25)
            q = P.quote_pair(p, mid, inv * mid, sigma, 0.0, 0.0, smult, bb, ba)
            inv_usd = inv * mid
            # The same box rule as the live loop (params.inventory_allows): checked on
            # the position AFTER the fill, and never blocking the reducing side.
            # The old backtest code used abs(inv*mid) < q_max, which both allowed the
            # box to be breached by the order it authorised and blocked the buy that
            # would shrink an oversized short.
            allow_bid = P.inventory_allows(p, inv_usd, q_max_usd, q["size_bid"], q["bid"], "buy")
            allow_ask = P.inventory_allows(p, inv_usd, q_max_usd, q["size_ask"], q["ask"], "sell")
            target_bid = q["bid"] if allow_bid else 0.0
            target_ask = q["ask"] if allow_ask else 0.0
            if half_bps_override is not None:
                hb = mid * half_bps_override * 1e-4
                target_bid = p.round_price(min(mid - hb, bb), "bid") if target_bid else 0.0
                target_ask = p.round_price(max(mid + hb, ba), "ask") if target_ask else 0.0
            # sizes follow the FINAL prices: the venue validates the notional at the
            # order's own limit price, so a half-spread override changes the size.
            size_bid = P.size_for_notional(p, target_bid, p.max_order_usd) if target_bid else 0.0
            size_ask = P.size_for_notional(p, target_ask, p.max_order_usd) if target_ask else 0.0

            if target_bid and (live_bid == 0 or abs(live_bid - target_bid) >= p.tick - 1e-12):
                if live_bid:
                    pending_bid_at = ts + latency_ms          # <- the cancel delay
                live_bid = 0.0
                live_bid_ts = ts
                # new order takes effect immediately once the cancel lands
                live_bid = target_bid if pending_bid_at is None else 0.0
                if pending_bid_at is None:
                    quote_size_bid = size_bid
            if target_ask and (live_ask == 0 or abs(live_ask - target_ask) >= p.tick - 1e-12):
                if live_ask:
                    pending_ask_at = ts + latency_ms
                live_ask = 0.0
                live_ask_ts = ts
                live_ask = target_ask if pending_ask_at is None else 0.0
                if pending_ask_at is None:
                    quote_size_ask = size_ask

        else:
            tr = ev
            px, sz = tr["p"], tr["s"]
            # bid side
            if live_bid and quote_size_bid > 0:
                hit = px < live_bid if fill_rule == "through" else px <= live_bid
                if hit:
                    fill_sz = min(quote_size_bid, sz)
                    inv += fill_sz
                    cash -= fill_sz * live_bid
                    m5 = mid_at(book_ts, book_mid, ts + 5000)
                    fills.append({"ts": ts, "side": "buy", "px": live_bid, "sz": fill_sz,
                                  "mid": mid_at(book_ts, book_mid, ts),
                                  "mid_1s": mid_at(book_ts, book_mid, ts + 1000),
                                  "mid_5s": m5,
                                  "quote_age_ms": ts - live_bid_ts})
                    quote_size_bid -= fill_sz
                    if quote_size_bid <= 0:
                        live_bid, quote_size_bid = 0.0, 0.0
            # ask side
            if live_ask and quote_size_ask > 0:
                hit = px > live_ask if fill_rule == "through" else px >= live_ask
                if hit:
                    fill_sz = min(quote_size_ask, sz)
                    inv -= fill_sz
                    cash += fill_sz * live_ask
                    m5 = mid_at(book_ts, book_mid, ts + 5000)
                    fills.append({"ts": ts, "side": "sell", "px": live_ask, "sz": fill_sz,
                                  "mid": mid_at(book_ts, book_mid, ts),
                                  "mid_1s": mid_at(book_ts, book_mid, ts + 1000),
                                  "mid_5s": m5,
                                  "quote_age_ms": ts - live_ask_ts})
                    quote_size_ask -= fill_sz
                    if quote_size_ask <= 0:
                        live_ask, quote_size_ask = 0.0, 0.0

    end_mid = book_mid[-1]
    span_h = max(1e-9, (book_ts[-1] - book_ts[0]) / 3.6e6)
    equity = cash + inv * end_mid

    # Two components, and they must not double count:
    #   spread_capture = signed (mid at fill - our price)   <- what the quote earned instantly
    #   drift_5s       = signed (mid at +5 s - mid at fill)  <- adverse selection only
    #   net_edge       = capture + drift = signed (mid at +5 s - our price)
    # The old code added |mid - px| to (mid_5s - px), counting the capture twice.
    spread_capture = 0.0
    drift_5s = 0.0
    exit_edge = 0.0
    toxic_n = 0
    for f in fills:
        sign = 1.0 if f["side"] == "buy" else -1.0
        spread_capture += (f["mid"] - f["px"]) * sign * f["sz"]
        if f["mid_5s"]:
            drift = (f["mid_5s"] - f["mid"]) * sign
            drift_5s += drift * f["sz"]
            exit_edge += (f["mid_5s"] - f["px"]) * sign * f["sz"]
            if drift < 0:
                toxic_n += 1
    markouts = [(f["mid_5s"] - f["mid"]) * (1.0 if f["side"] == "buy" else -1.0) / f["px"] * 1e4
                for f in fills if f["mid_5s"]]
    markouts.sort()
    med_markout = markouts[len(markouts) // 2] if markouts else 0.0

    return {
        "symbol": p.symbol, "venue": p.venue, "fills": len(fills), "span_h": span_h,
        "fills_per_h": len(fills) / span_h,
        "gross_spread_usd": round(spread_capture, 6),
        "markout_5s_usd": round(drift_5s, 6),
        "adverse_5s_usd": round(-drift_5s, 6),
        "exit_edge_5s_usd": round(exit_edge, 6),
        "inventory_end": round(inv, 6), "equity_usd": round(equity, 6),
        # decision metric: spread capture minus 5s adverse selection, both realised at
        # the fill. Excludes the residual inventory mark, which in a 30-minute sample
        # is dominated by where the price happens to end.
        "net_edge_usd": round(spread_capture + drift_5s, 6),
        "net_edge_bps_per_fill": round((spread_capture + drift_5s) /
                                       max(1e-12, sum(f["sz"] * f["px"] for f in fills)) * 1e4, 3),
        "fills_per_usd_edge": round(spread_capture / max(1, len(fills)), 6),
        "toxic_fill_share": round(toxic_n / max(1, len(fills)), 3),
        "median_markout_5s_bps": round(med_markout, 3),
        "session_blocks": session_blocks,
        "half_bps_override": half_bps_override,
        "quote_size_bid": quote_size_bid,
        "quote_size_ask": quote_size_ask,
        "_fills": fills,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--params", default="params/params.json")
    ap.add_argument("--requote-ms", type=int, default=250)
    ap.add_argument("--latency-ms", type=int, default=0,
                    help="cancel/modify delay; 0 = the venue's account profile (200 RH, 300 mainnet)")
    ap.add_argument("--fill-rule", default="through", choices=["through", "touch"])
    ap.add_argument("--half-bps", type=float, default=None)
    ap.add_argument("--sweep", default="", help="comma list of half-spreads to compare")
    ap.add_argument("--csv", default="", help="write per-fill csv here")
    ap.add_argument("--no-session-scaling", action="store_true")
    ap.add_argument("--session", default="all", choices=["all", "rth", "off"],
                    help="slice the recording by US session (24/7 markets ignore this)")
    a = ap.parse_args()

    key = f"{a.venue}:{a.symbol}"
    cfg = P.load(a.params) if os.path.exists(a.params) else {}
    if key not in cfg:
        print(f"[backtest] {key} missing from {a.params}; using defaults")
        from lighter_client import Rest, load_registry
        reg = load_registry(a.venue, Rest(a.venue))
        m = reg[a.symbol]
        p = P.SymbolParams(venue=a.venue, symbol=m.symbol, market_id=m.market_id,
                           market_type=m.market_type, price_decimals=m.price_decimals,
                           size_decimals=m.size_decimals, tick_bps=m.tick_bps(),
                           min_quote_usd=m.min_quote_amount, min_base=m.min_base_amount)
    else:
        p = cfg[key]

    book = load_books(a.root, a.venue, a.symbol)
    # parquet when the tree has it (scripts/build_live_dataset.py), JSONL otherwise
    trades = load_trades(a.root, a.venue, a.symbol)
    d = os.path.join(a.root, a.venue, a.symbol.replace("/", "_"))
    if not book:
        print(f"[backtest] no replayable books for {key} under {d}")
        return 2
    book.sort(key=lambda r: r["ts"])
    trades.sort(key=lambda r: r["ts"])
    if a.session != "all" and R.is_equity(p.symbol):
        keep = lambda ts: (R.session_of(ts, p.symbol).name == "RTH") == (a.session == "rth")  # noqa: E731
        book = [b for b in book if keep(b["ts"])]
        trades = [t for t in trades if keep(t["ts"])]
        if not book:
            print(f"[backtest] {key}: no books in session {a.session}")
            return 2
    latency_ms = a.latency_ms or P.LATENCY_MS_BY_PROFILE[P.profile_of(a.venue)]["cancel"]
    # the recordings hold a 32-hour hole between sessions; dividing fills by wall time
    # understates the rate ~30x. Rates use active time (holes > 5 min excluded).
    bts_all = [b["ts"] for b in book]
    active_ms, seg = 0, bts_all[0]
    for prev, cur in zip(bts_all, bts_all[1:]):
        if cur - prev > 300_000:
            active_ms += prev - seg
            seg = cur
    active_ms += bts_all[-1] - seg
    active_h = max(1e-9, active_ms / 3.6e6)
    print(f"[backtest] {key} books={len(book)} trades={len(trades)} "
          f"active={active_h:.2f}h latency={latency_ms}ms rule={a.fill_rule}")

    sweeps = [float(x) for x in a.sweep.split(",") if x.strip()] if a.sweep else [a.half_bps]
    results = []
    for hb in sweeps:
        res = run(book, trades, p, hb, a.requote_ms, latency_ms, a.fill_rule, p.q_max_usd,
                  not a.no_session_scaling)
        res["active_h"] = round(active_h, 3)
        res["fills_per_h"] = round(res["fills"] / active_h, 2)
        results.append(res)
        print(f"  half={('floor' if hb is None else f'{hb:g}bps'):>8}  fills={res['fills']:5d} "
              f"({res['fills_per_h']:.1f}/h)  gross=${res['gross_spread_usd']:+.4f}  "
              f"markout5s=${res['markout_5s_usd']:+.4f}  NET=${res['net_edge_usd']:+.4f} "
              f"({res['net_edge_bps_per_fill']:+.2f}bps/fill)  "
              f"toxic={res['toxic_fill_share']:.2f}  med_mark={res['median_markout_5s_bps']:+.2f}bps")

    out = os.path.join("data", "backtest")
    os.makedirs(out, exist_ok=True)
    stem = f"{a.venue}_{a.symbol.replace('/', '_')}_{a.session}_{a.fill_rule}"
    with open(os.path.join(out, f"{stem}.json"), "w", encoding="utf-8") as fh:
        json.dump([{k: v for k, v in r.items() if k != "_fills"} for r in results], fh, indent=2)
    if a.csv and results:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0]["_fills"][0].keys()) if results[0]["_fills"] else ["ts"])
            w.writeheader()
            for f in results[0]["_fills"]:
                w.writerow(f)
        print(f"[backtest] fills -> {a.csv}")
    print(f"[backtest] wrote {out}/{stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
