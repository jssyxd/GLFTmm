"""NautilusTrader backtest of Lighter-on-RH quoting, from this repo's own recordings.

Why a second engine: `backtest.py` is a hand-rolled replay. NautilusTrader supplies an
independent order lifecycle, a venue-side latency model and a real matching engine, so
disagreements between the two are information - see `cross_check.py`.

What NautilusTrader does NOT model: the FIFO queue ahead of a resting maker order. Its
fill rule is "a print at or through our price fills us" (verified in `--self-test`),
so every maker number here is an *upper bound* until `queue_filter()` is applied. That
filter is computed from the recorded tape, after the fact, and reports how many fills it
removed. Read results as:

    fills_nt        raw engine fills (optimistic, no queue)
    fills           fills the FIFO queue position allows (queue_filter)
    gross_capture_bps  per fill: signed (mid at fill - our price)     <- instant capture
    markout_avg_bps    per fill: signed mid DRIFT from fill to fill+5 s <- adverse selection
    net_exit_bps       per fill: gross + drift = signed (mid at +5 s - our price)
                       <- the honest per-fill edge; do NOT add gross and (m1 - px)
    cash_usd / inventory_final / mtm_usd / total_usd   <- accounting, NOT strategy edge
    total_usd includes marking the residual inventory at the last mid, so a one-sided
    run in a trending market shows up here and nowhere else. Never quote it alone.

Data path: books-*.jsonl (frames) -> book_replay.iter_books -> per-price diffs ->
OrderBookDelta (L2_MBP) + TradeTick -> engine. Latency comes from
`params.LATENCY_MS_BY_PROFILE` (one source of truth with the pricing kernel):
  rh-standard       maker insert 200 ms, cancel 200 ms, taker 300 ms
  rh-premium        maker 0,           cancel 0,        taker 200 ms
  mainnet-standard  maker 0,           cancel 300 ms,   taker 300 ms
Measured on the VPS (measurements/latency_orders_rh.json): cancel send -> gone from the
public book = 221.7 ms median, place send -> visible = 223.7 ms median.

Execution modes:
  post_only  LIMIT + post_only=True. The venue rejects a crossing order at arrival, so it
             can only be a maker. This is the mode a MM actually trades in.
  maker      LIMIT GTC, post_only=False. Rests like a maker, but if the book moves during
             the insert delay the order can cross and then fills as a taker (counted).
  taker      MARKET IOC on a cadence, alternating sides. Not a strategy: the cost baseline
             (spread + 300 ms taker delay) that the maker modes have to beat.

Sessions: `--sessions` accepts rth / pre / post / off / all. The bucket is the US equity
clock applied to every underlying (`regime.bucket_of`), so a 24/7 token is still sliced by
the information environment instead of being treated as one bucket.

Usage:
  uv run --with nautilus_trader --with pandas --with pyarrow python 05_lighter_mm/nt_backtest.py \
      --symbols INTC,USO --modes post_only,maker,taker --sessions rth,off
  python 05_lighter_mm/nt_backtest.py --self-test     # lifecycle + latency + fill semantics
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from collections import Counter
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import params as P  # noqa: E402
import regime as R  # noqa: E402
from book_replay import book_files, iter_books  # noqa: E402

VENUE_NAME = "LIGHTER_RH"
LATENCY_PROFILES = {k: (v["insert"], v["taker"], v["cancel"])
                    for k, v in P.LATENCY_MS_BY_PROFILE.items()}
LATENCY_PROFILES["rh"] = LATENCY_PROFILES[P.profile_of("rh")]
STALE_FILL_BPS = 25.0     # a fill this far from the contemporaneous mid means a stale book
MARKOUT_MS = 5_000
MARKOUT_SLACK_MS = 1_500  # require a book at or after ts+3.5 s for a 5 s markout


# --------------------------------------------------------------------- plumbing
def _nt():
    """Import NautilusTrader lazily so the rest of the package stays dependency-free."""
    from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.backtest.models import FixedFeeModel, LatencyModel
    from nautilus_trader.model.data import BookOrder, OrderBookDelta, TradeTick
    from nautilus_trader.model.enums import (AccountType, AggressorSide, AssetClass, BookAction,
                                             BookType, LiquiditySide, OmsType, OrderSide,
                                             TimeInForce)
    from nautilus_trader.model.identifiers import InstrumentId, Symbol, TradeId, Venue
    from nautilus_trader.model.instruments import PerpetualContract
    from nautilus_trader.model.objects import Currency, Money, Price, Quantity
    from nautilus_trader.persistence.catalog import ParquetDataCatalog
    from nautilus_trader.trading.strategy import Strategy, StrategyConfig
    return locals()


def make_instrument(N, symbol: str, price_decimals: int, size_decimals: int):
    quote = N["Currency"].from_str("USDG")
    return N["PerpetualContract"](
        instrument_id=N["InstrumentId"](N["Symbol"](f"{symbol}-PERP"), N["Venue"](VENUE_NAME)),
        raw_symbol=N["Symbol"](f"{symbol}-PERP"),
        underlying=symbol,
        asset_class=N["AssetClass"].EQUITY,
        quote_currency=quote,
        settlement_currency=quote,
        is_inverse=False,
        price_precision=price_decimals,
        size_precision=size_decimals,
        price_increment=N["Price"].from_str(f"{10 ** -price_decimals:.{price_decimals}f}"),
        size_increment=N["Quantity"].from_str(f"{10 ** -size_decimals:.{size_decimals}f}"),
        ts_event=0, ts_init=0,
        margin_init=Decimal("0.1"), margin_maint=Decimal("0.05"),
        maker_fee=Decimal("0"), taker_fee=Decimal("0"),
    )


def build_deltas(N, books: list[dict], iid, price_decimals: int, size_decimals: int):
    Price, Quantity = N["Price"], N["Quantity"]
    OrderBookDelta, BookOrder, BookAction, OrderSide = (
        N["OrderBookDelta"], N["BookOrder"], N["BookAction"], N["OrderSide"])
    px_fmt, sz_fmt = f".{price_decimals}f", f".{size_decimals}f"
    out, seq = [], 0
    prev_b: dict[float, float] = {}
    prev_a: dict[float, float] = {}
    for row in books:
        ts = row["ts"] * 1_000_000
        b = {float(p): float(s) for p, s in row["b"]}
        a = {float(p): float(s) for p, s in row["a"]}
        if seq == 0:
            out.append(OrderBookDelta(iid, BookAction.CLEAR, None, 0, seq, ts, ts))
            seq += 1
        for cur, prev, side in ((b, prev_b, OrderSide.BUY), (a, prev_a, OrderSide.SELL)):
            for px, sz in prev.items():
                if px not in cur:
                    out.append(OrderBookDelta(
                        iid, BookAction.DELETE,
                        BookOrder(side, Price.from_str(format(px, px_fmt)),
                                  Quantity.from_str(format(sz, sz_fmt)), 0),
                        0, seq, ts, ts))
                    seq += 1
            for px, sz in cur.items():
                if prev.get(px) != sz:
                    action = BookAction.UPDATE if px in prev else BookAction.ADD
                    out.append(OrderBookDelta(
                        iid, action,
                        BookOrder(side, Price.from_str(format(px, px_fmt)),
                                  Quantity.from_str(format(sz, sz_fmt)), 0),
                        0, seq, ts, ts))
                    seq += 1
        prev_b, prev_a = b, a
    return out


def load_raw_trades(root: str, venue: str, symbol: str) -> list[dict]:
    d = os.path.join(root, venue, symbol.replace("/", "_"))
    out = []
    for f in sorted(glob.glob(os.path.join(d, "trades-*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            out.append(json.loads(line))
    out.sort(key=lambda r: r["ts"])   # recordings written before 2026-11-27 were newest-first
    return out


def build_trades(N, raw_trades: list[dict], iid, price_decimals: int, size_decimals: int,
                 t0_ms: int, t1_ms: int):
    Price, Quantity, TradeTick, TradeId, AggressorSide = (
        N["Price"], N["Quantity"], N["TradeTick"], N["TradeId"], N["AggressorSide"])
    out = []
    for i, tr in enumerate(raw_trades):
        if not (t0_ms <= tr["ts"] <= t1_ms):
            continue
        side = AggressorSide.BUYER if tr["side"] == "buy" else AggressorSide.SELLER
        out.append(TradeTick(
            iid,
            Price.from_str(format(float(tr["p"]), f".{price_decimals}f")),
            Quantity.from_str(format(max(float(tr["s"]), 10 ** -size_decimals), f".{size_decimals}f")),
            side, TradeId(str(i)), tr["ts"] * 1_000_000, tr["ts"] * 1_000_000))
    return out


# --------------------------------------------------------------------- strategy
def make_strategy(N, cfg: dict):
    Strategy, StrategyConfig = N["Strategy"], N["StrategyConfig"]
    OrderSide, TimeInForce, Price, Quantity = (N["OrderSide"], N["TimeInForce"],
                                               N["Price"], N["Quantity"])

    class TouchQuoter(Strategy):
        """One live order per side, replaced only after the previous one is closed."""

        def __init__(self):
            super().__init__(StrategyConfig(strategy_id=f"Touch-{cfg['symbol']}-{cfg['mode']}"))
            self.iid = cfg["iid"]
            self.p = cfg["p"]
            self.mode = cfg["mode"]
            self.sessions = cfg["sessions"]
            self.loop_ms = cfg["loop_ms"]
            self.requote_ms = cfg["requote_ms"]
            self.deadband_ticks = cfg["deadband_ticks"]
            self.taker_every_ms = cfg["taker_every_ms"]
            self._last_loop = 0
            self._last_taker = 0
            self._legs = {"buy": {"order": None, "ts": 0, "px": 0.0, "state": "idle"},
                          "sell": {"order": None, "ts": 0, "px": 0.0, "state": "idle"}}
            self.fills: list[dict] = []
            self.placements: dict[str, dict] = {}
            self.counters = Counter()

        # -- lifecycle
        def on_start(self):
            self.subscribe_order_book_deltas(self.iid, book_type=N["BookType"].L2_MBP)
            self.subscribe_trade_ticks(self.iid)

        def on_reset(self):
            self.fills.clear()
            self.placements.clear()

        # -- market data
        def _book(self):
            return self.cache.order_book(self.iid)

        def _ref(self) -> tuple[float, float, float]:
            ob = self._book()
            if ob is None or ob.best_bid_price() is None or ob.best_ask_price() is None:
                return 0.0, 0.0, 0.0
            bb, ba = float(ob.best_bid_price()), float(ob.best_ask_price())
            return bb, ba, (bb + ba) / 2.0

        def on_order_book_deltas(self, deltas):
            bb, ba, mid = self._ref()
            if not (bb > 0 and ba > bb):
                return
            ts_ms = int(deltas.ts_event // 1_000_000)
            sess = R.session_of(ts_ms, self.p.symbol)
            allowed = sess.allow and (
                self.sessions == "all"
                or ((sess.name == "RTH") if self.sessions == "rth" else (sess.name != "RTH")))
            if not allowed:
                self.counters["session_blocked_frames"] += 1
                self._cancel_all()
                return
            if ts_ms - self._last_loop < self.loop_ms:
                return
            self._last_loop = ts_ms
            if self.mode == "taker":
                if ts_ms - self._last_taker >= self.taker_every_ms:
                    self._last_taker = ts_ms
                    side = OrderSide.BUY if (ts_ms // self.taker_every_ms) % 2 == 0 else OrderSide.SELL
                    self._market(side, mid, ts_ms)
                return

            q = P.quote_pair(self.p, mid, self._inv_usd(mid), self.p.sigma_1s_bps,
                             0.0, 0.0, sess.spread_mult, bb, ba)
            self._manage("buy", q["bid"], q["size_bid"], mid, ts_ms)
            self._manage("sell", q["ask"], q["size_ask"], mid, ts_ms)

        def _inv_usd(self, mid: float) -> float:
            return float(self.portfolio.net_position(self.iid)) * mid

        def _manage(self, leg: str, px: float, size: float, mid: float, ts_ms: int):
            side = OrderSide.BUY if leg == "buy" else OrderSide.SELL
            st = self._legs[leg]
            live = st["order"]
            if live is not None and not live.is_closed:
                # never place a second order on this side: while an order is INITIALIZED /
                # SUBMITTED the venue has not acknowledged it yet, and a replacement here
                # orphans it (it can never be cancelled and fills later - audit F1).
                moved = abs(st["px"] - px) >= self.deadband_ticks * self.p.tick
                if (moved and st["state"] == "resting" and live.is_open
                        and ts_ms - st["ts"] >= self.requote_ms):
                    self.cancel_order(live)          # exactly one cancel per order
                    st["state"] = "cancelling"
                    self.counters["cancels"] += 1
                return
            if st["order"] is not None and st["order"].is_closed:
                st["order"] = None
            if self._blocked(leg, mid, px, size):
                return
            if ts_ms - st["ts"] < self.requote_ms:
                return
            o = self.order_factory.limit(
                instrument_id=self.iid, order_side=side,
                quantity=Quantity.from_str(format(size, f".{self.p.size_decimals}f")),
                price=Price.from_str(format(px, f".{self.p.price_decimals}f")),
                time_in_force=TimeInForce.GTC,
                post_only=(self.mode == "post_only"))
            st.update(order=o, ts=ts_ms, px=px, state="inflight")
            self.placements[str(o.client_order_id)] = {
                "side": leg, "px": px, "qty": size, "ts": ts_ms}
            self.counters["placed"] += 1
            self.submit_order(o)

        def _blocked(self, leg: str, mid: float, px: float, size: float) -> bool:
            """Is this side blocked by the inventory box?

            Same rule as the live loop (params.inventory_allows): the box is
            checked on the position after the fill, and the reducing side is
            never blocked.  A short beyond the box must still be buyable back.
            """
            side = "buy" if leg == "buy" else "sell"
            return not P.inventory_allows(self.p, self._inv_usd(mid), self.p.q_max_usd,
                                          size, px, side)

        def _cancel_all(self):
            for leg, st in self._legs.items():
                o = st["order"]
                if o is not None and o.is_open and st["state"] != "cancelling":
                    self.cancel_order(o)
                    st["state"] = "cancelling"
                    self.counters["cancels"] += 1

        def _market(self, side, mid: float, ts_ms: int):
            # same sizing rule as the maker path: venue notional floor + base floor,
            # rounded UP onto the venue's size grid (params.size_for_notional)
            size = P.size_for_notional(self.p, mid, self.p.max_order_usd)
            o = self.order_factory.market(
                instrument_id=self.iid, order_side=side,
                quantity=Quantity.from_str(format(size, f".{self.p.size_decimals}f")),
                time_in_force=TimeInForce.IOC)
            self.counters["placed"] += 1
            self.placements[str(o.client_order_id)] = {
                "side": "buy" if side == OrderSide.BUY else "sell",
                "px": mid, "qty": size, "ts": ts_ms}
            self.submit_order(o)

        # -- execution events
        def _leg_of(self, cid: str):
            for leg, st in self._legs.items():
                o = st["order"]
                if o is not None and str(o.client_order_id) == cid:
                    return leg, st
            return None, None

        def on_order_filled(self, event):
            cid = str(event.client_order_id)
            self.fills.append({
                "cid": cid,
                "ts": int(event.ts_event // 1_000_000),
                "side": "buy" if event.order_side == OrderSide.BUY else "sell",
                "px": float(event.last_px),
                "qty": float(event.last_qty),
                "commission": float(event.commission),
                "liquidity": "maker" if event.liquidity_side == N["LiquiditySide"].MAKER else "taker",
            })
            leg, st = self._leg_of(cid)
            if leg and st["order"].is_closed:
                st["order"] = None

        def on_order_canceled(self, event):
            leg, st = self._leg_of(str(event.client_order_id))
            if leg:
                st["order"] = None
                st["state"] = "idle"

        def on_order_cancel_rejected(self, event):
            # the venue refused the cancel (already filled / already gone): keep the leg as
            # resting so the next loop can retry, and count it instead of hiding it
            self.counters["cancel_rejected"] += 1
            leg, st = self._leg_of(str(event.client_order_id))
            if leg:
                st["state"] = "resting" if (st["order"] and st["order"].is_open) else "idle"

        def on_order_accepted(self, event):
            leg, st = self._leg_of(str(event.client_order_id))
            if leg and st["state"] == "inflight":
                st["state"] = "resting"

        def on_order_rejected(self, event):
            self.counters["rejects"] += 1
            leg, st = self._leg_of(str(event.client_order_id))
            if leg:
                st["order"] = None
                st["state"] = "idle"

        def on_order_denied(self, event):
            self.counters["denied"] += 1
            leg, st = self._leg_of(str(event.client_order_id))
            if leg:
                st["order"] = None
                st["state"] = "idle"

        def on_stop(self):
            self._cancel_all()

    return TouchQuoter()


# --------------------------------------------------------------------- metrics
def _coverage_min(books: list[dict], gap_ms: int = 300_000) -> float:
    if len(books) < 2:
        return 0.0
    total, seg = 0, books[0]["ts"]
    for prev, cur in zip(books, books[1:]):
        if cur["ts"] - prev["ts"] > gap_ms:
            total += prev["ts"] - seg
            seg = cur["ts"]
    total += books[-1]["ts"] - seg
    return round(total / 60000.0, 2)


def book_index(books: list[dict]):
    import bisect
    ts = [b["ts"] for b in books]
    mids = [(b["b"][0][0] + b["a"][0][0]) / 2.0 for b in books]

    def at(t: int) -> tuple[float, dict | None]:
        i = bisect.bisect_right(ts, t) - 1
        if i < 0:
            return 0.0, None
        return mids[i], books[i]
    return ts, mids, at


def queue_filter(fills: list[dict], placements: dict[str, dict], books: list[dict],
                 raw_trades: list[dict]) -> tuple[list[dict], dict]:
    """Keep only maker fills a FIFO queue could have reached.

    For each maker fill, in time order, with the tape as the authority:

      * prints that can hit us are those by an aggressor on the opposite side
        (for our bid: taker sells) at or through our price;
      * `queue_ahead` is the resting size at our price at placement, minus the volume we
        already attributed to this same order in earlier partial fills;
      * if our price was not in the captured book at placement, only a print strictly
        through the price counts (we cannot see the queue, so do not invent one);
      * a fill is kept only if cumulative volume exceeds `queue_ahead`, and its size is
        limited to the excess.

    Cancellations ahead of us are ignored, so this remains an upper bound - but it is
    strictly below the engine's number, and it is computed from the tape, not the engine.
    """
    import bisect
    if not fills:
        return [], {"queue_dropped": 0, "queue_resized": 0, "queue_unknown_level": 0}
    bts = [b["ts"] for b in books]
    tr_ts = [t["ts"] for t in raw_trades]
    consumed_by_cid: dict[str, float] = {}
    kept, dropped, resized, unknown = [], 0, 0, 0
    for f in sorted(fills, key=lambda x: x["ts"]):
        pl = placements.get(f["cid"])
        if f["liquidity"] != "maker" or pl is None:
            kept.append(dict(f, qfilter="taker"))
            continue
        px, side, t0 = pl["px"], pl["side"], pl["ts"]
        i = bisect.bisect_right(bts, t0) - 1
        if i < 0:
            dropped += 1
            continue
        levels = books[i]["b" if side == "buy" else "a"]
        level = {round(float(p), 10): float(s) for p, s in levels}
        our_px = round(px, 10)
        known = our_px in level
        queue_ahead = level.get(our_px, 0.0) if known else 0.0
        if not known:
            unknown += 1
        lo = bisect.bisect_right(tr_ts, t0)
        hi = bisect.bisect_right(tr_ts, max(f["ts"], t0))
        vol = 0.0
        for t in raw_trades[lo:hi]:
            tp = float(t["p"])
            aggressive_against_us = (t.get("side") == "sell") if side == "buy" else (t.get("side") == "buy")
            if not aggressive_against_us:
                continue
            if known:
                if (side == "buy" and tp <= px) or (side == "sell" and tp >= px):
                    vol += float(t["s"])
            else:
                if (side == "buy" and tp < px) or (side == "sell" and tp > px):
                    vol += float(t["s"])
        prev = consumed_by_cid.get(f["cid"], 0.0)
        reachable = vol - queue_ahead - prev
        if reachable <= 0:
            dropped += 1
            continue
        qty = min(f["qty"], reachable)
        if qty + 1e-12 < f["qty"]:
            resized += 1
        consumed_by_cid[f["cid"]] = prev + qty
        kept.append(dict(f, qty=round(qty, 8), qfilter="passed",
                         queue_ahead=round(queue_ahead, 4), consumed=round(vol, 4)))
    return kept, {"queue_dropped": dropped, "queue_resized": resized,
                  "queue_unknown_level": unknown}


def fill_metrics(fills: list[dict], books: list[dict]) -> dict:
    """Per-fill edge with a strict 5 s horizon; drops fills that imply a stale book."""
    if not fills:
        return {"fills": 0}
    ts, mids, at = book_index(books)
    import bisect
    gross, drift, stale, truncated = [], [], 0, 0
    kept = []
    for f in fills:
        m0, _ = at(f["ts"])
        if not m0:
            continue
        dev_bps = abs(f["px"] - m0) / m0 * 1e4
        if dev_bps > STALE_FILL_BPS:
            stale += 1
            continue
        j = bisect.bisect_right(ts, f["ts"] + MARKOUT_MS) - 1
        has_horizon = j >= 0 and ts[j] >= f["ts"] + MARKOUT_MS - MARKOUT_SLACK_MS
        sign = 1.0 if f["side"] == "buy" else -1.0
        gross.append(sign * (m0 - f["px"]) / m0 * 1e4)      # instant spread capture
        if has_horizon:
            # adverse-selection component: mid DRIFT over the horizon, not (m1 - px).
            # net = gross + drift = (m1 - px); adding (m1 - px) to gross double counts
            # the capture (audit F7: -0.87 reported vs -2.18 actual).
            drift.append(sign * (mids[j] - m0) / m0 * 1e4)
        else:
            truncated += 1
        kept.append(f)
    cash, inv, fees = 0.0, 0.0, 0.0
    for f in kept:
        signed = f["qty"] * (1.0 if f["side"] == "buy" else -1.0)
        cash -= signed * f["px"]
        inv += signed
        fees += f.get("commission", 0.0)
    last_mid = mids[-1] if mids else 0.0
    mtm = inv * last_mid
    n = max(1, len(gross))
    return {
        "fills": len(kept),
        "fills_dropped_stale": stale,
        "gross_capture_bps": round(sum(gross) / n, 2) if gross else 0.0,
        "markout_n": len(drift),
        "markout_truncated_n": truncated,
        "markout_avg_bps": round(sum(drift) / max(1, len(drift)), 2) if drift else 0.0,
        "net_exit_bps": (round(sum(gross) / n + (sum(drift) / max(1, len(drift)) if drift else 0.0), 2)
                         if gross else 0.0),
        "markout_median_bps": round(sorted(drift)[len(drift) // 2], 2) if drift else 0.0,
        "toxic_share": round(sum(1 for x in drift if x < 0) / len(drift), 2) if drift else 0.0,
        "cash_usd": round(cash, 4),
        "inventory_final": round(inv, 6),
        "mtm_usd": round(mtm, 4),
        "fees_usd": round(fees, 6),
        "total_usd": round(cash + mtm - fees, 4),
        "notional_usd": round(sum(f["px"] * f["qty"] for f in kept), 2),
    }


# --------------------------------------------------------------------- one run
def run_one(a, symbol: str, mode: str, session: str, profile: str,
            insert_ms: float | None, cancel_ms: float | None,
            window: tuple[int, int] | None = None) -> dict:
    N = _nt()
    root, venue = a.root, a.venue
    key = f"{venue}:{symbol}"
    params = P.load(a.params) if os.path.exists(a.params) else {}
    if key not in params:
        return {"symbol": symbol, "mode": mode, "session": session,
                "error": f"{key} not in {a.params}"}
    p = params[key]

    books = list(iter_books(book_files(root, venue, symbol)))
    if window is not None:      # walk-forward fold: out-of-sample window only
        books = [b for b in books if window[0] <= b["ts"] < window[1]]
    if not books:
        return {"symbol": symbol, "mode": mode, "session": session, "error": "no books"}
    if session != "all":
        # US-clock bucket applied to every underlying (PRE/RTH/POST/OFF), so a 24/7 token
        # is sliced by the information environment rather than skipped.
        bucket = session.upper()
        books = [b for b in books if R.bucket_of(b["ts"]) == bucket]
    if len(books) < 50:
        return {"symbol": symbol, "mode": mode, "session": session,
                "error": "too few books after session filter"}

    ins_maker, ins_taker, cancel_def = LATENCY_PROFILES[profile]
    ins = insert_ms if insert_ms is not None else (ins_taker if mode == "taker" else ins_maker)
    can = cancel_ms if cancel_ms is not None else cancel_def

    iid = N["InstrumentId"](N["Symbol"](f"{symbol}-PERP"), N["Venue"](VENUE_NAME))
    instr = make_instrument(N, symbol, p.price_decimals, p.size_decimals)
    deltas = build_deltas(N, books, iid, p.price_decimals, p.size_decimals)
    raw_trades = load_raw_trades(root, venue, symbol)
    trades = build_trades(N, raw_trades, iid, p.price_decimals, p.size_decimals,
                          books[0]["ts"], books[-1]["ts"])

    if a.write_catalog:
        fingerprint = f"{len(books)}x{books[0]['ts']}x{books[-1]['ts']}x{p.half_floor_bps}x{ins}x{can}"
        catalog_dir = os.path.join(a.catalog, f"{venue}_{symbol}_{fingerprint}")
        if not os.path.isdir(catalog_dir):
            os.makedirs(catalog_dir, exist_ok=True)
            cat = N["ParquetDataCatalog"](catalog_dir)
            cat.write_data([instr])
            cat.write_data(deltas)
            if trades:
                cat.write_data(trades)

    engine = N["BacktestEngine"](N["BacktestEngineConfig"](trader_id="BT-001"))
    engine.add_venue(
        venue=N["Venue"](VENUE_NAME), oms_type=N["OmsType"].NETTING,
        account_type=N["AccountType"].MARGIN,
        starting_balances=[N["Money"](10_000, N["Currency"].from_str("USDG"))],
        base_currency=N["Currency"].from_str("USDG"), default_leverage=Decimal("1"),
        fee_model=N["FixedFeeModel"](N["Money"](Decimal("0.000001"), N["Currency"].from_str("USDG"))),
        latency_model=N["LatencyModel"](base_latency_nanos=1_000_000,
                                       insert_latency_nanos=int(ins * 1e6),
                                       update_latency_nanos=int(can * 1e6),
                                       cancel_latency_nanos=int(can * 1e6)),
        book_type=N["BookType"].L2_MBP)
    engine.add_instrument(instr)
    engine.add_data(deltas)
    if trades:
        engine.add_data(trades)

    strat = make_strategy(N, {
        "iid": iid, "symbol": p.symbol, "mode": mode, "p": p,
        "sessions": session, "loop_ms": a.loop_ms, "requote_ms": a.requote_ms,
        "deadband_ticks": a.deadband_ticks, "taker_every_ms": a.taker_every_ms,
    })
    engine.add_strategy(strat)
    engine.run()

    qfills, qstats = queue_filter(strat.fills, strat.placements, books, raw_trades)
    raw_m = fill_metrics(strat.fills, books)                 # NT's optimistic view
    q_m = fill_metrics(qfills, books)                        # queue-filtered view
    res = {
        "symbol": symbol, "mode": mode, "session": session,
        "window": None if window is None else {"start": window[0], "end": window[1]},
        "latency_profile": profile, "insert_ms": ins, "cancel_ms": can,
        "books": len(books), "deltas": len(deltas), "trades": len(trades),
        "coverage_min": _coverage_min(books),
        "placed": strat.counters["placed"], "cancels": strat.counters["cancels"],
        "rejects": strat.counters["rejects"], "denied": strat.counters["denied"],
        "session_blocked_frames": strat.counters["session_blocked_frames"],
        "cancel_rejected": strat.counters["cancel_rejected"],
        "fills_nt": len(strat.fills),
        "fill_taker_nt": sum(1 for f in strat.fills if f["liquidity"] == "taker"),
        **qstats,
        "raw": raw_m,
        "filtered": q_m,
    }
    engine.dispose()
    return res


# --------------------------------------------------------------------- self test
def self_test() -> int:
    """Pin the engine semantics we rely on (and only those).

    Three orders on one tape:
      * post-only buy above the ask    -> rejected at arrival (~insert latency)
      * maker buy at the touch         -> filled by a print at its own price even though
                                          size rests ahead of it: NT has NO queue model,
                                          which is why queue_filter() exists
      * maker buy one tick lower       -> never printed at, so we cancel it and measure
                                          the cancel delay from event timestamps
    """
    N = _nt()
    MS = 1_000_000
    iid = N["InstrumentId"](N["Symbol"]("TEST-PERP"), N["Venue"](VENUE_NAME))
    instr = make_instrument(N, "TEST", 2, 4)
    Strategy, StrategyConfig = N["Strategy"], N["StrategyConfig"]
    INSERT_MS, CANCEL_MS = 200, 200

    class Probe(Strategy):
        def __init__(self):
            super().__init__(StrategyConfig(strategy_id="Probe-001"))
            self.iid = iid
            self.trace: list[tuple] = []
            self.placed_at = 0
            self.cancel_sent_at: dict[str, int] = {}
            self.ids: dict[str, object] = {}

        def on_start(self):
            self.subscribe_order_book_deltas(self.iid, book_type=N["BookType"].L2_MBP)
            self.subscribe_trade_ticks(self.iid)

        def on_order_book_deltas(self, deltas):
            ob = self.cache.order_book(self.iid)
            if ob is None or ob.best_bid_price() is None or ob.best_ask_price() is None:
                return
            if self.trace:
                return
            self.trace.append(("book", float(ob.best_bid_price()), float(ob.best_ask_price())))
            self.placed_at = int(deltas.ts_event // MS)
            self.ids["cross"] = self.order_factory.limit(
                self.iid, N["OrderSide"].BUY, N["Quantity"].from_str("1.0000"),
                N["Price"].from_str("101.00"), time_in_force=N["TimeInForce"].GTC, post_only=True)
            self.ids["touch"] = self.order_factory.limit(
                self.iid, N["OrderSide"].BUY, N["Quantity"].from_str("1.0000"),
                N["Price"].from_str("100.00"), time_in_force=N["TimeInForce"].GTC, post_only=False)
            self.ids["deep"] = self.order_factory.limit(
                self.iid, N["OrderSide"].BUY, N["Quantity"].from_str("1.0000"),
                N["Price"].from_str("99.90"), time_in_force=N["TimeInForce"].GTC, post_only=False)
            for o in self.ids.values():
                self.submit_order(o)

        def _name(self, cid):
            for k, o in self.ids.items():
                if str(o.client_order_id) == str(cid):
                    return k
            return "?"

        def on_order_rejected(self, event):
            self.trace.append(("reject", self._name(event.client_order_id),
                               int(event.ts_event // MS) - self.placed_at))

        def on_order_accepted(self, event):
            name = self._name(event.client_order_id)
            self.trace.append(("accepted", name, int(event.ts_event // MS) - self.placed_at))
            if name == "deep":
                self.cancel_sent_at["deep"] = int(event.ts_event // MS)
                self.cancel_order(self.ids["deep"])

        def on_order_canceled(self, event):
            name = self._name(event.client_order_id)
            sent = self.cancel_sent_at.get(name)
            self.trace.append(("canceled", name,
                               None if sent is None else int(event.ts_event // MS) - sent))

        def on_order_filled(self, event):
            self.trace.append(("fill", self._name(event.client_order_id),
                               float(event.last_px),
                               "maker" if event.liquidity_side == N["LiquiditySide"].MAKER else "taker"))

    probe = Probe()

    def mk(px, sz, side, ts, action=None):
        return N["OrderBookDelta"](
            iid, action or N["BookAction"].ADD,
            N["BookOrder"](side, N["Price"].from_str(px),
                           N["Quantity"].from_str(format(sz, ".4f")), 0), 0, ts, ts, ts)

    def tr(px, sz, aggressor, ts, tid):
        return N["TradeTick"](iid, N["Price"].from_str(px), N["Quantity"].from_str(sz),
                              aggressor, N["TradeId"](tid), ts, ts)

    t = 1_700_000_000_000_000_000
    tape = [
        N["OrderBookDelta"](iid, N["BookAction"].CLEAR, None, 0, 0, t, t),
        mk("100.00", 5, N["OrderSide"].BUY, t + 1 * MS),
        mk("100.10", 5, N["OrderSide"].SELL, t + 2 * MS),
        # a taker BUY far above our bid must not fill us
        tr("100.50", "9.0000", N["AggressorSide"].BUYER, t + 300 * MS, "1"),
        # taker SELL at our touch: with no queue model this fills the 100.00 bid
        tr("100.00", "6.0000", N["AggressorSide"].SELLER, t + 500 * MS, "2"),
        # keep the clock moving past the cancel latency
        mk("100.20", 5, N["OrderSide"].SELL, t + 900 * MS),
        tr("100.10", "1.0000", N["AggressorSide"].BUYER, t + 1500 * MS, "3"),
    ]
    engine = N["BacktestEngine"](N["BacktestEngineConfig"](trader_id="BT-SELFTEST"))
    engine.add_venue(
        venue=N["Venue"](VENUE_NAME), oms_type=N["OmsType"].NETTING,
        account_type=N["AccountType"].MARGIN,
        starting_balances=[N["Money"](10_000, N["Currency"].from_str("USDG"))],
        base_currency=N["Currency"].from_str("USDG"), default_leverage=Decimal("1"),
        fee_model=N["FixedFeeModel"](N["Money"](Decimal("0.000001"), N["Currency"].from_str("USDG"))),
        latency_model=N["LatencyModel"](base_latency_nanos=1_000_000,
                                       insert_latency_nanos=INSERT_MS * 1_000_000,
                                       cancel_latency_nanos=CANCEL_MS * 1_000_000),
        book_type=N["BookType"].L2_MBP)
    engine.add_instrument(instr)
    engine.add_data(tape)
    engine.add_strategy(probe)
    engine.run()

    ev = probe.trace
    ok_book = any(e[0] == "book" and e[1] == 100.0 and e[2] == 100.1 for e in ev)
    ok_reject = any(e[0] == "reject" and e[1] == "cross" for e in ev)
    ok_fill = any(e[0] == "fill" and e[1] == "touch" and e[2] == 100.00 for e in ev)
    ok_no_deep_fill = not any(e[0] == "fill" and e[1] == "deep" for e in ev)
    acc = next((e[2] for e in ev if e[0] == "accepted" and e[1] == "deep"), None)
    can = next((e[2] for e in ev if e[0] == "canceled" and e[1] == "deep"), None)
    # NT releases a message at the first data timestamp at or after the deadline, so the
    # measured delay is the setting plus up to one frame gap (this tape has 300 ms gaps;
    # live recordings are ~50 ms, which is why the audit measured ~242 ms for a 200 ms setting).
    ok_latency = (acc is not None and INSERT_MS - 10 <= acc <= INSERT_MS + 400
                  and can is not None and CANCEL_MS - 10 <= can <= CANCEL_MS + 600)
    for e in ev:
        print(" ", e)
    print(f"book={ok_book} post_only_reject={ok_reject} nt_fills_at_touch_with_no_queue={ok_fill} "
          f"no_fill_one_tick_lower={ok_no_deep_fill} insert_delay_ms={acc} cancel_delay_ms={can} "
          f"latency_ok={ok_latency}")
    return 0 if all((ok_book, ok_reject, ok_fill, ok_no_deep_fill, ok_latency)) else 1


# --------------------------------------------------------------------- CLI
def run_walk_forward(a, symbols: list[str], modes: list[str], sessions: list[str]) -> int:
    """Trade only the out-of-sample test window of every fold from walkforward.py."""
    os.makedirs(a.out, exist_ok=True)
    results = []
    for sym in symbols:
        path = os.path.join(a.wf_dir, f"{a.venue}_{sym.replace('/', '_')}.json")
        if not os.path.exists(path):
            print(f"[nt-wf] {sym}: no fold file {path}")
            continue
        wf = json.load(open(path, encoding="utf-8"))
        folds = [f for f in wf.get("folds", []) if not f.get("skipped")]
        if not folds:
            print(f"[nt-wf] {sym}: {wf.get('skipped')}")
            continue
        for f in folds:
            for mode in modes:
                res = run_one(a, sym, mode, sessions[0] if sessions else "all",
                              a.latency_profile, a.insert_ms, a.cancel_ms,
                              window=(int(f["test_start"]), int(f["test_end"])))
                res["fold"] = f["fold"]
                results.append(res)
                if res.get("error"):
                    print(f"[nt-wf] {sym:6s} fold{f['fold']} {mode:9s} ERROR {res['error']}")
                else:
                    q = res["filtered"]
                    print(f"[nt-wf] {sym:6s} fold{f['fold']} {mode:9s} "
                          f"q={q.get('fills', 0):3d} gross={q.get('gross_capture_bps')} "
                          f"drift={q.get('markout_avg_bps')} net={q.get('net_exit_bps')}")
            with open(os.path.join(a.out, "nt_walkforward.json"), "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=1)
    # aggregate per symbol/mode: median net across folds, so one lucky fold cannot carry it
    agg: dict[tuple, list] = {}
    for r in results:
        if r.get("error"):
            continue
        agg.setdefault((r["symbol"], r["mode"]), []).append(r["filtered"])
    print(f"\n[nt-wf] {'symbol':7s} {'mode':9s} {'folds':>5s} {'fills':>6s} "
          f"{'net_med':>8s} {'net_min':>8s} {'net_max':>8s}")
    summary = []
    for (sym, mode), rows in sorted(agg.items()):
        nets = [x.get("net_exit_bps") for x in rows if x.get("net_exit_bps") is not None]
        fills = sum(x.get("fills", 0) for x in rows)
        if not nets:
            continue
        srt = sorted(nets)
        summary.append({"symbol": sym, "mode": mode, "folds": len(rows), "fills": fills,
                        "net_median": round(srt[len(srt) // 2], 2),
                        "net_min": srt[0], "net_max": srt[-1]})
        print(f"[nt-wf] {sym:7s} {mode:9s} {len(rows):5d} {fills:6d} "
              f"{srt[len(srt) // 2]:8.2f} {srt[0]:8.2f} {srt[-1]:8.2f}")
    with open(os.path.join(a.out, "nt_walkforward_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"[nt-wf] wrote {a.out}/nt_walkforward.json ({len(results)} runs)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbol")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--mode", default="post_only", choices=["post_only", "maker", "taker"])
    ap.add_argument("--modes", default="")
    ap.add_argument("--session", default="all", choices=["rth", "off", "pre", "post", "all"])
    ap.add_argument("--sessions", default="")
    ap.add_argument("--latency-profile", default=P.profile_of("rh"), choices=sorted(LATENCY_PROFILES))
    ap.add_argument("--insert-ms", type=float, default=None)
    ap.add_argument("--cancel-ms", type=float, default=None)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--params", default="params/params.json")
    ap.add_argument("--catalog", default="data/nt_catalog")
    ap.add_argument("--write-catalog", action="store_true",
                    help="also persist the deltas (the engine does not read them; ~200k objects)")
    ap.add_argument("--out", default="data/nt_results")
    ap.add_argument("--loop-ms", type=int, default=250)
    ap.add_argument("--requote-ms", type=int, default=1200)
    ap.add_argument("--deadband-ticks", type=int, default=2)
    ap.add_argument("--taker-every-ms", type=int, default=10_000)
    ap.add_argument("--log-level", default="ERROR")
    ap.add_argument("--walk-forward", action="store_true",
                    help="run each symbol over the test windows of data/walkforward/<venue>_<sym>.json")
    ap.add_argument("--wf-dir", default="data/walkforward")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    symbols = [s for s in (a.symbols.split(",") if a.symbols else [a.symbol]) if s]
    modes = [m for m in a.modes.split(",") if m] if a.modes else [a.mode]
    sessions = [s for s in a.sessions.split(",") if s] if a.sessions else [a.session]
    if not symbols:
        print("need --symbol or --symbols")
        return 2

    if a.walk_forward:
        return run_walk_forward(a, symbols, modes, sessions)

    os.makedirs(a.out, exist_ok=True)
    results = []
    for sym in symbols:
        for mode in modes:
            for sess in sessions:
                t0 = time.time()
                try:
                    res = run_one(a, sym, mode, sess, a.latency_profile, a.insert_ms, a.cancel_ms)
                except Exception as exc:  # noqa: BLE001 - report, never hide
                    import traceback
                    traceback.print_exc()
                    res = {"symbol": sym, "mode": mode, "session": sess, "error": repr(exc)}
                res["elapsed_s"] = round(time.time() - t0, 1)
                results.append(res)
                if res.get("error"):
                    print(f"[nt] {sym:10s} {mode:9s} {sess:4s} ERROR {res['error']}")
                else:
                    f = res["filtered"]
                    print(f"[nt] {sym:10s} {mode:9s} {sess:4s} nt={res['fills_nt']:4d} "
                          f"q={f.get('fills', 0):4d} drops={res['queue_dropped']:4d} "
                          f"gross={f.get('gross_capture_bps')} drift={f.get('markout_avg_bps')} "
                          f"net={f.get('net_exit_bps')} inv={f.get('inventory_final')}")
                with open(os.path.join(a.out, "nt_results.json"), "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=1)
    print(f"[nt] wrote {a.out}/nt_results.json ({len(results)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
