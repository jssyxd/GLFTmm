"""Lighter market maker: dry-run paper loop by default, live with --live.

Differences from the inherited `hyperliquid_sndk_live.py`, and why:

  inherited                                   here
  ------------------------------------------  ------------------------------------------
  REST poll of account + open orders, 1 s     event driven on the WS book; REST only at boot
  cancel -> immediate local state             cancel has a venue-tier tail (params.exposure_s);
                                              a quote is not considered gone until then
  fixed MIN_SPREAD_BPS=8 for every symbol     per-symbol half floor from params.json, with
                                              tick, latency and GLFT terms
  model threshold hardcoded 0.60              threshold from artifacts/<v>/<sym>/metrics.json,
                                              chosen on OOS precision/recall
  Q_MAX in contracts (0.05 "张")               q_max_usd, so the box is invariant to price
  LightGBM failure -> silent p=0.0             missing model is announced once and the symbol
                                              is quoted with the latency term only
  no VPIN in the live path                    VPIN fuse wired into the same loop
  no venue abstraction                        signer.py: DryRunSigner / LighterSdkSigner

Run:
  uv run --with websockets python 05_lighter_mm/run_mm.py \
      --venue rh --symbols USO,XAG --params params/params.json --minutes 10
  ... add --live after exporting LIGHTER_ACCOUNT_INDEX / LIGHTER_API_PRIVATE_KEY
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math

import numpy as np
import os
import sys
import time
from collections import Counter, deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F  # noqa: E402
import fill_collector as FC  # noqa: E402
import gbdt  # noqa: E402
import params as P  # noqa: E402
import regime as R  # noqa: E402
from lighter_client import VENUES, BookKeeper, Rest, load_registry, stream  # noqa: E402
from signer import Order, build_signer  # noqa: E402

log = logging.getLogger("lighter.mm")

LATENCY_MS = P.LATENCY_MS_BY_PROFILE["rh-standard"]["cancel"]  # set per venue in main()
DRIFT_KILL_BPS = 8.5
STALE_FEED_MS = 3000
VPIN_BUCKETS = 20
VPIN_CUT = 0.70
FREEZE_AFTER_KILL_S = 3.0


class VPIN:
    """Notional-bucketed order-flow imbalance, 0..1. Fuse when >= 0.70."""

    def __init__(self, bucket_usd: float, n: int = VPIN_BUCKETS):
        self.bucket = bucket_usd
        self.imb = deque(maxlen=n)
        self.hist = deque(maxlen=400)   # every completed bucket, for self-calibration
        self.buy = 0.0
        self.sell = 0.0
        self.filled = 0.0

    def ready(self) -> bool:
        # A single one-sided bucket reads as imbalance 1.0. In thin or trending
        # books most buckets are one-sided, so an absolute 0.70 threshold fires
        # continuously and silently turns quoting off (observed on XAG: 1 cut per
        # 15 s). Require a calibrated history instead.
        return len(self.hist) >= 40

    def threshold(self) -> float:
        """Relative fuse: max(0.80, 95th percentile of this symbol's own history)."""
        if len(self.hist) < 40:
            return 0.95
        xs = sorted(self.hist)
        return max(VPIN_CUT, xs[min(len(xs) - 1, int(0.95 * len(xs)))])

    def value(self) -> float:
        return sum(self.imb) / len(self.imb) if self.imb else 0.0

    def update(self, usd: float, side: str) -> float:
        remaining = usd
        while remaining > 0:
            take = min(remaining, self.bucket - self.filled)
            if side == "buy":
                self.buy += take
            else:
                self.sell += take
            self.filled += take
            remaining -= take
            if self.filled >= self.bucket - 1e-9:
                imb = abs(self.buy - self.sell) / self.bucket
                self.imb.append(imb)
                self.hist.append(imb)
                self.buy = self.sell = self.filled = 0.0
        if not self.imb:
            return 0.0
        return sum(self.imb) / len(self.imb)


class SymbolState:
    def __init__(self, p: P.SymbolParams, max_order_usd: float, dry: bool,
                 vpin_bucket_usd: float = P.VPIN_BUCKET_MIN_USD):
        self.p = p
        self.dry = dry
        # >=60 s of merged books is what the 30/60 s gate windows need; 400 books was
        # only ~47 s on QQQ and made the windows truncate (features drifted, p inflated)
        self.books: deque = deque(maxlen=2000)
        self.trades: deque = deque(maxlen=5000)
        self.inv = 0.0                       # base units
        self.cash = 0.0
        self.orders: dict[str, Order] = {}   # side -> order
        self.pending_free_at: dict[str, int] = {}
        self.last_requote_ms: dict[str, int] = {"buy": 0, "sell": 0}
        self.last_fill_ms = {"buy": 0, "sell": 0}
        self.vpin = VPIN(vpin_bucket_usd)
        self.frozen_until_ms = 0
        self.last_mid = 0.0
        self.mid_hist = deque(maxlen=40)     # ~1 s at 25 ms
        self.models = {}
        self.thresholds = {"y_up": 0.9, "y_down": 0.9}
        self.stats = Counter()
        self.max_order_usd = max_order_usd
        self.keeper = BookKeeper()          # frames -> book; never read a frame as a book
        # toxicity gate (H=1 s markout model; cuts quoting for a few hundred ms)
        self.tox_model = None
        self.tox_thr = None
        self.tox_feats: list[str] = []
        # market state -> (model, threshold, feature list, horizon), from a
        # walk-forward artifact tree; empty on the flat <venue>_<sym>_<h>s.json layout
        self.tox_by_state: dict[str, tuple] = {}
        self.tox_until_ms = 0
        self.tox_blocked_ms = 0
        # sessions the operator has taken this symbol out of (e.g. PRE/POST on a
        # symbol whose per-session record is bad); quoting stops, inventory is
        # flattened once per transition
        self.no_quote_sessions: set[str] = set()
        self.session_state: str = ""
        self.created_ms = int(time.time() * 1000)
        self.tox_events = []
        self.equity = None
        self.spread_hist: deque = deque(maxlen=4000)   # (ts, spread_bps), sampled 1/s

    def _load_state_models(self) -> None:
        """Per-market-state toxicity cells, if the artifact tree carries them.

        tox_walkforward.py writes <tox_dir>/<venue>/<SYMBOL>/<STATE>/<h>s.json with
        the market state as the CELL KEY (the same shape upstream's model_matrix
        uses for the direction model): the state is not a feature, so the flat
        model's feature vector stays valid and selecting a cell is one lookup.
        """
        sym_dir = os.path.join(self.tox_dir, self.p.venue,
                               self.p.symbol.replace("/", "_"))
        if not os.path.isdir(sym_dir):
            return
        for state in sorted(os.listdir(sym_dir)):
            best = None
            for h in (1, 5, 15, 30):
                cpath = os.path.join(sym_dir, state, f"{h}s.json")
                if not os.path.exists(cpath):
                    continue
                try:
                    meta = json.load(open(cpath, encoding="utf-8")).get("meta", {})
                except Exception:
                    continue
                if not meta.get("usable"):
                    continue
                if not gate_accepts(meta, getattr(self, "tox_allow_unusable", False)):
                    continue
                if best is None or (meta.get("auc_ws") or 0) > best[0]["auc_ws"]:
                    best = (meta, cpath)
            if not best:
                continue
            try:
                model = gbdt.StumpBooster.load(best[1])
            except Exception:
                log.exception("%s: state model %s failed to load", self.p.symbol, state)
                continue
            self.tox_by_state[state] = (
                model, float(best[0].get("threshold", 0.5)),
                list(getattr(model, "features", []) or self.tox_feats), best[0].get("h"))
            log.info("%s: toxicity gate cell %s H=%ds thr=%.3f auc_ws=%.3f lift=%.2f",
                     self.p.symbol, state, best[0]["h"],
                     self.tox_by_state[state][1], best[0]["auc_ws"], best[0]["lift"])

    # ---- model ---------------------------------------------------------
    def load_models(self, artifacts: str) -> None:
        self.tox_dir = (getattr(self, "tox_dir_override", None)
                        or os.path.join(artifacts, "toxicity_models"))
        if getattr(self, "no_tox", False):
            log.info("%s: toxicity gate disabled (--no-tox)", self.p.symbol)
            if self.models:
                log.info("%s: loaded %d model(s) thresholds=%s", self.p.symbol, len(self.models), self.thresholds)
            return
        # toxicity gate: pick the horizon that actually passed (lift >= 3, within-session
        # AUC >= 0.65, >= 30 out-of-time positives); prefer the shortest such horizon.
        best = None
        for h in (1, 5, 15, 30):
            tpath = os.path.join(self.tox_dir, f"{self.p.venue}_{self.p.symbol.replace('/', '_')}_{h}s.json")
            if not os.path.exists(tpath):
                continue
            try:
                meta = json.load(open(tpath, encoding="utf-8")).get("meta", {})
            except Exception:
                continue
            ok = gate_accepts(meta, getattr(self, "tox_allow_unusable", False))
            if ok and (best is None or (meta.get("auc_ws") or 0) > best[0]["auc_ws"]):
                best = (meta, tpath)
        if best:
            try:
                self.tox_model = gbdt.StumpBooster.load(best[1])
                self.tox_thr = float(best[0].get("threshold", 0.5))
                # the model's own feature list: a model trained with extra columns
                # (regime one-hots) would otherwise be fed the module constant
                self.tox_feats = list(getattr(self.tox_model, "features", []) or [])
                log.info("%s: toxicity gate H=%ds thr=%.3f auc_ws=%.3f lift=%.2f n=%d",
                         self.p.symbol, best[0]["h"], self.tox_thr, best[0]["auc_ws"],
                         best[0]["lift"], best[0]["positives"])
            except Exception:
                log.exception("%s: toxicity model failed to load -> gate off", self.p.symbol)
                self.tox_model = None
        else:
            log.warning("%s: no toxicity model passing the gate under %s -> gate off",
                        self.p.symbol, self.tox_dir)
        self._load_state_models()
        d = os.path.join(artifacts, self.p.venue, self.p.symbol.replace("/", "_"))
        mpath = os.path.join(d, "metrics.json")
        if not os.path.exists(mpath):
            log.warning("%s: no metrics.json at %s -> latency term only", self.p.symbol, d)
            return
        metrics = json.load(open(mpath, encoding="utf-8"))
        lgb = None
        for target in ("y_up", "y_down"):
            j = os.path.join(d, f"{target}.json")
            t = os.path.join(d, f"{target}.txt")
            if os.path.exists(j):                      # bundled GBDT
                self.models[target] = gbdt.StumpBooster.load(j)
            elif os.path.exists(t):                    # LightGBM backend
                if lgb is None:
                    try:
                        import lightgbm as lgb
                    except ImportError:
                        log.warning("%s: %s needs lightgbm -> skipped", self.p.symbol, target)
                        continue
                self.models[target] = lgb.Booster(model_file=t)
            else:
                continue
            info = metrics.get("models", {}).get(target, {})
            if not info.get("usable", True):
                # trainer flagged this model as not a usable gate (precision bar not
                # met, or it would cut >35% of the time). Keep the model out of the
                # loop rather than silently halting quoting.
                self.models.pop(target, None)
                log.warning("%s: %s model marked unusable (auc=%.3f cut=%.3f) -> ignored",
                            self.p.symbol, target, info.get("auc_oos", float("nan")),
                            info.get("cut_rate", float("nan")))
                continue
            thr = info.get("threshold")
            if thr is not None:
                self.thresholds[target] = float(thr)
        if self.models:
            log.info("%s: loaded %d model(s) thresholds=%s", self.p.symbol, len(self.models), self.thresholds)
        else:
            log.warning("%s: no model files in %s -> latency term only", self.p.symbol, d)

    def predict(self, row: dict) -> tuple[float, float]:
        if not self.models:
            return 0.0, 0.0
        X = [[row.get(k, 0.0) for k in F.FEATURES]]
        out = {}
        for target, model in self.models.items():
            if isinstance(model, gbdt.StumpBooster):
                out[target] = float(model.predict_proba(X)[0])
            else:
                out[target] = float(model.predict(X)[0])
        return out.get("y_up", 0.0), out.get("y_down", 0.0)

    # ---- market data ---------------------------------------------------
    def on_book(self, snap, snapshot: bool = False) -> None:
        merged = self.keeper.apply(snap, snapshot)
        if merged is None:            # delta before a snapshot, or a crossed (stale) book
            self.stats["book_dropped"] += 1
            return
        self.books.append({"ts": merged.ts_ms or int(time.time() * 1000),
                           "b": [[p, s] for p, s in merged.bids], "a": [[p, s] for p, s in merged.asks]})
        if merged.mid > 0:      # a crossed/one-sided frame must not poison the mid
            self.last_mid = merged.mid
            self.mid_hist.append((merged.ts_ms, merged.mid))
        return merged

    def on_trade(self, tr: dict) -> None:
        self.trades.append({"ts": tr["ts_ms"], "p": tr["price"], "s": tr["size"],
                            "usd": tr["usd"], "side": tr["taker_side"]})
        self.vpin.update(tr["usd"], tr["taker_side"])
        if self.dry:
            self._paper_fill(tr)

    def _paper_fill(self, tr: dict) -> None:
        """Dry-run fills: a print through our price, same rule as backtest.py."""
        for side in ("buy", "sell"):
            o = self.orders.get(side)
            if not o:
                continue
            hit = (tr["price"] < o.price) if side == "buy" else (tr["price"] > o.price)
            if not hit:
                continue
            sz = min(o.size, tr["size"])
            if side == "buy":
                self.inv += sz
                self.cash -= sz * o.price
            else:
                self.inv -= sz
                self.cash += sz * o.price
            o.size -= sz
            self.last_fill_ms[side] = tr["ts"]
            self.stats[f"fill_{side}"] += 1
            if o.size <= 1e-12:
                self.orders.pop(side, None)

    # ---- decisions -----------------------------------------------------
    def mid_drift_1s_bps(self, now_ms: int) -> float:
        if len(self.mid_hist) < 5 or not self.last_mid:
            return 0.0
        ref = None
        for ts, m in self.mid_hist:
            if ts <= now_ms - 1000:
                ref = m
            else:
                break
        if ref is None:
            ref = self.mid_hist[0][1]
        return (self.last_mid / ref - 1.0) * 1e4 if ref else 0.0


GATE_MIN_POSITIVES = 30


def gate_accepts(meta: dict, allow_unusable: bool = False) -> bool:
    """Whether a toxicity model may be wired into the live gate.

    Deny by default: the trainer writes `usable` from a verdict that still sees
    the test set (threshold picked on it, early stopping on it), so a model that
    does not even claim `usable` must never reach real money.  A leakage-free
    walk-forward then supplies the numbers this checks.
    """
    if not allow_unusable and meta.get("usable") is not True:
        return False
    return ((meta.get("lift") or 0) >= 3.0
            and (meta.get("auc_ws") or 0) >= 0.65
            and (meta.get("positives") or 0) >= GATE_MIN_POSITIVES)


def session_block_reason(sess, no_quote_sessions) -> str | None:
    """Why quoting must stop in this session, or None to keep quoting.

    Two independent reasons: the venue clock (`sess.allow`, e.g. an equity
    perp outside its trading window) and an operator decision recorded per
    symbol (a session whose live record is bad).
    """
    if not sess.allow:
        return f"session_{sess.name}"
    if sess.name in (no_quote_sessions or ()):
        return f"session_denied_{sess.name}"
    return None


def parse_no_quote_sessions(spec: str) -> dict[str, set[str]]:
    """`CRWV:PRE,CRWV:POST,INTC:PRE` -> {"CRWV": {"PRE","POST"}, "INTC": {"PRE"}}."""
    out: dict[str, set[str]] = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        sym, sess = item.split(":", 1)
        out.setdefault(sym.strip(), set()).add(sess.strip().upper())
    return out


def parse_account_index(raw: str | None) -> int | None:
    """The account index from the environment, or None when it is not set.

    `int(os.environ.get(...) or 0)` turns a missing variable into 0, and 0 is a
    valid account index, so the `if account_index` that gated the account loop
    silently disabled polling for any account 0.  Absent means None here.
    """
    if raw is None or not str(raw).strip():
        return None
    return int(str(raw).strip())


def order_adds_inventory(side: str, inv: float) -> bool:
    """True if placing this order would increase the absolute inventory.

    A buy adds to a long (or flattens a short), a sell adds to a short (or
    flattens a long).  Only the adding direction needs free collateral.
    """
    if side == "buy":
        return inv >= 0
    return inv <= 0


def fetch_account(rest_base: str, account_index: int, auth: str | None = None) -> dict:
    """Account read: collateral + signed position per market.

    The anonymous endpoint caches aggressively and was observed to omit an open position
    for minutes (INTC reached 0.85 while this returned flat).  Passing a signed `auth`
    token makes the read authenticated and fresh.
    """
    import urllib.request
    from urllib.parse import quote
    url = f"{rest_base}/api/v1/account?by=index&value={int(account_index)}"
    if auth:
        # the token is base64url-ish and contains + / = which must be escaped
        url += "&auth=" + quote(auth, safe="")
    with urllib.request.urlopen(url, timeout=5) as r:
        data = json.loads(r.read())
    acc = (data.get("accounts") or [{}])[0]
    pos = {}
    for p_ in acc.get("positions") or []:
        try:
            sz = float(p_.get("position") or 0.0) * (1 if int(p_.get("sign", 1)) >= 0 else -1)
        except (TypeError, ValueError):
            sz = 0.0
        if abs(sz) > 0:
            pos[int(p_["market_id"])] = sz
    # account-level pending_order_count is a stub (always 0 on RH); the real count is
    # per position in open_order_count
    orders = sum(int(p_.get("open_order_count") or 0) for p_ in acc.get("positions") or [])
    return {"equity": float(acc.get("collateral") or 0.0), "positions": pos,
            "available": float(acc.get("available_balance") or 0.0),
            "orders": orders}


class MarketMaker:
    def __init__(self, args, states: dict[str, SymbolState], signer, by_id: dict[int, str]):
        self.args = args
        self.states = states
        self.signer = signer
        self.by_id = by_id
        self.started = time.time()
        self.last_heartbeat = 0.0
        self._last_loop: dict[str, int] = {}
        self.killed = False
        self.live_equity = 0.0
        self.live_available = 0.0
        self.live_orders = 0
        self._dirty_markets: set[int] = set()
        self._dirty_at: dict[int, int] = {}

    async def on_book(self, snap, snapshot: bool = False) -> None:
        sym = self.by_id.get(snap.market_id)
        if not sym:
            return
        st = self.states[sym]
        merged = st.on_book(snap, snapshot)
        if merged is None:
            return
        now_ms = merged.ts_ms or int(time.time() * 1000)
        if now_ms - self._last_loop.get(sym, 0) < self.args.loop_ms:
            return
        self._last_loop[sym] = now_ms
        try:
            await self.step(st, merged, now_ms)
        except Exception:
            log.exception("%s step failed", sym)
            st.stats["errors"] += 1

    async def on_trade(self, tr: dict) -> None:
        sym = self.by_id.get(tr.get("market_id"))
        if not sym:
            return
        st = self.states[sym]
        st.on_trade(tr)
        self.tox_check(st, tr)

    def tox_check(self, st: SymbolState, tr: dict) -> None:
        from toxicity import FEATURES as TOX_FEATURES, live_row, select_gate
        """H=1 s adverse-markout gate: a toxic print blocks quoting for --tox-gate-ms.

        The model was trained on trade events (features as of the print), so it is
        evaluated on prints, not on every book tick.  Cost per print is one small
        DataFrame build; at <= a few prints/s that is negligible.
        """
        if (st.tox_model is None and not st.tox_by_state) or not self.args.tox_gate_ms:
            return
        now_ms = int(tr.get("ts_ms") or time.time() * 1000)
        # warm-up guard: the 30/60 s windows need >=60 s of merged books.  On a short or
        # freshly re-synced buffer the same print yields p ~10x higher (observed 0.074 vs
        # 0.007 at one timestamp), i.e. a false trigger; skip until the buffer is warm.
        if len(st.books) < 30 or (st.books[-1]["ts"] - st.books[0]["ts"]) < 60_000:
            st.stats["tox_warmup_skips"] += 1
            return
        row = live_row(list(st.books), list(st.trades), st.p.symbol, now_ms)
        if row is None:
            return
        # pick the cell for the market state we are in; the flat model is the
        # fallback, so a tree without cells behaves exactly as before
        state = R.session_of(now_ms, st.p.symbol).name
        model, thr, feats, is_cell = select_gate(
            st.tox_by_state, state, st.tox_model, st.tox_thr,
            st.tox_feats or list(TOX_FEATURES))
        try:
            p = float(model.predict_proba([[row.get(k, 0.0) for k in feats]])[0])
        except Exception:
            st.stats["tox_errors"] += 1
            return
        st.stats["tox_checks"] += 1
        if self.args.tox_log:
            try:
                os.makedirs(self.args.tox_log, exist_ok=True)
                rec = {"ts": now_ms, "venue": st.p.venue, "symbol": st.p.symbol,
                       "p": round(p, 6), "thr": round(thr, 6), "state": state,
                       "cell": is_cell,
                       "decision": "block" if p >= thr else "allow"}
                rec.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
                with open(os.path.join(self.args.tox_log, f"{st.p.venue}.jsonl"), "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            except Exception:
                log.exception("tox log write failed")
        if self.args.tox_debug and st.stats["tox_checks"] <= self.args.tox_debug:
            try:
                with open(os.path.join("data", "run", f"tox_debug_{st.p.venue}.jsonl"), "a") as fh:
                    fh.write(json.dumps({"ts": now_ms, "symbol": st.p.symbol, "p": p,
                                         "thr": thr, "state": state, "row": row,
                                         "n_books": len(st.books), "n_trades": len(st.trades),
                                         "last_book_ts": st.books[-1]["ts"] if st.books else 0,
                                         "first_book_ts": st.books[0]["ts"] if st.books else 0,
                                         "book_span_ms": (st.books[-1]["ts"] - st.books[0]["ts"]) if len(st.books) > 1 else 0,
                                         "books_in_30s": sum(1 for b in st.books if b["ts"] > now_ms - 30000)}) + "\n")
            except Exception:
                pass
        if p >= thr:
            wall = int(time.time() * 1000)
            prev = st.tox_until_ms
            st.tox_until_ms = max(prev, wall + self.args.tox_gate_ms)
            st.tox_blocked_ms += max(0, st.tox_until_ms - max(prev, wall))
            st.stats["tox_triggers"] += 1
            if self.args.verbose:
                log.debug("%s tox trigger p=%.3f thr=%.3f state=%s", st.p.symbol, p, thr, state)
            st.tox_events.append({"ts": now_ms, "symbol": st.p.symbol, "p": round(p, 4),
                                  "thr": round(thr, 4), "state": state, "usd": tr.get("usd"),
                                  "side": tr.get("taker_side")})

    async def step(self, st: SymbolState, snap, now_ms: int) -> None:
        if self.killed:
            return
        p = st.p
        bb, ba = snap.best_bid, snap.best_ask
        if not bb or not ba:
            return
        mid = (bb + ba) / 2.0

        # 1. stale feed watchdog
        if now_ms - snap.ts_ms > STALE_FEED_MS if snap.ts_ms else False:
            await self.flatten(st, "stale_feed")
            return

        # 2. impulse kill (cannot out-run the 200 ms RH cancel, so leave the book)
        drift = st.mid_drift_1s_bps(now_ms)
        if abs(drift) >= DRIFT_KILL_BPS:
            await self.flatten(st, f"drift_{drift:.1f}bps")
            st.frozen_until_ms = now_ms + int(FREEZE_AFTER_KILL_S * 1000)
            return
        if now_ms < st.frozen_until_ms:
            return

        # 3. VPIN fuse
        if st.vpin.ready() and st.vpin.value() >= st.vpin.threshold():
            await self.flatten(st, "vpin")
            st.frozen_until_ms = now_ms + 30_000
            st.stats["vpin_cuts"] += 1
            return

        # 4. session gate (venue-closed session, or one the operator has removed)
        sess = R.session_of(now_ms, p.symbol)
        why = session_block_reason(sess, st.no_quote_sessions)
        if why:
            if st.session_state != why:
                st.session_state = why
                await self.flatten(st, why)
            st.stats[f"skip_session_{sess.name}"] += 1
            return
        st.session_state = sess.name

        # 4b. toxicity gate (H=1 s model, triggered by prints)
        st.stats["steps"] += 1
        if int(time.time() * 1000) < st.tox_until_ms:
            st.stats["tox_blocked"] += 1
            await self.flatten(st, "toxicity")
            return

        # 4c. venue-spread regime filter: only quote when the observed spread is wide
        # enough relative to its own recent median.  A compressed spread means we are
        # behind faster makers -> fills would be pure adverse selection.
        spread_bps = (ba - bb) / mid * 1e4
        if not st.spread_hist or now_ms - st.spread_hist[-1][0] >= 900:
            st.spread_hist.append((now_ms, spread_bps))
        if self.args.spread_filter_mult > 0 and len(st.spread_hist) >= 60:
            med = float(np.median([x[1] for x in st.spread_hist]))
            if spread_bps < self.args.spread_filter_mult * med:
                st.stats["spread_skips"] += 1
                await self.flatten(st, "spread_filter")
                return

        # 5. features + toxicity
        row = F.live_features(p.symbol, now_ms, list(st.books), list(st.trades))
        if not row:
            return
        p_up, p_down = st.predict(row)
        sigma = max(row.get("rv_15s_bps", 0.0), p.tick / mid * 1e4 * 0.5, 0.05)

        inv_usd = st.inv * mid
        q = P.quote_pair(p, mid, inv_usd, sigma, p_up, p_down, sess.spread_mult, bb, ba,
                     inside_ticks=self.args.inside_ticks)
        if self.args.pad_ticks:
            # quote OUTSIDE the touch: with a 1-tick spread cost that is larger than the
            # half-spread on tight names, being first in the queue is not worth the edge
            bid_p = p.round_price(bb - self.args.pad_ticks * p.tick, "bid")
            ask_p = p.round_price(ba + self.args.pad_ticks * p.tick, "ask")
            if 0 < bid_p < ask_p:
                q["bid"], q["ask"] = bid_p, ask_p
                st.stats["pad_quotes"] += 1
        elif self.args.spread_mode == "ratio" and ba > bb:
            # quote at alpha of the venue spread from each touch (still post-only) instead
            # of a fixed tick inside; on a 4 bps market one tick is noise, alpha is not
            sp = ba - bb
            bid_r = p.round_price(bb + self.args.alpha * sp, "bid")
            ask_r = p.round_price(ba - self.args.alpha * sp, "ask")
            if 0 < bid_r < ask_r:
                q["bid"], q["ask"] = bid_r, ask_r
                st.stats["ratio_quotes"] += 1

        # 6. inventory hard box + cooldown
        cooling = {s: (now_ms - st.last_fill_ms[s]) < p.cooldown_s * 1000 for s in ("buy", "sell")}
        # The box is checked against where a fill leaves us, not where we are now:
        # the old check (inv_usd < q_max) authorised the very order that broke it.
        # The reducing side is never blocked, so a position can always be shrunk.
        allow_buy = (P.inventory_allows(p, inv_usd, p.q_max_usd, q["size_bid"], q["bid"], "buy")
                     and not cooling["buy"] and p_down < st.thresholds["y_down"])
        allow_sell = (P.inventory_allows(p, inv_usd, p.q_max_usd, q["size_ask"], q["ask"], "sell")
                      and not cooling["sell"] and p_up < st.thresholds["y_up"])

        await self.reconcile(st, "buy", q["bid"] if allow_buy else 0.0, q["size_bid"], now_ms)
        await self.reconcile(st, "sell", q["ask"] if allow_sell else 0.0, q["size_ask"], now_ms)

        if time.time() - self.last_heartbeat > 5:
            self.last_heartbeat = time.time()
            eq = st.cash + st.inv * mid
            log.info("%-9s %-6s mid=%.5g inv=%+.4f($%+.1f) p_up=%.2f p_down=%.2f sig=%.2f "
                     "half=%.2fbps bid=%s ask=%s eq=%+.4f fills=%d/%d",
                     p.symbol, sess.name, mid, st.inv, inv_usd, p_up, p_down, sigma,
                     q["half_bps"], q["bid"], q["ask"], eq,
                     st.stats["fill_buy"], st.stats["fill_sell"])

    def _log_order(self, st: SymbolState, side: str, action: str, price: float | None,
                   size: float | None, reason: str = "") -> None:
        if not self.args.order_log:
            return
        try:
            os.makedirs(self.args.order_log, exist_ok=True)
            with open(os.path.join(self.args.order_log, f"{st.p.venue}.jsonl"), "a") as fh:
                fh.write(json.dumps({"ts": int(time.time() * 1000), "venue": st.p.venue,
                                     "symbol": st.p.symbol, "side": side, "action": action,
                                     "price": price, "size": size, "reason": reason}) + "\n")
        except Exception:
            pass

    async def reconcile(self, st: SymbolState, side: str, price: float, size: float, now_ms: int) -> None:
        p = st.p
        cur = st.orders.get(side)
        free_at = st.pending_free_at.get(side, 0)
        if now_ms < free_at:
            return
        # Lighter enforces a 16-transaction nonce window and per-tier request rates;
        # a cancel+place pair per tick change burns it (observed: 98 tx/min on XAG).
        # Deadband + minimum interval, same idea as the inherited QueueDeadband.
        if self.args.simple_requote and p.market_id in self._dirty_markets:
            # a previous side already paid for cancel_all in this cycle
            if now_ms - self._dirty_at.get(p.market_id, 0) < self.args.requote_min_ms:
                return
        if cur is not None and now_ms - st.last_requote_ms[side] < self.args.requote_min_ms:
            return
        if price <= 0:
            if cur:
                # SDK 1.0's place() returns a tx hash, not an order index, so per-order
                # cancel raises ValueError; and every such error also burned a request.
                # cancel_all is the only reliable path here.
                try:
                    if self.args.simple_requote:
                        await self.signer.cancel_all(p.market_id)
                        self._log_order(st, side, "cancel_all", None, None, "side_off")
                        st.orders.clear()
                        st.stats["cancel_all"] += 1
                    else:
                        await self.signer.cancel(cur)
                        st.orders.pop(side, None)
                        st.pending_free_at[side] = now_ms + LATENCY_MS
                        st.stats[f"cancel_{side}"] += 1
                except Exception:
                    await self.signer.cancel_all(p.market_id)
                    st.orders.clear()
                    st.stats["cancel_all"] += 1
            return
        if cur is not None:
            if abs(cur.price - price) < 2 * p.tick - 1e-12:
                return
            if self.args.simple_requote:
                await self.signer.cancel_all(p.market_id)
                st.orders.clear()
                self._dirty_markets.add(p.market_id)
                self._dirty_at[p.market_id] = now_ms
                st.stats["cancel_all"] += 1
                return
            try:
                await self.signer.cancel(cur)
            except Exception:
                await self.signer.cancel_all(p.market_id)
                st.orders.clear()
                st.stats["cancel_all"] += 1
                return
            st.orders.pop(side, None)
            st.pending_free_at[side] = now_ms + LATENCY_MS
            st.stats[f"cancel_{side}"] += 1
            return
        if self.args.max_open_orders and len(st.orders) >= self.args.max_open_orders:
            st.stats["open_order_skips"] += 1
            return
        # Only an order that ADDS inventory needs free collateral.  A reducing order
        # frees margin, so holding it to the same test is a deadlock: once the
        # position's margin eats the available balance, the bot can neither quote
        # nor place the order that would shrink the position (seen on rh:INTC,
        # stuck for hours with +0.4455 INTC and 0 orders on the book).
        if (order_adds_inventory(side, st.inv)
                and self.args.live and self.live_available
                and self.live_available < price * size * 0.6):
            st.stats["margin_skips"] += 1
            return
        o = Order(market_id=p.market_id, symbol=p.symbol, side=side, price=price, size=size,
                  client_id=int(time.time() * 1000) % 2**31,
                  meta={"price_decimals": p.price_decimals, "size_decimals": p.size_decimals})
        try:
            await self.signer.place(o)
        except Exception as e:
            # The venue's margin requirement is not the local 0.6*notional estimate:
            # with a position open it stacks, so an order the guard allowed comes
            # back 21739 ("not enough margin").  That is a skip, not a step failure:
            # counting it keeps the requote loop alive and the telemetry honest.
            if "21739" in str(e):
                st.stats["venue_margin_rejects"] += 1
                st.pending_free_at[side] = now_ms + self.args.requote_min_ms
                return
            raise
        self._log_order(st, side, "place", price, size, "quote")
        st.orders[side] = o
        st.last_requote_ms[side] = now_ms
        st.stats[f"place_{side}"] += 1

    async def close_position(self, st: SymbolState) -> None:
        """Cross the touch with a reduce-only IOC so we never leave inventory behind."""
        p = st.p
        if abs(st.inv) < max(p.min_base, 10 ** (-p.size_decimals)):
            return
        if not st.books:
            return
        b = st.books[-1]
        bb, ba = b["b"][0][0], b["a"][0][0]
        side = "sell" if st.inv > 0 else "buy"
        px = ba * 1.01 if side == "buy" else bb * 0.99
        q = 10 ** p.size_decimals
        size = math.ceil(abs(st.inv) * q) / q
        px = p.round_price(px, side)
        # Dust positions: the close order's notional can fall under the venue's
        # minimum.  Lighter exempts taker orders from the minimums ("Minimums
        # apply to maker orders"), so an IOC close goes through; GRVT has a
        # dedicated error for it (2067 PositionClosingNotionalBelowMinimum),
        # so the same order would be rejected.  Say so instead of failing
        # silently, and keep the size exact (a reduce-only order larger than
        # the position is rejected too: 2401/2402).
        notional = size * px
        if notional < p.min_quote_usd:
            log.warning("%s close position %s %.6f @ %.4f is $%.2f, under the venue "
                        "minimum $%.2f: the venue may reject the close",
                        p.symbol, side, size, px, notional, p.min_quote_usd)
            st.stats["close_below_min"] += 1
        o = Order(market_id=p.market_id, symbol=p.symbol, side=side,
                  price=px, size=size,
                  client_id=int(time.time() * 1000) % 2**31,
                  meta={"price_decimals": p.price_decimals, "size_decimals": p.size_decimals,
                        "reduce_only": True,
                        "tif": getattr(self.signer.client, "ORDER_TIME_IN_FORCE_IMMEDIATE_OR_CANCEL", 0)
                        if getattr(self.signer, "client", None) is not None else 0})
        try:
            await self.signer.place(o)
            st.stats["close_positions"] += 1
            log.warning("%s close position %s %.6f @ %.4f", p.symbol, side, size, o.price)
        except Exception:
            log.exception("%s close position failed", p.symbol)

    async def flatten(self, st: SymbolState, why: str) -> None:
        if not st.orders:
            return
        if self.args.simple_requote:
            await self.signer.cancel_all(st.p.market_id)
            st.orders.clear()
        else:
            for side, o in list(st.orders.items()):
                try:
                    await self.signer.cancel(o)
                except Exception:
                    log.warning("per-order cancel failed, falling back to cancel_all")
                    await self.signer.cancel_all(st.p.market_id)
                    st.orders.clear()
                    break
                st.orders.pop(side, None)
                st.pending_free_at[side] = int(time.time() * 1000) + LATENCY_MS
        st.stats[f"flatten_{why.split('_')[0]}"] += 1
        log.warning("%s flatten: %s", st.p.symbol, why)


def load_warmup(states: dict[str, SymbolState], warmup_dir: str, venue: str,
                seconds: float = 900.0) -> None:
    """Seed the live buffers from recorded merged books + prints.

    Removes the online warm-up blind spot: the gate needs >=60 s of books and the drift
    guard needs 1 s of mids, so without this the first evaluations start from a short
    buffer (which is exactly where the false triggers came from).
    """
    for sym, st in states.items():
        path = os.path.join(warmup_dir, venue, sym.replace("/", "_") + ".jsonl")
        if not os.path.exists(path):
            log.warning("%s: no warmup file %s", sym, path)
            continue
        books = trades = 0
        # relative to NOW, not to the end of the file: a warm-up recorded an hour ago would
        # seed books that are stale by an hour and the 30/60 s windows would be empty
        cutoff = int(time.time() * 1000) - int(seconds * 1000)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                ts = int(r["ts"])
                if ts < cutoff:
                    continue
                if r.get("k") == "b":
                    st.books.append({"ts": ts, "b": r["b"], "a": r["a"]})
                    st.last_mid = (r["b"][0][0] + r["a"][0][0]) / 2.0
                    st.mid_hist.append((ts, st.last_mid))
                    books += 1
                elif r.get("k") == "t":
                    st.trades.append({"ts": ts, "p": r["p"], "s": r["s"],
                                      "usd": r["usd"], "side": r["side"]})
                    st.vpin.update(r["usd"], r["side"])
                    trades += 1
        log.info("%s: warmup %d books / %d prints from %s", sym, books, trades, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh", choices=list(VENUES))
    ap.add_argument("--symbols", required=True, help="comma list, e.g. USO,XAG or ALL_TRADEABLE")
    ap.add_argument("--params", default="params/params.json")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--loop-ms", type=int, default=200)
    ap.add_argument("--requote-min-ms", type=int, default=1200,
                    help="min interval between cancel+place on one side (tx budget)")
    ap.add_argument("--max-order-usd", type=float, default=0.0,
                    help="override per-market order size in USD (0 = params.json)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--tox-models", default="", help="override the toxicity model dir")
    ap.add_argument("--tox-allow-unusable", action="store_true",
                    help="load a gate model even when its meta says usable=false "
                         "(experiments only; production is deny-by-default)")
    ap.add_argument("--no-quote-sessions", default="",
                    help="SYMBOL:SESSION pairs to take out of quoting, e.g. "
                         "CRWV:PRE,CRWV:POST,INTC:PRE,INTC:POST")
    ap.add_argument("--warmup", default="", help="dir with recorded merged books/prints to seed buffers")
    ap.add_argument("--max-open-orders", type=int, default=0,
                    help="cap resting orders per symbol (1 = single order in flight)")
    ap.add_argument("--auth-poll", action="store_true",
                    help="poll the account with a signed auth token (fresh data)")
    ap.add_argument("--pad-ticks", type=int, default=0,
                    help="quote this many ticks OUTSIDE the touch (0 = inside policy)")
    ap.add_argument("--spread-mode", choices=["tick", "ratio"], default="tick",
                    help="tick = touch + inside_ticks; ratio = alpha of the venue spread")
    ap.add_argument("--alpha", type=float, default=0.33,
                    help="ratio mode: quote at alpha*venue_spread inside each touch")
    ap.add_argument("--spread-filter-mult", type=float, default=0.0,
                    help="skip quoting when venue spread < mult x its recent median (0=off)")
    ap.add_argument("--inside-ticks", type=int, default=1,
                    help="price improvement inside the spread (0 = sit at the touch)")
    ap.add_argument("--q-max-usd", type=float, default=0.0,
                    help="override per-market inventory cap (0 = params.json)")
    ap.add_argument("--simple-requote", action="store_true",
                    help="cancel_all + replace instead of per-order cancel (SDK 1.0 hides order ids)")
    ap.add_argument("--max-loss-usd", type=float, default=3.0,
                    help="live kill switch: stop and cancel when equity drops by this much")
    ap.add_argument("--tox-log", default="", help="dir for per-print gate decisions (jsonl)")
    ap.add_argument("--order-log", default="", help="dir for order events (jsonl)")
    ap.add_argument("--fill-log", default="", help="dir for inferred fills (position deltas, jsonl)")
    ap.add_argument("--fills-from-venue", action="store_true",
                    help="record fills from the venue's own order history instead of "
                         "inferring them from position deltas.  The position-delta "
                         "method loses every round trip that opens and closes inside "
                         "one poll window (measured: 20% of all fills, 58% on INTC)")
    ap.add_argument("--tox-debug", type=int, default=0,
                    help="dump the first N gate evaluations (features + p) to data/run")
    ap.add_argument("--no-tox", action="store_true", help="disable the toxicity gate (and its imports)")
    ap.add_argument("--tox-gate-ms", type=int, default=1500,
                    help="block quoting this long after a toxic print (0 = gate off)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--profile", default="",
                    help="force the account's latency profile "
                         "(rh-standard / rh-premium / mainnet-standard); "
                         "default = per-venue standard tier")
    a = ap.parse_args()
    global LATENCY_MS
    try:
        P.set_profile_override(a.profile or None)
    except ValueError as e:
        ap.error(str(e))
    LATENCY_MS = P.LATENCY_MS_BY_PROFILE[P.profile_of(a.venue)]["cancel"]
    if a.profile:
        log.warning("latency profile forced to %s (insert %d ms, cancel %d ms) — "
                    "this must match the account's actual tier, or the quotes are "
                    "priced against a latency the venue does not have",
                    a.profile, P.LATENCY_MS_BY_PROFILE[a.profile]["insert"],
                    P.LATENCY_MS_BY_PROFILE[a.profile]["cancel"])

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    cfg = P.load(a.params) if os.path.exists(a.params) else {}
    rest = Rest(a.venue)
    reg = load_registry(a.venue, rest)
    no_quote = parse_no_quote_sessions(a.no_quote_sessions)

    if a.symbols == "ALL_TRADEABLE":
        syms = [k.split(":", 1)[1] for k, v in cfg.items()
                if k.startswith(a.venue + ":") and v.verdict == "TRADEABLE"]
    else:
        syms = [s.strip() for s in a.symbols.split(",") if s.strip()]
    syms = [s for s in syms if s in reg]
    if not syms:
        log.error("no valid symbols; registry has %d, params has %d", len(reg), len(cfg))
        return 2

    states: dict[str, SymbolState] = {}
    sizing_problems: list[str] = []
    for s in syms:
        key = f"{a.venue}:{s}"
        if key in cfg:
            p = cfg[key]
        else:
            m = reg[s]
            p = P.SymbolParams(venue=a.venue, symbol=s, market_id=m.market_id,
                               market_type=m.market_type, price_decimals=m.price_decimals,
                               size_decimals=m.size_decimals, tick_bps=m.tick_bps(),
                               min_quote_usd=m.min_quote_amount, min_base=m.min_base_amount)
        bucket = P.vpin_bucket_usd(reg[s].daily_ntl)
        # quote_pair() sizes the order from p.max_order_usd, so the flag has to be
        # applied to the params -- passing it only to SymbolState left it unused
        # and every quote went out at the params.json size (12.0) instead.
        if a.max_order_usd:
            p.max_order_usd = a.max_order_usd
        if a.q_max_usd:
            p.q_max_usd = a.q_max_usd
        # Startup check: a sizing configuration the venue cannot execute is a
        # misconfiguration, not a market condition.  Fail loudly instead of
        # discovering it as a live rejection (Lighter 21706 / GRVT 2066).
        ref_px = reg[s].last_price or 0.0
        for problem in P.validate_sizing(p, ref_px):
            log.error("%s: %s", s, problem)
            sizing_problems.append(f"{s}: {problem}")
        st = SymbolState(p, p.max_order_usd, dry=not a.live, vpin_bucket_usd=bucket)
        st.no_quote_sessions = no_quote.get(s, set())
        if st.no_quote_sessions:
            log.warning("%s: quoting disabled in %s", s, sorted(st.no_quote_sessions))
        st.tox_dir_override = a.tox_models or None
        st.no_tox = a.no_tox
        st.tox_allow_unusable = a.tox_allow_unusable
        st.load_models(a.artifacts)
        log.info("%s: vpin bucket $%.0f (24h ntl $%.0f)", s, bucket, reg[s].daily_ntl)
        states[s] = st

    if sizing_problems:
        for msg in sizing_problems:
            log.error("sizing config: %s", msg)
        if a.live:
            # Going live with a configuration the venue cannot execute turns a
            # misconfiguration into a live rejection (and possibly a position
            # the bot cannot shrink).  Refuse to start.
            log.critical("refusing to start live with %d sizing problem(s)", len(sizing_problems))
            return 2
        log.warning("dry-run continues with %d sizing problem(s)", len(sizing_problems))

    # the SDK's SignerClient creates an aiohttp session in __init__, which needs a running
    # event loop; build it inside run() and hand it to the maker then.
    signer = None
    by_id = {states[s].p.market_id: s for s in states}
    mm = MarketMaker(a, states, None, by_id)

    log.info("mode=%s venue=%s symbols=%s loop=%dms latency_model=%dms",
             "LIVE" if a.live else "DRY-RUN", a.venue, list(states), a.loop_ms, LATENCY_MS)

    if a.warmup:
        load_warmup(states, a.warmup, a.venue)
    for d in (a.tox_log, a.order_log, a.fill_log):
        if d:
            os.makedirs(d, exist_ok=True)

    account_index = parse_account_index(os.environ.get("LIGHTER_ACCOUNT_INDEX"))
    if a.live and account_index is None:
        log.error("LIGHTER_ACCOUNT_INDEX is not set: live needs it to poll inventory; "
                  "refusing to run blind")
        return 2
    rest_base = VENUES[a.venue]["rest"]

    auth_holder = {"token": None, "minted": 0.0}
    fill_poll_tick = [0]

    # The venue fill source needs a signed auth token, which the account poll
    # only mints when --auth-poll is on.  Asking for the venue's fill records
    # implies it.
    collector = None
    if a.fills_from_venue:
        if not a.live:
            log.error("--fills-from-venue needs --live (it reads the account's orders)")
            return 2
        if not a.fill_log:
            log.error("--fills-from-venue needs --fill-log")
            return 2
        a.auth_poll = True
        collector = FC.FillCollector(a.venue, a.fill_log, Rest(a.venue), account_index)
        log.info("fill source: venue order history (position-delta inference disabled)")

    def _mint_auth() -> None:
        if not (a.live and a.auth_poll and signer is not None):
            return
        try:
            tok, err = signer.client.create_auth_token_with_expiry()
            if err:
                log.warning("auth token error: %s", err)
                return
            auth_holder["token"] = tok
            auth_holder["minted"] = time.time()
            log.info("auth token refreshed (len=%d)", len(tok))
        except Exception:
            log.exception("auth token mint failed")

    async def account_loop() -> None:
        """Live inventory/equity from the venue, plus the loss kill switch."""
        nonlocal start_eq
        backoff = 1.5 if a.auth_poll else 3.0
        log.info("account loop started (auth=%s)", bool(a.auth_poll))
        while True:
            if a.auth_poll and time.time() - auth_holder["minted"] > 480:
                await asyncio.to_thread(_mint_auth)
            try:
                snap = await asyncio.to_thread(fetch_account, rest_base, account_index,
                                               auth_holder["token"])
                backoff = 1.5 if a.auth_poll else 3.0
            except Exception as e:
                log.warning("account poll failed: %s (backoff %.1fs)", e, min(backoff * 1.5, 30.0))
                backoff = min(backoff * 1.5, 30.0)
                await asyncio.sleep(backoff)
                continue

            for sym, st in states.items():
                new_inv = snap["positions"].get(st.p.market_id, 0.0)
                if abs(new_inv - st.inv) > 1e-12:
                    delta = new_inv - st.inv
                    st.stats["vol_base"] += abs(delta)
                    st.stats["fill_events"] += 1
                    if a.fill_log and not a.fills_from_venue:
                        try:
                            os.makedirs(a.fill_log, exist_ok=True)
                            rec = {"ts": int(time.time() * 1000),
                                   "venue": str(st.p.venue), "symbol": str(st.p.symbol),
                                   "delta": float(delta), "inv_after": float(new_inv),
                                   "mid": float(st.last_mid or 0.0),
                                   "source": "position_delta"}
                            with open(os.path.join(a.fill_log, f"{st.p.venue}.jsonl"), "a") as fh:
                                fh.write(json.dumps(rec) + "\n")
                        except Exception:
                            log.exception("fill log write failed")
                st.inv = new_inv
                st.equity = snap["equity"]

            # The venue's own order history is the authoritative fill record; the
            # position-delta method above cannot see a round trip that opened and
            # closed inside this poll window.  It is polled every OTHER iteration:
            # at the account cadence (1.5 s) the two calls together rate-limited the
            # RH endpoint (6 x HTTP 429 in a 5-minute leg), and a fill 3 s late is
            # still a fill the collector dedupes, while the inventory read must stay
            # fresh because the box is enforced against it.
            poll_fills = collector is not None and auth_holder["token"] and (
                fill_poll_tick[0] % 2 == 0)
            fill_poll_tick[0] += 1
            if poll_fills:
                try:
                    mids = {s: st.last_mid or 0.0 for s, st in states.items()}
                    new_fills = await asyncio.to_thread(collector.poll,
                                                        auth_holder["token"], mids)
                    if new_fills:
                        log.info("venue fills: %d new (%d total)",
                                 len(new_fills), collector.n_fills)
                except Exception as e:
                    log.warning("fill collector failed: %s", e)

            mm.live_equity = snap["equity"]
            mm.live_available = snap["available"]
            mm.live_orders = snap.get("orders", 0)
            if start_eq is None:
                start_eq = snap["equity"]
                log.info("live equity start %.4f USDC", start_eq)
            if a.max_loss_usd and snap["equity"] < start_eq - a.max_loss_usd:
                log.critical("KILL SWITCH: equity %.4f < start %.4f - %.4f; flattening",
                             snap["equity"], start_eq, a.max_loss_usd)
                mm.killed = True
                for st in states.values():
                    try:
                        await self_kill(st)
                        await mm.close_position(st)
                    except Exception:
                        log.exception("flatten failed")
                break
            await asyncio.sleep(backoff)

    async def self_kill(st):
        try:
            await signer.cancel_all(st.p.market_id)
        except Exception:
            log.exception("cancel_all failed")
        st.orders.clear()

    start_eq = None
    async def run() -> None:
        nonlocal signer
        signer = build_signer(a.venue, VENUES[a.venue]["rest"], a.live)
        mm.signer = signer
        if a.live:
            # clear any order left behind by a previous process before quoting
            for st0 in states.values():
                try:
                    await signer.cancel_all(st0.p.market_id)
                except Exception:
                    log.warning("%s: startup cancel_all failed", st0.p.symbol)
        task = asyncio.create_task(
            stream(a.venue, by_id.keys(), mm.on_book, mm.on_trade, stop_after_s=a.minutes * 60))
        if a.live and a.auth_poll:
            _mint_auth()
        acct = (asyncio.create_task(account_loop())
                if a.live and account_index is not None else None)
        while not task.done() and not mm.killed:
            await asyncio.sleep(15)
            for s, st in states.items():
                mid = st.last_mid
                eq = st.cash + st.inv * mid
                elapsed = max(int(time.time() * 1000) - st.created_ms, 1)
                cut = st.tox_blocked_ms / elapsed
                log.info("[pnl] %-9s inv=%+.4f acct_eq=%+.4f ord=%d cut=%.1f%% tox=%d/%d stats=%s",
                         s, st.inv, mm.live_equity, mm.live_orders, 100 * cut,
                         st.stats.get("tox_triggers", 0), st.stats.get("tox_checks", 0),
                         dict(st.stats))
        if mm.killed:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if acct:
            acct.cancel()
        if a.live and signer is not None:
            for st in states.values():
                try:
                    await signer.cancel_all(st.p.market_id)
                except Exception:
                    log.exception("shutdown cancel_all failed")
                try:
                    await mm.close_position(st)
                except Exception:
                    log.exception("shutdown close_position failed")

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        out = os.path.join("data", "run")
        os.makedirs(out, exist_ok=True)
        summary = {}
        for s, st in states.items():
            elapsed = max(int(time.time() * 1000) - st.created_ms, 1)
            summary[s] = {"inv": st.inv, "cash": st.cash, "mid": st.last_mid,
                          "equity": st.cash + st.inv * st.last_mid, "stats": dict(st.stats),
                          "params": st.p.symbol,
                          "cut_ratio": round(st.tox_blocked_ms / elapsed, 4),
                          "blocked_ms": st.tox_blocked_ms, "elapsed_ms": elapsed,
                          "tox_triggers": st.stats.get("tox_triggers", 0),
                          "tox_checks": st.stats.get("tox_checks", 0),
                          "tox_gate_ms": a.tox_gate_ms}
        ev_path = os.path.join(out, f"tox_events_{a.venue}_{int(time.time())}.jsonl")
        with open(ev_path, "w", encoding="utf-8") as fh:
            for s, st in states.items():
                for ev in st.tox_events[:20000]:
                    fh.write(json.dumps(ev) + "\n")
        path = os.path.join(out, f"{a.venue}_{int(time.time())}.json")
        json.dump(summary, open(path, "w", encoding="utf-8"), indent=2)
        log.info("summary -> %s", path)
        log.info("tox events -> %s", ev_path)
        for s, row in summary.items():
            log.info("%-9s equity=%+.4f fills=%d/%d steps=%d tox=%d/%d cut=%.1f%%",
                     s, row["equity"],
                     row["stats"].get("fill_buy", 0), row["stats"].get("fill_sell", 0),
                     row["stats"].get("steps", 0), row["tox_triggers"], row["tox_checks"],
                     100 * row["cut_ratio"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
