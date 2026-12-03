"""Causal per-symbol feature builder for Lighter L2 + prints.

Contract (same as the repo's audit rules, OMP_INSPECTOR_01):
  * a feature at time t may only use data with ts <= t
  * a label at time t may only use data with ts > t
  * no bfill, no centred windows, no future rows

Sampling grid: every `grid_ms` (default 250 ms) because Lighter books update at
event rate, not clock rate, and per-second sampling throws away the decision
granularity that matters at a sub-second cancel delay.

Labels are DIRECTION-SPLIT on purpose. The repo's SNDK model used
`|future_ret| > 5bps`, which cannot tell a buyer-side sweep from a seller-side one,
yet the live loop consumed it as P(toxic_down) vs P(toxic_up). Here:

    y_up   = 1 if max mid over (t, t+H]  >=  mid(t) + k_bps
    y_down = 1 if min mid over (t, t+H]  <=  mid(t) - k_bps

`fut_ret_bps` (markout at t+H) is kept for backtest attribution, never as a feature.

CLI:
  uv run --with pandas --with numpy python 05_lighter_mm/features.py \
      --venue rh --symbol USO --horizon-s 5 --k-bps 1.5
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

try:  # training path only; the live loop imports this module without pandas
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import regime as regime_mod  # noqa: E402
import book_replay as BR  # noqa: E402
from book_replay import book_files, iter_books  # noqa: E402

EPS = 1e-9


# --------------------------------------------------------------------------- IO
BOOK_COLUMNS = ["ts", "bb", "bsz", "ba", "asz", "bid5", "ask5", "bid5px", "ask5px"]


def frames_from_books(books) -> pd.DataFrame:
    """Top-of-book frame from (ts, b, a) triples — replay rows or parquet columns.

    Same columns and same dedup as the JSONL path, so a caller cannot tell which
    source produced the frame.
    """
    rows = []
    for ts, b, a in books:
        rows.append(top_of_book_row(ts, b, a))
    return frames_from_rows(rows)


def top_of_book_row(ts, b, a) -> tuple:
    """One BOOK_COLUMNS row from a replayed book."""
    return (int(ts), b[0][0], b[0][1], a[0][0], a[0][1],
            sum(p * s for p, s in b[:5]), sum(p * s for p, s in a[:5]),
            b[min(4, len(b) - 1)][0], a[min(4, len(a) - 1)][0])


def frames_from_rows(rows: list[tuple]) -> pd.DataFrame:
    """Sort/dedup a list of BOOK_COLUMNS rows (the frame every consumer gets)."""
    df = pd.DataFrame(rows, columns=BOOK_COLUMNS)
    if not df.empty:
        df.sort_values("ts", inplace=True, kind="mergesort")
        df.drop_duplicates(subset=["ts"], inplace=True, keep="last")
        df.reset_index(drop=True, inplace=True)
    return df


def load_recording(root: str, venue: str, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top-of-book + trades for one market, from parquet if the tree has it.

    scripts/build_live_dataset.py writes books_<venue>_<sym>.parquet (ts, b, a —
    the replay rows) and trades_<venue>_<sym>.parquet next to the tape.  A caller
    pointed at that directory reads one columnar file per symbol instead of
    replaying every JSONL frame and gets the same frames as the recording path.
    """
    bpath, tpath = BR.parquet_frames(root, venue, symbol)
    if bpath:
        bdf = pd.read_parquet(bpath, columns=BOOK_COLUMNS)
        if tpath and os.path.exists(tpath):
            tdf = pd.read_parquet(tpath, columns=["ts", "px", "sz", "usd", "side"])
        else:
            tdf = pd.DataFrame(columns=["ts", "px", "sz", "usd", "side"])
        return bdf, tdf
    d = os.path.join(root, venue, symbol.replace("/", "_"))
    books = []
    for r in iter_books(book_files(root, venue, symbol)):
        b, a = r["b"], r["a"]
        books.append((r["ts"], b[0][0], b[0][1], a[0][0], a[0][1],
                      sum(p * s for p, s in b[:5]), sum(p * s for p, s in a[:5]),
                      b[min(4, len(b) - 1)][0], a[min(4, len(a) - 1)][0]))
    trades = []
    for f in sorted(glob.glob(os.path.join(d, "trades-*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            trades.append((r["ts"], r["p"], r["s"], r["usd"], r["side"]))
    bdf = pd.DataFrame(books, columns=BOOK_COLUMNS)
    tdf = pd.DataFrame(trades, columns=["ts", "px", "sz", "usd", "side"])
    # books collapse to one row per stamp (the frame is indexed by ts); trades do
    # NOT: several prints can share a millisecond, and dropping them halves the
    # recorded flow (rh:CRWV 5,525 -> 2,749 prints), which understates every
    # trade-count feature and every markout sample built from this frame
    if not bdf.empty:
        bdf.sort_values("ts", inplace=True, kind="mergesort")
        bdf.drop_duplicates(subset=["ts"], inplace=True, keep="last")
        bdf.reset_index(drop=True, inplace=True)
    if not tdf.empty:
        tdf.sort_values("ts", inplace=True, kind="mergesort")
        tdf.drop_duplicates(inplace=True, keep="last")
        tdf.reset_index(drop=True, inplace=True)
    return bdf, tdf


# ------------------------------------------------------------------ feature math
def _ofi(tdf: pd.DataFrame, grid_ts: np.ndarray, window_ms: int) -> np.ndarray:
    """Taker-flow imbalance over (t-window, t], as-of t. Vectorised, strictly past."""
    if tdf.empty:
        return np.zeros(len(grid_ts))
    ts = tdf["ts"].to_numpy()
    signed = np.where(tdf["side"].to_numpy() == "buy", 1.0, -1.0) * tdf["usd"].to_numpy()
    csum = np.concatenate([[0.0], np.cumsum(signed)])
    lo = np.searchsorted(ts, grid_ts - window_ms, side="right")
    hi = np.searchsorted(ts, grid_ts, side="right")
    flow = csum[hi] - csum[lo]
    gross_csum = np.concatenate([[0.0], np.cumsum(tdf["usd"].to_numpy())])
    gross = gross_csum[hi] - gross_csum[lo]
    return flow / (gross + EPS)


def _counts(tdf: pd.DataFrame, grid_ts: np.ndarray, window_ms: int) -> np.ndarray:
    if tdf.empty:
        return np.zeros(len(grid_ts))
    ts = tdf["ts"].to_numpy()
    lo = np.searchsorted(ts, grid_ts - window_ms, side="right")
    hi = np.searchsorted(ts, grid_ts, side="right")
    return (hi - lo).astype(float)


def _realized_vol(book: pd.DataFrame, grid_ts: np.ndarray, window_ms: int) -> np.ndarray:
    """Std of mid log-returns over the window, computed on book updates (past only)."""
    if len(book) < 3:
        return np.zeros(len(grid_ts))
    ts = book["ts"].to_numpy()
    mid = ((book["bb"] + book["ba"]) / 2.0).to_numpy()
    r = np.diff(np.log(np.maximum(mid, EPS)))
    r_ts = ts[1:]
    c1 = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    lo = np.searchsorted(r_ts, grid_ts - window_ms, side="right")
    hi = np.searchsorted(r_ts, grid_ts, side="right")
    n = (hi - lo).astype(float)
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    var = np.where(n > 2, (s2 - s1 * s1 / np.maximum(n, 1)) / np.maximum(n - 1, 1), 0.0)
    return np.sqrt(np.maximum(var, 0.0)) * 1e4


def build(bdf, tdf, symbol: str,
          grid_ms: int = 0, horizon_s: float = 5.0, k_bps: float = 1.5,
          k_mode: str = "fixed", target_pos_rate: float = 0.10,
          tick_bps: float = 0.0):
    if pd is None:
        raise RuntimeError("build() needs pandas: uv run --with pandas --with numpy ...")
    if bdf.empty:
        return pd.DataFrame()
    t0, t1 = int(bdf["ts"].iloc[0]), int(bdf["ts"].iloc[-1])
    # Sample on book events by default. A fixed time grid on a sparse book repeats
    # the same state for many consecutive rows while the label is decided by the
    # next update -> the model can predict the label from "row is a duplicate",
    # which is pure leakage (observed: AUC 0.98 on 10 minutes of USO data).
    if grid_ms and grid_ms > 0:
        grid_ts = np.arange(t0, t1 + 1, grid_ms, dtype=np.int64)
        g = pd.DataFrame({"ts": grid_ts})
    else:
        g = bdf[["ts"]].copy()
        grid_ts = g["ts"].to_numpy()
    # as-of join: for each grid point take the last book with ts <= grid ts
    g = pd.merge_asof(g, bdf, on="ts", direction="backward", allow_exact_matches=True)
    g = g.dropna(subset=["bb", "ba"]).reset_index(drop=True)
    if g.empty:
        return g

    mid = (g["bb"] + g["ba"]) / 2.0
    g["mid"] = mid
    g["spread_bps"] = (g["ba"] - g["bb"]) / mid * 1e4
    micro = (g["bb"] * g["asz"] + g["ba"] * g["bsz"]) / (g["bsz"] + g["asz"] + EPS)
    g["micro_dev_bps"] = (micro - mid) / mid * 1e4
    g["obi_top1"] = (g["bsz"] - g["asz"]) / (g["bsz"] + g["asz"] + EPS)
    g["obi_top5"] = (g["bid5"] - g["ask5"]) / (g["bid5"] + g["ask5"] + EPS)
    g["log_depth_ratio"] = np.log((g["bid5"] + 1.0) / (g["ask5"] + 1.0))
    g["depth_usd_min"] = np.minimum(g["bid5"], g["ask5"])
    # book slope: bps from touch to 5th level per side
    g["slope_bid_bps"] = (mid - g["bid5px"]) / mid * 1e4
    g["slope_ask_bps"] = (g["ask5px"] - mid) / mid * 1e4
    g["slope_asym"] = g["slope_ask_bps"] - g["slope_bid_bps"]

    ts_arr = g["ts"].to_numpy()
    g["ofi_1s"] = _ofi(tdf, ts_arr, 1000)
    g["ofi_5s"] = _ofi(tdf, ts_arr, 5000)
    g["ofi_30s"] = _ofi(tdf, ts_arr, 30_000)
    g["n_trades_1s"] = _counts(tdf, ts_arr, 1000)
    g["n_trades_5s"] = _counts(tdf, ts_arr, 5000)
    g["rv_15s_bps"] = _realized_vol(g, ts_arr, 15_000)

    # returns strictly from past mids: mid[t] / mid[t-w] - 1 (time based, so it also
    # works when rows are book events rather than a fixed grid)
    mv0 = mid.to_numpy()
    for w in (1000, 5000, 30_000):
        idx = np.searchsorted(ts_arr, ts_arr - w, side="right") - 1
        past = np.where(idx >= 0, mv0[np.maximum(idx, 0)], np.nan)
        g[f"ret_{w // 1000}s_bps"] = (mv0 / past - 1.0) * 1e4

    # time since last print
    if not tdf.empty:
        tts = tdf["ts"].to_numpy()
        idx = np.searchsorted(tts, ts_arr, side="right") - 1
        last = np.where(idx >= 0, tts[np.maximum(idx, 0)], ts_arr[0])
        g["since_trade_ms"] = np.clip(ts_arr - last, 0, 120_000)
    else:
        g["since_trade_ms"] = 120_000.0

    # session regime (equity vs 24/7). Encoded as ordinal + one-hot for the model.
    sessions = np.array([regime_mod.session_of(int(t), symbol).name for t in ts_arr])
    g["session"] = sessions
    for name in regime_mod.SESSIONS:
        g[f"sess_{name}"] = (sessions == name).astype(np.int8)

    # ---- labels: future window (t, t+H], never mixed into features
    H = int(horizon_s * 1000)
    ts_ = g["ts"].to_numpy()
    mv = mid.to_numpy()
    n = len(ts_)
    fmax = np.full(n, np.nan)
    fmin = np.full(n, np.nan)
    fwd_mid = np.full(n, np.nan)
    for i in range(n):
        end = int(np.searchsorted(ts_, ts_[i] + H, side="right"))
        if end <= i + 1:
            continue
        win = mv[i + 1:end]
        fmax[i] = win.max()
        fmin[i] = win.min()
        fwd_mid[i] = mv[end - 1]
    g["fmax_bps"] = (fmax / mv - 1.0) * 1e4
    g["fmin_bps"] = (fmin / mv - 1.0) * 1e4
    g["fut_ret_bps"] = (fwd_mid / mv - 1.0) * 1e4
    warm_ms = 60_000
    g = g[g["ts"] >= t0 + warm_ms]
    g = g[g["fut_ret_bps"].notna()].reset_index(drop=True)
    if k_mode == "rate" and len(g):
        # Both sides get the same k: the larger of the two (1-r) quantiles makes
        # the realized positive rate at most r on each side. Never below the tick
        # floor, otherwise a single tick move is the label.
        r = min(max(float(target_pos_rate), 0.001), 0.50)
        up_q = float(np.nanquantile(g["fmax_bps"].to_numpy(), 1.0 - r))
        dn_q = float(np.nanquantile(-g["fmin_bps"].to_numpy(), 1.0 - r))
        k_bps = round(max(up_q, dn_q, 1.5 * tick_bps, 1e-9), 4)
    g["y_up"] = (g["fmax_bps"] >= k_bps).astype(np.int8)
    g["y_down"] = (g["fmin_bps"] <= -k_bps).astype(np.int8)
    g.attrs["k_bps"] = k_bps
    return g


FEATURES = [
    "spread_bps", "micro_dev_bps", "obi_top1", "obi_top5", "log_depth_ratio",
    "depth_usd_min", "slope_bid_bps", "slope_ask_bps", "slope_asym",
    "ofi_1s", "ofi_5s", "ofi_30s", "n_trades_1s", "n_trades_5s",
    "rv_15s_bps", "ret_1s_bps", "ret_5s_bps", "ret_30s_bps", "since_trade_ms",
] + [f"sess_{n}" for n in regime_mod.SESSIONS]

LABELS = ["y_up", "y_down"]


def load_dataset(root: str, venue: str, symbol: str, **kw) -> pd.DataFrame:
    bdf, tdf = load_recording(root, venue, symbol)
    return build_dataset(bdf, tdf, symbol, **kw)


def build_dataset(bdf, tdf, symbol: str, **kw) -> pd.DataFrame:
    """The same dataset load_dataset builds, from an already-loaded recording.

    A caller that needs the raw frames as well (the toxicity events) would
    otherwise parse the recording twice: the JSONL parse is the expensive part
    of a symbol, so a second pass over it dominates the run.
    """
    if bdf.empty:
        for k in ("tick", "k_mode", "target_pos_rate"):
            kw.pop(k, None)
        return build(bdf, tdf, symbol, **kw)
    # k must clear the venue's price grid, otherwise a single tick move trips the
    # label and the positive rate saturates near 1.0 (observed on INTC: 1 tick =
    # 1.9 bps > k=1.5).
    mid = float(bdf["bb"].iloc[-1] + bdf["ba"].iloc[-1]) / 2.0
    tick = _infer_tick(bdf, kw.pop("tick", None))
    tick_bps = tick / mid * 1e4 if mid else 0.0
    k_mode = kw.pop("k_mode", "fixed")
    target_pos_rate = float(kw.pop("target_pos_rate", 0.10))
    want = float(kw.get("k_bps", 0.0))
    kw["tick_bps"] = tick_bps
    if k_mode == "rate":
        # The caller wants a chosen label frequency; build() picks k from the
        # realized move distribution and still honours the tick floor.
        kw["k_bps"] = 0.0
        kw["k_mode"] = "rate"
        kw["target_pos_rate"] = target_pos_rate
    else:
        kw["k_mode"] = "fixed"
        if want <= 0:
            # "auto": a move must be worth at least three grid steps to count as
            # toxic. Below that the label fires on ordinary tick noise and
            # saturates (observed: base rate 0.92 on XAG with k=1.5 bps while one
            # tick is 2.5 bps).
            kw["k_bps"] = round(max(3.0 * tick_bps, 3.0), 3)
        else:
            kw["k_bps"] = max(want, 1.5 * tick_bps)
    out = build(bdf, tdf, symbol, **kw)
    out.attrs["k_bps"] = float(getattr(out, "attrs", {}).get("k_bps", kw["k_bps"]))
    out.attrs["tick_bps"] = tick_bps
    return out


def _infer_tick(bdf, tick: float | None = None) -> float:
    """Venue tick: explicit when known, else a gap that actually recurs.

    The old heuristic was the single smallest gap over the whole tape. One
    anomalous quote (a 0.001 improvement on a 0.01 grid) then shrinks the tick
    and understates k, which saturates the label. Requiring the gap to appear at
    least three times makes the estimate robust to a stray print.
    """
    if tick and tick > 0:
        return float(tick)
    prices = sorted(set(round(float(x), 8) for x in bdf["bb"].tolist()))
    gaps = [round(b - a, 8) for a, b in zip(prices, prices[1:]) if b > a]
    if not gaps:
        return 0.01
    from collections import Counter
    counts = Counter(gaps)
    repeated = [g for g, c in counts.items() if c >= 3]
    return float(min(repeated)) if repeated else float(min(gaps))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--grid-ms", type=int, default=0, help="0 = sample on book events (default)")
    ap.add_argument("--horizon-s", type=float, default=5.0)
    ap.add_argument("--k-bps", type=float, default=0.0, help="0 = auto (>= 3 ticks)")
    a = ap.parse_args()

    df = load_dataset(a.root, a.venue, a.symbol, grid_ms=a.grid_ms, horizon_s=a.horizon_s, k_bps=a.k_bps)
    eff_k = float(df.attrs.get("k_bps", a.k_bps)) if hasattr(df, "attrs") else a.k_bps
    if df.empty:
        print("[features] no data")
        return 2
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.venue}_{a.symbol.replace('/', '_')}.parquet")
    df.to_parquet(path, index=False)
    span_h = (df["ts"].iloc[-1] - df["ts"].iloc[0]) / 3.6e6
    print(f"[features] {a.venue}/{a.symbol} rows={len(df)} span={span_h:.2f}h "
          f"k_bps={eff_k} y_up={df['y_up'].mean():.3f} y_down={df['y_down'].mean():.3f} "
          f"spread_med={df['spread_bps'].median():.2f}bps -> {path}")
    print(df.groupby("session").agg(n=("ts", "size"), up=("y_up", "mean"), down=("y_down", "mean"),
                                    spr=("spread_bps", "median")).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def live_features(symbol: str, ts_ms: int, book_hist: list[dict], trade_hist: list[dict]) -> dict:
    """One feature row from live buffers, identical columns to build().

    book_hist: [{'ts','b':[[p,s]..],'a':[[p,s]..]}] most recent last
    trade_hist: [{'ts','p','s','usd','side'}] most recent last
    """
    if not book_hist:
        return {}
    b = book_hist[-1]
    bids = b["b"]
    asks = b["a"]
    if not bids or not asks:
        return {}
    bb, bsz = bids[0]
    ba, asz = asks[0]
    mid = (bb + ba) / 2.0
    bid5 = sum(p * s for p, s in bids[:5])
    ask5 = sum(p * s for p, s in asks[:5])
    micro = (bb * asz + ba * bsz) / (bsz + asz + EPS)
    row = {
        "spread_bps": (ba - bb) / mid * 1e4,
        "micro_dev_bps": (micro - mid) / mid * 1e4,
        "obi_top1": (bsz - asz) / (bsz + asz + EPS),
        "obi_top5": (bid5 - ask5) / (bid5 + ask5 + EPS),
        "log_depth_ratio": float(np.log((bid5 + 1.0) / (ask5 + 1.0))),
        "depth_usd_min": min(bid5, ask5),
        "slope_bid_bps": (mid - bids[min(4, len(bids) - 1)][0]) / mid * 1e4,
        "slope_ask_bps": (asks[min(4, len(asks) - 1)][0] - mid) / mid * 1e4,
    }
    row["slope_asym"] = row["slope_ask_bps"] - row["slope_bid_bps"]

    tts = np.array([t["ts"] for t in trade_hist], dtype=np.int64) if trade_hist else np.array([], dtype=np.int64)
    for w, name in ((1000, "ofi_1s"), (5000, "ofi_5s"), (30000, "ofi_30s")):
        if len(tts) == 0:
            row[name] = 0.0
            continue
        m = tts > ts_ms - w
        sel = [t for t, keep in zip(trade_hist, m) if keep]
        gross = sum(t["usd"] for t in sel)
        net = sum(t["usd"] * (1 if t["side"] == "buy" else -1) for t in sel)
        row[name] = net / (gross + EPS)
    for w, name in ((1000, "n_trades_1s"), (5000, "n_trades_5s")):
        if len(tts) == 0:
            row[name] = 0.0
        else:
            row[name] = float(np.sum(tts > ts_ms - w))

    # realized vol on the book buffer (15 s)
    mids = np.array([(x["b"][0][0] + x["a"][0][0]) / 2.0 for x in book_hist if x["b"] and x["a"]])
    bts = np.array([x["ts"] for x in book_hist if x["b"] and x["a"]], dtype=np.int64)
    if len(mids) > 3:
        keep = bts > ts_ms - 15000
        mm = mids[keep]
        if len(mm) > 3:
            r = np.diff(np.log(np.maximum(mm, EPS)))
            row["rv_15s_bps"] = float(np.std(r) * 1e4)
        else:
            row["rv_15s_bps"] = 0.0
    else:
        row["rv_15s_bps"] = 0.0

    for w in (1000, 5000, 30000):
        target = ts_ms - w
        past = [m for t, m in zip(bts, mids) if t <= target]
        row[f"ret_{w // 1000}s_bps"] = (mid / past[-1] - 1.0) * 1e4 if past else 0.0

    if trade_hist:
        row["since_trade_ms"] = float(min(120000, max(0, ts_ms - trade_hist[-1]["ts"])))
    else:
        row["since_trade_ms"] = 120000.0

    sess = regime_mod.session_of(ts_ms, symbol).name
    for name in regime_mod.SESSIONS:
        row[f"sess_{name}"] = 1.0 if name == sess else 0.0
    row["session"] = sess
    return row
