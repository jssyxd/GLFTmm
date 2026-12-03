"""Re-labels a touch fill by its own markout, and measures the queue.

Two questions, one tape:

* **toxicity** - if a maker rests at the touch now, does the fill pay? The
  label is the markout of that hypothetical fill five seconds later, not the
  direction of the mid. A model trained on the direction answers a different
  question, which is why its precision at the strict threshold was 0.125.
* **queue** - when a fill finally reaches a resting order, how much of the
  queue ahead of it had already been consumed? A fill at the front and a fill
  at the back are different events, and only the first is worth having.

The toxicity model uses the book-only features, so the live loop can compute
it from the book stream alone.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "/opt/grvt-mm/GLFTmm/05_lighter_mm")

import features as F  # noqa: E402
import toxicity as T  # noqa: E402
from gbdt import StumpBooster  # noqa: E402
from trainer import auc  # noqa: E402

BOOK_FEATURES = [
    "bk_ofi_1s", "bk_ofi_5s", "bk_ofi_30s",
    "sig_park_15s", "sig_gk_15s", "sig_gk_60s",
    "spread_bps", "obi_top1", "obi_top5", "log_depth_ratio5",
    "rv_15s", "ret_1s", "ret_5s", "ret_30s",
]


def load(root: str, venue: str, symbol: str):
    return F.load_recording(root, venue, symbol)


def tox_report(bdf, tdf, horizon_ms: int, k_bps: float) -> dict:
    q = bdf["ts"].to_numpy()
    g, aux = T._features_frame(bdf, tdf, q)
    bts, bmid, i0 = aux["bts"], aux["bmid"], aux["i0"]
    ok = i0 >= 0
    mid0 = bmid[np.maximum(i0, 0)]
    j = np.searchsorted(bts, q + horizon_ms, side="left")
    ok &= j < len(bts)
    mid_h = bmid[np.minimum(j, len(bts) - 1)]

    out = {}
    for side, edge in (
        ("bid", mid_h - bdf["bb"].to_numpy()[np.maximum(i0, 0)]),
        ("ask", bdf["ba"].to_numpy()[np.maximum(i0, 0)] - mid_h),
    ):
        markout = edge / np.maximum(mid0, 1e-9) * 1e4
        y = ((markout < -k_bps) & ok).astype(float)
        X = g[BOOK_FEATURES].to_numpy()
        keep = ok
        X, y = X[keep], y[keep]
        split = int(len(y) * 0.7)
        booster = StumpBooster(n_rounds=200).fit(
            X[:split], y[:split], X[split:], y[split:], BOOK_FEATURES
        )
        p = booster.predict_proba(X[split:])
        # The gate is a ranking: the top decile is what it refuses.
        order = np.argsort(-p)
        top = order[: max(1, len(p) // 10)]
        out[side] = {
            "n": int(len(y)),
            "base_rate": round(float(y[split:].mean()), 4),
            "auc": round(auc(y[split:], p), 4),
            "top_decile_toxic": round(float(y[split:][top].mean()), 4),
            "all_toxic": round(float(y[split:].mean()), 4),
        }
    return out


def queue_report(bdf, tdf, horizon_ms: int) -> list[dict]:
    """Markout of a fill by how much of the initial queue had been eaten."""
    bts = bdf["ts"].to_numpy()
    bb = bdf["bb"].to_numpy(float)
    ba = bdf["ba"].to_numpy(float)
    bsz = bdf["bsz"].to_numpy(float)
    asz = bdf["asz"].to_numpy(float)
    mid = (bb + ba) / 2.0

    def mid_at(t: int):
        i = np.searchsorted(bts, t, side="right") - 1
        return mid[i] if 0 <= i < len(mid) else np.nan

    buckets = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]
    acc = {b: [] for b in buckets}
    # One episode per (side, price): the resting size at placement, then the
    # prints that hit it until the touch moves.
    episode = {"bid": None, "ask": None}
    px = tdf["px"].to_numpy(float)
    sz = tdf["sz"].to_numpy(float)
    side = tdf["side"].to_numpy()
    ts = tdf["ts"].to_numpy()

    for i in range(len(ts)):
        t = ts[i]
        b = np.searchsorted(bts, t, side="right") - 1
        if b < 0:
            continue
        if side[i] == "sell":
            key, price, queue0 = "bid", bb[b], bsz[b]
        else:
            key, price, queue0 = "ask", ba[b], asz[b]
        ep = episode[key]
        if ep is None or ep["price"] != price:
            ep = {"price": price, "queue0": queue0, "consumed": 0.0}
            episode[key] = ep
        frac = ep["consumed"] / max(ep["queue0"], 1e-9)
        earned = (mid_at(t + horizon_ms) - price) if key == "bid" else (price - mid_at(t + horizon_ms))
        m0 = (bb[b] + ba[b]) / 2.0
        if m0 > 0 and np.isfinite(earned):
            for lo, hi in buckets:
                if lo <= frac < hi:
                    acc[(lo, hi)].append(earned / m0 * 1e4)
                    break
        ep["consumed"] += sz[i]

    rows = []
    for (lo, hi), vals in acc.items():
        if not vals:
            continue
        rows.append({
            "bucket": f"{int(lo * 100)}-{int(hi * 100)}%",
            "prints": len(vals),
            "markout_bps": round(float(np.median(vals)), 2),
            "mean_bps": round(float(np.mean(vals)), 2),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/train_slice")
    ap.add_argument("--venue", default="grvt")
    ap.add_argument("--symbol", default="SOXL_USDT_Perp")
    ap.add_argument("--horizon-ms", type=int, default=5000)
    ap.add_argument("--k-bps", type=float, default=2.0)
    ap.add_argument("--mode", default="both", choices=["tox", "queue", "both"])
    a = ap.parse_args()

    bdf, tdf = load(a.root, a.venue, a.symbol)
    if bdf.empty:
        print(json.dumps({"error": "no books"}))
        return
    out = {"symbol": a.symbol, "books": int(len(bdf)), "trades": int(len(tdf))}
    if a.mode in ("tox", "both"):
        out["toxicity"] = tox_report(bdf, tdf, a.horizon_ms, a.k_bps)
    if a.mode in ("queue", "both"):
        out["queue"] = queue_report(bdf, tdf, a.horizon_ms)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
