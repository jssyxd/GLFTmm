"""Does the direction gate improve the markout of the fills it lets through?

The matrix says a cell is usable when its test precision clears the bar, but
precision on the label is not the same thing as money.  This walks the recorded
tape, asks the cell's model at every print, drops the fills the gate would have
blocked, and compares the maker markout of the surviving fills with the
ungated tape.

Maker sign (same as grvt_mm/markout.py):
  * a print with side ``sell`` fills a resting bid; the maker is long and earns
    ``mid(t+h) - price``
  * a print with side ``buy`` fills a resting ask; the maker is short and earns
    ``price - mid(t+h)``

The gate blocks a side, never the whole book:
  * ``y_up``   blocks ask fills (a short quote run over by a rise)
  * ``y_down`` blocks bid fills (a long quote run over by a fall)

CLI:
  uv run --with pandas --with numpy --with lightgbm python gated_markout.py \
      --root data/raw --venue grvt --symbol USAR_USDT_Perp \
      --cell artifacts/model_matrix/grvt/USAR_USDT_Perp/RTH/direction \
      --test-only --sweep 0.2,0.4,0.6,0.8
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F  # noqa: E402
import gbdt  # noqa: E402

HORIZONS = (1, 5, 15, 60)
MAKER_REBATE_BPS = -1.0   # GRVT RWA book: the maker pays 1 bps until 2026-12-21
TAKER_FEE_BPS = 4.5


def _load_model(cell_dir: str, target: str):
    """One direction model from a matrix cell: LightGBM .txt or bundled .json."""
    txt = os.path.join(cell_dir, f"{target}.txt")
    if os.path.exists(txt):
        import lightgbm as lgb

        return "lightgbm", lgb.Booster(model_file=txt)
    js = os.path.join(cell_dir, f"{target}.json")
    if os.path.exists(js):
        return "numpy", gbdt.StumpBooster.load(js)
    return None, None


def _predict(kind: str, model, X: np.ndarray) -> np.ndarray:
    if kind == "lightgbm":
        return model.predict(X)
    return model.predict_proba(X)


def _mid_at(ts: np.ndarray, mid: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Last mid at or before each query time (causal)."""
    idx = np.searchsorted(ts, q, side="right") - 1
    out = np.full(len(q), np.nan)
    ok = idx >= 0
    out[ok] = mid[idx[ok]]
    return out


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(values),
            "mean": round(statistics.mean(values), 3),
            "median": round(statistics.median(values), 3)}


def run(root: str, venue: str, symbol: str, cell_dir: str, test_only: bool,
        thresholds: list[float], gate: str = "both") -> dict:
    with open(os.path.join(cell_dir, "metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    models = {}
    for target in ("y_up", "y_down"):
        kind, model = _load_model(cell_dir, target)
        if model is not None:
            models[target] = (kind, model)
    if not models:
        raise SystemExit(f"no model files under {cell_dir}")

    bdf, tdf = F.load_recording(root, venue, symbol)
    if bdf.empty or tdf.empty:
        raise SystemExit(f"no tape for {symbol}")
    frame = F.build_dataset(bdf, tdf, symbol, horizon_s=5.0, k_bps=0.0)
    if frame.empty:
        raise SystemExit("the feature frame is empty")

    # Every print, with the feature row that was knowable at its timestamp.
    pts = tdf["ts"].to_numpy()
    side = tdf["side"].to_numpy()
    px = tdf["px"].to_numpy(float)
    fidx = np.searchsorted(frame["ts"].to_numpy(), pts, side="right") - 1
    valid = fidx >= 0
    pts, side, px, fidx = pts[valid], side[valid], px[valid], fidx[valid]
    X = frame[F.FEATURES].to_numpy(np.float32)[fidx]
    bts = bdf["ts"].to_numpy()
    bmid = ((bdf["bb"] + bdf["ba"]) / 2.0).to_numpy(float)
    mid0 = _mid_at(bts, bmid, pts)

    test_start = metrics.get("test_ts_start_ms")
    if test_only and test_start is not None:
        keep = pts >= int(test_start)
        pts, side, px, X, mid0 = pts[keep], side[keep], px[keep], X[keep], mid0[keep]

    preds = {t: _predict(k, m, X) for t, (k, m) in models.items()}
    # The maker's fill side: 'sell' print -> bid fill (long), 'buy' -> ask (short).
    is_bid = side == "sell"
    is_ask = side == "buy"

    # Maker-only P&L: there is no taker unwind.  Two defensible marks:
    #   net_mtm     = markout - maker_fee (inventory marked at the mid)
    #   net_capture = markout + half spread at the exit - maker_fee (the exit
    #                 is another post-only order that fills at the opposite touch)
    # The truth is between them; the fill probability of the exit is what the
    # backtest measures.
    bb = bdf["bb"].to_numpy(float)
    ba = bdf["ba"].to_numpy(float)
    bidx15 = np.clip(np.searchsorted(bts, pts + 15_000, side="right") - 1, 0, len(bts) - 1)
    mid15 = (bb[bidx15] + ba[bidx15]) / 2.0
    half_spread15 = (ba[bidx15] - bb[bidx15]) / np.maximum(mid15, 1e-9) * 1e4 / 2.0

    marks: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        midh = _mid_at(bts, bmid, pts + h * 1000)
        edge = np.where(is_bid, midh - px, px - midh)
        marks[h] = edge / np.maximum(mid0, 1e-9) * 1e4

    out = {"symbol": symbol, "cell": cell_dir, "test_only": test_only,
           "prints": int(len(pts)), "test_start_ms": test_start,
           "base": {}, "sweep": []}
    for h in HORIZONS:
        out["base"][f"{h}s"] = _stats([float(v) for v in marks[h] if np.isfinite(v)])
    base15 = out["base"]["15s"]["mean"]
    if base15 is not None:
        out["base"]["net15_mtm"] = round(base15 + MAKER_REBATE_BPS, 3)
        out["base"]["net15_capture"] = round(
            base15 + float(np.nanmean(half_spread15)) + MAKER_REBATE_BPS, 3)

    for thr in thresholds:
        keep = np.ones(len(pts), dtype=bool)
        blocked_up = blocked_down = 0
        if "y_up" in preds and gate in ("both", "y_up"):
            hit = is_ask & (preds["y_up"] >= thr)
            blocked_up = int(hit.sum())
            keep &= ~hit
        if "y_down" in preds and gate in ("both", "y_down"):
            hit = is_bid & (preds["y_down"] >= thr)
            blocked_down = int(hit.sum())
            keep &= ~hit
        row = {"threshold": thr, "kept": int(keep.sum()),
               "blocked_up": blocked_up, "blocked_down": blocked_down,
               "block_rate": round(1.0 - keep.mean(), 4)}
        for h in HORIZONS:
            row[f"{h}s"] = _stats([float(v) for v in marks[h][keep] if np.isfinite(v)])
        # Mean is the P&L-relevant number; the median is 0 whenever most prints
        # leave the mid unchanged, which is most of a thin book.
        mean15 = row["15s"]["mean"]
        hs15 = float(np.nanmean(half_spread15[keep])) if keep.any() else 0.0
        row["half_spread15"] = round(hs15, 3)
        row["net15_mtm"] = (round(mean15 + MAKER_REBATE_BPS, 3)
                            if mean15 is not None else None)
        row["net15_capture"] = (round(mean15 + hs15 + MAKER_REBATE_BPS, 3)
                                if mean15 is not None else None)
        row["net15_taker"] = (round(mean15 + MAKER_REBATE_BPS - TAKER_FEE_BPS, 3)
                              if mean15 is not None else None)
        out["sweep"].append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="markout of gated vs ungated fills")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", default="grvt")
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--cell", required=True, help="a direction cell directory")
    ap.add_argument("--test-only", action="store_true",
                    help="score only the cell's untouched test block")
    ap.add_argument("--sweep", default="0.3,0.5,0.7,0.9")
    ap.add_argument("--gate", default="both", choices=["both", "y_up", "y_down"])
    a = ap.parse_args()
    thresholds = [float(x) for x in a.sweep.split(",") if x.strip()]
    res = run(a.root, a.venue, a.symbol, a.cell, a.test_only, thresholds, a.gate)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
