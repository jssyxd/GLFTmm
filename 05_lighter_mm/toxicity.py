"""Maker-toxicity model: does observed taker flow predict an adverse markout?

Per observed trade t (the venue's trade channel is sampled, so this is a sample of
taker prints, not the full tape):

    markout_bps = sign * (mid(t+H) / mid(t) - 1) * 1e4        sign = +1 buy, -1 sell
    toxic       = markout_bps >= k_bps                        (the maker got run over)

Features use only data with ts <= t (the trade itself is included: the decision is
made after observing a print, and the label is the future).  `mid(t+H)` is the last
book update at or before t+H, and the row is dropped unless a book update happens
strictly inside (t, t+H] -- otherwise a data hole would fake a stale markout.

Artifacts: artifacts/toxicity/<venue>_<symbol>.json (schema mirrors trainer.py).

CLI:
  uv run --with pandas --with numpy python 05_lighter_mm/toxicity.py \
      --venue rh --symbols SPY,QQQ,NVDA,XAG --horizon-s 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F  # noqa: E402
import gbdt  # noqa: E402
import regime as regime_mod  # noqa: E402
import trainer as T  # noqa: E402
import walkforward as W  # noqa: E402

pd = F.pd
EPS = 1e-9
MIN_ROWS = 1500
MIN_POS = 50


def _asof_mid(bts: np.ndarray, bmid: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Last book index/mid with ts <= q, for every q. -1 where none."""
    i = np.searchsorted(bts, q, side="right") - 1
    mid = np.where(i >= 0, bmid[np.maximum(i, 0)], np.nan)
    return i, mid


def _window_ret(bts, bmid, q, window_ms):
    _, m0 = _asof_mid(bts, bmid, q)
    _, m1 = _asof_mid(bts, bmid, q - window_ms)
    return np.log(np.maximum(m0, EPS) / np.maximum(m1, EPS)) * 1e4


def build_events(bdf, tdf, symbol: str, horizon_s: float = 5.0, k_bps: float | None = None):
    if tdf.empty or bdf.empty:
        return pd.DataFrame(), {}
    bts = bdf["ts"].to_numpy()
    bmid = ((bdf["bb"] + bdf["ba"]) / 2.0).to_numpy()
    tick = F._infer_tick(bdf)
    tick_bps = tick / float(np.median(bmid)) * 1e4
    k = float(k_bps) if k_bps else max(3.0 * tick_bps, 3.0)

    q = tdf["ts"].to_numpy()
    i0, mid0 = _asof_mid(bts, bmid, q)
    H = int(horizon_s * 1000)
    # markout at the first book update at or after t+H. Requiring an update *inside*
    # (t, t+H] would condition the sample on future activity (the label's own driver)
    # and inflate AUC; only data holes and the end of the recording drop a row.
    j = np.searchsorted(bts, q + H, side="left")
    ok_j = j < len(bts)
    jj = np.minimum(j, len(bts) - 1)
    mid1 = bmid[jj]
    gap = np.diff(bts)
    big = np.concatenate([[0], np.cumsum(gap > 300_000)])
    crosses_hole = np.zeros(len(q), dtype=bool)
    crosses_hole[ok_j] = (big[np.maximum(jj[ok_j], 0)] - big[np.maximum(i0[ok_j], 0)]) > 0
    fresh = ok_j & ~crosses_hole
    side = tdf["side"].to_numpy()
    sign = np.where(side == "buy", 1.0, -1.0)
    markout = np.where(fresh, sign * np.log(np.maximum(mid1, EPS) / np.maximum(mid0, EPS)) * 1e4, np.nan)
    stale_s = np.where(fresh, (bts[jj] - (q + H)) / 1000.0, np.nan)

    g = pd.DataFrame({
        "ts": q,
        "side_sign": sign,
        "log_usd": np.log(np.maximum(tdf["usd"].to_numpy(), 1.0)),
        "ofi_1s": F._ofi(tdf, q, 1_000),
        "ofi_5s": F._ofi(tdf, q, 5_000),
        "ofi_30s": F._ofi(tdf, q, 30_000),
        "n_tr_5s": F._counts(tdf, q, 5_000),
        "n_tr_30s": F._counts(tdf, q, 30_000),
        "rv_15s": F._realized_vol(bdf, q, 15_000),
        "ret_1s": _window_ret(bts, bmid, q, 1_000),
        "ret_5s": _window_ret(bts, bmid, q, 5_000),
        "ret_30s": _window_ret(bts, bmid, q, 30_000),
        "markout_bps": markout,
        "markout_lag_s": stale_s,
    })
    # book state as of the trade (nearest update at or before t)
    idx = np.maximum(i0, 0)
    bb = bdf["bb"].to_numpy()[idx]
    ba = bdf["ba"].to_numpy()[idx]
    bsz = bdf["bsz"].to_numpy()[idx]
    asz = bdf["asz"].to_numpy()[idx]
    b5 = bdf["bid5"].to_numpy()[idx]
    a5 = bdf["ask5"].to_numpy()[idx]
    m = (bb + ba) / 2.0
    g["spread_bps"] = np.where(m > 0, (ba - bb) / np.maximum(m, EPS) * 1e4, 0.0)
    g["obi_top1"] = (bsz - asz) / np.maximum(bsz + asz, EPS)
    g["obi_top5"] = (b5 - a5) / np.maximum(b5 + a5, EPS)
    g["log_depth_ratio5"] = np.log((b5 + 1.0) / (a5 + 1.0))
    prev_t = np.concatenate([[q[0]], q[:-1]])
    g["since_trade_ms"] = (g["ts"] - prev_t).astype(float)

    g = g[np.isfinite(g["markout_bps"])].reset_index(drop=True)
    g["toxic"] = (g["markout_bps"] >= k).astype(int)
    meta = {"symbol": symbol, "k_bps": round(k, 3), "tick_bps": round(tick_bps, 4),
            "horizon_s": horizon_s, "rows": int(len(g)),
            "base_rate": round(float(g["toxic"].mean()) if len(g) else 0.0, 4),
            "mean_markout_bps": round(float(g["markout_bps"].mean()) if len(g) else 0.0, 3)}
    return g, meta


FEATURES = ["side_sign", "log_usd", "ofi_1s", "ofi_5s", "ofi_30s", "n_tr_5s", "n_tr_30s",
            "spread_bps", "obi_top1", "obi_top5", "log_depth_ratio5", "rv_15s",
            "ret_1s", "ret_5s", "ret_30s", "since_trade_ms"]


def train_symbol(g: pd.DataFrame, symbol: str, venue: str, horizon_s: float,
                 allow_small: bool = False) -> dict:
    out = {"symbol": symbol, "venue": venue, "rows": int(len(g))}
    if len(g) < MIN_ROWS and not allow_small:
        out["skipped"] = f"insufficient rows={len(g)} < {MIN_ROWS}"
        return out
    npos = int(g["toxic"].sum())
    if npos < MIN_POS and not allow_small:
        out["skipped"] = f"insufficient positives={npos} < {MIN_POS}"
        return out
    # time-ordered split, purge H at the boundary; segments keep folds off the holes
    n = len(g)
    cut_ts = int(g["ts"].iloc[int(0.7 * n)])
    tr = g[g["ts"] < cut_ts - horizon_s * 1000]
    te = g[g["ts"] >= cut_ts]
    if len(tr) < 200 or len(te) < 200 or tr["toxic"].nunique() < 2 or te["toxic"].nunique() < 2:
        out["skipped"] = f"split degenerate train={len(tr)} test={len(te)}"
        return out
    Xtr, ytr = tr[FEATURES].to_numpy(float), tr["toxic"].to_numpy(int)
    Xte, yte = te[FEATURES].to_numpy(float), te["toxic"].to_numpy(int)
    booster = gbdt.StumpBooster().fit(Xtr, ytr, Xte, yte, FEATURES)
    p = booster.predict_proba(Xte)
    thr, metrics = T.pick_threshold(yte, p, target_precision=0.45, min_recall=0.20)
    auc = T.auc(yte, p)
    # interpretable check: mean markout in predicted deciles, out of time
    order = np.argsort(p)
    dec = np.array_split(order, 10)
    decile = [round(float(np.nanmean(te["markout_bps"].to_numpy()[d])), 2) for d in dec]
    out.update({
        "train_rows": int(len(tr)), "test_rows": int(len(te)),
        "train_base": round(float(ytr.mean()), 4), "test_base": round(float(yte.mean()), 4),
        "auc": round(float(auc), 4), "brier": round(float(T.brier(yte, p)), 4),
        "threshold": round(float(thr), 4), "pass_rate": round(float((p >= thr).mean()), 4),
        **{k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
           for k, v in metrics.items()},
        "markout_by_pred_decile_bps": decile,
        "side_sign_only_auc": round(float(T.auc(yte, te["side_sign"].to_numpy())), 4),
        "usable": bool(auc >= 0.55 and float((p >= thr).mean()) < 0.35),
        "smoke": bool(len(g) < 20000),
        "features": FEATURES, "met_bar": bool(metrics.get("met_bar")),
    })
    # per-session AUC where there is enough data
    sess = np.array([regime_mod.session_of(int(t), symbol).name for t in te["ts"]])
    per = {}
    for s in np.unique(sess):
        m_ = sess == s
        if m_.sum() >= 200 and len(np.unique(yte[m_])) == 2:
            per[str(s)] = {"n": int(m_.sum()), "auc": round(float(T.auc(yte[m_], p[m_])), 3),
                           "base": round(float(yte[m_].mean()), 3)}
    out["by_session"] = per
    # Pooled AUC over mixed sessions is inflated by session base-rate drift (PRE 0.7%
    # vs RTH 18% on QQQ): the score only has to separate sessions, not trades.  The
    # honest number is the n-weighted AUC computed inside each session.
    if per:
        w = sum(v["n"] for v in per.values())
        out["auc_within_session"] = round(sum(v["auc"] * v["n"] for v in per.values()) / w, 4)
        out["min_session_auc"] = round(min(v["auc"] for v in per.values()), 4)
    out["usable"] = bool(per and out.get("met_bar") and out.get("auc_within_session", 0) >= 0.55
                         and out.get("min_session_auc", 0) >= 0.50
                         and out.get("pass_rate", 1) < 0.35)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="maker-toxicity model on recorded trades")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--horizon-s", type=float, default=5.0)
    ap.add_argument("--k-bps", type=float, default=0.0, help="0 = auto max(3*tick,3bps)")
    ap.add_argument("--allow-small", action="store_true")
    ap.add_argument("--out", default="artifacts/toxicity")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for sym in a.symbols.split(","):
        sym = sym.strip()
        if not sym:
            continue
        bdf, tdf = F.load_recording(a.root, a.venue, sym)
        g, meta = build_events(bdf, tdf, sym, a.horizon_s, a.k_bps or None)
        res = train_symbol(g, sym, a.venue, a.horizon_s, a.allow_small)
        res["k_bps"] = meta.get("k_bps")
        summary[sym] = res
        print(f"{sym:8s} rows={res.get('rows')} base={res.get('test_base', meta.get('base_rate'))} "
              f"auc={res.get('auc')} brier={res.get('brier')} thr={res.get('threshold')} "
              f"pass={res.get('pass_rate')} by_session={res.get('by_session')} "
              f"deciles={res.get('markout_by_pred_decile_bps')}", flush=True)
        with open(os.path.join(a.out, f"{a.venue}_{sym.replace('/', '_')}_{int(a.horizon_s)}s.json"), "w") as fh:
            json.dump(res, fh, indent=1)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    ok = [s for s, r in summary.items() if r.get("usable")]
    print(f"[toxicity] {len(summary)} symbols, usable={ok or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
