"""Maker-toxicity model: does observed taker flow predict an adverse markout?

Per observed trade t (the venue's trade channel is sampled, so this is a sample of
taker prints, not the full tape):

    markout_h = sign * (mid(t+h) / mid(t) - 1) * 1e4        sign = +1 buy, -1 sell
    toxic_h   = markout_h >= k                              (the maker got run over)

Features use only data with ts <= t (the trade itself is included: the decision is
made after observing a print, and the label is the future).  `mid(t+h)` is the first
book update at or after t+h; a row whose interval crosses a >5 min data hole, or that
runs past the end of the recording, is dropped.

Features (18): trade-side flow + TRUE top-of-book OFI (Cont-Kukanov-Stoikov, computed
on the merged book at event granularity, not on a REST snapshot) + Garman-Klass and
Parkinson volatility from 1 s OHLC + book state at t.

Artifacts: artifacts/toxicity/<venue>_<symbol>_<h>s.json

CLI:
  uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py \
      --venue rh --symbols SPY,QQQ --horizons 1,5,15,30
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

pd = F.pd
EPS = 1e-9
MIN_ROWS = 1500
MIN_POS = 50
LN2 = np.log(2.0)


# ------------------------------------------------------------------ helpers
def _asof_lt(ts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of the last element with ts <= q (-1 if none)."""
    return np.searchsorted(ts, q, side="right") - 1


def _asof_ge(ts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of the first element with ts >= q (len if none)."""
    return np.searchsorted(ts, q, side="left")


def _win_sum(cum: np.ndarray, ts: np.ndarray, q: np.ndarray, window_ms: int) -> np.ndarray:
    """cum[hi] - cum[lo] over book events in (q-window, q]."""
    hi = np.searchsorted(ts, q, side="right")
    lo = np.searchsorted(ts, q - window_ms, side="right")
    return cum[hi] - cum[lo]


def book_ofi(bdf) -> tuple[np.ndarray, np.ndarray]:
    """Cont-Kukanov-Stoikov top-of-book OFI, per merged book event, plus cumsum."""
    bb = bdf["bb"].to_numpy(float)
    ba = bdf["ba"].to_numpy(float)
    bs = bdf["bsz"].to_numpy(float)
    as_ = bdf["asz"].to_numpy(float)
    pbb = np.concatenate([[bb[0]], bb[:-1]])
    pba = np.concatenate([[ba[0]], ba[:-1]])
    pbs = np.concatenate([[bs[0]], bs[:-1]])
    pas = np.concatenate([[as_[0]], as_[:-1]])
    dwb = np.where(bb > pbb, bs, np.where(bb == pbb, bs - pbs, -pbs))
    dwa = np.where(ba < pba, as_, np.where(ba == pba, as_ - pas, -pas))
    ofi = dwb - dwa
    return ofi, np.concatenate([[0.0], np.cumsum(ofi)])


def vol_terms(bdf):
    """1 s OHLC -> cumulative sums of the Parkinson and Garman-Klass per-second terms."""
    idx = pd.to_datetime(bdf["ts"].to_numpy(), unit="ms")
    mid = ((bdf["bb"] + bdf["ba"]) / 2.0).to_numpy(float)
    ohlc = pd.Series(mid, index=idx).resample("1s").agg(["first", "max", "min", "last"]).dropna()
    hi, lo, op, cl = ohlc["max"].to_numpy(), ohlc["min"].to_numpy(), ohlc["first"].to_numpy(), ohlc["last"].to_numpy()
    hl = np.log(np.maximum(hi, EPS) / np.maximum(lo, EPS)) ** 2
    co = np.log(np.maximum(cl, EPS) / np.maximum(op, EPS)) ** 2
    park = hl / (4.0 * LN2)                       # sigma^2 per second (Parkinson)
    gk = 0.5 * hl - (2.0 * LN2 - 1.0) * co        # sigma^2 per second (Garman-Klass)
    # second-resolution timestamps in MILLISECONDS, the unit every other
    # timestamp in this module uses.  Do not derive it from the dtype of the
    # resampled index: pandas 3 keeps datetime64[us] here (pandas 2 kept
    # datetime64[ns]), so a fixed // 1_000_000 yields seconds under pandas 3
    # and the as-of join against q (ms) silently matches nothing -- which made
    # all three vol features identically zero.
    sec_ts = np.asarray(ohlc.index.as_unit("ms").astype("int64"))
    return sec_ts, park, gk


def _rolling_asof(sec_ts, vals, q, window_s):
    """Mean of per-second values over the `window_s` seconds ending at each q (as-of)."""
    cum = np.concatenate([[0.0], np.cumsum(vals)])
    hi = np.searchsorted(sec_ts, q, side="right")
    lo = np.searchsorted(sec_ts, q - window_s * 1000, side="right")
    n = np.maximum(hi - lo, 1)
    return (cum[hi] - cum[lo]) / n


# ------------------------------------------------------------------ build
def _features_frame(bdf, tdf, q=None):
    """All 22 features for every event time q (default: every trade ts). Causal."""
    bts = bdf["ts"].to_numpy()
    bmid = ((bdf["bb"] + bdf["ba"]) / 2.0).to_numpy()
    if q is None:
        q = tdf["ts"].to_numpy()
    i0 = _asof_lt(bts, q)
    mid0 = bmid[np.maximum(i0, 0)]
    ofi, ofi_cum = book_ofi(bdf)
    sec_ts, park, gk = vol_terms(bdf)
    sig_park_15 = np.sqrt(np.maximum(_rolling_asof(sec_ts, park, q, 15), 0.0)) * 1e4
    sig_gk_15 = np.sqrt(np.maximum(_rolling_asof(sec_ts, gk, q, 15), 0.0)) * 1e4
    sig_gk_60 = np.sqrt(np.maximum(_rolling_asof(sec_ts, gk, q, 60), 0.0)) * 1e4

    # the trade that defines side/size at each q: the last print at or before it
    # (for the offline path q == every trade ts, so this is the identity)
    tts = tdf["ts"].to_numpy()
    tj = np.searchsorted(tts, q, side="right") - 1
    has = tj >= 0
    side_sign = np.where(has & (tdf["side"].to_numpy()[np.maximum(tj, 0)] == "buy"), 1.0, -1.0)
    side_sign = np.where(has, side_sign, 0.0)
    log_usd = np.where(has, np.log(np.maximum(tdf["usd"].to_numpy()[np.maximum(tj, 0)], 1.0)), 0.0)
    g = pd.DataFrame({
        "ts": q,
        "side_sign": side_sign,
        "log_usd": log_usd,
        "ofi_1s": F._ofi(tdf, q, 1_000),
        "ofi_5s": F._ofi(tdf, q, 5_000),
        "ofi_30s": F._ofi(tdf, q, 30_000),
        "n_tr_5s": F._counts(tdf, q, 5_000),
        "n_tr_30s": F._counts(tdf, q, 30_000),
        "bk_ofi_1s": _win_sum(ofi_cum, bts, q, 1_000),
        "bk_ofi_5s": _win_sum(ofi_cum, bts, q, 5_000),
        "bk_ofi_30s": _win_sum(ofi_cum, bts, q, 30_000),
        "sig_park_15s": sig_park_15,
        "sig_gk_15s": sig_gk_15,
        "sig_gk_60s": sig_gk_60,
        "rv_15s": F._realized_vol(bdf, q, 15_000),
        "ret_1s": np.log(np.maximum(mid0, EPS) / np.maximum(bmid[np.maximum(_asof_lt(bts, q - 1_000), 0)], EPS)) * 1e4,
        "ret_5s": np.log(np.maximum(mid0, EPS) / np.maximum(bmid[np.maximum(_asof_lt(bts, q - 5_000), 0)], EPS)) * 1e4,
        "ret_30s": np.log(np.maximum(mid0, EPS) / np.maximum(bmid[np.maximum(_asof_lt(bts, q - 30_000), 0)], EPS)) * 1e4,
    })
    idx = np.maximum(i0, 0)
    bb, ba = bdf["bb"].to_numpy()[idx], bdf["ba"].to_numpy()[idx]
    bsz, asz = bdf["bsz"].to_numpy()[idx], bdf["asz"].to_numpy()[idx]
    b5, a5 = bdf["bid5"].to_numpy()[idx], bdf["ask5"].to_numpy()[idx]
    m = (bb + ba) / 2.0
    g["spread_bps"] = np.where(m > 0, (ba - bb) / np.maximum(m, EPS) * 1e4, 0.0)
    g["obi_top1"] = (bsz - asz) / np.maximum(bsz + asz, EPS)
    g["obi_top5"] = (b5 - a5) / np.maximum(b5 + a5, EPS)
    g["log_depth_ratio5"] = np.log((b5 + 1.0) / (a5 + 1.0))
    # gap to the previous print (live q is a single timestamp, so q[:-1] would be empty)
    prev_t = np.where(tj > 0, tts[np.maximum(tj - 1, 0)], q)
    g["since_trade_ms"] = (q - prev_t).astype(float)
    gap = np.diff(bts)
    big = np.concatenate([[0], np.cumsum(gap > 300_000)])
    return g, {"bts": bts, "bmid": bmid, "i0": i0, "big": big}


def build_events(bdf, tdf, symbol: str, horizons: list[int], k_bps: float | None = None,
                 tick: float | None = None):
    if tdf.empty or bdf.empty:
        return pd.DataFrame(), {}
    q = tdf["ts"].to_numpy()
    bmid = ((bdf["bb"] + bdf["ba"]) / 2.0).to_numpy()
    tick = F._infer_tick(bdf, tick)
    tick_bps = tick / float(np.median(bmid)) * 1e4
    k = float(k_bps) if k_bps else max(3.0 * tick_bps, 3.0)
    g, aux = _features_frame(bdf, tdf, q)
    bts, bmid, i0, big = aux["bts"], aux["bmid"], aux["i0"], aux["big"]
    mid0 = bmid[np.maximum(i0, 0)]

    valid = np.ones(len(g), dtype=bool)
    meta_h = {}
    for h in horizons:
        j = _asof_ge(bts, q + h * 1000)
        ok = j < len(bts)
        jj = np.minimum(j, len(bts) - 1)
        crosses = np.zeros(len(q), dtype=bool)
        crosses[ok] = (big[np.maximum(jj[ok], 0)] - big[np.maximum(i0[ok], 0)]) > 0
        good = ok & ~crosses
        mid1 = bmid[jj]
        mk = np.where(good, g["side_sign"].to_numpy() * np.log(np.maximum(mid1, EPS) / np.maximum(mid0, EPS)) * 1e4, np.nan)
        g[f"markout_{h}s"] = mk
        g[f"toxic_{h}s"] = (mk >= k).astype(float)
        g.loc[~good, f"toxic_{h}s"] = np.nan
        valid &= good
        meta_h[h] = {"rows": int(good.sum()),
                     "base": round(float(np.nanmean(g[f"toxic_{h}s"])), 4)}
    g = g[valid].reset_index(drop=True)
    meta = {"symbol": symbol, "k_bps": round(k, 3), "tick_bps": round(tick_bps, 4),
            "horizons": horizons, "rows": int(len(g)), "per_h": meta_h,
            "mean_markout_5s_bps": round(float(g["markout_5s"].mean()), 3) if 5 in horizons else None}
    return g, meta


FEATURES = ["side_sign", "log_usd", "ofi_1s", "ofi_5s", "ofi_30s", "n_tr_5s", "n_tr_30s",
            "bk_ofi_1s", "bk_ofi_5s", "bk_ofi_30s", "sig_park_15s", "sig_gk_15s", "sig_gk_60s",
            "spread_bps", "obi_top1", "obi_top5", "log_depth_ratio5", "rv_15s",
            "ret_1s", "ret_5s", "ret_30s", "since_trade_ms"]

# Feature families the ablation in SOP-03 §2.1 cuts.  The three OFI/vol groups are
# the ones the doc claims are (in)significant; everything else is kept in every set.
OFI_TRADE = ["ofi_1s", "ofi_5s", "ofi_30s"]
OFI_BOOK = ["bk_ofi_1s", "bk_ofi_5s", "bk_ofi_30s"]
VOL_GK = ["sig_park_15s", "sig_gk_15s", "sig_gk_60s"]

ABLATION_SETS = {
    "full": [],
    "no_book_ofi": OFI_BOOK,
    "no_book_ofi_no_vol": OFI_BOOK + VOL_GK,
    "only_book_ofi": OFI_TRADE + VOL_GK,
    "only_vol": OFI_TRADE + OFI_BOOK,
}


def feature_set(name: str) -> list[str]:
    """Features kept for one ablation set (drops = the families removed)."""
    if name not in ABLATION_SETS:
        raise KeyError(f"unknown ablation set {name!r}; known: {sorted(ABLATION_SETS)}")
    drop = set(ABLATION_SETS[name])
    return [f for f in FEATURES if f not in drop]


def train_one(g: pd.DataFrame, symbol: str, venue: str, h: int, allow_small: bool = False,
              save_dir: str | None = None, k_bps: float | None = None,
              features: list[str] | None = None, min_rows: int | None = None,
              min_pos: int | None = None, val_frac: float = 0.15,
              test_frac: float = 0.15, n_rounds: int | None = None,
              n_bins: int | None = None) -> dict:
    feats = list(features) if features else FEATURES
    min_rows = MIN_ROWS if min_rows is None else int(min_rows)
    min_pos = MIN_POS if min_pos is None else int(min_pos)
    out = {"symbol": symbol, "venue": venue, "horizon_s": h, "rows": int(len(g))}
    y_all = g[f"toxic_{h}s"]
    if len(g) < min_rows and not allow_small:
        out["skipped"] = f"insufficient rows={len(g)} < {min_rows}"
        return out
    npos_all = int(y_all.sum())
    if npos_all < min_pos and not allow_small:
        out["skipped"] = f"insufficient positives={npos_all} < {min_pos}"
        return out

    # Chronological train / validation / test. The h-second embargo between
    # train and validation is the label horizon, so no train label is read from
    # the block the threshold is chosen on.
    n = len(g)
    i1 = int(n * (1.0 - val_frac - test_frac))
    i2 = int(n * (1.0 - test_frac))
    i1 = min(max(i1, 1), n - 2)
    i2 = min(max(i2, i1 + 1), n - 1)
    cut1, cut2 = int(g["ts"].iloc[i1]), int(g["ts"].iloc[i2])
    tr = g[g["ts"] < cut1 - h * 1000]
    va = g[(g["ts"] >= cut1) & (g["ts"] < cut2)]
    te = g[g["ts"] >= cut2]
    ytr, yva, yte = (tr[f"toxic_{h}s"].to_numpy(int), va[f"toxic_{h}s"].to_numpy(int),
                     te[f"toxic_{h}s"].to_numpy(int))
    if (len(tr) < 100 or len(va) < 50 or len(te) < 50
            or len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2
            or len(np.unique(yte)) < 2):
        out["skipped"] = f"split degenerate train={len(tr)} val={len(va)} test={len(te)}"
        return out

    Xtr = tr[feats].to_numpy(float)
    Xva = va[feats].to_numpy(float)
    Xte = te[feats].to_numpy(float)
    kw = {}
    if n_rounds:
        kw["n_rounds"] = int(n_rounds)
    if n_bins:
        kw["n_bins"] = int(n_bins)
    booster = gbdt.StumpBooster(**kw).fit(Xtr, ytr, Xva, yva, feats)
    # how often each feature was actually picked as a split: the booster is greedy
    # (one stump per round, best gain wins), so a feature can be dropped without
    # changing the model at all if another one always out-gains it.
    usage: dict[str, int] = {}
    for t in booster.trees:
        name = feats[t["f"]] if t["f"] < len(feats) else f"f{t['f']}"
        usage[name] = usage.get(name, 0) + 1
    p_va = booster.predict_proba(Xva)
    p = booster.predict_proba(Xte)
    base = float(yte.mean())
    base_va = float(yva.mean())
    # The threshold is selected on validation and only measured on test.
    thr, metrics = T.pick_threshold(yva, p_va,
                                    target_precision=max(0.45, 3.0 * base_va),
                                    min_recall=0.20)
    auc = T.auc(yte, p)
    te_pred = p >= thr
    te_tp = float((te_pred & (yte == 1)).sum())
    te_prec = te_tp / max(1.0, float(te_pred.sum()))
    te_rec = te_tp / max(1.0, float(yte.sum()))

    out.update({
        "train_rows": int(len(tr)), "val_rows": int(len(va)), "test_rows": int(len(te)),
        "train_base": round(float(ytr.mean()), 4), "val_base": round(base_va, 4),
        "test_base": round(base, 4),
        "positives": int(yte.sum()),
        "auc_val": round(float(T.auc(yva, p_va)), 4),
        "auc": round(float(auc), 4), "brier": round(float(T.brier(yte, p)), 4),
        "threshold": round(float(thr), 4), "threshold_source": "validation",
        "pass_rate": round(float(te_pred.mean()), 4),
        "precision": round(float(metrics.get("precision", 0.0)), 4),
        "recall": round(float(metrics.get("recall", 0.0)), 4),
        "test_precision": round(te_prec, 4), "test_recall": round(te_rec, 4),
        "met_bar": bool(metrics.get("met_bar")),
        "lift": round(float(metrics.get("precision", 0.0)) / max(base_va, 1e-9), 3),
        "features": feats, "feature_usage": usage, "usable": False,
    })
    mk = te[f"markout_{h}s"].to_numpy(float)
    order = np.argsort(p)
    out["markout_by_pred_decile_bps"] = [round(float(np.nanmean(mk[d])), 2) for d in np.array_split(order, 10)]

    sess = np.array([regime_mod.session_of(int(t), symbol).name for t in te["ts"]])
    per = {}
    for s in np.unique(sess):
        m_ = sess == s
        if m_.sum() >= 200 and len(np.unique(yte[m_])) == 2:
            per[str(s)] = {"n": int(m_.sum()), "auc": round(float(T.auc(yte[m_], p[m_])), 3),
                           "base": round(float(yte[m_].mean()), 3)}
    out["by_session"] = per
    if per:
        w = sum(v["n"] for v in per.values())
        out["auc_within_session"] = round(sum(v["auc"] * v["n"] for v in per.values()) / w, 4)
        out["min_session_auc"] = round(min(v["auc"] for v in per.values()), 4)
    # The verdict must be computed before the model is written: the saved meta
    # carries `usable`, and the live loader reads it from the file. Computing it
    # after booster.save() wrote the placeholder False made every saved model
    # claim to be unusable.
    test_bar = bool(te_prec >= max(0.45, 3.0 * base) and te_rec >= 0.20)
    out["test_met_bar"] = test_bar
    out["test_lift"] = round(te_prec / max(base, 1e-9), 3)
    out["usable"] = bool(
        out.get("met_bar")
        and test_bar
        and out.get("lift", 0) >= 3.0
        and out.get("auc_within_session", 0) >= 0.65
        and out.get("min_session_auc", 0) >= 0.50
        and out.get("pass_rate", 1) < 0.35
        and out.get("recall", 0) >= 0.20
        and out.get("positives", 0) >= 20)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{venue}_{symbol.replace('/', '_')}_{h}s.json")
        booster.save(path, meta={"threshold": float(thr), "h": h, "k_bps": k_bps,
                                 "auc_ws": out.get("auc_within_session"),
                                 "lift": out.get("lift"), "positives": out.get("positives"),
                                 "recall": out.get("recall"), "pass_rate": out.get("pass_rate"),
                                 "usable": out.get("usable"), "features": feats,
                                 "feature_usage": usage,
                                 "trained_at_ms": int(__import__("time").time() * 1000)})
        out["model_path"] = path
    return out


def select_gate(by_state, state: str, model, thr, feats):
    """The gate cell for `state`, falling back to the flat model.

    Walk-forward artifacts are keyed by market state (regime.SESSIONS names), so
    the live loop looks the current state up and uses the flat model when the
    tree has no cell for it.  Returns (model, threshold, feature list, is_cell).
    """
    cell = by_state.get(state) if by_state else None
    if cell:
        return cell[0], cell[1], cell[2], True
    return model, thr, feats, False


def live_row(books, trades, symbol: str, now_ms: int) -> dict | None:
    """Feature row at the most recent trade, from the live buffers of run_mm.

    books:  [{"ts","b":[[p,s]..],"a":[[p,s]..]}] merged books, oldest first
    trades: [{"ts","usd","side"}] (side = taker side)
    """
    if len(books) < 3 or len(trades) < 2:
        return None
    bdf = pd.DataFrame([
        {"ts": b["ts"],
         "bb": b["b"][0][0], "ba": b["a"][0][0],
         "bsz": b["b"][0][1], "asz": b["a"][0][1],
         "bid5": sum(p * s for p, s in b["b"][:5]),
         "ask5": sum(p * s for p, s in b["a"][:5])}
        for b in books if b["b"] and b["a"]])
    tdf = pd.DataFrame([{"ts": t["ts"], "usd": max(float(t["usd"]), 0.0),
                         "side": t["side"]} for t in trades])
    if bdf.empty or tdf.empty:
        return None
    bdf = bdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    tdf = tdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    tdf = tdf[tdf["ts"] <= now_ms]
    if tdf.empty:
        return None
    q = np.array([int(tdf["ts"].iloc[-1])])
    g, _ = _features_frame(bdf, tdf, q)
    return g.iloc[-1].to_dict()


def main() -> int:
    ap = argparse.ArgumentParser(description="maker-toxicity model on recorded trades")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--horizons", default="1,5,15,30")
    ap.add_argument("--k-bps", type=float, default=0.0, help="0 = auto max(3*tick,3bps)")
    ap.add_argument("--allow-small", action="store_true")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    ap.add_argument("--min-pos", type=int, default=MIN_POS)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--n-rounds", type=int, default=0)
    ap.add_argument("--n-bins", type=int, default=0)
    ap.add_argument("--out", default="artifacts/toxicity")
    ap.add_argument("--save-models", default="", help="dir for live-ready model files")
    ap.add_argument("--sessions", default="",
                    help="keep only these session names, comma list (e.g. WEEKEND,OVERNIGHT,POST)")
    ap.add_argument("--only-open-sessions", action="store_true",
                    help="drop rows in sessions where the venue rule forbids quoting "
                         "(weekend/holiday); a gate trained on them is diluted to noise")
    ap.add_argument("--ablate", action="store_true",
                    help="feature ablation instead of a production model: train every "
                         "ABLATION_SETS on the same events and write one JSON")
    ap.add_argument("--ablate-out", default="",
                    help="output file for --ablate (default <out>/ablation.json)")
    a = ap.parse_args()
    train_kw = dict(min_rows=a.min_rows, min_pos=a.min_pos,
                    val_frac=a.val_frac, test_frac=a.test_frac,
                    n_rounds=a.n_rounds or None, n_bins=a.n_bins or None)
    horizons = [int(x) for x in a.horizons.split(",") if x.strip()]

    os.makedirs(a.out, exist_ok=True)
    for sym in a.symbols.split(","):
        sym = sym.strip()
        if not sym:
            continue
        bdf, tdf = F.load_recording(a.root, a.venue, sym)
        g, meta = build_events(bdf, tdf, sym, horizons, a.k_bps or None)
        if a.sessions and not g.empty:
            want = {x.strip() for x in a.sessions.split(",") if x.strip()}
            names = np.array([regime_mod.session_of(int(t), sym).name for t in g["ts"]])
            keep = np.isin(names, list(want))
            print(f"{sym}: session filter {sorted(want)} kept {int(keep.sum())}/{len(keep)} rows", flush=True)
            g = g[keep].reset_index(drop=True)
        if a.only_open_sessions and not g.empty:
            allow = np.array([regime_mod.session_of(int(t), sym).allow for t in g["ts"]])
            kept = int(allow.sum())
            g = g[allow].reset_index(drop=True)
            print(f"{sym}: open-session filter kept {kept}/{len(allow)} rows", flush=True)
        if a.ablate:
            h = horizons[0]
            sets = {}
            for name in ABLATION_SETS:
                res = train_one(g, sym, a.venue, h, a.allow_small,
                                k_bps=meta.get("k_bps"), features=feature_set(name),
                                **train_kw)
                res.pop("features", None)
                sets[name] = {"dropped": ABLATION_SETS[name], "kept": feature_set(name),
                              "auc": res.get("auc"), "auc_within_session": res.get("auc_within_session"),
                              "lift": res.get("lift"), "positives": res.get("positives"),
                              "rows": res.get("rows"), "test_rows": res.get("test_rows"),
                              "train_rows": res.get("train_rows"),
                              "test_base": res.get("test_base"),
                              "feature_usage": res.get("feature_usage"),
                              "skipped": res.get("skipped")}
                print(f"{sym:8s} {name:22s} auc={res.get('auc')} auc_ws={res.get('auc_within_session')} "
                      f"lift={res.get('lift')} {res.get('skipped','')}", flush=True)
            out = {"symbol": sym, "venue": a.venue, "horizon_s": h, "k_bps": meta.get("k_bps"),
                   "tick_bps": meta.get("tick_bps"),
                   "rows": int(len(g)), "sets": sets}
            path = a.ablate_out or os.path.join(a.out, f"{a.venue}_{sym.replace('/', '_')}_ablation.json")
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            blob = {}
            if os.path.exists(path):
                try:
                    with open(path) as fh:
                        blob = json.load(fh)
                except Exception:
                    blob = {}
            blob[sym] = out
            blob["_meta"] = {
                "venue": a.venue, "horizon_s": h, "root": a.root,
                "sessions": a.sessions, "only_open_sessions": a.only_open_sessions,
                "features_total": len(FEATURES),
                "ablated_at_ms": int(__import__("time").time() * 1000),
                "command": f"toxicity.py --venue {a.venue} --symbols "
                           f"{a.symbols} --horizons {a.horizons} --ablate",
            }
            with open(path, "w") as fh:
                json.dump(blob, fh, indent=1)
            print(f"[ablate] wrote {path}", flush=True)
            continue
        for h in horizons:
            res = train_one(g, sym, a.venue, h, a.allow_small,
                            save_dir=(a.save_models or None), k_bps=meta.get("k_bps"),
                            **train_kw)
            res["k_bps"] = meta.get("k_bps")
            with open(os.path.join(a.out, f"{a.venue}_{sym.replace('/', '_')}_{h}s.json"), "w") as fh:
                json.dump(res, fh, indent=1)
            print(f"{sym:8s} H={h:2d}s rows={res.get('rows')} pos={res.get('positives')} "
                  f"auc_ws={res.get('auc_within_session')} lift={res.get('lift')} "
                  f"pass={res.get('pass_rate')} {'PASS' if res.get('usable') else ''}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
