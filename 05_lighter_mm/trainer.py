"""Per-symbol LightGBM toxicity gate training (direction-split).

What "the model" is here, in one sentence: two binary classifiers per symbol that
answer "given only past book/flow state, how likely is the mid to trade through a
threshold in the next H seconds to the UP side / DOWN side", used by run_mm.py as
an asymmetric quote gate — not as a direction predictor.

Design decisions that differ from the inherited SNDK model:
  * direction-split labels (up vs down) instead of |ret| > k.
  * threshold chosen from the precision/recall trade-off on OOS data, not the
    hardcoded 0.60.
  * refuses to train when the sample or the positive count cannot support an AUC
    estimate; `--allow-small` produces a model marked `"smoke": true`.
  * metrics are reported per session regime (RTH/PRE/POST/OVERNIGHT/WEEKEND),
    because a model that only works when the US market is closed is not the same
    product as one that works at 09:30 ET.

CLI:
  uv run --with pandas --with numpy --with lightgbm python 05_lighter_mm/trainer.py \
      --venue rh --symbols USO,XAG,INTC --allow-small
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F  # noqa: E402
import gbdt  # noqa: E402

DEFAULT_PARAMS = dict(
    objective="binary",
    num_leaves=15,
    learning_rate=0.05,
    n_estimators=200,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=2,
)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank AUC with tie handling; no sklearn dependency."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def pick_threshold(y: np.ndarray, p: np.ndarray, target_precision: float = 0.45,
                   min_recall: float = 0.20) -> tuple[float, dict]:
    """Smallest cut whose OOS precision reaches target, subject to a recall floor."""
    best = (float(np.quantile(p, 0.98)), {"precision": float("nan"), "recall": 0.0})
    if y.sum() == 0:
        return best[0], best[1]
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    k = np.arange(1, len(p) + 1)
    precision = tp / k
    recall = tp / max(1, y.sum())
    ok = (precision >= target_precision) & (recall >= min_recall)
    if ok.any():
        i = int(np.argmax(ok))          # smallest cut achieving the bar
        thr = float(p[order][i])
        return thr, {"precision": float(precision[i]), "recall": float(recall[i]),
                     "met_bar": True}
    # fall back: max-F1 operating point, reported honestly as "not meeting bar"
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    i = int(np.argmax(f1))
    return float(p[order][i]), {"precision": float(precision[i]), "recall": float(recall[i]),
                                "met_bar": False}


def _chrono_masks(ts: np.ndarray, embargo_ms: int, val_frac: float,
                  test_frac: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Train / validation / test masks on a chronological split with an embargo.

    The embargo removes train rows whose label window would reach into the
    validation block: with a 5 s label, the last train row must sit at least 5 s
    before the first validation timestamp. A plain 70/30 index split left the
    tail of train labelled by test-period prices.
    """
    n = len(ts)
    val_frac = min(max(val_frac, 0.0), 0.45)
    test_frac = min(max(test_frac, 0.05), 0.45)
    i1 = int(n * (1.0 - val_frac - test_frac))
    i2 = int(n * (1.0 - test_frac))
    i1 = min(max(i1, 1), n - 2)
    i2 = min(max(i2, i1 + 1), n - 1)
    cut1, cut2 = int(ts[i1]), int(ts[i2])
    tr = ts < (cut1 - int(embargo_ms))
    va = (ts >= cut1) & (ts < cut2)
    te = ts >= cut2
    return tr, va, te, i1
_LGB_ALIASES = {
    "min_child_samples": "min_data_in_leaf",
    "subsample": "bagging_fraction",
    "subsample_freq": "bagging_freq",
    "colsample_bytree": "feature_fraction",
    "reg_lambda": "lambda_l2",
    "n_jobs": "num_threads",
}


def _lgb_params(params: dict, jobs: int) -> dict:
    """Map the sklearn-style defaults onto lgb.train's native parameter names."""
    out: dict = {}
    for key, value in params.items():
        if key in ("n_estimators", "verbose"):
            continue
        out[_LGB_ALIASES.get(key, key)] = value
    out["num_threads"] = int(jobs)
    out["verbosity"] = -1
    return out


def fit_symbol(df: pd.DataFrame, symbol: str, params: dict, allow_small: bool,
               min_rows: int, min_pos: int, backend: str = "numpy",
               embargo_ms: int = 0, val_frac: float = 0.15,
               test_frac: float = 0.15, min_oos_pos: int = 20,
               n_rounds: int | None = None, n_bins: int | None = None,
               lgbm_jobs: int = 2) -> dict | None:
    df = df.sort_values("ts").reset_index(drop=True)
    X = df[F.FEATURES].to_numpy(dtype=np.float32)
    ts = df["ts"].to_numpy()
    tr_m, va_m, te_m, split = _chrono_masks(ts, embargo_ms, val_frac, test_frac)
    out = {"symbol": symbol, "rows": int(len(df)), "split": split,
           "split_val": int(va_m.sum()), "split_test": int(te_m.sum()),
           "span_h": float((df["ts"].iloc[-1] - df["ts"].iloc[0]) / 3.6e6),
           "label_rate": {}, "models": {},
           "smoke": bool(len(df) < min_rows)}

    for target in ("y_up", "y_down"):
        y = df[target].to_numpy(dtype=np.int8)
        npos = int(y.sum())
        out["label_rate"][target] = float(npos / max(1, len(y)))
        if not allow_small and (len(df) < min_rows or npos < min_pos):
            out["models"][target] = {"skipped": f"insufficient data rows={len(df)} pos={npos} "
                                                f"(need rows>={min_rows}, pos>={min_pos})"}
            continue
        Xtr, ytr = X[tr_m], y[tr_m]
        Xva, yva = X[va_m], y[va_m]
        Xte, yte = X[te_m], y[te_m]
        if (len(Xtr) < 100 or len(Xva) < 50 or len(Xte) < 50
                or len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2):
            out["models"][target] = {
                "skipped": f"split degenerate train={len(Xtr)} val={len(Xva)} test={len(Xte)}"}
            continue
        if backend == "lightgbm":
            import lightgbm as lgb
            # Native API: the sklearn wrapper needs scikit-learn, and this
            # pipeline only needs a Booster.
            p = _lgb_params(params, lgbm_jobs)
            dtr = lgb.Dataset(Xtr, label=ytr, feature_name=F.FEATURES,
                              free_raw_data=False)
            dva = lgb.Dataset(Xva, label=yva, reference=dtr, free_raw_data=False)
            booster = lgb.train(p, dtr, num_boost_round=int(params.get("n_estimators", 200)),
                                valid_sets=[dva], valid_names=["val"],
                                callbacks=[lgb.early_stopping(30, verbose=False),
                                           lgb.log_evaluation(0)])
            p_va = booster.predict(Xva)
            p_te = booster.predict(Xte)
            p_tr = booster.predict(Xtr)
            best_iter = int(getattr(booster, "best_iteration", 0)
                            or params.get("n_estimators", 200))
            importance = dict(sorted(
                zip(F.FEATURES, [float(x) for x in booster.feature_importance("gain")]),
                key=lambda kv: -kv[1])[:8])
        else:
            kw = {}
            if n_rounds:
                kw["n_rounds"] = int(n_rounds)
            if n_bins:
                kw["n_bins"] = int(n_bins)
            booster = gbdt.StumpBooster(**kw).fit(Xtr, ytr, Xva, yva, F.FEATURES)
            p_va = booster.predict_proba(Xva)
            p_te = booster.predict_proba(Xte)
            p_tr = booster.predict_proba(Xtr)
            best_iter = len(booster.trees)
            counts: dict[str, int] = {}
            for t in booster.trees:
                nm = F.FEATURES[t["f"]]
                counts[nm] = counts.get(nm, 0) + 1
            importance = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8])
        # Threshold is chosen on validation, never on the rows the verdict is
        # reported on.
        thr, pr = pick_threshold(yva, p_va)
        npos_te = int(yte.sum())
        cut_rate = float((p_te >= thr).mean())
        te_pred = p_te >= thr
        tp = float((te_pred & (yte == 1)).sum())
        te_prec = tp / max(1.0, float(te_pred.sum()))
        te_rec = tp / max(1.0, float(npos_te))
        per_session = {}
        if "session" in df.columns:
            sess_te = df["session"].to_numpy()[te_m]
            for s in np.unique(sess_te):
                m = sess_te == s
                if m.sum() >= 30 and len(np.unique(yte[m])) == 2:
                    per_session[str(s)] = {"n": int(m.sum()),
                                           "auc": auc(yte[m], p_te[m]),
                                           "rate": float(yte[m].mean())}
        # The verdict must survive the untouched test block as well as validation:
        # a val-only rule marked a 0.09-precision test cell as usable.
        test_bar = bool(te_prec >= 0.45 and te_rec >= 0.20)
        usable = (bool(pr.get("met_bar", True)) and test_bar
                  and cut_rate <= 0.35 and npos_te >= min_oos_pos)
        out["models"][target] = {
            "usable": usable,
            "auc_train": auc(ytr, p_tr),
            "auc_val": auc(yva, p_va),
            "auc_oos": auc(yte, p_te),
            "brier_oos": brier(yte, p_te),
            "base_rate_oos": float(yte.mean()),
            "positives_oos": npos_te,
            "threshold": thr,
            "threshold_source": "validation",
            "at_threshold": pr,
            "test_at_threshold": {"precision": te_prec, "recall": te_rec,
                                  "met_bar": test_bar,
                                  "lift": te_prec / max(1e-9, float(yte.mean()))},
            "cut_rate": cut_rate,
            "best_iter": best_iter,
            "per_session": per_session,
            "feature_importance": importance,
            "booster": booster,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", required=True, help="comma list or 'all' (all recorded)")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--params-file", default="params/params.json")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--horizon-s", type=float, default=5.0)
    ap.add_argument("--k-bps", type=float, default=0.0, help="0 = auto (>= 3 ticks)")
    ap.add_argument("--grid-ms", type=int, default=0, help="0 = book events")
    ap.add_argument("--min-rows", type=int, default=2000)
    ap.add_argument("--min-pos", type=int, default=50)
    ap.add_argument("--allow-small", action="store_true")
    ap.add_argument("--backend", default="numpy", choices=["numpy", "lightgbm"],
                    help="numpy = bundled GBDT (no scipy); lightgbm for large datasets")
    ap.add_argument("--embargo-s", type=float, default=5.0,
                    help="gap between the train block and validation (the label horizon)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--min-oos-pos", type=int, default=20,
                    help="minimum positives in the test block before a side is usable")
    ap.add_argument("--n-rounds", type=int, default=0, help="0 = StumpBooster default")
    ap.add_argument("--n-bins", type=int, default=0, help="0 = StumpBooster default")
    ap.add_argument("--lgbm-jobs", type=int, default=2)
    ap.add_argument("--k-mode", default="fixed", choices=["fixed", "rate"],
                    help="rate = pick k from the target positive rate")
    ap.add_argument("--target-pos-rate", type=float, default=0.10)
    a = ap.parse_args()

    if a.symbols == "all":
        # every symbol we have a recording for on this venue, in registry order
        base = os.path.join(a.root, a.venue)
        syms = []
        if os.path.isdir(base):
            dirs = os.listdir(base)
            reg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "params", "params.json")
            known = {}
            if os.path.exists(a.params_file):
                blob = json.load(open(a.params_file, encoding="utf-8"))["markets"]
                known = {k.split(":", 1)[1]: k for k in blob if k.startswith(a.venue + ":")}
            for d in dirs:
                if d in known:
                    syms.append(d)
                elif d.replace("_", "/") in known:
                    syms.append(d.replace("_", "/"))
                else:
                    syms.append(d)          # best effort; load_dataset will 404 quietly
    else:
        syms = [s.strip() for s in a.symbols.split(",") if s.strip()]

    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for sym in syms:
        df = F.load_dataset(a.root, a.venue, sym, grid_ms=a.grid_ms, horizon_s=a.horizon_s,
                            k_bps=a.k_bps, k_mode=a.k_mode, target_pos_rate=a.target_pos_rate)
        if df.empty:
            print(f"[trainer] {sym}: no data, skip")
            continue
        res = fit_symbol(df, sym, DEFAULT_PARAMS, a.allow_small, a.min_rows, a.min_pos,
                         a.backend, embargo_ms=int(a.embargo_s * 1000),
                         val_frac=a.val_frac, test_frac=a.test_frac,
                         min_oos_pos=a.min_oos_pos,
                         n_rounds=a.n_rounds or None, n_bins=a.n_bins or None,
                         lgbm_jobs=a.lgbm_jobs)
        if res is None:
            continue
        d = os.path.join(a.out, a.venue, sym.replace("/", "_"))
        os.makedirs(d, exist_ok=True)
        for target, m in list(res["models"].items()):
            b = m.pop("booster", None)
            if b is None:
                continue
            if a.backend == "lightgbm":
                b.save_model(os.path.join(d, f"{target}.txt"))
            else:
                b.save(os.path.join(d, f"{target}.json"),
                       meta={"symbol": sym, "target": target, "k_bps": a.k_bps,
                             "horizon_s": a.horizon_s, "grid_ms": a.grid_ms,
                             "threshold": m.get("threshold")})
        res["label_rate"] = {k: float(v) for k, v in res["label_rate"].items()}
        with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, default=float)
        summary[sym] = res
        line = f"[trainer] {sym:12} rows={res['rows']:6d} span={res['span_h']:5.2f}h"
        for target in ("y_up", "y_down"):
            m = res["models"].get(target, {})
            if "auc_oos" in m:
                line += (f" | {target}: auc={m['auc_oos']:.3f} base={m['base_rate_oos']:.3f} "
                         f"thr={m['threshold']:.3f} cut={m['cut_rate']:.3f} "
                         f"P={m['at_threshold'].get('precision', float('nan')):.2f}")
            else:
                line += f" | {target}: SKIP({m.get('skipped', '?')})"
        print(line)

    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"[trainer] wrote {a.out}/summary.json ({len(summary)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
