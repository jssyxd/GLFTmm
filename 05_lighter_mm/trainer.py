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


def fit_symbol(df: pd.DataFrame, symbol: str, params: dict, allow_small: bool,
               min_rows: int, min_pos: int, backend: str = "numpy") -> dict | None:
    df = df.sort_values("ts").reset_index(drop=True)
    X = df[F.FEATURES].to_numpy(dtype=np.float32)
    split = int(len(df) * 0.70)
    out = {"symbol": symbol, "rows": int(len(df)), "split": split,
           "span_h": float((df["ts"].iloc[-1] - df["ts"].iloc[0]) / 3.6e6),
           "label_rate": {}, "models": {}, "smoke": bool(len(df) < min_rows or allow_small and False)}

    for target in ("y_up", "y_down"):
        y = df[target].to_numpy(dtype=np.int8)
        npos = int(y.sum())
        out["label_rate"][target] = float(npos / max(1, len(y)))
        if not allow_small and (len(df) < min_rows or npos < min_pos):
            out["models"][target] = {"skipped": f"insufficient data rows={len(df)} pos={npos} "
                                                f"(need rows>={min_rows}, pos>={min_pos})"}
            continue
        Xtr, ytr = X[:split], y[:split]
        Xte, yte = X[split:], y[split:]
        if len(np.unique(ytr)) < 2:
            out["models"][target] = {"skipped": "train split has a single class"}
            continue
        if backend == "lightgbm":
            import lightgbm as lgb
            clf = lgb.LGBMClassifier(**params)
            clf.fit(Xtr, ytr, eval_set=[(Xte, yte)], eval_metric="auc",
                    callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])
            p_te = clf.predict_proba(Xte)[:, 1]
            p_tr = clf.predict_proba(Xtr)[:, 1]
            best_iter = int(getattr(clf, "best_iteration_", 0) or params["n_estimators"])
            importance = dict(sorted(zip(F.FEATURES, [float(x) for x in clf.feature_importances_]),
                                     key=lambda kv: -kv[1])[:8])
            booster = clf.booster_
        else:
            booster = gbdt.StumpBooster().fit(Xtr, ytr, Xte, yte, F.FEATURES)
            p_te = booster.predict_proba(Xte)
            p_tr = booster.predict_proba(Xtr)
            best_iter = len(booster.trees)
            counts: dict[str, int] = {}
            for t in booster.trees:
                nm = F.FEATURES[t["f"]]
                counts[nm] = counts.get(nm, 0) + 1
            importance = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8])
        thr, pr = pick_threshold(yte, p_te)
        per_session = {}
        if "session" in df.columns:
            sess_te = df["session"].iloc[split:].to_numpy()
            for s in np.unique(sess_te):
                m = sess_te == s
                if m.sum() >= 30:
                    per_session[str(s)] = {"n": int(m.sum()),
                                           "auc": auc(yte[m], p_te[m]),
                                           "rate": float(yte[m].mean())}
        cut_rate = float((p_te >= thr).mean())
        # A gate that fires 97% of the time is not a gate, it is a shutdown.
        usable = bool(pr.get("met_bar", True)) and cut_rate <= 0.35
        out["models"][target] = {
            "usable": usable,
            "auc_train": auc(ytr, p_tr),
            "auc_oos": auc(yte, p_te),
            "brier_oos": brier(yte, p_te),
            "base_rate_oos": float(yte.mean()),
            "threshold": thr,
            "at_threshold": pr,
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
        df = F.load_dataset(a.root, a.venue, sym, grid_ms=a.grid_ms, horizon_s=a.horizon_s, k_bps=a.k_bps)
        if df.empty:
            print(f"[trainer] {sym}: no data, skip")
            continue
        res = fit_symbol(df, sym, DEFAULT_PARAMS, a.allow_small, a.min_rows, a.min_pos, a.backend)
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
