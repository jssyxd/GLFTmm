"""Rolling (walk-forward) training: per-symbol toxicity parameters with no forward peeking.

Why not `trainer.py`: that fits one 70/30 split and reports the AUC of a single holdout.
On 45 minutes of data a single split is a coin flip; the honest question is "does the same
decision rule survive several consecutive out-of-sample windows", which needs folds.

Fold construction (time only, no shuffling):

    |<------ train ------>|purge|<-- test -->|
    t0                  t1     t1+H        t1+H+T

* purge = label horizon H (default 5 s) + 5 s of slack. A row at the end of train has a
  label that looks into the test window; without the purge the test AUC is inflated.
* rolling (default): train window is a fixed `--train-min`; anchored: train always starts
  at the first row.
* threshold is chosen on the *tail* of the train window (last 25 %), never on test.
* metrics are reported per session (RTH / OFF) because a gate that only works outside
  US hours is a different product.

* metric rows are also split by US session, but the primary output can be bucketed:
  `--bucket each` trains and evaluates a separate rolling model per market state
  (`PRE` / `RTH` / `POST` / `OFF`, the last one = overnight + weekend + holiday).
  The bucket is the US equity clock applied to every underlying (`regime.bucket_of`),
  because a 24/7 token still lives inside the US information environment.

Outputs `data/walkforward/<venue>_<symbol>.json` (folds + chosen parameters) and
`params/ml_params.json` (what `run_mm` should load), plus `data/walkforward/summary.md`.
With `--bucket each` the fold files go to `data/walkforward/<bucket>/` (so
`nt_backtest.py --walk-forward --wf-dir data/walkforward/off` works unchanged), the
params keys gain a `:<bucket>` suffix, and the summary is `buckets_summary.md`.

Usage:
  uv run --with pandas --with numpy python 05_lighter_mm/walkforward.py \
      --venue rh --symbols all --train-min 20 --test-min 5
  ... --bucket each          # one model per market state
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
import regime as R  # noqa: E402
from trainer import auc, brier, pick_threshold  # noqa: E402

DEFAULT_GAP_MS = 5 * 60_000     # a hole longer than this means the recorder stopped
MIN_TRAIN_ROWS = 300
MIN_TEST_ROWS = 100
MIN_TRAIN_POS = 20
MIN_TEST_POS = 5


def contiguous_segments(ts: np.ndarray, gap_ms: int) -> list[tuple[int, int]]:
    """Row index ranges separated by recording gaps.

    The recordings are not continuous: `data/raw` holds a 45-minute session plus a
    short overnight one, 32 hours apart. Folding on the raw time axis would fabricate
    hundreds of empty folds (observed: 389) and average models trained on nothing.
    """
    if len(ts) == 0:
        return []
    cuts = [0]
    for i in range(1, len(ts)):
        if int(ts[i]) - int(ts[i - 1]) > gap_ms:
            cuts.append(i)
    cuts.append(len(ts))
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


def make_folds(ts: np.ndarray, train_min: float, test_min: float, purge_min: float,
               anchored: bool, gap_ms: int | None = None) -> list[dict]:
    """Return [{train_start, train_end, test_start, test_end}] in ms, per contiguous segment."""
    train_ms = int(train_min * 60_000)
    test_ms = int(test_min * 60_000)
    purge_ms = int(purge_min * 60_000)
    gap_ms = gap_ms if gap_ms is not None else DEFAULT_GAP_MS
    folds: list[dict] = []
    for lo, hi in contiguous_segments(ts, gap_ms):
        seg = ts[lo:hi]
        if len(seg) < 2:
            continue
        t_first, t_last = int(seg[0]), int(seg[-1])
        train_end = t_first + train_ms
        while True:
            test_start = train_end + purge_ms
            test_end = test_start + test_ms
            if test_end > t_last:
                break
            folds.append(dict(train_start=t_first if anchored else train_end - train_ms,
                              train_end=train_end, test_start=test_start, test_end=test_end,
                              segment=(lo, hi)))
            train_end += test_ms
    return folds


def _slice(df: pd.DataFrame, t0: int, t1: int) -> pd.DataFrame:
    return df[(df["ts"] >= t0) & (df["ts"] < t1)]


def _session_of(ts_ms: int, symbol: str) -> str:
    s = R.session_of(int(ts_ms), symbol)
    return "RTH" if s.name == "RTH" else s.name


def _eval(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    if len(y) == 0:
        return {"rows": 0}
    fired = p >= thr
    tp = int((fired & (y == 1)).sum())
    out = {
        "rows": int(len(y)),
        "base_rate": float(y.mean()),
        "auc": auc(y, p),
        "brier": brier(y, p),
        "cut_rate": float(fired.mean()),
        "precision": float(tp / max(1, fired.sum())),
        "recall": float(tp / max(1, int(y.sum()))),
        "positives": int(y.sum()),
    }
    return out


def _verdict_reason(usable: bool, pass_rate: float, n_folds: int, med_auc: float,
                    med_prec: float, med_cut: float, target_precision: float) -> str:
    if usable:
        return (f"{int(round(pass_rate * n_folds))}/{n_folds} folds clear the bar "
                f"(precision>={target_precision}, cut<=0.35, auc>=0.55)")
    fails = []
    npass = int(round(pass_rate * n_folds))
    if pass_rate < 0.75:
        fails.append(f"{npass}/{n_folds} folds clear the bar (need 75%)")
    if np.isnan(med_auc) or med_auc < 0.55:
        fails.append(f"median auc {med_auc:.2f} (need >=0.55)")
    if med_prec < target_precision:
        fails.append(f"median precision {med_prec:.2f} (need {target_precision})")
    if med_cut > 0.35:
        fails.append(f"median cut {med_cut:.2f} (need <=0.35)")
    return "fails: " + "; ".join(fails) if fails else "unusable for an unlisted reason"


def walk_forward(df: pd.DataFrame, symbol: str, venue: str, a) -> dict:
    df = df.sort_values("ts").reset_index(drop=True)
    ts = df["ts"].to_numpy()
    gap_ms = int(a.gap_min * 60_000)
    folds = make_folds(ts, a.train_min, a.test_min, a.purge_min, a.anchored, gap_ms)
    res = {"symbol": f"{venue}:{symbol}", "rows": int(len(df)),
           "span_h": round((int(ts[-1]) - int(ts[0])) / 3.6e6, 3),
           "data_latest_ts": int(ts[-1]),
           "coverage_h": round(sum((int(ts[hi - 1]) - int(ts[lo])) for lo, hi in
                                   contiguous_segments(ts, int(a.gap_min * 60_000))) / 3.6e6, 3),
           "skipped_folds": 0,
           "folds": [], "params": {}, "skipped": None}
    if len(folds) < a.min_folds:
        res["skipped"] = f"only {len(folds)} fold(s) fit the {a.train_min}+{a.test_min} min budget"
        return res

    per_target: dict[str, list[dict]] = {"y_up": [], "y_down": []}
    for k, fd in enumerate(folds, 1):
        tr = _slice(df, fd["train_start"], fd["train_end"])
        te = _slice(df, fd["test_start"], fd["test_end"])
        rec = {"fold": k,
               "train_start": int(fd["train_start"]), "train_end": int(fd["train_end"]),
               "test_start": int(fd["test_start"]), "test_end": int(fd["test_end"]),
               "train_rows": int(len(tr)), "test_rows": int(len(te))}
        if len(tr) < MIN_TRAIN_ROWS or len(te) < MIN_TEST_ROWS:
            rec["skipped"] = f"insufficient rows (train {len(tr)}, test {len(te)})"
            res["skipped_folds"] = res.get("skipped_folds", 0) + 1
            continue
        # threshold is chosen on the last 25 % of the train window only
        inner = int(len(tr) * 0.75)
        fit_df, val_df = tr.iloc[:inner], tr.iloc[inner:]
        Xfit = fit_df[F.FEATURES].to_numpy(dtype=np.float32)
        Xval = val_df[F.FEATURES].to_numpy(dtype=np.float32)
        Xte = te[F.FEATURES].to_numpy(dtype=np.float32)
        for target in ("y_up", "y_down"):
            yfit = fit_df[target].to_numpy(dtype=np.int8)
            yval = val_df[target].to_numpy(dtype=np.int8)
            yte = te[target].to_numpy(dtype=np.int8)
            if yfit.sum() < MIN_TRAIN_POS or yfit.sum() == len(yfit):
                rec[target] = {"skipped": f"train positives {int(yfit.sum())}"}
                continue
            booster = gbdt.StumpBooster().fit(Xfit, yfit, Xval, yval, F.FEATURES)
            p_val = booster.predict_proba(Xval)
            p_te = booster.predict_proba(Xte)
            thr, val_stats = pick_threshold(yval, p_val, a.target_precision, a.min_recall)
            m = _eval(yte, p_te, thr)
            m.update({"threshold": float(thr), "val_precision": val_stats.get("precision"),
                      "val_recall": val_stats.get("recall")})
            # per-session test metrics
            sess = np.array([_session_of(t, symbol) for t in te["ts"].to_numpy()])
            m["per_session"] = {}
            for name in sorted(set(sess)):
                idx = sess == name
                if idx.sum() >= 30:
                    m["per_session"][name] = _eval(yte[idx], p_te[idx], thr)
            rec[target] = m
            if int(yte.sum()) >= MIN_TEST_POS and not np.isnan(m["auc"]):
                per_target[target].append(m)
        res["folds"].append(rec)

    for target, rows in per_target.items():
        if not rows:
            res["params"][target] = {"usable": False, "reason": "no fold produced a model"}
            continue
        thr = float(np.median([m["threshold"] for m in rows]))
        prec = [m["precision"] for m in rows]
        aucs = [m["auc"] for m in rows if not np.isnan(m["auc"])]
        cuts = [m["cut_rate"] for m in rows]
        base = [m["base_rate"] for m in rows]
        med_prec = float(np.median(prec))
        med_auc = float(np.median(aucs)) if aucs else float("nan")
        med_cut = float(np.median(cuts))
        # A gate that clears the bar in 2 of 4 windows is a coin flip: require the rule to
        # hold in >=75 % of folds, not just on the median (XAG y_down passed on the median
        # while two folds sat at precision 0.33).
        passes = [m["precision"] >= a.target_precision and m["cut_rate"] <= 0.35
                  and not np.isnan(m["auc"]) and m["auc"] >= 0.55 for m in rows]
        pass_rate = float(sum(passes) / len(passes))
        usable = bool(pass_rate >= 0.75 and not np.isnan(med_auc) and med_auc >= 0.55)
        res["params"][target] = {
            "threshold": round(thr, 4),
            "usable": usable,
            "folds": len(rows),
            "median_auc": round(med_auc, 3),
            "median_precision": round(med_prec, 3),
            "median_cut_rate": round(med_cut, 3),
            "median_base_rate": round(float(np.median(base)), 3),
            "fold_aucs": [round(x, 3) for x in aucs],
            "fold_precisions": [round(x, 3) for x in prec],
            "fold_pass_rate": round(pass_rate, 2),
            "reason": _verdict_reason(usable, pass_rate, len(rows), med_auc, med_prec,
                                      med_cut, a.target_precision),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", default="all")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="data/walkforward")
    ap.add_argument("--params-out", default="params/ml_params.json")
    ap.add_argument("--train-min", type=float, default=20.0)
    ap.add_argument("--test-min", type=float, default=5.0)
    ap.add_argument("--purge-min", type=float, default=1.0)
    ap.add_argument("--horizon-s", type=float, default=5.0)
    ap.add_argument("--k-bps", type=float, default=0.0)
    ap.add_argument("--min-folds", type=int, default=2)
    ap.add_argument("--bucket", default="all",
                    help="all | each | pre | rth | post | off - train per market state "
                         "(US equity clock, see regime.bucket_of)")
    ap.add_argument("--min-bucket-rows", type=int, default=300,
                    help="skip a bucket with fewer feature rows than this")
    ap.add_argument("--gap-min", type=float, default=5.0,
                    help="a hole longer than this splits the recording into separate segments")
    ap.add_argument("--anchored", action="store_true")
    ap.add_argument("--target-precision", type=float, default=0.45)
    ap.add_argument("--min-recall", type=float, default=0.20)
    a = ap.parse_args()
    a.purge_min = max(a.purge_min, a.horizon_s / 60.0 + 5.0 / 60.0)

    base = os.path.join(a.root, a.venue)
    if a.symbols == "all":
        syms = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    else:
        syms = [s.strip() for s in a.symbols.split(",") if s.strip()]

    os.makedirs(a.out, exist_ok=True)
    if a.bucket == "each":
        buckets: list[str | None] = list(R.BUCKETS)
    elif a.bucket in ("all", ""):
        buckets = [None]
    else:
        name = a.bucket.upper()
        if name not in R.BUCKETS:
            print(f"[wf] unknown bucket {a.bucket!r}; choose all|each|{'|'.join(x.lower() for x in R.BUCKETS)}")
            return 2
        buckets = [name]
    summary_name = ("summary.md" if buckets == [None]
                    else "buckets_summary.md" if len(buckets) > 1
                    else f"{buckets[0].lower()}_summary.md")

    ml_params, summary = {}, []
    for sym in syms:
        df = F.load_dataset(a.root, a.venue, sym, horizon_s=a.horizon_s, k_bps=a.k_bps)
        if df.empty:
            print(f"[wf] {sym}: no data")
            continue
        k_bps = float(df.attrs.get("k_bps", a.k_bps))
        for bucket in buckets:
            label = bucket or "all"
            sub = df
            if bucket is not None:
                mask = np.array([R.bucket_of(t) == bucket for t in df["ts"].to_numpy()], dtype=bool)
                sub = df[mask].reset_index(drop=True)
            if len(sub) < a.min_bucket_rows:
                res = {"symbol": f"{a.venue}:{sym}", "rows": int(len(sub)), "bucket": label,
                       "skipped": f"only {len(sub)} rows in bucket {label} "
                                  f"(min {a.min_bucket_rows})"}
            else:
                res = walk_forward(sub, sym, a.venue, a)
                res["bucket"] = label
                res["k_bps"] = k_bps
            tag = "" if bucket is None else bucket.lower()
            out_dir = a.out if bucket is None else os.path.join(a.out, tag)
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"{a.venue}_{sym.replace('/', '_')}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1, default=float)
            key = f"{a.venue}:{sym}" + ("" if bucket is None else f":{tag}")
            evaluated = len({m for t in ("y_up", "y_down")
                             for m in range(len(res.get("folds", ())))
                             if res["folds"][m].get(t, {}).get("auc") is not None})
            ml_params[key] = {"bucket": label, "k_bps": k_bps, "horizon_s": a.horizon_s,
                              "span_h": res.get("span_h"),
                              "coverage_h": res.get("coverage_h"),
                              "folds": evaluated,
                              "rows": res.get("rows"),
                              "params": res.get("params", {})}
            summary.append(res)
            if res.get("skipped"):
                print(f"[wf] {sym:10s} {label:4s} rows={res['rows']:6d} {res['skipped']}")
            else:
                u = res["params"]["y_up"]
                d = res["params"]["y_down"]
                print(f"[wf] {sym:10s} {label:4s} rows={res['rows']:6d} folds={len(res['folds'])} "
                      f"up auc={u.get('median_auc')} P={u.get('median_precision')} usable={u.get('usable')} | "
                      f"dn auc={d.get('median_auc')} P={d.get('median_precision')} usable={d.get('usable')}")

    with open(a.params_out, "w", encoding="utf-8") as fh:
        json.dump({"meta": {"generated": "walkforward.py", "train_min": a.train_min,
                            "test_min": a.test_min, "purge_min": a.purge_min,
                            "horizon_s": a.horizon_s, "buckets": [b or "all" for b in buckets]},
                   "markets": ml_params}, fh, indent=1, default=float)

    lines = ["# Rolling (walk-forward) training summary", "",
             f"train {a.train_min} min / test {a.test_min} min / purge {a.purge_min:.2f} min, "
             f"threshold picked on the train tail, metrics on the test fold.", "",
             "| symbol | bucket | rows | coverage h | folds | up auc | up P | up cut | up pass | up usable | dn auc | dn P | dn cut | dn pass | dn usable |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in summary:
        if r.get("skipped"):
            lines.append(f"| {r['symbol']} | {r.get('bucket', 'all')} | {r['rows']} | — | 0 | — | — | — | — | — | — | — | — | — | — |")
            continue
        u, d = r["params"]["y_up"], r["params"]["y_down"]
        nf = len({m for t in ("y_up", "y_down") for m in range(len(r["folds"]))
                  if r["folds"][m].get(t, {}).get("auc") is not None})
        lines.append(f"| {r['symbol']} | {r.get('bucket', 'all')} | {r['rows']} | {r.get('coverage_h')} | {nf} | "
                     f"{u.get('median_auc')} | {u.get('median_precision')} | {u.get('median_cut_rate')} | "
                     f"{u.get('fold_pass_rate')} | {u.get('usable')} | "
                     f"{d.get('median_auc')} | {d.get('median_precision')} | {d.get('median_cut_rate')} | "
                     f"{d.get('fold_pass_rate')} | {d.get('usable')} |")
    with open(os.path.join(a.out, summary_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[wf] wrote {a.out}/ ({summary_name}) and {a.params_out} ({len(ml_params)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
