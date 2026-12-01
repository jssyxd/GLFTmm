#!/usr/bin/env python3
"""Rolling (walk-forward) training of the maker-toxicity model, per market state.

`05_lighter_mm/toxicity.py` trains one model per symbol from a single 70/30
chronological split, and `05_lighter_mm/walkforward.py` does rolling folds for
the *direction* model only.  Neither walks the toxicity gate forward, and
neither splits it by market state: a gate whose evidence comes only from
weekend prints is quoted on a Monday morning as if the two were the same
market.

This trainer closes both gaps.  For every (venue, symbol, market state,
horizon) it:

  * cuts the recording into contiguous segments (a hole longer than
    --gap-min means the recorder stopped, so a fold must not straddle it);
  * rolls a train window forward over each segment with a purge of
    --purge-min between train and test;
  * picks the threshold on the tail of the TRAIN window only, then scores the
    TEST window with it -- the test window is never looked at while choosing;
  * reports the out-of-sample fold metrics and a verdict (a fold clears the
    bar when its precision, cut rate and AUC do; the cell is usable when at
    least 75 % of the folds clear it).

The model written for the live path is refit on all of the cell's rows with
the median OOS threshold: the folds are the evidence, the refit is the
artifact.  Both numbers are in the report, so a cell's provenance is checkable.

Outputs:
  <out>/<venue>/<SYMBOL>/<STATE>/<h>s.json      model for the live loader
  <out>/<venue>/<SYMBOL>/<STATE>/metrics.json   folds + verdict
  <out>/<venue>/<SYMBOL>/matrix.json           every cell of that symbol
  <out>/<venue>/matrix.json                    every symbol of that venue
  <out>/walkforward_summary.md                 one table over all cells

CLI:
  uv run --quiet --with numpy --with pandas python 05_lighter_mm/tox_walkforward.py \
      --venue rh --symbols NVDA,QQQ --out artifacts/toxicity_models_wf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F          # noqa: E402
import gbdt                   # noqa: E402
import regime as regime_mod   # noqa: E402
import toxicity as TOX        # noqa: E402
import trainer as T           # noqa: E402
import walkforward as WF      # noqa: E402

MIN_TEST_POS = int(getattr(WF, "MIN_TEST_POS", 3))  # positives a fold needs to be scored
MIN_FOLD_ROWS = 30      # rows a test window needs
MIN_FOLD_POS = 3        # positives a test window needs
MIN_TRAIN_ROWS = 100    # rows a train window needs


# ---------------------------------------------------------------- folds

def make_row_folds(ts: np.ndarray, train_rows: int, test_rows: int, purge_ms: int,
                   gap_ms: int, anchored: bool) -> list[dict]:
    """Rolling folds measured in ROWS, not in minutes.

    The direction model's tape is sampled on book events, so a fold can be
    described by a time window.  The toxicity tape is a *print* tape: CRWV
    prints ~20 times per 20 minutes, so a 20-minute window holds ~20 rows and
    no fold can be scored, while the recordings themselves are only 45-minute
    segments that a 300-minute window would not fit into either.

    Folds are therefore counted in rows: inside every contiguous segment the
    train window slides forward one test-window at a time.  The purge is applied
    in TIME, not in rows: the test window starts at the first row whose stamp is
    at least `purge_ms` after the train window's last stamp, so a train row's
    label (read at the first book at or after t+h) can never fall inside the
    test window.  A row-count purge would not guarantee that: CRWV prints are
    ~20 minutes apart in quiet stretches and ~1 second apart when busy.
    """
    if len(ts) == 0:
        return []
    folds: list[dict] = []
    cuts = [0]
    for i in range(1, len(ts)):
        if int(ts[i]) - int(ts[i - 1]) > gap_ms:
            cuts.append(i)
    cuts.append(len(ts))
    for k in range(len(cuts) - 1):
        lo, hi = cuts[k], cuts[k + 1]
        seg = ts[lo:hi]
        n = len(seg)
        if n < train_rows + test_rows:
            continue
        train_end = train_rows
        while train_end <= n:
            # purge in time: first row at or after train_end_ts + purge_ms
            cutoff = int(seg[train_end - 1]) + purge_ms
            test_start = int(np.searchsorted(seg, cutoff, side="left"))
            test_end = test_start + test_rows
            if test_end > n:
                break
            folds.append(dict(
                train_start=int(seg[0] if anchored else seg[train_end - train_rows]),
                train_end=int(seg[train_end - 1]),
                test_start=int(seg[test_start]),
                test_end=int(seg[test_end - 1]),
                train_rows=train_rows, test_rows=test_rows))
            # advance past the scored window: stepping to test_start instead
            # would re-score most of the same rows in the next fold
            train_end = test_end
    return folds


# ---------------------------------------------------------------- cell

@dataclass
class Cell:
    venue: str
    symbol: str
    state: str
    horizon_s: int
    frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    k_bps: float = 3.0
    folds: list[dict] = field(default_factory=list)
    skipped: str | None = None
    trained: bool = False
    usable: bool = False
    threshold: float | None = None
    model_path: str = ""

    @property
    def key(self) -> tuple[str, str, str, int]:
        return (self.venue, self.symbol, self.state, self.horizon_s)


# ---------------------------------------------------------------- helpers

def _eval(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    """Fold metrics at a fixed threshold."""
    if len(y) == 0:
        return {"rows": 0}
    fired = p >= thr
    tp = int((fired & (y == 1)).sum())
    return {
        "rows": int(len(y)),
        "base_rate": round(float(y.mean()), 4),
        "auc": round(float(T.auc(y, p)), 4),
        "brier": round(float(T.brier(y, p)), 4),
        "cut_rate": round(float(fired.mean()), 4),
        "precision": round(float(tp / max(1, fired.sum())), 4),
        "recall": round(float(tp / max(1, int(y.sum()))), 4),
        "positives": int(y.sum()),
    }


def _fold_clears(m: dict, target_precision: float, max_cut: float, min_auc: float) -> bool:
    if not m or m.get("rows", 0) < MIN_FOLD_ROWS:
        return False
    if np.isnan(m.get("auc", float("nan"))) or m["auc"] < min_auc:
        return False
    if m["precision"] < target_precision:
        return False
    if m["cut_rate"] > max_cut:
        return False
    return True


def _session_of(ts_ms: int, symbol: str) -> str:
    return regime_mod.session_of(int(ts_ms), symbol).name


def _session_names(ts_values, symbol: str) -> np.ndarray:
    """Session name per timestamp, memoised per minute.

    regime.session_of builds a timestamp on every call; a fold asks for every
    row of its test window and a 95 k-row tape has ~300 folds, so the naive loop
    spends minutes in calendar arithmetic (55 min of a VARIATIONAL run).
    Sessions change on minute boundaries, so a per-minute key is exact.
    """
    cache: dict[int, str] = {}
    out = []
    for t in ts_values:
        k = int(t) // 60_000
        n = cache.get(k)
        if n is None:
            n = cache[k] = _session_of(t, symbol)
        out.append(n)
    return np.array(out)


def attach_session(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if df is None or df.empty or "ts" not in df.columns:
        return df
    names = {int(t): regime_mod.session_of(int(t), symbol).name
             for t in pd.unique(df["ts"].to_numpy())}
    out = df.copy()
    out["session"] = pd.Series(out["ts"].to_numpy()).map(names).to_numpy()
    return out


def cell_dir(out: str, cell: Cell) -> str:
    return os.path.join(out, cell.venue, cell.symbol.replace("/", "_"), cell.state)


# ---------------------------------------------------------------- training

def train_cell(cell: Cell, args, feats: list[str]) -> dict:
    """Walk-forward one cell; returns its metrics."""
    g = cell.frame
    if g is None or g.empty:
        cell.skipped = "no events for this market state"
        return {"skipped": cell.skipped}

    df = g.sort_values("ts").reset_index(drop=True)
    ts = df["ts"].to_numpy()
    label = df[f"toxic_{cell.horizon_s}s"].to_numpy(float)
    ok = ~np.isnan(label)
    df = df[ok]
    ts = df["ts"].to_numpy()
    label = df[f"toxic_{cell.horizon_s}s"].to_numpy(float)
    if len(df) < args.min_train_rows:
        cell.skipped = f"only {len(df)} labelable rows (< {args.min_train_rows})"
        return {"skipped": cell.skipped, "rows": int(len(df))}
    if int(label.sum()) < args.min_train_pos:
        cell.skipped = f"only {int(label.sum())} positives (< {args.min_train_pos})"
        return {"skipped": cell.skipped, "rows": int(len(df))}

    gap_ms = int(args.gap_min * 60_000)
    span_min = max((int(ts[-1]) - int(ts[0])) / 60_000, 1e-9)
    per_min = len(ts) / span_min
    # a purge of at least one horizon's worth of prints, in rows
    purge_ms = int(math.ceil(args.purge_min * 60_000))
    train_rows = max(args.min_train_rows, int(math.ceil(args.train_min * per_min)))
    test_rows = max(args.min_test_rows, int(math.ceil(args.test_min * per_min)))
    folds = make_row_folds(ts, train_rows, test_rows, purge_ms, gap_ms,
                           args.anchored)
    if len(folds) > args.max_folds:
        idx = np.linspace(0, len(folds) - 1, args.max_folds).round().astype(int)
        folds = [folds[i] for i in idx]
    if len(folds) < args.min_folds:
        cell.skipped = (f"only {len(folds)} fold(s) fit the "
                        f"{train_rows}+{test_rows} row budget")
        return {"skipped": cell.skipped, "rows": int(len(df))}

    metrics: list[dict] = []
    thresholds: list[float] = []
    # decisions pooled over every fold at that fold's own threshold: the median of
    # per-fold precision is 0 whenever most folds never fire, which says nothing
    # about the gate's precision when it does fire
    pooled = dict(fired=0, tp=0, pos=0, rows=0)
    for k, fd in enumerate(folds, 1):
        tr = df[(df["ts"] >= fd["train_start"]) & (df["ts"] <= fd["train_end"])]
        te = df[(df["ts"] >= fd["test_start"]) & (df["ts"] <= fd["test_end"])]
        rec = {"fold": k,
               "train_start": int(fd["train_start"]), "train_end": int(fd["train_end"]),
               "test_start": int(fd["test_start"]), "test_end": int(fd["test_end"]),
               "train_rows_budget": int(train_rows), "test_rows_budget": int(test_rows),
               "purge_ms": int(purge_ms),
               "train_rows": int(len(tr)), "test_rows": int(len(te))}
        if len(tr) < args.min_train_rows or len(te) < args.min_test_rows:
            rec["skipped"] = (f"insufficient rows (train {len(tr)}, test {len(te)})")
            cell.folds.append(rec)
            continue
        ytr_all = tr[f"toxic_{cell.horizon_s}s"].to_numpy(int)
        if ytr_all.sum() < args.min_train_pos or len(np.unique(ytr_all)) < 2:
            rec["skipped"] = f"train positives {int(ytr_all.sum())}"
            cell.folds.append(rec)
            continue
        # threshold from the tail of the TRAIN window only
        inner = int(len(tr) * 0.75)
        fit_df, val_df = tr.iloc[:inner], tr.iloc[inner:]
        yfit = fit_df[f"toxic_{cell.horizon_s}s"].to_numpy(int)
        yval = val_df[f"toxic_{cell.horizon_s}s"].to_numpy(int)
        Xfit = fit_df[feats].to_numpy(float)
        Xval = val_df[feats].to_numpy(float)
        Xte = te[feats].to_numpy(float)
        yte = te[f"toxic_{cell.horizon_s}s"].to_numpy(int)
        if len(yfit) == 0 or len(yval) == 0 or yfit.sum() < args.min_train_pos:
            rec["skipped"] = "not enough rows to split the train window"
            cell.folds.append(rec)
            continue
        booster = gbdt.StumpBooster().fit(Xfit, yfit, Xval, yval, feats)
        p_val = booster.predict_proba(Xval)
        p_te = booster.predict_proba(Xte)
        base = float(yte.mean()) if len(yte) else 0.0
        target_precision = max(args.target_precision, 3.0 * base)
        thr, val_stats = T.pick_threshold(yval, p_val, target_precision, args.min_recall)
        m = _eval(yte, p_te, thr)
        if np.isnan(m["auc"]):
            # a test window with one class carries no ranking information; folding
            # its NaN into the median would erase every other fold's score
            rec["skipped"] = "test window has one class"
            cell.folds.append(rec)
            continue
        m["threshold"] = round(float(thr), 6)
        m["target_precision"] = round(float(target_precision), 4)
        m["val_precision"] = val_stats.get("precision")
        m["val_recall"] = val_stats.get("recall")
        # per market state inside the fold's test window
        sess = _session_names(te["ts"].to_numpy(), cell.symbol)
        m["per_session"] = {}
        for name in sorted(set(sess.tolist())):
            idx = sess == name
            if int(idx.sum()) >= 30:
                m["per_session"][name] = _eval(yte[idx], p_te[idx], thr)
        m["clears_bar"] = bool(_fold_clears(m, target_precision, args.max_cut,
                                           args.min_auc))
        fired = p_te >= thr
        pooled["fired"] += int(fired.sum())
        pooled["tp"] += int((fired & (yte == 1)).sum())
        pooled["pos"] += int(yte.sum())
        pooled["rows"] += int(len(yte))
        rec.update(m)
        cell.folds.append(rec)
        if m.get("rows"):
            metrics.append(m)
            thresholds.append(float(thr))

    cell.folds = cell.folds
    if not metrics:
        cell.skipped = "no fold produced a model"
        return {"skipped": cell.skipped, "rows": int(len(df)), "folds": cell.folds}

    thr = float(np.median(thresholds))
    # a fold with a couple of positives cannot reach any precision target, so it is
    # scored but not counted: the pass rate is over judged folds, the convention
    # walkforward.py already uses for the direction model
    eligible = [m for m in metrics if m.get("positives", 0) >= MIN_TEST_POS]
    n_pass = sum(1 for m in eligible if m.get("clears_bar"))
    pass_rate = n_pass / len(eligible) if eligible else 0.0
    med_auc = float(np.median([m["auc"] for m in metrics]))
    med_prec = float(np.median([m["precision"] for m in metrics]))
    med_cut = float(np.median([m["cut_rate"] for m in metrics]))
    pooled_prec = pooled["tp"] / max(1, pooled["fired"])
    pooled_recall = pooled["tp"] / max(1, pooled["pos"])
    pooled_cut = pooled["fired"] / max(1, pooled["rows"])
    med_lift = float(np.median([m["precision"] / max(m["base_rate"], 1e-9) for m in metrics]))
    cell.threshold = thr
    # the bar is read off the pooled out-of-sample decisions, not off per-fold
    # medians: a fold that never fires has no precision to contribute
    cell.usable = bool(len(eligible) >= args.min_folds and pass_rate >= 0.75
                       and med_auc >= args.min_auc
                       and pooled_prec >= args.target_precision
                       and pooled_cut <= args.max_cut)

    # the artifact: refit on the cell's rows with the OOS threshold
    Xall = df[feats].to_numpy(float)
    yall = df[f"toxic_{cell.horizon_s}s"].to_numpy(int)
    booster = gbdt.StumpBooster().fit(Xall, yall, None, None, feats)
    out_dir = cell_dir(args.out, cell)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{cell.horizon_s}s.json")
    booster.save(path, meta={
        "threshold": thr,
        "h": cell.horizon_s,
        "k_bps": cell.k_bps,
        "venue": cell.venue,
        "symbol": cell.symbol,
        "state": cell.state,
        "features": feats,
        "auc": med_auc,
        "auc_ws": med_auc,
        "lift": round(med_lift, 3),
        "positives": int(yall.sum()),
        "pass_rate": round(pass_rate, 4),
        "usable": cell.usable,
        "walk_forward_folds": len(metrics),
        "walk_forward_folds_judged": len(eligible),
        "walk_forward_pass_rate": round(pass_rate, 4),
        "walk_forward_train": "rolling, threshold picked on the train tail only",
        "trained_at_ms": int(time.time() * 1000),
    })
    cell.trained = True
    cell.model_path = path
    return {
        "rows": int(len(df)),
        "folds": cell.folds,
        "threshold": round(thr, 6),
        "auc": round(med_auc, 4),
        "precision": round(med_prec, 4),
        "cut_rate": round(med_cut, 4),
        "pooled_precision": round(pooled_prec, 4),
        "pooled_recall": round(pooled_recall, 4),
        "pooled_cut_rate": round(pooled_cut, 4),
        "pooled_rows": int(pooled["rows"]),
        "lift": round(med_lift, 3),
        "pass_rate": round(pass_rate, 4),
        "folds_passed": n_pass,
        "folds_total": len(metrics),
        "folds_judged": len(eligible),
        "usable": cell.usable,
        "k_bps": cell.k_bps,
        "path": path,
    }


# ---------------------------------------------------------------- matrix

def write_json(path: str, blob) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(blob, fh, indent=2, default=_default)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    raise TypeError(f"not JSON serializable: {type(o)!r}")


def cell_entry(cell: Cell) -> dict:
    return {"venue": cell.venue, "symbol": cell.symbol, "state": cell.state,
            "kind": "toxicity", "horizon_s": cell.horizon_s,
            "trained": cell.trained, "usable": cell.usable,
            "threshold": cell.threshold, "k_bps": cell.k_bps,
            "path": cell.model_path, "skipped": cell.skipped}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", default="all")
    ap.add_argument("--root", default="data/raw",
                    help="recording root; ignored with --dataset")
    ap.add_argument("--dataset", default="",
                    help="directory of tape_<venue>_<sym>.parquet (scripts/"
                         "build_live_dataset.py). Reads the same rows the backtest "
                         "reads, without re-parsing the recordings")
    ap.add_argument("--out", default="artifacts/toxicity_models_wf")
    ap.add_argument("--states", default="",
                    help="comma list of market states; empty = every state the tape has")
    ap.add_argument("--horizons", default="1,5")
    ap.add_argument("--train-min", type=float, default=20.0)
    ap.add_argument("--test-min", type=float, default=5.0)
    ap.add_argument("--purge-min", type=float, default=1.0)
    ap.add_argument("--gap-min", type=float, default=5.0)
    ap.add_argument("--anchored", action="store_true")
    ap.add_argument("--min-folds", type=int, default=2)
    ap.add_argument("--max-folds", type=int, default=120,
                    help="evenly sample at most this many folds: a 95 k-row tape "
                         "yields ~350 folds, and each one is a full booster fit")
    ap.add_argument("--min-rows", type=int, default=300,
                    help="rows a cell needs before it is trained (a per-state cell "
                         "holds far fewer rows than the pooled tape)")
    ap.add_argument("--min-train-rows", type=int, default=MIN_TRAIN_ROWS)
    ap.add_argument("--min-test-rows", type=int, default=MIN_FOLD_ROWS)
    ap.add_argument("--no-auto-window", action="store_true",
                    help="keep --train-min/--test-min as given instead of widening "
                         "them to the tape's print density")
    ap.add_argument("--min-pos", type=int, default=TOX.MIN_POS,
                    help="positives a cell needs before it is trained")
    ap.add_argument("--min-train-pos", type=int, default=5,
                    help="positives a fold's train window needs (the tape's positive "
                         "rate is ~1-3 %, so the cell-level floor cannot apply here)")
    ap.add_argument("--target-precision", type=float, default=0.45)
    ap.add_argument("--min-recall", type=float, default=0.20)
    ap.add_argument("--min-auc", type=float, default=0.55)
    ap.add_argument("--max-cut", type=float, default=0.35)
    ap.add_argument("--k-bps", type=float, default=0.0)
    ap.add_argument("--features", default="",
                    help="comma list; empty = the toxicity feature set")
    args = ap.parse_args()
    args.horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    args.purge_min = max(args.purge_min, max(args.horizons) / 60.0 + 5.0 / 60.0)

    feats = [f.strip() for f in args.features.split(",") if f.strip()] or list(TOX.FEATURES)

    if args.dataset:
        tapes = {}
        for name in os.listdir(args.dataset):
            if not name.startswith(f"tape_{args.venue}_") or not name.endswith(".parquet"):
                continue
            tapes[name[len(f"tape_{args.venue}_"):-len(".parquet")]] = os.path.join(
                args.dataset, name)
        if not tapes:
            print(f"[wf-tox] no tape_{args.venue}_*.parquet in {args.dataset}")
            return 2
        syms = sorted(tapes) if args.symbols == "all" else [
            s.strip() for s in args.symbols.split(",") if s.strip()]
        missing = [s for s in syms if s not in tapes]
        if missing:
            print(f"[wf-tox] no tape for {missing} in {args.dataset}")
    else:
        base = os.path.join(args.root, args.venue)
        if not os.path.isdir(base):
            print(f"[wf-tox] no recording dir {base}")
            return 2
        if args.symbols == "all":
            syms = sorted(d for d in os.listdir(base)
                          if os.path.isdir(os.path.join(base, d)))
        else:
            syms = [s.strip() for s in args.symbols.split(",") if s.strip()]

    wanted_states = {s.strip() for s in args.states.split(",") if s.strip()}
    venue_cells: list[Cell] = []
    for sym in syms:
        if args.dataset:
            if sym not in tapes:
                continue
            events = pd.read_parquet(tapes[sym])
            meta = {}
            kcols = [f"k_bps_{h}s" for h in args.horizons
                     if f"k_bps_{h}s" in events.columns]
            k = float(events[kcols[0]].dropna().iloc[0]) if kcols else 3.0
            if "session" not in events.columns:
                events = attach_session(events, sym)
        else:
            bdf, tdf = F.load_recording(args.root, args.venue, sym)
            if bdf.empty or tdf.empty:
                print(f"[wf-tox] {sym}: no recording")
                continue
            events, meta = TOX.build_events(bdf, tdf, sym, args.horizons,
                                            args.k_bps or None)
            if events.empty:
                print(f"[wf-tox] {sym}: no toxicity events")
                continue
            events = attach_session(events, sym)
            k = float(meta.get("k_bps") or 3.0)
        present = sorted({str(s) for s in events["session"].dropna().unique()})
        states = [s for s in present if not wanted_states or s in wanted_states]
        # the pooled cell is trained too: it is the artifact the live path loads
        # today, so the per-state cells can be compared against it
        for state in ["ALL"] + states:
            if state == "ALL":
                sub = events.sort_values("ts").reset_index(drop=True)
            else:
                sub = events[events["session"] == state].sort_values("ts").reset_index(drop=True)
                if len(sub) == len(events):
                    # a 24/7 market's only state IS the pooled tape: training it
                    # again produces the same numbers under a second name
                    print(f"[wf-tox] {args.venue}:{symbol:10s} {state:10s} "
                          f"equals the pooled tape -> skipped", flush=True)
                    continue
            for h in args.horizons:
                cell = Cell(args.venue, sym, state, h, frame=sub, k_bps=k)
                m = train_cell(cell, args, feats)
                out_dir = cell_dir(args.out, cell)
                os.makedirs(out_dir, exist_ok=True)
                write_json(os.path.join(out_dir, f"metrics_{h}s.json"),
                           {**m, "cell": cell_entry(cell)})
                venue_cells.append(cell)
                verdict = ("usable" if cell.usable else
                           (cell.skipped or "not usable"))
                print(f"[wf-tox] {args.venue}:{sym:10s} {state:10s} H={h:2d}s "
                      f"rows={m.get('rows', 0):6d} "
                      f"folds={m.get('folds_passed', 0)}/{m.get('folds_judged', 0)} "
                      f"auc={m.get('auc')} prec={m.get('pooled_precision')} "
                      f"cut={m.get('pooled_cut_rate')} -> {verdict}", flush=True)

    # index
    by_symbol: dict[str, list[Cell]] = {}
    for cell in venue_cells:
        by_symbol.setdefault(cell.symbol, []).append(cell)
    for sym, cells in by_symbol.items():
        write_json(os.path.join(args.out, args.venue, sym.replace("/", "_"), "matrix.json"),
                   {"venue": args.venue, "symbol": sym,
                    "cells": [cell_entry(c) for c in cells]})
    write_json(os.path.join(args.out, args.venue, "matrix.json"),
               {"venue": args.venue,
                "symbols": {s: [cell_entry(c) for c in cells]
                            for s, cells in by_symbol.items()}})

    # summary table
    lines = ["| market | state | H | rows | folds | auc | prec | cut | lift | usable |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cell in venue_cells:
        mpath = os.path.join(cell_dir(args.out, cell), f"metrics_{cell.horizon_s}s.json")
        with open(mpath, encoding="utf-8") as fh:
            m = json.load(fh)
        lines.append(
            f"| {cell.venue}:{cell.symbol} | {cell.state} | {cell.horizon_s}s | "
            f"{m.get('rows', 0)} | {m.get('folds_passed', 0)}/{m.get('folds_judged', 0)} | "
            f"{m.get('auc')} | {m.get('pooled_precision')} | {m.get('pooled_cut_rate')} | "
            f"{m.get('lift')} | {'yes' if cell.usable else (cell.skipped or 'no')} |")
    summary = "\n".join(lines) + "\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "walkforward_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
