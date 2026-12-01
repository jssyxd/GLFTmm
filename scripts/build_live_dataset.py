#!/usr/bin/env python3
"""Build the per-symbol feature/label dataset the backtest and the toxicity
walk-forward read.

Two tables per symbol, both derived from the same sources:

  decisions_<venue>_<sym>.parquet   one row per LIVE gate evaluation (print):
      the features the deployed gate actually consumed, its decision, and the
      label the print could not carry online (post-print markout).  Long
      format (one row per horizon) so `05_lighter_mm/markout_report.py` reads
      it unchanged.

  tape_<venue>_<sym>.parquet         one row per RECORDED print, wide format
      (markout_<h>s / toxic_<h>s per horizon).  This is the training tape the
      toxicity walk-forward folds over.

Both carry the regime columns the models need: session, bucket, is_rth, allow,
spread_mult and the sess_* one-hots.

Sources:
  --telemetry  live gate telemetry (tox jsonl per venue)
  --raw        recorded books + prints (data/raw) -> labels and the tape
  --models     deployed toxicity models -> the k_bps each gate was trained with

Label convention (identical to 05_lighter_mm/toxicity.py::build_events):
  mid0  = last merged book with ts <= print ts
  mid1  = first merged book with ts >= print ts + h
  markout_h = side_sign * log(mid1/mid0) * 1e4      (side_sign: +1 taker buy)
  toxic_h   = markout_h >= k
  a print whose [t, t+h] window crosses a >5 min recording hole is dropped
  (label_ok = false), never forward-filled.

CLI:
  uv run --quiet --with numpy --with pandas --with pyarrow \
      python scripts/build_live_dataset.py \
      --telemetry data/live_records/raw/evoxt/telemetry \
      --raw data/raw --models data/live_records/raw/evoxt/artifacts/toxicity_models \
      --out data/live_dataset
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "05_lighter_mm"))

import book_replay as BR      # noqa: E402
import features as F          # noqa: E402
import regime as R            # noqa: E402
import toxicity as TX         # noqa: E402

HORIZONS = (1, 5)
HOLE_MS = 300_000            # >5 min without a book: the recorder stopped
CACHE_VERSION = 2


# ---------------------------------------------------------------- regime

def regime_columns(ts: np.ndarray, symbol: str) -> dict:
    """Session / bucket / one-hot columns for a list of timestamps."""
    sessions = np.array([R.session_of(int(t), symbol).name for t in ts])
    buckets = np.array([R.bucket_of(int(t)) for t in ts])
    mult = np.array([R.session_of(int(t), symbol).spread_mult for t in ts])
    allow = np.array([R.session_of(int(t), symbol).allow for t in ts])
    cols = {
        "session": sessions,
        "bucket": buckets,
        "is_rth": sessions == "RTH",
        "allow_quote": allow,
        "spread_mult": mult.astype(float),
    }
    for name in R.SESSIONS:
        cols[f"sess_{name}"] = (sessions == name).astype(np.int8)
    return cols


# ---------------------------------------------------------------- books cache

def cache_paths(cache_dir: Path, venue: str, symbol: str) -> tuple[Path, Path]:
    stem = f"{venue}_{symbol.replace('/', '-')}"
    return cache_dir / f"{stem}_books.parquet", cache_dir / f"{stem}_trades.parquet"


def load_recording_cached(raw: str, venue: str, symbol: str,
                          cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """features.load_recording, cached: the book merge is the expensive part."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bpath, tpath = cache_paths(cache_dir, venue, symbol)
    if bpath.is_file() and tpath.is_file():
        try:
            bdf = pd.read_parquet(bpath)
            tdf = pd.read_parquet(tpath)
            return bdf, tdf
        except Exception:
            pass
    bdf, tdf = F.load_recording(raw, venue, symbol)
    bdf.to_parquet(bpath, index=False)
    tdf.to_parquet(tpath, index=False)
    return bdf, tdf


def export_frames(raw: str, venue: str, symbol: str, bpath: Path, tpath: Path,
                  cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the frames backtest.py consumes, and return them.

    backtest.py reads the touch only (b[0]/a[0] of every replayed book), so the
    frame it needs is the same BOOK_COLUMNS table the tape is built from.  It
    comes from the load cache, so the directory serves the backtest without a
    second replay of the JSONL.
    """
    bdf, tdf = load_recording_cached(raw, venue, symbol, cache_dir)
    bdf.to_parquet(bpath, index=False)
    tdf.to_parquet(tpath, index=False)
    return bdf, tdf


# ---------------------------------------------------------------- labels

class MidSeries:
    """Merged book series with as-of lookups, mirroring toxicity.py's label math."""

    def __init__(self, bdf: pd.DataFrame):
        self.ts = bdf["ts"].to_numpy(dtype=np.int64)
        self.mid = ((bdf["bb"].to_numpy(float) + bdf["ba"].to_numpy(float)) / 2.0)
        gap = np.diff(self.ts)
        self.big = np.concatenate([[0], np.cumsum(gap > HOLE_MS)])

    def labels(self, q: np.ndarray, side_sign: np.ndarray, horizons=HORIZONS) -> dict:
        """markout_h / toxic_h per horizon; NaN where the window is not labelable."""
        i0 = np.searchsorted(self.ts, q, side="right") - 1
        mid0 = np.where(i0 >= 0, self.mid[np.maximum(i0, 0)], np.nan)
        out: dict = {}
        for h in horizons:
            j = np.searchsorted(self.ts, q + h * 1000, side="left")
            ok = (j < len(self.ts)) & (i0 >= 0)
            jj = np.minimum(j, len(self.ts) - 1)
            crosses = np.zeros(len(q), dtype=bool)
            crosses[ok] = (self.big[np.maximum(jj[ok], 0)]
                           - self.big[np.maximum(i0[ok], 0)]) > 0
            good = ok & ~crosses
            mid1 = self.mid[jj]
            with np.errstate(divide="ignore", invalid="ignore"):
                mk = side_sign * np.log(np.maximum(mid1, 1e-9) / np.maximum(mid0, 1e-9)) * 1e4
            mk = np.where(good, mk, np.nan)
            out[f"markout_{h}s"] = mk
            out[f"label_ok_{h}s"] = good
        return out


def k_bps_for(models_dir: Path | None, venue: str, symbol: str, h: int,
              auto_k: float) -> float:
    """The k the deployed gate for this symbol/horizon was trained with."""
    if models_dir:
        path = models_dir / f"{venue}_{symbol.replace('/', '_')}_{h}s.json"
        if path.is_file():
            try:
                meta = json.loads(path.read_text()).get("meta") or {}
                k = meta.get("k_bps")
                if k:
                    return float(k)
            except (OSError, json.JSONDecodeError):
                pass
    return float(auto_k)


# ---------------------------------------------------------------- live rows

def read_live_telemetry(telemetry: Path, venue: str, symbol: str) -> pd.DataFrame:
    path = telemetry / "tox" / f"{venue}.jsonl"
    if not path.is_file():
        return pd.DataFrame()
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("symbol") != symbol:
                continue
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = df["ts"].astype(np.int64)
    return df.sort_values("ts").reset_index(drop=True)


def live_decisions(live: pd.DataFrame, series: MidSeries, venue: str, symbol: str,
                   models_dir: Path | None, auto_k: float) -> pd.DataFrame:
    """Live gate rows + labels, long format (one row per horizon)."""
    if live.empty:
        return pd.DataFrame()
    q = live["ts"].to_numpy(np.int64)
    side_sign = live.get("side_sign", pd.Series(np.ones(len(live)))).to_numpy(float)
    lab = series.labels(q, side_sign)
    base = live.copy()
    base["venue"] = venue
    base["symbol"] = symbol
    for name, vals in regime_columns(q, symbol).items():
        base[name] = vals
    frames = []
    for h in HORIZONS:
        part = base.copy()
        part["horizon_s"] = h
        part["threshold"] = live.get("thr")
        part["decision"] = live.get("decision")
        part["p"] = live.get("p")
        part[f"markout_{h}s"] = lab[f"markout_{h}s"]
        part[f"label_ok_{h}s"] = lab[f"label_ok_{h}s"]
        part["k_bps"] = k_bps_for(models_dir, venue, symbol, h, auto_k)
        part[f"toxic_{h}s"] = np.where(lab[f"label_ok_{h}s"],
                                       part[f"markout_{h}s"] >= part["k_bps"], np.nan)
        keep = [c for c in part.columns
                if c in TX.FEATURES or c.startswith("sess_")
                or c in ("ts", "venue", "symbol", "horizon_s", "p", "threshold",
                         "decision", "session", "bucket", "is_rth", "allow_quote",
                         "spread_mult", "k_bps", "label_ok", "label_ok_1s",
                         "label_ok_5s")
                or c.startswith("markout_") or c.startswith("toxic_")]
        frames.append(part[keep])
    out = pd.concat(frames, ignore_index=True)
    out["ts_utc"] = pd.to_datetime(out["ts"], unit="ms", utc=True)
    return out.sort_values(["horizon_s", "ts"]).reset_index(drop=True)


# ---------------------------------------------------------------- tape

def recorded_tape(bdf: pd.DataFrame, tdf: pd.DataFrame, venue: str, symbol: str,
                   models_dir: Path | None) -> pd.DataFrame:
    """Recorded prints with features + labels (wide format), for walk-forward."""
    if bdf.empty or tdf.empty:
        return pd.DataFrame()
    g, meta = TX.build_events(bdf, tdf, symbol, list(HORIZONS))
    if g.empty:
        return pd.DataFrame()
    q = g["ts"].to_numpy(np.int64)
    for name, vals in regime_columns(q, symbol).items():
        g[name] = vals
    g["venue"] = venue
    g["symbol"] = symbol
    g["ts_utc"] = pd.to_datetime(g["ts"], unit="ms", utc=True)
    for h in HORIZONS:
        g[f"k_bps_{h}s"] = k_bps_for(models_dir, venue, symbol, h,
                                     float(meta.get("k_bps") or 3.0))
    return g.reset_index(drop=True)


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry", default="data/live_records/raw/evoxt/telemetry")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--models", default="data/live_records/raw/evoxt/artifacts/toxicity_models")
    ap.add_argument("--out", default="data/live_dataset")
    ap.add_argument("--cache", default="data/live_dataset/_cache")
    ap.add_argument("--venues", default="rh,mainnet")
    ap.add_argument("--symbols", default="", help="comma list; empty = every symbol in the telemetry")
    ap.add_argument("--skip-frames", action="store_true",
                    help="do not write books_/trades_ parquet; backtest.py then has "
                         "nothing to read and falls back to the JSONL recordings")
    ap.add_argument("--skip-tape", action="store_true",
                    help="only the live decision table (no recorded tape)")
    args = ap.parse_args()

    telemetry = Path(args.telemetry)
    raw = Path(args.raw)
    models = Path(args.models) if args.models else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache)

    venues = [v.strip() for v in args.venues.split(",") if v.strip()]
    wanted = {s.strip() for s in args.symbols.split(",") if s.strip()}

    index = []
    for venue in venues:
        tox_path = telemetry / "tox" / f"{venue}.jsonl"
        if not tox_path.is_file():
            print(f"[{venue}] no telemetry at {tox_path}")
            continue
        symbols = sorted({json.loads(line)["symbol"]
                           for line in tox_path.open() if line.strip()})
        if wanted:
            symbols = [s for s in symbols if s in wanted]
        for symbol in symbols:
            stem = f"{venue}_{symbol.replace('/', '-')}"
            frames_b = out_dir / f"books_{stem}.parquet"
            frames_t = out_dir / f"trades_{stem}.parquet"
            if frames_b.exists():
                # replay once: the same rows the backtest consumes feed the tables
                bdf, tdf = F.load_recording(str(out_dir), venue, symbol)
            elif args.skip_frames:
                bdf, tdf = load_recording_cached(str(raw), venue, symbol, cache_dir)
            else:
                bdf, tdf = export_frames(str(raw), venue, symbol, frames_b,
                                         frames_t, cache_dir)
            if bdf.empty:
                print(f"[{venue}:{symbol}] no recording -> skip")
                continue
            mid = ((bdf["bb"].to_numpy(float) + bdf["ba"].to_numpy(float)) / 2.0)
            tick = F._infer_tick(bdf)
            tick_bps = tick / float(np.median(mid)) * 1e4 if len(mid) else 0.0
            auto_k = max(3.0 * tick_bps, 3.0)
            series = MidSeries(bdf)

            live = read_live_telemetry(telemetry, venue, symbol)
            dec = live_decisions(live, series, venue, symbol, models, auto_k)
            stem = f"{venue}_{symbol.replace('/', '-')}"
            if not dec.empty:
                path = out_dir / f"decisions_{stem}.parquet"
                dec.to_parquet(path, index=False)
                lab_ok = {h: int(dec[f"label_ok_{h}s"].sum()) for h in HORIZONS}
                print(f"[{venue}:{symbol}] decisions {len(dec)} rows "
                      f"(label_ok {lab_ok}) -> {path.name}")
            else:
                lab_ok = {h: 0 for h in HORIZONS}
                print(f"[{venue}:{symbol}] no live telemetry rows")

            tape = pd.DataFrame()
            if not args.skip_tape:
                tape = recorded_tape(bdf, tdf, venue, symbol, models)
                if not tape.empty:
                    path = out_dir / f"tape_{stem}.parquet"
                    tape.to_parquet(path, index=False)
                    print(f"[{venue}:{symbol}] tape {len(tape)} rows -> {path.name}")

            sessions = sorted(set(dec["session"].tolist())) if not dec.empty else []
            index.append({
                "venue": venue,
                "symbol": symbol,
                "decisions_parquet": f"decisions_{stem}.parquet" if not dec.empty else "",
                "tape_parquet": f"tape_{stem}.parquet" if not tape.empty else "",
                "n_decisions": int(len(dec)),
                "n_tape": int(len(tape)),
                "n_label_ok_1s": lab_ok.get(1, 0),
                "n_label_ok_5s": lab_ok.get(5, 0),
                "sessions": ",".join(sessions),
                "tick_bps": round(tick_bps, 4),
                "auto_k_bps": round(auto_k, 3),
                "first_ts_utc": (dec["ts_utc"].min() if not dec.empty else None),
                "last_ts_utc": (dec["ts_utc"].max() if not dec.empty else None),
            })

    if index:
        idx = pd.DataFrame(index).sort_values(["venue", "symbol"])
        idx.to_parquet(out_dir / "index.parquet", index=False)
        print(f"index -> {out_dir / 'index.parquet'} ({len(idx)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
