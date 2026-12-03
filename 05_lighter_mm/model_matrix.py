"""Per-symbol, per-market-state model matrix.

A model cell is one (venue, symbol, market state, kind, horizon) tuple.  The
market state is a *cell key*, not a feature: the live path picks the cell that
matches the state it is in right now, and a state with too little data gets no
cell at all rather than a gate borrowed from a state that has data.

The organising structure is a registry keyed by (symbol, state, kind).  One
trainer walks the registry and fills every cell, so a state that was empty
cannot drift into being trained by a different code path than one that was full.

  direction  <out>/<venue>/<SYMBOL>/<STATE>/direction/{y_up.json,y_down.json,metrics.json}
  toxicity   <out>/<venue>/<SYMBOL>/<STATE>/toxicity/{<h>s.json,metrics.json}
  index      <out>/<venue>/<SYMBOL>/matrix.json   every cell of that symbol
             <out>/<venue>/matrix.json              every symbol of that venue

A cell trains on its own state's rows only.  The chronological 70/30 split and
the row/positive gates are the ones of trainer.fit_symbol (direction) and
toxicity.train_one (toxicity); this script does not re-implement them.  A
direction cell is trained when at least one of y_up / y_down produced weights;
the reason for the side that did not is in metrics.models.<target>.skipped.

CLI:
  uv run --quiet --with numpy --with pandas python 05_lighter_mm/model_matrix.py \
      --venue grvt --symbols all --out artifacts/model_matrix
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as F  # noqa: E402
import gbdt  # noqa: E402
import regime as regime_mod  # noqa: E402
import toxicity as TOX  # noqa: E402
import trainer as T  # noqa: E402

# Direction gates use trainer.py's own gates; its CLI defaults are the only
# place they are written down (--min-rows 2000 --min-pos 50).  Toxicity gates
# use toxicity.MIN_ROWS / toxicity.MIN_POS, applied inside toxicity.train_one.
MIN_ROWS = 2000
MIN_POS = 50

DIRECTION = "direction"
TOXICITY = "toxicity"
DIRECTION_TARGETS = ("y_up", "y_down")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)!r}")


def _write_json(path: str, blob) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(blob, fh, indent=2, default=_json_default)


def _rel(cfg: "Config", path: str) -> str:
    """Path relative to --out, so the matrix tree is relocatable."""
    return os.path.relpath(path, os.path.abspath(cfg.out))


def _fmt_auc(v) -> str:
    if v is None:
        return "nan"
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "nan"


def _state_order(states) -> list[str]:
    order = {name: i for i, name in enumerate(regime_mod.SESSIONS)}
    return sorted({str(s) for s in states}, key=lambda s: (order.get(s, len(order)), s))


# --------------------------------------------------------------------- config
@dataclass
class Config:
    root: str = "data/raw"
    venue: str = "grvt"
    out: str = "artifacts/model_matrix"
    symbols: list[str] = field(default_factory=lambda: ["all"])
    states: list[str] | None = None
    horizons: list[int] = field(default_factory=lambda: [1, 5, 15, 30])
    grid_ms: int = 0
    horizon_s: float = 5.0
    k_bps: float = 0.0
    min_rows: int = MIN_ROWS
    min_pos: int = MIN_POS
    allow_small: bool = False
    params_file: str = "params/params.json"
    backend: str = "numpy"
    n_rounds: int = 0
    n_bins: int = 0
    lgbm_jobs: int = 2
    val_frac: float = 0.15
    test_frac: float = 0.15
    min_oos_pos: int = 20
    min_rows_tox: int = 1500
    min_pos_tox: int = 50
    k_mode: str = "fixed"
    target_pos_rate: float = 0.10
    shard_index: int = 0
    shard_count: int = 1


@dataclass
class SymbolData:
    """The two frames a symbol contributes: direction rows and toxicity events."""
    symbol: str
    direction: pd.DataFrame
    events: pd.DataFrame
    k_bps: float | None = None
    tox_k_bps: float | None = None
    ts_max: int | None = None
    boundaries: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    book_ts: np.ndarray | None = None


@dataclass
class Cell:
    symbol: str
    state: str
    kind: str
    horizon_s: int | None = None
    rows: int = 0
    trained: bool = False
    skipped: str | None = None
    path: str = ""
    models: dict[str, str] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    k_bps: float | None = None
    frame: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.symbol, self.state, self.kind)


class Registry:
    """Every cell of the matrix, keyed by (symbol, state, kind)."""

    def __init__(self) -> None:
        self._cells: dict[tuple[str, str, str], list[Cell]] = {}
        self._symbols: list[str] = []

    def add_symbol(self, symbol: str) -> None:
        if symbol not in self._symbols:
            self._symbols.append(symbol)

    def add(self, cell: Cell) -> None:
        self.add_symbol(cell.symbol)
        self._cells.setdefault(cell.key, []).append(cell)

    def get(self, symbol: str, state: str, kind: str) -> list[Cell]:
        return self._cells.get((symbol, state, kind), [])

    def symbols(self) -> list[str]:
        return list(self._symbols)

    def cells_of(self, symbol: str) -> list[Cell]:
        out = []
        for (sym, _state, _kind), group in self._cells.items():
            if sym == symbol:
                out.extend(group)
        return out

    def cells(self) -> list[Cell]:
        out = []
        for group in self._cells.values():
            out.extend(group)
        return out


# ----------------------------------------------------------------------- data
def attach_session(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Add the market-state column derived from the row timestamps."""
    if df is None or df.empty or "ts" not in df.columns:
        return df
    names = {int(t): regime_mod.session_of(int(t), symbol).name
             for t in pd.unique(df["ts"].to_numpy())}
    out = df.copy()
    out["session"] = pd.Series(out["ts"].to_numpy()).map(names).to_numpy()
    return out


def state_boundaries(symbol: str, t0: int, t1: int, step_ms: int = 60_000) -> np.ndarray:
    """The timestamps inside (t0, t1] where the market state changes.

    A label window that straddles one of these is labelled by the *other*
    state's prices, which is exactly the cross-state contamination a per-state
    cell exists to remove, so the cell drops those rows.

    The grid is aligned to whole minutes: every session edge falls on one
    (04:00, 09:00, 09:30, the close, 20:00, midnight), so a grid that started
    at an arbitrary offset would place the edge up to a minute late.
    """
    if t1 <= t0:
        return np.empty(0, dtype=np.int64)
    start = (int(t0) // step_ms) * step_ms
    grid = np.arange(start, t1 + step_ms, step_ms, dtype=np.int64)
    grid = grid[(grid > t0) & (grid <= t1)]
    if grid.size == 0:
        grid = np.array([t1], dtype=np.int64)
    names = np.array([regime_mod.session_of(int(t), symbol).name for t in grid])
    changed = np.flatnonzero(names[1:] != names[:-1])
    # the edge sits on the first grid point of the new state
    return grid[changed + 1]


def purge_cross_window(ts: np.ndarray, label_ts: np.ndarray, boundaries: np.ndarray,
                       horizon_ms: int, ts_max: int | None) -> np.ndarray:
    """Rows whose label is decided by another market state, or by a truncated window.

    `label_ts` is the timestamp the label was actually read at, which is not
    always `ts + horizon`: the direction label is the extreme over the window
    `(t, t+H]`, while the toxicity label is the mid of the first book update at
    or after `q+h`, which can sit later than `q+h` when the book is quiet. A row
    is kept only when the state at `label_ts` is the row's own state and the
    window was fully covered.

    A row after the last edge has no boundary to cross, so it is kept: only the
    end of the tape can disqualify it.
    """
    if ts.size == 0:
        return np.ones(0, dtype=bool)
    keep = np.ones(ts.size, dtype=bool)
    if boundaries.size:
        # a boundary in (ts, label_ts] contaminates the label
        idx = np.searchsorted(boundaries, ts, side="right")
        has_next = idx < boundaries.size
        nxt = boundaries[np.clip(idx, 0, boundaries.size - 1)]
        keep &= ~(has_next & (nxt <= label_ts))
    if ts_max is not None:
        keep &= label_ts <= ts_max
    return keep


def _symbol_tick(cfg: Config, symbol: str) -> float | None:
    """Venue tick from the registry's price_decimals, not from the tape.

    A perp whose price_decimals is 2 trades on 0.01; taking the smallest gap
    observed on the tape lets one stray quote redefine the grid.
    """
    if not cfg.params_file or not os.path.exists(cfg.params_file):
        return None
    try:
        with open(cfg.params_file, encoding="utf-8") as fh:
            blob = json.load(fh)
    except Exception:
        return None
    raw = (blob.get("markets") or {}).get(f"{cfg.venue}:{symbol}")
    if not raw:
        return None
    try:
        return float(10.0 ** -int(raw["price_decimals"]))
    except (KeyError, TypeError, ValueError):
        return None


def load_symbol_data(cfg: Config, symbol: str) -> SymbolData:
    # The recording is parsed once and used for both the direction rows and the
    # toxicity events: a second parse of the JSONL is the dominant cost of a
    # symbol.
    bdf, tdf = F.load_recording(cfg.root, cfg.venue, symbol)
    tick = _symbol_tick(cfg, symbol)
    direction = F.build_dataset(bdf, tdf, symbol, grid_ms=cfg.grid_ms,
                                 horizon_s=cfg.horizon_s, k_bps=cfg.k_bps,
                                 tick=tick, k_mode=cfg.k_mode,
                                 target_pos_rate=cfg.target_pos_rate)
    if not direction.empty and "session" not in direction.columns:
        direction = attach_session(direction, symbol)
    dir_k = direction.attrs.get("k_bps") if hasattr(direction, "attrs") else None
    # Toxicity labels share the direction k, so a cell's two halves are scaled
    # by the same definition of "a move".
    events, meta = TOX.build_events(bdf, tdf, symbol, cfg.horizons,
                                    dir_k or (cfg.k_bps or None), tick=tick)
    if not events.empty:
        events = attach_session(events, symbol)
    k = meta.get("k_bps")
    ts_max = int(bdf["ts"].max()) if not bdf.empty else None
    bounds = (state_boundaries(symbol, int(direction["ts"].min()), ts_max)
              if ts_max is not None and not direction.empty else np.empty(0, dtype=np.int64))
    return SymbolData(symbol=symbol, direction=direction, events=events,
                      k_bps=float(dir_k) if dir_k else (float(k) if k else None),
                      tox_k_bps=float(k) if k else None,
                      ts_max=ts_max, boundaries=bounds,
                      book_ts=bdf["ts"].to_numpy() if not bdf.empty else None)


def _slice(frame: pd.DataFrame, state: str) -> pd.DataFrame:
    """The rows of one market state, in chronological order. Never mixed."""
    if frame is None or frame.empty or "session" not in frame.columns:
        return pd.DataFrame()
    sub = frame[frame["session"] == state]
    if "ts" in sub.columns:
        sub = sub.sort_values("ts")
    return sub.reset_index(drop=True)


def _label_timestamps(frame: pd.DataFrame, kind: str, horizon_ms: int,
                      book_ts: np.ndarray | None) -> np.ndarray:
    """The timestamp each row's label was read at.

    The direction label is the extreme mid over the window `(t, t+H]`, so it is
    read at `t+H`. The toxicity label is the mid of the first book update at or
    after `q+h`, which can sit later than `q+h` when the book is quiet, so the
    book's own timeline decides.
    """
    ts = frame["ts"].to_numpy()
    if kind == TOXICITY and book_ts is not None and book_ts.size:
        j = np.searchsorted(book_ts, ts + horizon_ms, side="left")
        j = np.minimum(j, book_ts.size - 1)
        return book_ts[j]
    return ts + horizon_ms


def _slice_purged(frame: pd.DataFrame, state: str, kind: str, horizon_ms: int,
                  boundaries: np.ndarray, ts_max: int | None,
                  book_ts: np.ndarray | None) -> pd.DataFrame:
    """The rows of one market state whose label was read inside that state.

    A row whose label is decided by the next state's prices is kept out, because
    that is exactly the cross-state contamination this matrix exists to remove.
    """
    sub = _slice(frame, state)
    if sub.empty or "ts" not in sub.columns or horizon_ms <= 0:
        return sub
    label_ts = _label_timestamps(sub, kind, horizon_ms, book_ts)
    keep = purge_cross_window(sub["ts"].to_numpy(), label_ts, boundaries,
                              horizon_ms, ts_max)
    return sub[keep].reset_index(drop=True)


def choose_states(cfg: Config, data: SymbolData) -> list[str]:
    """The states to build: the requested ones, else the ones the data contains."""
    if cfg.states:
        unknown = [s for s in cfg.states if s not in regime_mod.SESSIONS]
        for s in unknown:
            print(f"[matrix] unknown state {s!r}, ignored")
        return _state_order([s for s in cfg.states if s in regime_mod.SESSIONS])
    present: set[str] = set()
    for frame in (data.direction, data.events):
        if frame is None or frame.empty or "session" not in frame.columns:
            continue
        present |= {str(s) for s in frame["session"].dropna().unique()}
    return _state_order(present)


# -------------------------------------------------------------------- filling
def plan(cfg: Config, data: SymbolData) -> list[Cell]:
    """The registry content for one symbol: one cell per (state, kind, horizon)."""
    cells: list[Cell] = []
    dir_horizon_ms = int(cfg.horizon_s * 1000)
    for state in choose_states(cfg, data):
        d = Cell(symbol=data.symbol, state=state, kind=DIRECTION)
        d.horizon_s = int(cfg.horizon_s)
        d.frame = _slice_purged(data.direction, state, DIRECTION, dir_horizon_ms,
                                data.boundaries, data.ts_max, data.book_ts)
        d.k_bps = data.k_bps
        cells.append(d)
        for h in cfg.horizons:
            t = Cell(symbol=data.symbol, state=state, kind=TOXICITY, horizon_s=int(h))
            t.frame = _slice_purged(data.events, state, TOXICITY, int(h) * 1000,
                                    data.boundaries, data.ts_max, data.book_ts)
            t.k_bps = data.tox_k_bps
            cells.append(t)
    return cells


def fill(cfg: Config, cell: Cell) -> None:
    """Train one cell on its own state's rows and write its artifacts."""
    try:
        if cell.kind == DIRECTION:
            _fill_direction(cfg, cell)
        else:
            _fill_toxicity(cfg, cell)
    except Exception as exc:      # degrade, never crash the whole matrix
        cell.trained = False
        cell.skipped = f"error: {exc}"


def _fill_direction(cfg: Config, cell: Cell) -> None:
    sub = cell.frame
    cell.rows = int(len(sub))
    out_dir = cell_dir(cfg, cell.symbol, cell.state, DIRECTION)
    os.makedirs(out_dir, exist_ok=True)
    if sub.empty:
        cell.skipped = "no direction rows for state"
        cell.metrics = {"venue": cfg.venue, "symbol": cell.symbol, "state": cell.state,
                        "kind": DIRECTION, "rows": 0, "split": 0, "span_h": 0.0,
                        "smoke": False, "label_rate": {}, "models": {},
                        "horizon_s": cell.horizon_s, "k_bps": cell.k_bps,
                        "usable": False,
                        "usable_sides": {"y_up": False, "y_down": False}}
        cell.path = _rel(cfg, os.path.join(out_dir, "metrics.json"))
        _write_json(os.path.join(out_dir, "metrics.json"), cell.metrics)
        return
    res = T.fit_symbol(sub, cell.symbol, T.DEFAULT_PARAMS, cfg.allow_small,
                       cfg.min_rows, cfg.min_pos, cfg.backend,
                       embargo_ms=int(cfg.horizon_s * 1000),
                       val_frac=cfg.val_frac, test_frac=cfg.test_frac,
                       min_oos_pos=cfg.min_oos_pos,
                       n_rounds=cfg.n_rounds or None, n_bins=cfg.n_bins or None,
                       lgbm_jobs=cfg.lgbm_jobs)
    models: dict[str, dict] = {}
    for target in DIRECTION_TARGETS:
        m = dict(res["models"].get(target) or {})
        booster = m.pop("booster", None)
        if booster is None:
            m.setdefault("skipped", "no model")
            models[target] = m
            continue
        if cfg.backend == "lightgbm":
            # LightGBM's Booster has no meta argument; the verdict lives in
            # metrics.json, and run_mm reads the .txt with lgb.Booster.
            path = os.path.join(out_dir, f"{target}.txt")
            booster.save_model(path)
        else:
            path = os.path.join(out_dir, f"{target}.json")
            # The saved meta carries `usable` explicitly: the repo's loader reads
            # a missing key as usable, so a cell whose model was rejected would
            # be loaded as a working gate.
            booster.save(path, meta={"venue": cfg.venue, "symbol": cell.symbol,
                                     "target": target, "kind": DIRECTION, "state": cell.state,
                                     "k_bps": cell.k_bps, "horizon_s": cell.horizon_s,
                                     "grid_ms": cfg.grid_ms, "threshold": m.get("threshold"),
                                     "usable": bool(m.get("usable", False)),
                                     "trained_at_ms": _now_ms()})
        m["path"] = _rel(cfg, path)
        models[target] = m
        cell.models[target] = m["path"]
        cell.trained = True

    ts = sub["ts"].to_numpy()
    split = int(res.get("split") or 0)
    n_test = int(res.get("split_test") or 0)
    # Per-side verdict: the live loop gates each side independently, so a cell
    # with a usable y_down and an unusable y_up must not be reported as a
    # whole-cell failure. `usable` stays as "at least one side".
    usable_sides = {t: bool((models.get(t) or {}).get("usable")) for t in DIRECTION_TARGETS}
    usable = bool(cell.trained and any(usable_sides.values()))
    test_start = len(ts) - n_test if 0 < n_test < len(ts) else None
    # The horizon and the k that scaled the labels are part of the cell's
    # provenance: a cell trained at 5 s must not be loadable as a 15 s cell.
    cell.metrics = {
        "venue": cfg.venue, "symbol": cell.symbol, "state": cell.state,
        "kind": DIRECTION, "rows": int(res.get("rows", len(sub))), "split": split,
        "span_h": float(res.get("span_h", 0.0)), "smoke": bool(res.get("smoke", False)),
        "label_rate": {k: float(v) for k, v in (res.get("label_rate") or {}).items()},
        "train_ts_end_ms": int(ts[split - 1]) if 0 < split <= len(ts) else None,
        "val_ts_start_ms": int(ts[split]) if 0 < split < len(ts) else None,
        "test_ts_start_ms": int(ts[test_start]) if test_start is not None else None,
        "embargo_ms": int(cfg.horizon_s * 1000),
        "val_frac": cfg.val_frac, "test_frac": cfg.test_frac,
        "horizon_s": cell.horizon_s, "k_bps": cell.k_bps,
        "usable": usable, "usable_sides": usable_sides,
        "models": models,
    }
    cell.path = _rel(cfg, os.path.join(out_dir, "metrics.json"))
    _write_json(os.path.join(out_dir, "metrics.json"), cell.metrics)
    if not cell.trained:
        cell.skipped = "; ".join(f"{t}: {m['skipped']}" for t, m in models.items()
                                 if "skipped" in m)


def _fill_toxicity(cfg: Config, cell: Cell) -> None:
    sub = cell.frame
    cell.rows = int(len(sub))
    if sub.empty:
        cell.skipped = "no toxicity events for state"
        return
    out_dir = cell_dir(cfg, cell.symbol, cell.state, TOXICITY)
    os.makedirs(out_dir, exist_ok=True)
    res = TOX.train_one(sub, cell.symbol, cfg.venue, int(cell.horizon_s), cfg.allow_small,
                         save_dir=out_dir, k_bps=cell.k_bps,
                         min_rows=cfg.min_rows_tox, min_pos=cfg.min_pos_tox,
                         val_frac=cfg.val_frac, test_frac=cfg.test_frac,
                         n_rounds=cfg.n_rounds or None, n_bins=cfg.n_bins or None)
    res.pop("model_path", None)
    res["path"] = ""
    cell.metrics = dict(res)
    if res.get("skipped"):
        cell.skipped = str(res["skipped"])
        return

    src = os.path.join(out_dir, f"{cfg.venue}_{cell.symbol.replace('/', '_')}_{cell.horizon_s}s.json")
    dst = os.path.join(out_dir, f"{cell.horizon_s}s.json")
    with open(src, encoding="utf-8") as fh:
        blob = json.load(fh)
    meta = dict(blob.get("meta") or {})
    meta.update({"venue": cfg.venue, "symbol": cell.symbol, "kind": TOXICITY,
                 "state": cell.state, "h": int(cell.horizon_s),
                 "usable": bool(res.get("usable"))})
    gbdt.StumpBooster().load(src).save(dst, meta=meta)
    os.remove(src)

    cell.trained = True
    cell.path = _rel(cfg, dst)
    cell.metrics["path"] = cell.path
    cell.metrics["usable"] = bool(res.get("usable"))
    ts = sub["ts"].to_numpy()
    ntr = int(res.get("train_rows") or 0)
    nva = int(res.get("val_rows") or 0)
    nte = int(res.get("test_rows") or 0)
    cell.metrics["train_ts_end_ms"] = int(ts[ntr - 1]) if ntr > 0 else None
    cell.metrics["val_ts_start_ms"] = int(ts[ntr]) if 0 < ntr < len(ts) else None
    cell.metrics["test_ts_start_ms"] = int(ts[len(ts) - nte]) if nte > 0 else None
    cell.metrics["embargo_ms"] = int(cell.horizon_s) * 1000
    cell.metrics["val_frac"] = cfg.val_frac
    cell.metrics["test_frac"] = cfg.test_frac


def write_kind_metrics(cfg: Config, cells: list[Cell]) -> None:
    """One metrics.json per (state, kind).

    The direction cell holds both targets in one file; the toxicity cell holds
    one entry per horizon.
    """
    groups: dict[tuple[str, str], list[Cell]] = {}
    for c in cells:
        groups.setdefault((c.state, c.kind), []).append(c)
    for (state, kind), group in groups.items():
        if kind == DIRECTION:
            continue                      # written by _fill_direction
        out_dir = cell_dir(cfg, group[0].symbol, state, kind)
        _write_json(os.path.join(out_dir, "metrics.json"), {
            "venue": cfg.venue, "symbol": group[0].symbol, "state": state, "kind": kind,
            # Every horizon states whether it is usable, so a reader never has to
            # infer it from a missing key, and every horizon carries the k that
            # scaled its labels.
            "horizons": {
                str(c.horizon_s): {
                    "trained": c.trained,
                    "usable": bool(c.metrics.get("usable", False)) if c.metrics else False,
                    "k_bps": c.k_bps,
                    "horizon_s": c.horizon_s,
                    "skipped": c.skipped,
                    "path": c.path,
                    "metrics": c.metrics,
                }
                for c in group
            },
        })


def build_symbol(cfg: Config, data: SymbolData) -> list[Cell]:
    """Plan, fill and write every cell of one symbol."""
    cells = plan(cfg, data)
    for cell in cells:
        fill(cfg, cell)
    write_kind_metrics(cfg, cells)
    return cells


# --------------------------------------------------------------------- layout
def symbol_dir(cfg: Config, symbol: str) -> str:
    return os.path.join(cfg.out, cfg.venue, symbol.replace("/", "_"))


def cell_dir(cfg: Config, symbol: str, state: str, kind: str) -> str:
    return os.path.join(symbol_dir(cfg, symbol), state, kind)


def cell_entry(cell: Cell) -> dict:
    entry = {
        "kind": cell.kind,
        "state": cell.state,
        "horizon_s": cell.horizon_s,
        "trained": cell.trained,
        # `usable` is written explicitly on every cell, never left to a
        # default: a loader that reads a missing key as "usable" would turn an
        # empty cell into an ungated maker.
        "usable": bool(cell.metrics.get("usable", False)) if cell.metrics else False,
        "usable_sides": (cell.metrics.get("usable_sides") if cell.metrics else None),
        "k_bps": cell.k_bps,
        "skipped": cell.skipped,
        "path": cell.path,
        "rows": cell.rows,
        "metrics": cell.metrics,
    }
    if cell.models:
        entry["models"] = cell.models
    return entry


def _summary(cells: list[Cell]) -> dict:
    by_state: dict[str, dict] = {}
    for c in cells:
        b = by_state.setdefault(c.state, {"cells": 0, "trained": 0, "usable": 0})
        b["cells"] += 1
        b["trained"] += 1 if c.trained else 0
        b["usable"] += 1 if (c.metrics or {}).get("usable") else 0
    return {"cells": len(cells),
            "trained": sum(1 for c in cells if c.trained),
            "usable": sum(1 for c in cells if (c.metrics or {}).get("usable")),
            "by_state": by_state}


def write_symbol_matrix(cfg: Config, symbol: str, cells: list[Cell]) -> str:
    path = os.path.join(symbol_dir(cfg, symbol), "matrix.json")
    _write_json(path, {
        "venue": cfg.venue,
        "symbol": symbol,
        "states": _state_order([c.state for c in cells]),
        "cells": [cell_entry(c) for c in cells],
        "summary": _summary(cells),
    })
    return path


def write_venue_matrix(cfg: Config, registry: Registry) -> str:
    symbols = registry.symbols()
    per_symbol = {}
    for sym in symbols:
        cells = registry.cells_of(sym)
        per_symbol[sym] = {
            "matrix_path": _rel(cfg, os.path.join(symbol_dir(cfg, sym), "matrix.json")),
            "summary": _summary(cells),
            "cells": [cell_entry(c) for c in cells],
        }
    path = os.path.join(cfg.out, cfg.venue, "matrix.json")
    _write_json(path, {
        "venue": cfg.venue,
        "root": cfg.root,
        "generated_at_ms": _now_ms(),
        "states": _state_order([c.state for c in registry.cells()]),
        "horizons": list(cfg.horizons),
        "symbols": per_symbol,
        "summary": _summary(registry.cells()),
    })
    return path


# -------------------------------------------------------------------- output
def print_cell(cfg: Config, cell: Cell) -> None:
    head = f"[matrix] {cfg.venue}/{cell.symbol} {cell.state} {cell.kind}"
    metrics = cell.metrics or {}
    if cell.kind == TOXICITY:
        line = (f"{head} h={cell.horizon_s} rows={cell.rows} "
                f"pos={metrics.get('positives', 0)} auc={_fmt_auc(metrics.get('auc'))}")
    else:
        models = metrics.get("models", {})
        rate = metrics.get("label_rate", {})
        rows = int(metrics.get("rows", cell.rows) or 0)
        pos = "/".join(str(int(round(float(rate.get(t, 0.0) or 0.0) * rows)))
                       for t in DIRECTION_TARGETS)
        auc = "/".join(_fmt_auc((models.get(t) or {}).get("auc_oos"))
                       for t in DIRECTION_TARGETS)
        line = f"{head} rows={rows} pos={pos} auc={auc}"
    print(line + (" trained" if cell.trained else f" SKIPPED {cell.skipped}"))


# ---------------------------------------------------------------------- input
def _known_symbols(cfg: Config) -> dict[str, str]:
    """Recording directory -> symbol, from the screening registry (params.json)."""
    if not cfg.params_file or not os.path.exists(cfg.params_file):
        return {}
    try:
        with open(cfg.params_file, encoding="utf-8") as fh:
            blob = json.load(fh)
    except Exception:
        return {}
    out: dict[str, str] = {}
    for key in (blob.get("markets") or {}):
        if not key.startswith(cfg.venue + ":"):
            continue
        sym = key.split(":", 1)[1]
        out[sym.replace("/", "_")] = sym
    return out


def resolve_symbols(cfg: Config) -> list[str]:
    if cfg.symbols and cfg.symbols != ["all"]:
        syms = [s.strip() for s in cfg.symbols if s.strip()]
    else:
        base = os.path.join(cfg.root, cfg.venue)
        if not os.path.isdir(base):
            return []
        known = _known_symbols(cfg)
        syms = []
        for d in sorted(os.listdir(base)):
            if not os.path.isdir(os.path.join(base, d)):
                continue
            syms.append(known.get(d) or known.get(d.replace("_", "/")) or d)
    # A shard is a contiguous slice of the sorted list. Each kernel owns a few
    # symbols and can finish inside the session limit; the venue index is
    # rebuilt from whatever the shards wrote.
    n = max(1, cfg.shard_count)
    i = min(max(0, cfg.shard_index), n - 1)
    return syms[i::n]


def parse_args(argv=None) -> Config:
    ap = argparse.ArgumentParser(description="per-symbol, per-market-state model matrix")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", default="grvt")
    ap.add_argument("--symbols", default="all", help="comma list or 'all' (all recorded)")
    ap.add_argument("--states", default="",
                    help="market states to build (default: every state the rows contain)")
    ap.add_argument("--horizons", default="1,5,15,30", help="toxicity horizons in seconds")
    ap.add_argument("--out", default="artifacts/model_matrix")
    ap.add_argument("--grid-ms", type=int, default=0, help="0 = sample on book events")
    ap.add_argument("--horizon-s", type=float, default=5.0, help="direction label horizon")
    ap.add_argument("--k-bps", type=float, default=0.0, help="0 = auto")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS, help="direction row gate")
    ap.add_argument("--min-pos", type=int, default=MIN_POS, help="direction positive gate")
    ap.add_argument("--allow-small", action="store_true")
    ap.add_argument("--params-file", default="params/params.json",
                    help="screening registry used to map a recording dir to its symbol")
    ap.add_argument("--backend", default="numpy", choices=["numpy", "lightgbm"],
                    help="numpy = bundled GBDT; lightgbm = multi-threaded, for full tape runs")
    ap.add_argument("--n-rounds", type=int, default=0, help="0 = bundled default")
    ap.add_argument("--n-bins", type=int, default=0, help="0 = bundled default")
    ap.add_argument("--lgbm-jobs", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--min-oos-pos", type=int, default=20,
                    help="minimum test positives before a direction side is usable")
    ap.add_argument("--min-rows-tox", type=int, default=1500,
                    help="toxicity row gate; lower it when the tape is short")
    ap.add_argument("--min-pos-tox", type=int, default=50)
    ap.add_argument("--k-mode", default="fixed", choices=["fixed", "rate"],
                    help="rate = choose k from the target positive rate")
    ap.add_argument("--target-pos-rate", type=float, default=0.10)
    ap.add_argument("--shard-index", type=int, default=0,
                    help="0-based shard of the symbol list")
    ap.add_argument("--shard-count", type=int, default=1,
                    help="split symbols into this many shards")
    a = ap.parse_args(argv)
    states = [s.strip() for s in a.states.split(",") if s.strip()]
    return Config(
        root=a.root, venue=a.venue, out=a.out,
        symbols=[s.strip() for s in a.symbols.split(",") if s.strip()] or ["all"],
        states=states or None,
        horizons=[int(x) for x in a.horizons.split(",") if x.strip()],
        grid_ms=a.grid_ms, horizon_s=a.horizon_s, k_bps=a.k_bps,
        min_rows=a.min_rows, min_pos=a.min_pos, allow_small=a.allow_small,
        params_file=a.params_file, backend=a.backend,
        n_rounds=a.n_rounds, n_bins=a.n_bins, lgbm_jobs=a.lgbm_jobs,
        val_frac=a.val_frac, test_frac=a.test_frac, min_oos_pos=a.min_oos_pos,
        min_rows_tox=a.min_rows_tox, min_pos_tox=a.min_pos_tox,
        k_mode=a.k_mode, target_pos_rate=a.target_pos_rate,
        shard_index=a.shard_index, shard_count=max(1, a.shard_count),
    )


def main() -> int:
    cfg = parse_args()
    syms = resolve_symbols(cfg)
    if not syms:
        print(f"[matrix] no symbols under {cfg.root}/{cfg.venue}")
        return 1
    os.makedirs(cfg.out, exist_ok=True)

    registry = Registry()
    for sym in syms:
        data = load_symbol_data(cfg, sym)
        if data.direction.empty and data.events.empty:
            print(f"[matrix] {sym}: no data, skip")
            registry.add_symbol(sym)
            write_symbol_matrix(cfg, sym, [])
            continue
        cells = build_symbol(cfg, data)
        for cell in cells:
            registry.add(cell)
            print_cell(cfg, cell)
        write_symbol_matrix(cfg, sym, cells)
        # Rebuild the venue index after every symbol: a timeout then leaves a
        # readable, consistent index for everything completed so far.
        write_venue_matrix(cfg, registry)

    path = write_venue_matrix(cfg, registry)
    cells = registry.cells()
    summary = _summary(cells)
    print(f"[matrix] summary venue={cfg.venue} symbols={len(registry.symbols())} "
          f"cells={summary['cells']} trained={summary['trained']}")
    for state, b in summary["by_state"].items():
        print(f"[matrix]   {state:10s} cells={b['cells']} trained={b['trained']}")
    print(f"[matrix] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
