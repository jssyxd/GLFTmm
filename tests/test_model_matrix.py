"""Contract tests for the per-symbol, per-market-state model matrix.

The whole promise of the matrix is that a cell sees its own market state only,
so the frames built here make a pooled model and a per-state model impossible to
confuse: the two states have different row counts, different label base rates
and different signal strength.  A cell that mixed the states would show the
pooled numbers and fail these assertions.
"""

import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

import features as F  # noqa: E402
import model_matrix as M  # noqa: E402
import regime  # noqa: E402
import toxicity as TOX  # noqa: E402

ET = regime.ET
SYMBOL = "INTC_USDT_Perp"        # GRVT equity perp -> the US equity clock
COMMODITY = "XAU_USDC_SFP"       # no equity anchor -> CONT_24_7
TINY = "AMD_USDT_Perp"

RTH_START = int(dt.datetime(2026, 11, 24, 11, 0, tzinfo=ET).timestamp() * 1000)
POST_START = int(dt.datetime(2026, 11, 24, 17, 0, tzinfo=ET).timestamp() * 1000)

RTH_ROWS = 500
POST_ROWS = 800
EVENT_ROWS = 700


def _session_of(ts) -> list[str]:
    return [regime.session_of(int(t), SYMBOL).name for t in ts]


def _direction_frame(symbol=SYMBOL, blocks=((RTH_START, RTH_ROWS, 1.5, 0.6),
                                             (POST_START, POST_ROWS, 0.0, -0.4))):
    """Direction rows: RTH carries a signal, POST is noise, and the base rates differ."""
    rng = np.random.default_rng(3)
    frames = []
    for start, n, strength, offset in blocks:
        ts = start + np.arange(n) * 1000
        x = rng.normal(size=n)
        p = 1.0 / (1.0 + np.exp(-(strength * x + offset)))
        d = pd.DataFrame({"ts": ts,
                          "y_up": (rng.random(n) < p).astype(int),
                          "y_down": (rng.random(n) < 1.0 - p).astype(int)})
        d["obi_top1"] = x
        d["spread_bps"] = rng.normal(size=n)
        for feat in F.FEATURES:
            if feat in d.columns or feat.startswith("sess_"):
                continue
            d[feat] = 1.0        # constant: the model has nothing to split on there
        sess = np.array([regime.session_of(int(t), symbol).name for t in ts])
        d["session"] = sess
        for name in regime.SESSIONS:
            d[f"sess_{name}"] = (sess == name).astype(int)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _events_frame(symbol=SYMBOL, blocks=((RTH_START, EVENT_ROWS), (POST_START, EVENT_ROWS)),
                  horizons=(1, 5)):
    """Toxicity events: one row per print, with the toxicity label already set."""
    rng = np.random.default_rng(5)
    frames = []
    for start, n in blocks:
        ts = start + np.arange(n) * 1000
        side = rng.choice([-1.0, 1.0], size=n)
        x = rng.normal(size=n)
        g = pd.DataFrame({"ts": ts})
        g["side_sign"] = side
        g["ofi_1s"] = rng.normal(size=n)
        for feat in TOX.FEATURES:
            if feat in g.columns:
                continue
            g[feat] = 1.0        # constant: the model has nothing to split on there
        for h in horizons:
            mk = 2.0 * side * x + rng.normal(size=n) * 0.5
            g[f"markout_{h}s"] = mk
            g[f"toxic_{h}s"] = (mk >= 3.0).astype(int)
        g["session"] = [regime.session_of(int(t), symbol).name for t in ts]
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def _data(symbol, direction, events, k_bps=3.0):
    return M.SymbolData(symbol=symbol, direction=direction, events=events, k_bps=k_bps)


def _run(out_dir, data_by_symbol, **cfg_kw):
    kw = dict(root="synthetic", venue="grvt", out=str(out_dir), horizons=[1, 5],
              allow_small=True)
    kw.update(cfg_kw)
    cfg = M.Config(**kw)
    registry = M.Registry()
    for symbol, data in data_by_symbol.items():
        cells = M.build_symbol(cfg, data)
        for cell in cells:
            registry.add(cell)
        M.write_symbol_matrix(cfg, symbol, cells)
    M.write_venue_matrix(cfg, registry)
    return cfg, registry


_BUILT = {}


def _matrix(tmp_path_factory):
    """The full matrix, built once per session (the booster fits are not cheap)."""
    if "matrix" not in _BUILT:
        out = tmp_path_factory.mktemp("matrix")
        data = {
            SYMBOL: _data(SYMBOL, _direction_frame(), _events_frame()),
            COMMODITY: _data(COMMODITY, _direction_frame(COMMODITY, ((RTH_START, 400, 1.2, 0.3),)),
                             _events_frame(COMMODITY, ((RTH_START, EVENT_ROWS),))),
        }
        cfg, registry = _run(out / "model_matrix", data)
        _BUILT["matrix"] = (out / "model_matrix", cfg, registry)
    return _BUILT["matrix"]


def _tiny(tmp_path_factory):
    """A matrix whose states are all too small to train, with the gates on."""
    if "tiny" not in _BUILT:
        out = tmp_path_factory.mktemp("tiny")
        direction = _direction_frame(TINY, ((RTH_START, 20, 1.5, 0.6), (POST_START, 15, 1.5, 0.6)))
        events = _events_frame(TINY, ((RTH_START, 20), (POST_START, 15)))
        cfg, registry = _run(out / "model_matrix", {TINY: _data(TINY, direction, events)},
                             allow_small=False)
        _BUILT["tiny"] = (out / "model_matrix", cfg, registry)
    return _BUILT["tiny"]


def _cells(registry, symbol):
    return {(c.kind, c.state, c.horizon_s): c for c in registry.cells_of(symbol)}


def test_cell_trains_on_its_own_state_rows_only(tmp_path_factory):
    """A cell must contain its own state's rows and nothing else."""
    _out, _cfg, registry = _matrix(tmp_path_factory)
    cells = _cells(registry, SYMBOL)
    rth = cells[(M.DIRECTION, "RTH", 5)]
    post = cells[(M.DIRECTION, "POST", 5)]

    assert rth.trained and post.trained
    # the row count is the state's own, not the pooled one
    assert rth.metrics["rows"] == RTH_ROWS
    assert post.metrics["rows"] == POST_ROWS
    # the base rate is the state's own, not the pooled average of the two
    assert rth.metrics["label_rate"]["y_up"] > 0.55
    assert post.metrics["label_rate"]["y_up"] < 0.48
    # RTH carries a signal and POST does not: a cell that mixed the states
    # would show the same intermediate AUC in both
    assert rth.metrics["models"]["y_up"]["auc_oos"] > 0.65
    assert post.metrics["models"]["y_up"]["auc_oos"] < 0.62


def test_state_with_too_few_rows_is_skipped_and_writes_no_model(tmp_path_factory):
    """A thin state gets a skip reason and no model file: the gate stays off."""
    out, _cfg, registry = _tiny(tmp_path_factory)
    cells = _cells(registry, TINY)
    assert cells, "the thin states must still produce cells"
    for cell in cells.values():
        assert not cell.trained
        assert cell.skipped
        assert "rows" in cell.skipped or "positive" in cell.skipped
    assert not (out / "grvt" / TINY / "RTH" / "direction" / "y_up.json").exists()
    assert not (out / "grvt" / TINY / "RTH" / "direction" / "y_down.json").exists()
    assert not (out / "grvt" / TINY / "RTH" / "toxicity" / "5s.json").exists()


def test_registry_covers_every_state_present_and_lists_them(tmp_path_factory):
    """Every (symbol, state) in the data is a cell, and the symbol index lists them."""
    out, _cfg, registry = _matrix(tmp_path_factory)
    blob = json.loads((out / "grvt" / SYMBOL / "matrix.json").read_text())
    states = {c["state"] for c in blob["cells"]}
    assert states == {"RTH", "POST"}
    kinds = {(c["kind"], c["state"]) for c in blob["cells"]}
    assert ("direction", "RTH") in kinds
    assert ("toxicity", "RTH") in kinds
    assert ("direction", "POST") in kinds
    assert ("toxicity", "POST") in kinds
    # the commodity has no equity anchor, so it has exactly one state
    commodity = json.loads((out / "grvt" / COMMODITY / "matrix.json").read_text())
    assert {c["state"] for c in commodity["cells"]} == {"CONT_24_7"}


def test_model_files_land_in_the_state_layout(tmp_path_factory):
    out, _cfg, _registry = _matrix(tmp_path_factory)
    assert (out / "grvt" / SYMBOL / "RTH" / "direction" / "y_up.json").exists()
    assert (out / "grvt" / SYMBOL / "RTH" / "direction" / "y_down.json").exists()
    assert (out / "grvt" / SYMBOL / "RTH" / "direction" / "metrics.json").exists()
    assert (out / "grvt" / SYMBOL / "RTH" / "toxicity" / "5s.json").exists()
    assert (out / "grvt" / SYMBOL / "RTH" / "toxicity" / "metrics.json").exists()


def test_venue_matrix_lists_every_symbol(tmp_path_factory):
    out, _cfg, registry = _matrix(tmp_path_factory)
    blob = json.loads((out / "grvt" / "matrix.json").read_text())
    assert set(blob["symbols"]) == {SYMBOL, COMMODITY}
    for symbol in blob["symbols"]:
        assert blob["symbols"][symbol]["cells"]
        assert blob["symbols"][symbol]["matrix_path"].endswith(f"{symbol}/matrix.json")


def test_split_is_chronological(tmp_path_factory):
    """The test rows of a cell are strictly later than its train rows."""
    _out, _cfg, registry = _matrix(tmp_path_factory)
    checked = 0
    for cell in registry.cells():
        if not cell.trained:
            continue
        train_end = cell.metrics["train_ts_end_ms"]
        test_start = cell.metrics["test_ts_start_ms"]
        assert train_end is not None and test_start is not None
        assert train_end < test_start
        checked += 1
    assert checked >= 4


def test_state_boundaries_fall_on_the_session_edges():
    """The edges the purge uses must be the real session edges, not a minute off."""
    t0 = int(dt.datetime(2026, 11, 24, 0, 0, tzinfo=ET).timestamp() * 1000)
    t1 = int(dt.datetime(2026, 11, 25, 0, 0, tzinfo=ET).timestamp() * 1000)
    bounds = M.state_boundaries(SYMBOL, t0, t1)
    edges = {dt.datetime.fromtimestamp(int(b) / 1000, tz=ET).strftime("%H:%M")
             for b in bounds}
    assert edges == {"04:00", "09:30", "16:00", "20:00"}


def test_a_row_whose_label_window_crosses_a_boundary_is_dropped():
    """A row at 15:59:58 with a 5 s horizon is labelled by POST prices, so the
    RTH cell must not contain it: that is the contamination the matrix exists
    to remove."""
    t0 = int(dt.datetime(2026, 11, 24, 0, 0, tzinfo=ET).timestamp() * 1000)
    t1 = int(dt.datetime(2026, 11, 26, 0, 0, tzinfo=ET).timestamp() * 1000)
    bounds = M.state_boundaries(SYMBOL, t0, t1)
    at_155958 = int(dt.datetime(2026, 11, 24, 15, 59, 58, tzinfo=ET).timestamp() * 1000)
    at_155900 = int(dt.datetime(2026, 11, 24, 15, 59, 0, tzinfo=ET).timestamp() * 1000)
    ts = np.array([at_155958, at_155900])
    label_ts = ts + 5000
    keep = M.purge_cross_window(ts, label_ts, bounds, 5000, t1)
    assert keep.tolist() == [False, True]
    # a row with no forward window left on the tape is dropped too
    assert not M.purge_cross_window(np.array([t1]), np.array([t1 + 5000]),
                                    bounds, 5000, t1)[0]


def test_a_row_after_the_last_boundary_is_kept():
    """A row with no boundary after it cannot cross one, so only the end of the
    tape may disqualify it.  Dropping these would silently throw away the tail
    of every recording."""
    t0 = int(dt.datetime(2026, 11, 24, 0, 0, tzinfo=ET).timestamp() * 1000)
    t1 = int(dt.datetime(2026, 11, 26, 12, 0, tzinfo=ET).timestamp() * 1000)
    bounds = M.state_boundaries(SYMBOL, t0, t1)
    # a row after the last edge but still on the tape: it cannot cross a
    # boundary, so it is kept
    after_last = int(bounds[-1]) + 1000
    assert after_last + 5000 <= t1
    assert M.purge_cross_window(np.array([after_last]), np.array([after_last + 5000]),
                                bounds, 5000, t1)[0]
    # but a row whose label window runs past the tape is still dropped
    assert not M.purge_cross_window(np.array([t1 - 1000]), np.array([t1 + 4000]),
                                    bounds, 5000, t1)[0]


def test_a_toxicity_label_read_after_the_boundary_is_dropped():
    """The toxicity label is the mid of the first book update at or after q+h.

    When the book is quiet between q+h and the session edge, that first update
    sits after the edge, so the label is the next state's mid even though no
    edge lies in (q, q+h].  The cell must not keep such a row.
    """
    t0 = int(dt.datetime(2026, 11, 24, 0, 0, tzinfo=ET).timestamp() * 1000)
    t1 = int(dt.datetime(2026, 11, 26, 12, 0, tzinfo=ET).timestamp() * 1000)
    bounds = M.state_boundaries(SYMBOL, t0, t1)
    edge = int(bounds[2])          # the 16:00 close
    q = edge - 2500
    # the book is quiet from before q+h until after the edge, so the first
    # update at or after q+h is the one after the edge
    book_ts = np.array([q - 1000, edge + 500], dtype=np.int64)
    label_ts = M._label_timestamps(
        pd.DataFrame({"ts": np.array([q], dtype=np.int64)}),
        M.TOXICITY,
        1000,
        book_ts,
    )
    assert label_ts[0] > edge
    keep = M.purge_cross_window(np.array([q]), label_ts, bounds, 1000, t1)
    assert not keep[0]


def test_every_cell_states_whether_it_is_usable(tmp_path_factory):
    """The index must never leave `usable` to a default: a loader that reads a
    missing key as usable turns an empty cell into an ungated maker."""
    out, _cfg, registry = _matrix(tmp_path_factory)
    symbol_index = json.loads((out / f"grvt/{SYMBOL}/matrix.json").read_text())
    venue_index = json.loads((out / "grvt/matrix.json").read_text())
    cells = list(symbol_index["cells"])
    for sym in venue_index["symbols"].values():
        cells.extend(sym["cells"])
    assert cells
    for cell in cells:
        assert "usable" in cell
        assert isinstance(cell["usable"], bool)
        if not cell["trained"]:
            assert cell["usable"] is False


def test_a_trained_cell_records_its_horizon_and_k(tmp_path_factory):
    """A cell's horizon and k are its provenance: a cell trained at one horizon
    must not be loadable as a cell of another."""
    _out, _cfg, registry = _matrix(tmp_path_factory)
    for cell in registry.cells():
        if cell.kind != M.DIRECTION:
            continue
        assert cell.metrics["horizon_s"] == 5
        assert cell.metrics["k_bps"] is not None
