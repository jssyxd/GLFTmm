"""Tests for the rolling toxicity walk-forward.

The fold geometry is the part that silently rots: if a test window ever starts
before the train window's labels have resolved, every OOS number is optimistic
and nothing in the output says so.  These tests pin that property directly.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "05_lighter_mm"))

import tox_walkforward as TW  # noqa: E402


def _tape(segments, step_ms=20_000, gap_ms=10 * 60_000):
    """Timestamps of `n` evenly spaced prints per segment."""
    chunks, t = [], 1_700_000_000_000
    for n in segments:
        chunks.append(t + np.arange(n) * step_ms)
        t = chunks[-1][-1] + gap_ms + step_ms
    return np.concatenate(chunks).astype(np.int64)


def test_folds_never_overlap_and_are_ordered():
    ts = _tape([400, 400])
    folds = TW.make_row_folds(ts, train_rows=100, test_rows=30,
                              purge_ms=60_000, gap_ms=10 * 60_000, anchored=False)
    assert folds, "expected folds on a 800-row tape"
    for f in folds:
        assert f["train_start"] <= f["train_end"] < f["test_start"] <= f["test_end"]
    # each fold moves forward or stays ordered in time
    for a, b in zip(folds, folds[1:]):
        assert b["test_start"] >= a["test_end"]


def test_purge_covers_the_label_horizon():
    """No train row's label window may reach into its test window."""
    horizon_ms = 5_000
    ts = _tape([600])
    folds = TW.make_row_folds(ts, train_rows=100, test_rows=30,
                              purge_ms=horizon_ms + 5_000, gap_ms=10 * 60_000,
                              anchored=False)
    assert folds
    for f in folds:
        assert f["test_start"] - f["train_end"] >= horizon_ms


def test_folds_do_not_straddle_a_recording_hole():
    """A fold must stay inside one contiguous segment."""
    gap_ms = 10 * 60_000
    ts = _tape([200, 200], gap_ms=gap_ms)
    folds = TW.make_row_folds(ts, train_rows=100, test_rows=30,
                              purge_ms=60_000, gap_ms=gap_ms, anchored=False)
    assert folds
    for f in folds:
        window = ts[(ts >= f["train_start"]) & (ts <= f["test_end"])]
        gaps = np.diff(window)
        assert gaps.max() <= gap_ms, "fold straddles a recorder hole"


def test_short_segments_produce_no_folds():
    ts = _tape([80, 80])
    folds = TW.make_row_folds(ts, train_rows=100, test_rows=30,
                              purge_ms=60_000, gap_ms=10 * 60_000, anchored=False)
    assert folds == []


def test_anchored_train_window_grows_from_the_segment_start():
    ts = _tape([400])
    folds = TW.make_row_folds(ts, train_rows=100, test_rows=30,
                              purge_ms=60_000, gap_ms=10 * 60_000, anchored=True)
    assert folds
    assert folds[0]["train_start"] == int(ts[0])
    assert folds[-1]["train_start"] == int(ts[0])


def test_fold_clears_bar_needs_every_condition():
    good = {"rows": 500, "auc": 0.7, "precision": 0.6, "cut_rate": 0.2,
            "base_rate": 0.05}
    assert TW._fold_clears(good, target_precision=0.45, max_cut=0.35, min_auc=0.55)
    assert not TW._fold_clears({**good, "auc": 0.5}, 0.45, 0.35, 0.55)
    assert not TW._fold_clears({**good, "precision": 0.2}, 0.45, 0.35, 0.55)
    assert not TW._fold_clears({**good, "cut_rate": 0.9}, 0.45, 0.35, 0.55)
    assert not TW._fold_clears({**good, "rows": 10}, 0.45, 0.35, 0.55)


def test_session_attachment_matches_regime_module():
    import pandas as pd
    import regime as R

    # find one stamp the regime module calls RTH, then check attach_session agrees
    probe = None
    for hour_utc in range(0, 24):
        ts_ms = 1_764_615_600_000 + hour_utc * 3_600_000  # 2025-12-01 UTC (Monday)
        if R.session_of(ts_ms, "NVDA").name == "RTH":
            probe = ts_ms
            break
    if probe is None:
        pytest.skip("no RTH hour found on that Monday")
    df = pd.DataFrame({"ts": [probe]})
    out = TW.attach_session(df, "NVDA")
    assert out["session"].iloc[0] == "RTH"


def test_written_cell_carries_what_the_live_loader_reads(tmp_path):
    """The live gate refuses a model without `usable`/`auc_ws`/`threshold`.

    tests/test_tox_walkforward.py cannot import run_mm (it pulls the venue SDK),
    so this pins the file contract instead: if train_cell ever stops writing a
    key that load_models reads, the gate silently goes dark on the VPS.
    """
    import argparse
    import gbdt
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 600
    ts = 1_700_000_000_000 + np.arange(n) * 20_000
    df = pd.DataFrame({"ts": ts})
    for k in TW.TOX.FEATURES:
        df[k] = rng.normal(size=n)
    # a real signal in one feature so folds can clear the bar
    signal = df["of i_1s"] if "of i_1s" in df else df["ofi_1s"]
    treat = (signal + rng.normal(scale=0.5, size=n)) > 0.8
    df["toxic_1s"] = treat.astype(float)
    df["toxic_1s"] = np.where(rng.random(n) < 0.05, 1.0, df["toxic_1s"])
    df["session"] = "RTH"

    args = argparse.Namespace(
        out=str(tmp_path), min_train_rows=100, min_train_pos=3, gap_min=5.0,
        purge_min=0.2, train_min=5.0, test_min=3.0, min_test_rows=30,
        anchored=False, min_folds=2, max_folds=120, min_pos=3,
        target_precision=0.45,
        min_recall=0.20, min_auc=0.55, max_cut=0.45)
    cell = TW.Cell("rh", "TEST", "RTH", 1, frame=df, k_bps=3.0)
    m = TW.train_cell(cell, args, list(TW.TOX.FEATURES))
    if not cell.trained:
        pytest.skip(f"cell did not train: {m.get('skipped')}")

    path = TW.cell_dir(args.out, cell) + "/1s.json"
    import json
    blob = json.load(open(path, encoding="utf-8"))
    meta = blob["meta"]
    assert blob["features"] == list(TW.TOX.FEATURES)
    gbdt.StumpBooster.load(path)  # the file must load through the live loader
    assert meta["usable"] in (True, False)
    assert meta["threshold"] == pytest.approx(m["threshold"], abs=1e-6)
    assert meta["features"] == list(TW.TOX.FEATURES)
    assert meta["state"] == "RTH"
    assert "walk_forward_folds" in meta


def test_gate_selection_falls_back_to_the_flat_model():
    """A state cell wins; a state without one uses the flat model unchanged."""
    import toxicity as T

    flat = ("flat-model", 0.25, ["a", "b"])
    cell = ("rth-model", 0.40, ["a", "b"])
    by_state = {"RTH": cell}

    got = T.select_gate(by_state, "RTH", *flat)
    assert got == (cell[0], cell[1], cell[2], True)
    got = T.select_gate(by_state, "WEEKEND", *flat)
    assert got == (flat[0], flat[1], flat[2], False)
    got = T.select_gate({}, "RTH", *flat)
    assert got == (flat[0], flat[1], flat[2], False)
