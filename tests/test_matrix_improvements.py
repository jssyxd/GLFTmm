"""Contracts for the training fixes: tick, k mode, split, per-side gate, shards."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "05_lighter_mm"))

import features as F  # noqa: E402
import matrix_gate  # noqa: E402
import model_matrix as M  # noqa: E402
import trainer as T  # noqa: E402


def _tape(n: int = 4000, step_bps: float = 2.0, seed: int = 7):
    """A random-walk mid on a 0.01 grid, plus prints every few seconds."""
    rng = np.random.default_rng(seed)
    ts = 1_796_000_000_000 + np.arange(n, dtype=np.int64) * 1000
    mid = 100.0 * np.exp(np.cumsum(rng.normal(0.0, step_bps / 1e4, size=n)))
    mid = np.round(mid, 2)
    half = 0.01
    bdf = pd.DataFrame({
        "ts": ts,
        "bb": mid - half, "bsz": rng.uniform(1, 10, n),
        "ba": mid + half, "asz": rng.uniform(1, 10, n),
        "bid5": rng.uniform(20, 40, n), "ask5": rng.uniform(20, 40, n),
        "bid5px": mid - 5 * half, "ask5px": mid + 5 * half,
    })
    tidx = np.arange(0, n, 5)
    tdf = pd.DataFrame({
        "ts": ts[tidx], "px": mid[tidx], "sz": 1.0, "usd": 100.0,
        "side": np.where(rng.random(len(tidx)) < 0.5, "buy", "sell"),
    })
    return bdf, tdf


def test_rate_mode_hits_the_target_positive_rate():
    bdf, tdf = _tape()
    df = F.build_dataset(bdf, tdf, "AAPL_USDT_Perp", k_mode="rate",
                         target_pos_rate=0.10, tick=0.01)
    assert 0.05 <= df["y_up"].mean() <= 0.15
    assert 0.05 <= df["y_down"].mean() <= 0.15
    assert df.attrs["k_bps"] >= 1.5 * df.attrs["tick_bps"]


def test_explicit_tick_is_not_redfined_by_a_stray_quote():
    bdf, _ = _tape(n=500)
    bdf.loc[10, "bb"] = bdf.loc[10, "bb"] + 0.001  # a non-grid print
    assert F._infer_tick(bdf, 0.01) == 0.01
    # Without the explicit value, the recurring 0.01 gap must still win.
    assert F._infer_tick(bdf) == 0.01


def test_three_way_split_is_ordered_and_disjoint():
    ts = np.arange(1_796_000_000_000, 1_796_000_000_000 + 10_000, 1, dtype=np.int64)
    tr, va, te, i1 = T._chrono_masks(ts, embargo_ms=5_000, val_frac=0.15, test_frac=0.15)
    assert not np.any(tr & va) and not np.any(tr & te) and not np.any(va & te)
    assert ts[tr].max() + 5_000 <= ts[va].min()
    assert ts[va].max() < ts[te].min()
    assert i1 > 0


def test_per_side_usable_is_a_single_side_verdict():
    cell = matrix_gate.Cell.from_json({
        "kind": "direction", "state": "RTH", "horizon_s": 5,
        "trained": True, "usable": True,
        "metrics": {"usable_sides": {"y_up": False, "y_down": True},
                    "models": {"y_up": {"threshold": 0.8, "usable": False},
                               "y_down": {"threshold": 0.3, "usable": True}}},
    })
    assert cell.usable_sides == {"y_up": False, "y_down": True}
    assert cell.thresholds == {"y_up": 0.8, "y_down": 0.3}


def test_legacy_cell_without_side_flags_keeps_quoting():
    cell = matrix_gate.Cell.from_json({
        "kind": "direction", "state": "RTH", "horizon_s": 5,
        "trained": True, "usable": True,
        "metrics": {"models": {"y_up": {"threshold": 0.8},
                               "y_down": {"threshold": 0.3}}},
    })
    assert cell.usable_sides == {"y_up": True, "y_down": True}


def test_shard_is_a_disjoint_slice_of_the_symbol_list(tmp_path):
    cfg = M.Config(root=str(tmp_path), venue="grvt", shard_index=1, shard_count=3)
    (tmp_path / "grvt").mkdir()
    for name in ("A_USDT_Perp", "B_USDT_Perp", "C_USDT_Perp", "D_USDT_Perp"):
        (tmp_path / "grvt" / name).mkdir()
    got = M.resolve_symbols(cfg)
    assert got == ["B_USDT_Perp"]
    cfg.shard_index = 0
    assert M.resolve_symbols(cfg) == ["A_USDT_Perp", "D_USDT_Perp"]
