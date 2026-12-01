"""The gate's behaviour: a symbol with no evidence for its market state is not quoted."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_lighter_mm"))

from matrix_gate import DIRECTION, TOXICITY, MatrixGate  # noqa: E402

def _ts_in(state: str) -> int:
    """A timestamp in a named market state, found from the regime's own calendar.

    The timestamps are derived rather than written out, so the test cannot drift
    from the calendar the matrix was trained on.
    """
    import regime

    day = 1796147400000  # 2026-12-01, a Tuesday, 15:10 UTC
    for offset in range(0, 24 * 60, 5):
        ts = day + offset * 60_000
        if regime.session_of(ts, "AAPL_USDT_Perp").name == state:
            return ts
    raise AssertionError(f"no timestamp in {state} was found on the chosen day")


RTH_MS = _ts_in("RTH")
OVERNIGHT_MS = _ts_in("OVERNIGHT")


def _cell(
    kind: str = DIRECTION,
    state: str = "RTH",
    horizon_s: int = 5,
    trained: bool = True,
    usable: bool = True,
    threshold: float | None = 0.9,
    skipped: str | None = None,
) -> dict:
    metrics: dict = {"skipped": skipped}
    if threshold is not None:
        metrics["models"] = {
            "y_up": {"threshold": threshold},
            "y_down": {"threshold": threshold},
        }
    return {
        "kind": kind,
        "state": state,
        "horizon_s": horizon_s,
        "trained": trained,
        "usable": usable,
        "k_bps": 3.0,
        "metrics": metrics,
        "path": f"grvt/AAPL_USDT_Perp/{state}/{kind}/metrics.json",
    }


def _index(symbols: dict[str, list[dict]]) -> dict:
    return {
        "venue": "grvt",
        "states": ["RTH", "OVERNIGHT"],
        "symbols": {
            name: {"matrix_path": f"grvt/{name}/matrix.json", "cells": cells}
            for name, cells in symbols.items()
        },
    }


def _write(tmp_path: Path, blob: dict) -> Path:
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(blob), encoding="utf-8")
    return path


def test_a_symbol_with_no_cell_for_its_state_is_not_quoted(tmp_path):
    """The rule the matrix design states: an empty cell is not a cell that quotes."""
    gate = MatrixGate.load(
        _write(tmp_path, _index({"AAPL_USDT_Perp": [_cell(state="RTH")]}))
    )

    verdict = gate.verdict("AAPL_USDT_Perp", OVERNIGHT_MS)

    assert not verdict.quote
    assert "no direction cell for OVERNIGHT" in verdict.reason


def test_a_symbol_with_no_model_at_all_is_not_quoted(tmp_path):
    gate = MatrixGate.load(_write(tmp_path, _index({})))

    verdict = gate.verdict("AAPL_USDT_Perp", RTH_MS)

    assert not verdict.quote
    assert "not in the matrix at all" in verdict.reason


def test_a_cell_that_was_not_trained_is_not_quoted(tmp_path):
    gate = MatrixGate.load(
        _write(
            tmp_path,
            _index(
                {
                    "AAPL_USDT_Perp": [
                        _cell(trained=False, usable=False, threshold=None,
                              skipped="insufficient rows=412 < 1500")
                    ]
                }
            ),
        )
    )

    verdict = gate.verdict("AAPL_USDT_Perp", RTH_MS)

    assert not verdict.quote
    assert not verdict.trained
    assert "insufficient rows" in verdict.reason


def test_a_trained_cell_that_fails_its_own_gate_is_not_quoted(tmp_path):
    """Trained is not the same as usable, and only usable may quote."""
    gate = MatrixGate.load(
        _write(
            tmp_path,
            _index({"AAPL_USDT_Perp": [_cell(trained=True, usable=False)]}),
        )
    )

    verdict = gate.verdict("AAPL_USDT_Perp", RTH_MS)

    assert not verdict.quote
    assert verdict.trained
    assert not verdict.usable
    assert "does not clear its own gate" in verdict.reason


def test_a_usable_cell_quotes_with_its_threshold(tmp_path):
    gate = MatrixGate.load(
        _write(tmp_path, _index({"AAPL_USDT_Perp": [_cell(threshold=0.9)]})),
    )

    verdict = gate.verdict("AAPL_USDT_Perp", RTH_MS)

    assert verdict.quote
    assert verdict.usable
    assert verdict.threshold == 0.9
    assert verdict.state == "RTH"


def test_the_tighter_of_the_two_direction_thresholds_is_the_one_that_applies(tmp_path):
    """A quote is not worth making if either direction says the move is likely."""
    cell = _cell(threshold=None)
    cell["metrics"]["models"] = {"y_up": {"threshold": 0.9}, "y_down": {"threshold": 0.4}}
    gate = MatrixGate.load(
        _write(tmp_path, _index({"AAPL_USDT_Perp": [cell]})),
    )

    verdict = gate.verdict("AAPL_USDT_Perp", RTH_MS)

    assert verdict.quote
    assert verdict.threshold == 0.9


def test_the_shortest_horizon_is_the_one_that_reacts_first(tmp_path):
    gate = MatrixGate.load(
        _write(
            tmp_path,
            _index(
                {
                    "AAPL_USDT_Perp": [
                        _cell(horizon_s=15, threshold=0.95),
                        _cell(horizon_s=1, threshold=0.80),
                    ]
                }
            ),
        )
    )

    verdict = gate.verdict("AAPL_USDT_Perp", RTH_MS)

    assert verdict.threshold == 0.80
    assert verdict.horizons == (1, 15)


def test_a_toxicity_cell_that_was_not_trained_leaves_the_gate_off(tmp_path):
    """A gate that is silently off is a gate that is not there."""
    gate = MatrixGate.load(
        _write(
            tmp_path,
            _index(
                {
                    "AAPL_USDT_Perp": [
                        _cell(kind=TOXICITY, trained=False, usable=False, threshold=None,
                              skipped="insufficient rows=576 < 1500")
                    ]
                }
            ),
        )
    )

    verdict = gate.toxicity_verdict("AAPL_USDT_Perp", RTH_MS, 5)

    assert not verdict.quote
    assert "insufficient rows" in verdict.reason


def test_a_usable_toxicity_cell_is_reported_as_usable(tmp_path):
    gate = MatrixGate.load(
        _write(
            tmp_path,
            _index({"AAPL_USDT_Perp": [_cell(kind=TOXICITY, threshold=None)]}),
        )
    )

    verdict = gate.toxicity_verdict("AAPL_USDT_Perp", RTH_MS, 5)

    assert verdict.quote
    assert verdict.usable


def test_a_single_symbol_matrix_file_loads_too(tmp_path):
    """The gate reads the per-symbol file when the index is not there."""
    path = tmp_path / "AAPL_USDT_Perp" / "matrix.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "venue": "grvt",
                "symbol": "AAPL_USDT_Perp",
                "states": ["RTH"],
                "cells": [_cell()],
            }
        ),
        encoding="utf-8",
    )

    gate = MatrixGate.load(path)

    assert gate.verdict("AAPL_USDT_Perp", RTH_MS).quote


def test_the_summary_counts_cells_trained_and_usable(tmp_path):
    gate = MatrixGate.load(
        _write(
            tmp_path,
            _index(
                {
                    "AAPL_USDT_Perp": [
                        _cell(state="RTH"),
                        _cell(state="OVERNIGHT", trained=False, usable=False, threshold=None),
                    ]
                }
            ),
        )
    )

    summary = gate.summary()

    assert summary["symbols"] == 1
    assert summary["by_state"]["RTH"] == {"cells": 1, "trained": 1, "usable": 1}
    assert summary["by_state"]["OVERNIGHT"] == {"cells": 1, "trained": 0, "usable": 0}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
