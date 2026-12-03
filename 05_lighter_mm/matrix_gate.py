"""The gate that decides whether a symbol may be quoted in the current market state.

The model matrix holds one cell per (symbol, market state, kind, horizon). A cell is
either empty, trained but not usable, or usable. The rule the matrix design states is
that **an empty cell is not a cell that quotes**: a symbol with no evidence for the
market state it is in right now is not quoted at all.

The failure this prevents is quiet. The existing Lighter loop treats a missing model as
a prediction of zero, which passes its threshold, so a symbol with no model is quoted
with no gate at all. The gate here is the opposite: no cell, no quote, and the reason
is always named.

Usage:

    gate = MatrixGate.load(Path("artifacts/model_matrix/grvt/matrix.json"))
    verdict = gate.verdict("AAPL_USDT_Perp", now_ms)
    if verdict.quote:
        place_orders(verdict.threshold, verdict.k_bps)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The market-state rules live beside this module, with the trainer that
# produced the matrix.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import regime  # noqa: E402

# The two kinds of cell the matrix holds.
DIRECTION = "direction"
TOXICITY = "toxicity"


@dataclass(frozen=True)
class Verdict:
    """The gate's answer for one symbol at one moment."""

    quote: bool
    state: str
    reason: str
    threshold: float | None = None
    k_bps: float | None = None
    trained: bool = False
    usable: bool = False
    horizons: tuple[int, ...] = ()
    allow_buy: bool = False
    allow_sell: bool = False
    threshold_up: float | None = None
    threshold_down: float | None = None


@dataclass
class Cell:
    """One cell of the matrix."""

    kind: str
    state: str
    horizon_s: int
    trained: bool
    usable: bool
    k_bps: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    path: str | None = None

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "Cell":
        return cls(
            kind=str(raw.get("kind", "")),
            state=str(raw.get("state", "")),
            horizon_s=int(raw.get("horizon_s") or 0),
            trained=bool(raw.get("trained", False)),
            usable=bool(raw.get("usable", False)),
            k_bps=raw.get("k_bps"),
            metrics=raw.get("metrics") or {},
            path=raw.get("path"),
        )

    @property
    def thresholds(self) -> dict[str, float]:
        """The per-side probability thresholds written by the trainer."""
        models = self.metrics.get("models") or {}
        out: dict[str, float] = {}
        for target, model in models.items():
            if isinstance(model, dict) and model.get("threshold") is not None:
                out[str(target)] = float(model["threshold"])
        return out

    @property
    def usable_sides(self) -> dict[str, bool]:
        """Per-side verdicts; `run_mm` gates each side independently.

        Artifacts written before per-side verdicts only carry the cell-level
        `usable` (the AND of both sides) and per-model thresholds.  When a model
        has no explicit flag, fall back to the cell flag so an old "usable"
        artifact keeps quoting instead of silently turning into a full stop.
        """
        sides = self.metrics.get("usable_sides")
        if isinstance(sides, dict):
            return {str(k): bool(v) for k, v in sides.items()}
        models = self.metrics.get("models") or {}
        out: dict[str, bool] = {}
        for t, m in models.items():
            if isinstance(m, dict) and "usable" in m:
                out[str(t)] = bool(m["usable"])
            else:
                out[str(t)] = bool(self.usable)
        return out

    @property
    def threshold(self) -> float | None:
        """Largest side threshold, kept for older callers."""
        ts = self.thresholds
        return max(ts.values()) if ts else None


@dataclass
class SymbolMatrix:
    """Every cell of one symbol."""

    symbol: str
    cells: list[Cell] = field(default_factory=list)

    def cells_for(self, kind: str, state: str) -> list[Cell]:
        return [c for c in self.cells if c.kind == kind and c.state == state]


class MatrixGate:
    """Reads a trained matrix and answers whether a symbol may be quoted."""

    def __init__(self, venue: str, symbols: dict[str, SymbolMatrix]):
        self.venue = venue
        self.symbols = symbols

    @classmethod
    def load(cls, path: str | Path) -> "MatrixGate":
        """Loads a venue matrix index, or a single symbol matrix."""
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))

        # A venue index nests the symbols; a single symbol file is one symbol.
        if "symbols" in raw:
            symbols = {
                name: SymbolMatrix(
                    symbol=name,
                    cells=[Cell.from_json(c) for c in (entry.get("cells") or [])],
                )
                for name, entry in (raw.get("symbols") or {}).items()
            }
            return cls(str(raw.get("venue", "grvt")), symbols)

        name = str(raw.get("symbol", path.parent.name))
        cells = [Cell.from_json(c) for c in (raw.get("cells") or [])]
        return cls(str(raw.get("venue", "grvt")), {name: SymbolMatrix(symbol=name, cells=cells)})

    # ------------------------------------------------------------------ queries

    def market_state(self, ts_ms: int, symbol: str) -> str:
        """The market state of a symbol at a moment, by the matrix's own rules."""
        return regime.session_of(int(ts_ms), symbol).name

    def state_cell(self, symbol: str, state: str, kind: str = DIRECTION) -> Cell | None:
        """The cell of one kind for one symbol and state, if the matrix has one."""
        matrix = self.symbols.get(symbol)
        if matrix is None:
            return None
        cells = matrix.cells_for(kind, state)
        if not cells:
            return None
        # The shortest horizon reacts first, so it is the one to act on.
        return min(cells, key=lambda c: c.horizon_s)

    def verdict(self, symbol: str, ts_ms: int) -> Verdict:
        """Whether the symbol may be quoted right now, and why."""
        state = self.market_state(ts_ms, symbol)

        if symbol not in self.symbols:
            return Verdict(False, state, f"{symbol} is not in the matrix at all")

        cell = self.state_cell(symbol, state, DIRECTION)
        if cell is None:
            return Verdict(
                False,
                state,
                f"{symbol} has no {DIRECTION} cell for {state}: the recording had no data in that state, so there is no evidence to quote on",
            )

        horizons = tuple(
            sorted(c.horizon_s for c in self.symbols[symbol].cells_for(DIRECTION, state))
        )

        if not cell.trained:
            return Verdict(
                False,
                state,
                f"{symbol} {state} {DIRECTION} was not trained: {cell.metrics.get('skipped') or 'the gates were not met'}",
                horizons=horizons,
            )

        sides = cell.usable_sides
        allow_buy = bool(sides.get("y_down", False))
        allow_sell = bool(sides.get("y_up", False))
        if not (allow_buy or allow_sell):
            return Verdict(
                False, state,
                f"{symbol} {state} {DIRECTION} was trained but does not clear its own gate (buy=no, sell=no)",
                k_bps=cell.k_bps, trained=True, horizons=horizons,
                threshold_up=cell.thresholds.get("y_up"),
                threshold_down=cell.thresholds.get("y_down"),
            )
        # The two-sided verdict needs both models; a one-sided cell is answered
        # by verdict_for_side, which is what a per-side gate should call.
        quote = allow_buy and allow_sell
        return Verdict(
            quote, state,
            f"{symbol} {state} {DIRECTION}: buy={'yes' if allow_buy else 'no'} "
            f"sell={'yes' if allow_sell else 'no'}",
            threshold=cell.threshold, k_bps=cell.k_bps, trained=True,
            usable=quote, horizons=horizons,
            allow_buy=allow_buy, allow_sell=allow_sell,
            threshold_up=cell.thresholds.get("y_up"),
            threshold_down=cell.thresholds.get("y_down"),
        )

    def verdict_for_side(self, symbol: str, ts_ms: int, side: str) -> Verdict:
        """Whether one side of a quote may be rested.

        The two direction models protect different sides, and that mapping is
        the reason a one-sided quote can be sound when the cell as a whole is
        not:

        * resting an **ask** loses when the price rises through it, so the
          model that protects it is the up model.
        * resting a **bid** loses when the price falls through it, so the
          model that protects it is the down model.

        A cell needs both because a two-sided quote needs both. A maker that
        rests only one side needs only the model that protects that side, and
        refusing it both sides because the other model failed throws away a
        real edge.
        """
        if side not in ("bid", "ask"):
            raise ValueError(f"side must be 'bid' or 'ask', not {side!r}")

        state = self.market_state(ts_ms, symbol)
        target = "y_up" if side == "ask" else "y_down"

        if symbol not in self.symbols:
            return Verdict(False, state, f"{symbol} is not in the matrix at all")

        cells = self.symbols[symbol].cells_for(DIRECTION, state)
        if not cells:
            return Verdict(
                False,
                state,
                f"{symbol} has no direction cell for {state}: no evidence to quote on",
            )

        cell = min(cells, key=lambda c: c.horizon_s)
        if not cell.trained:
            return Verdict(
                False,
                state,
                f"{symbol} {state} was not trained: {cell.metrics.get('skipped') or 'gates not met'}",
                horizons=tuple(sorted(c.horizon_s for c in cells)),
            )

        model = (cell.metrics.get("models") or {}).get(target) or {}
        if not model.get("usable"):
            at = model.get("at_threshold") or {}
            return Verdict(
                False,
                state,
                f"the {target} model that protects the {side} does not clear its gate "
                f"(precision {at.get('precision', 0):.3f} at a {model.get('cut_rate', 0):.3f} cut rate)",
                k_bps=cell.k_bps,
                trained=True,
            )

        return Verdict(
            True,
            state,
            f"the {target} model protects the {side} for {symbol} in {state}",
            threshold=model.get("threshold"),
            k_bps=cell.k_bps,
            trained=True,
            usable=True,
            horizons=tuple(sorted(c.horizon_s for c in cells)),
        )

    def width_signal(self, symbol: str, ts_ms: int, side: str) -> float:
        """How much wider than the base quote a side should rest.

        A veto is the wrong shape for a maker whose job is turnover: a cell
        that fails the precision bar still has a book to quote, and refusing
        to quote at all throws away every fill. The evidence becomes a
        distance instead. One is a quote at the base width, and each weaker
        grade pushes the quote further from the touch and shrinks it.

        * a cell whose model clears the bar quotes at the base width
        * a trained cell below the bar quotes wider
        * an untrained cell quotes wider still
        * a symbol absent from the matrix is not quoted at all
        """
        if side not in ("bid", "ask"):
            raise ValueError(f"side must be 'bid' or 'ask', not {side!r}")
        if symbol not in self.symbols:
            return 0.0
        state = self.market_state(ts_ms, symbol)
        target = "y_up" if side == "ask" else "y_down"
        cells = self.symbols[symbol].cells_for(DIRECTION, state)
        if not cells:
            return 3.0
        cell = min(cells, key=lambda c: c.horizon_s)
        if not cell.trained:
            return 2.0
        model = (cell.metrics.get("models") or {}).get(target) or {}
        if model.get("usable"):
            return 1.0
        return 1.5

    def toxicity_verdict(self, symbol: str, ts_ms: int, horizon_s: int) -> Verdict:
        """Whether the toxicity gate for a symbol and state may be relied on."""
        state = self.market_state(ts_ms, symbol)

        if symbol not in self.symbols:
            return Verdict(False, state, f"{symbol} is not in the matrix at all")

        cells = [
            c
            for c in self.symbols[symbol].cells_for(TOXICITY, state)
            if c.horizon_s == horizon_s
        ]
        if not cells:
            return Verdict(
                False,
                state,
                f"{symbol} has no {TOXICITY} cell for {state} at {horizon_s}s",
            )

        cell = cells[0]
        if not cell.trained:
            return Verdict(
                False,
                state,
                f"{symbol} {state} {TOXICITY} at {horizon_s}s was not trained: "
                f"{cell.metrics.get('skipped') or 'the gates were not met'}",
            )
        if not cell.usable:
            return Verdict(
                False,
                state,
                f"{symbol} {state} {TOXICITY} at {horizon_s}s was trained but does not clear its own gate",
                k_bps=cell.k_bps,
                trained=True,
            )

        return Verdict(
            True,
            state,
            f"{symbol} {state} {TOXICITY} at {horizon_s}s is trained and usable",
            k_bps=cell.k_bps,
            trained=True,
            usable=True,
        )

    def summary(self) -> dict[str, Any]:
        """How much of the matrix is trained and usable, by state."""
        by_state: dict[str, dict[str, int]] = {}
        for matrix in self.symbols.values():
            for cell in matrix.cells:
                bucket = by_state.setdefault(
                    cell.state, {"cells": 0, "trained": 0, "usable": 0}
                )
                bucket["cells"] += 1
                bucket["trained"] += 1 if cell.trained else 0
                bucket["usable"] += 1 if cell.usable else 0
        return {
            "venue": self.venue,
            "symbols": len(self.symbols),
            "by_state": by_state,
        }
