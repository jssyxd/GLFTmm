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
    def threshold(self) -> float | None:
        """The probability above which the model says the price moves.

        The direction cell carries one threshold per direction, and the tighter of
        the two is the one that has to be cleared, because a quote is not worth
        making if either side says the move is likely.
        """
        models = self.metrics.get("models") or {}
        thresholds = [
            float(model["threshold"])
            for model in models.values()
            if isinstance(model, dict) and model.get("threshold") is not None
        ]
        if not thresholds:
            return None
        return max(thresholds)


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

        if not cell.usable:
            return Verdict(
                False,
                state,
                f"{symbol} {state} {DIRECTION} was trained but does not clear its own gate, so it may not be quoted",
                k_bps=cell.k_bps,
                trained=True,
                horizons=horizons,
            )

        return Verdict(
            True,
            state,
            f"{symbol} {state} {DIRECTION} is trained and usable",
            threshold=cell.threshold,
            k_bps=cell.k_bps,
            trained=True,
            usable=True,
            horizons=horizons,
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

    def state_quotable(self, symbol: str, ts_ms: int) -> bool:
        """Whether a state has any usable direction model at all.

        A state with no usable model has no evidence either way, and the live
        record is unambiguous about what quoting there costs: every net loss
        was made in such a state, and every net gain in a state with one.
        The check is per state, not per side, because a state with one usable
        direction still has a book worth quoting on the other side, wider.
        """
        state = self.market_state(ts_ms, symbol)
        if symbol not in self.symbols:
            return False
        cells = self.symbols[symbol].cells_for(DIRECTION, state)
        if not cells:
            return False
        cell = min(cells, key=lambda c: c.horizon_s)
        if not cell.trained:
            return False
        models = (cell.metrics or {}).get("models") or {}
        return any((m or {}).get("usable") for m in models.values())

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
