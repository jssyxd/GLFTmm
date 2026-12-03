"""The bracket rule that keeps markout honest.

A mid series that starts after the fill must not answer "the mid 5 s later" with
its first element: that is a price from the future, and it produced 118 confident
markouts on rh:INTC from fills that had no book at all.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import build_fill_markout as MK  # noqa: E402


TS = np.array([1_000, 2_000, 3_000], dtype=np.int64)
MID = np.array([100.0, 101.0, 102.0])


def test_probe_uses_the_last_book_within_staleness():
    assert MK.probe_bracketed(TS, MID, 2_500, slack_ms=1_000) == 101.0
    assert MK.probe_bracketed(TS, MID, 2_000, slack_ms=1_000) == 101.0


def test_probe_refuses_a_stale_or_future_instant():
    assert np.isnan(MK.probe_bracketed(TS, MID, 9_000, slack_ms=1_000))
    assert np.isnan(MK.probe_bracketed(TS, MID, 500, slack_ms=1_000))


def test_forward_mid_never_reaches_into_a_future_series():
    # fill at 500, +5 s -> 5_500, past the end of the series
    assert np.isnan(MK.forward_mid(TS, MID, 5_500, slack_ms=5_000))
    # fill at 500, +1 s -> 1_500, covered
    assert MK.forward_mid(TS, MID, 1_500, slack_ms=5_000) == 101.0


def test_forward_mid_refuses_a_hole():
    # series starts at 1_000; a 100 ms tolerance makes the 900 ms gap a hole
    assert np.isnan(MK.forward_mid(TS, MID, 100, slack_ms=100))
