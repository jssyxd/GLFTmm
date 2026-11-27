"""Session classification contract for Lighter 24/7 tokenized-equity books.

`regime_report.py` attributes every recorded book row to one of these buckets, so a
boundary bug silently moves samples between RTH and OVERNIGHT and changes the answer
to "is this symbol quotable". Pin the boundaries, the early-close day and the holiday.
"""

import datetime as dt
import os
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

import regime  # noqa: E402

ET = ZoneInfo("America/New_York")


def at(y, m, d, hh, mm) -> int:
    return int(dt.datetime(y, m, d, hh, mm, tzinfo=ET).timestamp() * 1000)


def test_rth_pre_post_overnight_boundaries():
    assert regime.session_of(at(2026, 11, 24, 9, 29), "NVDA").name == "PRE"
    assert regime.session_of(at(2026, 11, 24, 9, 30), "NVDA").name == "RTH"
    assert regime.session_of(at(2026, 11, 24, 15, 59), "NVDA").name == "RTH"
    assert regime.session_of(at(2026, 11, 24, 16, 1), "NVDA").name == "POST"
    assert regime.session_of(at(2026, 11, 24, 20, 1), "NVDA").name == "OVERNIGHT"
    assert regime.session_of(at(2026, 11, 25, 3, 59), "NVDA").name == "OVERNIGHT"
    assert regime.session_of(at(2026, 11, 25, 4, 1), "NVDA").name == "PRE"


def test_holiday_and_weekend_are_not_rth():
    # 2026-11-26 is Thanksgiving; a Thursday, so only the holiday table can catch it.
    assert regime.session_of(at(2026, 11, 26, 12, 0), "INTC").name == "HOLIDAY"
    assert regime.session_of(at(2026, 11, 28, 12, 0), "INTC").name == "WEEKEND"


def test_early_close_shifts_the_rth_end():
    # 2026-11-27 closes at 13:00 ET, so 13:30 is POST (until 20:00), not RTH.
    assert regime.session_of(at(2026, 11, 27, 12, 59), "INTC").name == "RTH"
    assert regime.session_of(at(2026, 11, 27, 13, 30), "INTC").name == "POST"
    assert regime.session_of(at(2026, 11, 27, 20, 30), "INTC").name == "OVERNIGHT"


def test_non_equity_is_24_7_regardless_of_calendar():
    assert regime.session_of(at(2026, 11, 26, 12, 0), "XAG").name == "CONT_24_7"
    assert regime.session_of(at(2026, 11, 28, 3, 0), "BTC").name == "CONT_24_7"
