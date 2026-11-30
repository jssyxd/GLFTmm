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


def test_grvt_symbol_resolves_to_its_base_ticker():
    # GRVT names perps <BASE>_<QUOTE>_<KIND>; the base is what the calendar keys on.
    assert regime.underlying_from_symbol("INTC_USDT_Perp") == "INTC"
    assert regime.underlying_from_symbol("AAPL_USDT_Perp") == "AAPL"
    assert regime.underlying_from_symbol("XAU_USDC_SFP") == "XAU"
    # Lighter naming is untouched.
    assert regime.underlying_from_symbol("NVDA/USDG") == "NVDA"
    assert regime.underlying_from_symbol("NVDA") == "NVDA"


def test_grvt_equity_perp_follows_the_us_equity_clock():
    # Without the fix every GRVT symbol was CONT_24_7, so the session feature was
    # a constant and the model could not tell RTH from overnight.
    assert regime.is_equity("INTC_USDT_Perp")
    assert regime.session_of(at(2026, 11, 24, 9, 30), "INTC_USDT_Perp").name == "RTH"
    assert regime.session_of(at(2026, 11, 24, 9, 29), "INTC_USDT_Perp").name == "PRE"
    assert regime.session_of(at(2026, 11, 24, 16, 1), "INTC_USDT_Perp").name == "POST"
    assert regime.session_of(at(2026, 11, 24, 20, 1), "INTC_USDT_Perp").name == "OVERNIGHT"
    assert regime.session_of(at(2026, 11, 28, 12, 0), "INTC_USDT_Perp").name == "WEEKEND"
    assert regime.session_of(at(2026, 11, 26, 12, 0), "INTC_USDT_Perp").name == "HOLIDAY"
    assert regime.session_of(at(2026, 11, 27, 13, 30), "INTC_USDT_Perp").name == "POST"


def test_grvt_commodity_and_crypto_stay_24_7():
    # The venue classifies these COMMODITY / CRYPTO, so they have no equity clock.
    for sym in ("XAU_USDT_Perp", "XAG_USDT_Perp", "CL_USDC_SFP", "COPPER_USDT_Perp",
                "BZ_USDT_Perp", "NATGAS_USDT_Perp", "XPD_USDT_Perp", "XPT_USDT_Perp",
                "ONDO_USDT_Perp", "PAXG_USDT_Perp", "XAUT_USDT_Perp"):
        assert not regime.is_equity(sym), sym
        assert regime.session_of(at(2026, 11, 24, 12, 0), sym).name == "CONT_24_7", sym


def test_grvt_equity_set_matches_the_venue_classification():
    # GRVT_EQUITY_BASES is a hand copy of the venue's own asset_class list; a new
    # equity perp on the venue must not silently fall back to CONT_24_7.
    #
    # The venue list is read from the committed fixture, not from
    # 05_lighter_mm/params/params_grvt.json: that path is gitignored, so a test
    # bound to it passes only in a workspace that happens to have screened the
    # venue and fails in every fresh clone and CI run. The fixture is the
    # snapshot the copy was taken from; regenerate it with the command in
    # tests/fixtures/grvt_equity_bases.json when the venue adds an equity perp.
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "tests", "fixtures", "grvt_equity_bases.json")
    with open(path) as fh:
        fixture = json.load(fh)
    assert set(fixture["bases"]) == set(regime.GRVT_EQUITY_BASES)
    assert len(set(regime.GRVT_EQUITY_BASES)) == len(regime.GRVT_EQUITY_BASES)

