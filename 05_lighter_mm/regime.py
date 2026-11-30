"""Market-session regime for 24/7 tokenized-equity books.

Why this exists: on Lighter a tokenized equity (e.g. NVDA/USDG, NVDA perp) trades
24/7, but its *information environment* does not. Three structurally different
regimes share one order book:

  RTH       09:30-16:00 ET, Mon-Fri, non-holiday   -> external anchor is live; the
            chain book tracks the lit market; adverse selection is highest (arb
            bots vs your sub-second cancel), spread is tightest.
  PRE/POST  04:00-09:30 / 16:00-20:00 ET           -> thinner anchor, gap risk at
            the 09:30 open and the 16:00 close.
  OVERNIGHT 20:00-04:00 ET + weekends + holidays   -> no external anchor at all;
            the book is autonomous, spread widens, mean reversion is weaker and a
            stale quote cannot be arbitraged against anything (this is where a
            slow maker can actually earn).

Training must therefore carry the session as a feature AND be evaluated per
session: a model fitted on overnight data has no idea what an opening auction
looks like.

Calendar is data, not logic. Verify against NYSE/Nasdaq before a live run:
https://www.nyse.com/markets/hours-calendars
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# Full-day closures (NYSE/Nasdaq), 2026-2027.
HOLIDAYS: set[str] = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}

# 13:00 ET closes.
EARLY_CLOSES: set[str] = {
    "2026-11-27", "2026-12-24", "2027-07-02", "2027-11-26",
}

# Instruments whose underlying is a US-listed security or a US-listed ETF/trust.
# Everything else (crypto, FX, metals) is treated as a 24/7 asset with no anchor gap.
EQUITY_UNDERLYINGS: set[str] = {
    # mega-cap tech
    "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA",
    # semis / compute
    "AMD", "INTC", "AVGO", "TSM", "MU", "MRVL", "SNDK", "AAOI", "LITE", "CRWV",
    "NBIS", "IREN", "SMIC", "SKHY", "SKHYNIXUSD",
    # crypto-financials & other US listings
    "COIN", "MSTR", "HOOD", "CRCL", "BMNR", "PLTR", "ORCL", "IBM", "BABA",
    "RKLB", "BE", "BB", "TTWO", "MRNA", "OURA", "STRC", "CBRS", "SMCI", "USAR",
    "SOFI", "MCD", "UBER", "CLSK", "WULF", "LUNR", "RGTI", "QBTS", "AMC", "ASTS",
    # ETFs / trusts / index proxies
    "SPY", "QQQ", "IWM", "DIA", "SOXL", "EWY", "BOTZ", "MAGS", "URA", "SGOV",
    "USO", "SLV", "GLD", "TQQQ",
}

SESSIONS = ("RTH", "PRE", "POST", "OVERNIGHT", "WEEKEND", "HOLIDAY", "CONT_24_7")

# ---------------------------------------------------------------- GRVT universe
# GRVT names its perps `<BASE>_<QUOTE>_<KIND>` (AAPL_USDT_Perp, XAU_USDC_SFP), so
# the base ticker is the part before the first underscore.  A Lighter symbol never
# contains an underscore (verified: 0 of the 347 markets in params/params.json),
# which is what keeps the two venues apart here.
#
# The venue publishes `asset_class` per instrument (EQUITY / COMMODITY / CRYPTO)
# and that classification is authoritative, so it drives the set below.  EQUITY
# perps get the US equity clock; commodities and crypto stay 24/7, matching how
# the Lighter stack treats XAG and BTC.
#
# No per-exchange calendar is used, and that is a measured decision, not an
# omission.  Over the recorded window (2026-11-29 17:00Z .. 2026-11-30 11:00Z,
# which contains the KRX and TSE Monday sessions but no US RTH) neither hourly
# realized volatility nor taker-print flow separated the Korean, Japanese,
# Taiwanese, Brazilian, European and US groups: every group's flow profile had
# the same shape, and the one common spike (22:30Z) shows up in the metals group
# too, so it is a venue-wide event rather than an exchange session.  GRVT perps
# price continuously; the informative anchor for a maker is therefore the US
# calendar, the same one the Lighter track already uses.
GRVT_EQUITY_BASES: frozenset[str] = frozenset({
    # mega-cap tech
    "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMAT", "AVGO",
    "QCOM", "ORCL", "IBM", "CRM", "NOW", "NFLX", "LLY", "V", "PAYP", "DIS",
    "HD", "DELL", "CSCO", "GS", "JPM", "WMT", "MU", "MRVL", "GLW", "AXTI",
    "WDC", "COHR", "CRWD", "CRDO", "FLNC", "NVO", "NOK", "ASML", "ARM",
    "BABA", "TSM",
    # semis / compute
    "AMD", "INTC", "LITE", "MRNA",
    # crypto-financials & other US listings
    "COIN", "MSTR", "HOOD", "CRCL", "BMNR", "PLTR", "BE", "BBX", "BRKB",
    "BX", "CBRS", "SMCI", "USAR", "STRC", "KORU", "SNDK", "UBER", "XLE",
    # pre-IPO / private (venue still classifies them EQUITY)
    "ANTHROPIC", "OPENAI", "SPACEX", "MINIMAX", "QNTX", "DRAM",
    # ADRs and foreign listings
    "SAMSUNG", "SAMSUNGEM", "SKHYNIX", "SKHY", "NAVER", "HANMI",
    "LGELECTRONICS", "HYUNDAI", "KODEX200", "KSTR",
    # ETFs / trusts / index proxies
    "SPY", "QQQ", "IWM", "SOXL", "TQQQ", "SQQQ", "UVXY", "URNM", "EWJ",
    "EWY", "EWT", "EWZ", "STXX", "ASTS", "RKLB", "AAOI", "CRWV", "IREN",
    "NBIS", "ONDS",
})


def _parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


@dataclass(frozen=True)
class Session:
    name: str
    spread_mult: float      # multiplier on the half-spread floor
    q_mult: float           # multiplier on max inventory
    allow: bool             # quote at all?
    minutes_to_event: float  # minutes until the next session boundary (0 if n/a)


def underlying_from_symbol(symbol: str) -> str:
    """'NVDA/USDG' -> 'NVDA'; 'NVDA' -> 'NVDA'; 'BTC' -> 'BTC'.

    GRVT instruments are '<BASE>_<QUOTE>_<KIND>' (AAPL_USDT_Perp), so the base
    ticker is the part before the first underscore.  Lighter symbols never
    contain an underscore, so the two never collide.
    """
    if "_" in symbol:
        return symbol.split("_", 1)[0]
    return symbol.split("/")[0]


def is_equity(symbol: str) -> bool:
    """Does this symbol track a listed equity?

    GRVT perps are matched against the venue's own EQUITY classification; a
    Lighter symbol against the Lighter list.  Commodities and crypto on either
    venue are 24/7 and are not equities.
    """
    if "_" in symbol:
        return underlying_from_symbol(symbol) in GRVT_EQUITY_BASES
    return underlying_from_symbol(symbol) in EQUITY_UNDERLYINGS


def session_of(ts_ms: int, symbol: str) -> Session:
    if not is_equity(symbol):
        return Session("CONT_24_7", 1.0, 1.0, True, 0.0)

    t = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=ET)
    day = t.date().isoformat()
    mins = t.hour * 60 + t.minute
    weekday = t.weekday()  # 0=Mon

    if weekday >= 5:
        # Weekend: no anchor until Monday 04:00 ET. Quote wide, hold little.
        return Session("WEEKEND", 3.0, 0.4, True, 0.0)
    if day in HOLIDAYS:
        return Session("HOLIDAY", 3.0, 0.4, True, 0.0)

    close_mins = 13 * 60 if day in EARLY_CLOSES else 16 * 60

    if 4 * 60 <= mins < 9 * 60 + 30:
        mult = 2.5 if mins >= 9 * 60 else 1.8          # 09:00-09:30 = open auction risk
        return Session("PRE", mult, 0.6, True, 9 * 60 + 30 - mins)
    if 9 * 60 + 30 <= mins < close_mins:
        if close_mins - mins <= 15:
            return Session("RTH", 2.0, 0.5, True, close_mins - mins)
        return Session("RTH", 1.0, 1.0, True, close_mins - mins)
    if close_mins <= mins < 20 * 60:
        mult = 2.0 if mins < close_mins + 30 else 1.5
        return Session("POST", mult, 0.6, True, 20 * 60 - mins)
    # 20:00-04:00 next weekday morning
    to_open = (28 * 60 - mins) if mins >= 20 * 60 else (4 * 60 - mins)
    return Session("OVERNIGHT", 2.2, 0.5, True, to_open)


# ---------------------------------------------------------------- bucketing
# "Market state" is the US equity clock applied to *every* underlying.  For a 24/7
# token (XAG, BTC) the venue never closes, but the information environment still
# follows the US calendar, so the same four buckets are what a per-state model has to
# be trained and evaluated on.  PRE/POST are the bookend windows, OFF is everything
# else (overnight, weekend, holiday).
BUCKETS = ("PRE", "RTH", "POST", "OFF")
_BUCKET_OF_SESSION = {"PRE": "PRE", "RTH": "RTH", "POST": "POST",
                      "OVERNIGHT": "OFF", "WEEKEND": "OFF", "HOLIDAY": "OFF",
                      "CONT_24_7": "OFF"}


def bucket_of(ts_ms: int) -> str:
    """PRE / RTH / POST / OFF on the US equity clock, independent of the symbol."""
    return _BUCKET_OF_SESSION[session_of(int(ts_ms), "SPY").name]


def bucket_rows(ts_values) -> list[str]:
    return [bucket_of(t) for t in ts_values]


def session_label_for_features(ts_ms: int, symbol: str) -> str:
    return session_of(ts_ms, symbol).name


def next_boundary_ms(ts_ms: int, symbol: str) -> int:
    s = session_of(ts_ms, symbol)
    return ts_ms + int(s.minutes_to_event * 60_000)


def describe_calendar(start: str = "2026-11-25", days: int = 45) -> list[dict]:
    """Human-readable diagnostic used by `python regime.py`."""
    d0 = _parse_date(start)
    out = []
    for i in range(days):
        d = d0 + dt.timedelta(days=i)
        t = dt.datetime(d.year, d.month, d.day, 10, 0, tzinfo=ET)
        s = session_of(int(t.timestamp() * 1000), "SPY")
        sat = dt.datetime(d.year, d.month, d.day, 22, 0, tzinfo=ET)
        s2 = session_of(int(sat.timestamp() * 1000), "SPY")
        out.append({"date": d.isoformat(), "10:00ET": s.name, "22:00ET": s2.name})
    return out


if __name__ == "__main__":
    for row in describe_calendar(days=40):
        print(f"{row['date']}  10:00ET={row['10:00ET']:<9} 22:00ET={row['22:00ET']}")
