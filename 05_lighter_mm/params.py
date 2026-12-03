"""Per-symbol parameters + the single pricing kernel used by backtest and live run.

Everything numeric that decides a quote lives here, so a backtest and a live run
cannot drift apart.

Three correction terms, in the order they bind:

  1. tick floor        half >= tick_bps                (venue grid; 1 cent on NVDA = 0.68 bps)
  2. latency hurdle    half >= z(p_toxic) * sigma_1s * sqrt(T_exposure)
  3. GLFT term         half >= (1/gamma)ln(1+gamma/k) + ((2q+1)gamma*sigma_px^2)/(2k*A)

`T_exposure` is NOT the holding period — it is the time during which a quote cannot
be withdrawn: the account tier's cancel/modify delay (200 ms standard on RH, 300 ms on
mainnet) + network jitter. That is why a node that
quotes at 0.34 bps half-spread on NVDA is guaranteed to lose: term 2 alone is 1.4-2.2 bps.

No fee term: verified maker_fee = taker_fee = 0 on both deployments, with the fee
switches enabled.  If a venue ever turns fees on, set `maker_fee_bps` and term 1
becomes `2.5 * maker_fee_bps` (repo convention).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict

JITTER_S = 0.05        # observed network + block cadence allowance

# Latency by account tier, from apidocs.lighter.xyz/docs/account-types (checked 2026-11-27):
#   Standard        maker insert 200 ms, cancel/modify 200 ms, taker 300 ms
#   Premium         maker/cancel 0 ms,     taker 200 ms
# mainnet standard keeps a 300 ms cancel/modify delay; RH standard is the 200 ms tier.
# The number that prices into the half-spread is `cancel`: the window during which a
# resting quote cannot be withdrawn.  run_mm and nt_backtest derive from this table.
LATENCY_MS_BY_PROFILE: dict[str, dict[str, int]] = {
    "rh-standard": {"insert": 200, "cancel": 200, "taker": 300},
    "rh-premium": {"insert": 0, "cancel": 0, "taker": 200},
    "mainnet-standard": {"insert": 0, "cancel": 300, "taker": 300},
}
DEFAULT_PROFILE = {"rh": "rh-standard", "mainnet": "mainnet-standard"}

# Set by the CLI (--profile).  The account tier is a property of the ACCOUNT, not
# of the venue: an account on the RH chain that has bought the Premium tier gets
# 0 ms maker/cancel on that chain, while a mainnet Standard account keeps the
# 300 ms cancel delay.  Selecting the profile must therefore be possible per
# run, and it must reach every consumer of the latency table (the pricing
# kernel, the cancel-delay timer in run_mm, the screener's hurdle).
_PROFILE_OVERRIDE: str | None = None


def set_profile_override(profile: str | None) -> None:
    """Force the latency profile for this run (None = per-venue default)."""
    global _PROFILE_OVERRIDE
    if profile is not None and profile not in LATENCY_MS_BY_PROFILE:
        raise ValueError(f"unknown latency profile {profile!r}; "
                         f"known: {sorted(LATENCY_MS_BY_PROFILE)}")
    _PROFILE_OVERRIDE = profile


def profile_of(venue: str) -> str:
    if _PROFILE_OVERRIDE is not None:
        return _PROFILE_OVERRIDE
    return DEFAULT_PROFILE.get(venue, "rh-standard")


def exposure_s(profile: str = "rh-standard", jitter_s: float = JITTER_S) -> float:
    """Seconds a resting quote cannot be withdrawn: cancel/modify delay + jitter."""
    return LATENCY_MS_BY_PROFILE[profile]["cancel"] / 1000.0 + jitter_s
Z_CALM = 1.65          # 95%
Z_TOXIC = 2.58         # 99%


@dataclass
class SymbolParams:
    venue: str
    symbol: str
    market_id: int
    market_type: str
    price_decimals: int
    size_decimals: int
    tick_bps: float
    min_quote_usd: float
    min_base: float
    half_floor_bps: float = 2.0
    q_max_usd: float = 150.0
    max_order_usd: float = 12.0
    cooldown_s: float = 3.0
    gamma: float = 0.5
    k_bps: float = 2.0          # fill-intensity decay per bps of distance
    A_per_s: float = 2.0        # fills/s at the touch (calibrated when data exists)
    sigma_1s_bps: float = 2.0
    toxic_up_thr: float = 0.90
    toxic_down_thr: float = 0.90
    vpin_cut: float = 0.70
    verdict: str = "WATCH"
    reason: str = ""
    spread_pool_usd_day: float = 0.0
    daily_trades: int = 0
    measured_spread_bps: float = 0.0
    depth_usd: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def tick(self) -> float:
        return 10.0 ** (-self.price_decimals)

    @property
    def size_step(self) -> float:
        """The quantum the venue accepts for order size.

        Lighter: sizes are integers in units of 10^-size_decimals, so the step
        is that quantum and `min_base` is a separate floor on top of it.
        GRVT: the same integer grid (`base_decimals`, 9 for RWA perps), and
        `min_size` is both a floor and the grain (error 2065 InvalidContractGrainSize).
        """
        return 10.0 ** (-self.size_decimals)

    def round_price(self, px: float, side: str) -> float:
        q = round(px, self.price_decimals)
        if side == "bid":
            return q if q <= px + 1e-12 else round(q - self.tick, self.price_decimals)
        return q if q >= px - 1e-12 else round(q + self.tick, self.price_decimals)

    def round_size(self, sz: float) -> float:
        return round(sz, self.size_decimals)


# --------------------------------------------------------------- order sizing
def size_for_notional(p: SymbolParams, price: float, target_usd: float) -> float:
    """Base-unit size for an order of `target_usd` at `price`, on the venue grid.

    The venue checks the order's NOTIONAL against its minimum, and it computes
    that notional from the order's own limit price, not from the mark.  So a
    size derived from the mid can be rejected even when the mid-based notional
    looks fine: Lighter rejects with `21706 invalid order base or quote amount`
    (observed 9.98 vs a $10.00 minimum) and GRVT with `2066 NotionalBelowMinimum`
    ("try again with a higher price or size").

    Two floors bind, and they bind in this order:

      1. notional floor  size * price >= p.min_quote_usd
      2. base floor      size >= p.min_base

    The size is then rounded UP onto the venue's integer grid, because rounding
    down is what lands just under the notional floor.  Rounding up can only make
    the order bigger than requested, never smaller than the venue allows.

    `price` must be the price the order will actually rest at.  For a two-sided
    quote that differs per side, so the caller passes the side it is sizing.
    """
    if price <= 0:
        return 0.0
    notional = max(target_usd, p.min_quote_usd)
    size = notional / price
    if size < p.min_base:
        size = p.min_base
    step = p.size_step
    return math.ceil(size / step) * step


def min_order_notional_usd(p: SymbolParams, price: float) -> float:
    """The smallest notional the venue will accept for one order at `price`.

    This is the floor that decides whether an account can be traded at all:
    at Lighter's $10 minimum a $20 account cannot hold a position smaller than
    half its equity; GRVT's $5 minimum halves that.  The base floor counts too
    when it is the binding one (a $30 stock with a 0.01 minimum size is $0.30,
    but a $1,500-per-contract name with a 1-contract minimum is $1,500).
    """
    if price <= 0:
        return p.min_quote_usd
    return max(p.min_quote_usd, p.min_base * price)


def inventory_allows(p: SymbolParams, inv_usd: float, q_max_usd: float,
                     size: float, price: float, side: str) -> bool:
    """May we rest an order of `size` units at `price` on `side`, at `inv_usd`?

    The box is checked on the position AFTER the fill, not before.  The old
    check (`inv_usd < q_max_usd`) let the box be breached by the very order it
    authorised: at $10.5 of order size against a $10.5 cap, a flat book passes
    the check and the fill lands at $10.5, and the next check passes again with
    the book at $10.5.  The box has to be evaluated against where the fill
    leaves us, which is the only way "one position = at most q_max" means
    anything.

    The reducing side is never blocked: a position that cannot be shrunk is a
    position the bot is stuck with (the deadlock that pinned rh:INTC for 9.6
    hours, SOP-04 invariant 10).

    The tolerance is exactly one size-grid step of notional, which is the
    bound on how far rounding the size UP can overshoot the configured target.
    Without it, a cap equal to the order size would be unreachable in practice
    (10.5 rounds to 10.5048) and the bot would silently never quote.
    """
    order_usd = size * price
    tol = p.size_step * price
    if side == "buy":
        return inv_usd + order_usd <= q_max_usd + tol + 1e-9
    return inv_usd - order_usd >= -q_max_usd - tol - 1e-9


def validate_sizing(p: SymbolParams, ref_price: float) -> list[str]:
    """Problems that make this symbol's sizing configuration unworkable.

    Checked at startup, not discovered by a live rejection:

    * `max_order_usd` below the venue's minimum order notional: the venue
      raises the order to its minimum anyway (GRVT error 2066) or rejects it
      (Lighter 21706), so the configured size is a fiction.
    * `q_max_usd` below one minimum order: the box cannot hold even a single
      fill, so the bot either never quotes or breaches the box on the first
      fill.  On Lighter the $10 minimum against a $20 account is exactly this
      case; GRVT's $5 minimum is what makes a $20 account workable.
    """
    problems: list[str] = []
    if ref_price <= 0:
        return problems
    floor = min_order_notional_usd(p, ref_price)
    if p.max_order_usd < floor - 1e-9:
        problems.append(
            f"max_order_usd {p.max_order_usd:.2f} < venue minimum order ${floor:.2f} "
            f"(min_quote {p.min_quote_usd:.2f}, min_base {p.min_base} @ ${ref_price:.4f})")
    if p.q_max_usd < floor - 1e-9:
        problems.append(
            f"q_max_usd {p.q_max_usd:.2f} < venue minimum order ${floor:.2f}: "
            f"the box cannot hold one fill")
    elif p.q_max_usd < p.max_order_usd - 1e-9:
        problems.append(
            f"q_max_usd {p.q_max_usd:.2f} < max_order_usd {p.max_order_usd:.2f}: "
            f"a single fill would breach the box")
    return problems


# --------------------------------------------------------------- calibration
def calibrate_glft(book: list[dict], trades: list[dict], symbol: str,
                   bin_bps: float = 1.0, max_bps: float = 40.0) -> dict:
    """Fit arrival intensity A (fills/s at touch) and decay k (per bps) from prints.

    For each print we take the distance of its price from the *contemporaneous* mid
    (as-of the last book update at or before the print).  Counts per distance bucket
    divided by observation time give an empirical intensity curve; a log-linear fit
    log(I) = log(A) - k*d yields A and k.  Purely descriptive of past data.
    """
    if not book or not trades:
        return {"A_per_s": 2.0, "k_bps": 2.0, "source": "default"}
    ts = [b["ts"] for b in book]
    mids = [(b["b"][0][0] + b["a"][0][0]) / 2.0 if b["b"] and b["a"] else 0.0 for b in book]
    span_s = max(1.0, (ts[-1] - ts[0]) / 1000.0)
    import bisect

    buckets: dict[int, int] = {}
    for tr in trades:
        i = bisect.bisect_right(ts, tr["ts"]) - 1
        if i < 0:
            continue
        m = mids[i]
        if not m:
            continue
        d_bps = abs(tr["p"] - m) / m * 1e4
        if d_bps > max_bps:
            continue
        b = int(d_bps // bin_bps)
        buckets[b] = buckets.get(b, 0) + 1
    if len(buckets) < 3:
        return {"A_per_s": 2.0, "k_bps": 2.0, "source": "insufficient"}
    xs, ys = [], []
    for b, c in sorted(buckets.items()):
        xs.append((b + 0.5) * bin_bps)
        ys.append(math.log(max(c / span_s, 1e-6)))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs) or 1e-9
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    k = max(0.05, -slope)
    A = math.exp(intercept)
    return {"A_per_s": round(A, 4), "k_bps": round(k, 4), "source": "calibrated",
            "buckets": {f"{b * bin_bps:.0f}-{(b + 1) * bin_bps:.0f}bps": c for b, c in sorted(buckets.items())}}


# ------------------------------------------------------------- pricing kernel
def glft_half_bps(p: SymbolParams, mid: float, inv_units: float, sigma_1s_bps: float) -> float:
    """Stationary GLFT base half-spread, in bps, with an explicit unit convention.

    Work in bps space: distance d is measured in bps from the touch, and the fill
    intensity decays as I(d) = A * exp(-k * d) with k in 1/bps.  The classical
    stationary solution's base term is then

        delta* = (1/gamma) * ln(1 + gamma/k)          [bps]

    The inherited repo also carried an analytic inventory term
    `(2q+1)gamma*sigma^2/(2*k*A)`, which is dimensionally inconsistent (price^3).
    Inventory is handled instead by `inventory_skew_bps` below, where the units are
    checkable: bps of shift = ratio * lambda * sigma_1s_bps * sqrt(horizon_s).

    A_per_s and k_bps are calibrated per symbol by `calibrate_glft` from recorded
    prints; A is reported and used for fill-cadence expectations, not for this term.
    """
    k = max(p.k_bps, 0.05)
    g = max(p.gamma, 1e-3)
    return (1.0 / g) * math.log(1.0 + g / k)


def latency_half_bps(p_toxic: float, sigma_1s_bps: float,
                     profile: str = "rh-standard", jitter_s: float = JITTER_S,
                     z_calm: float = Z_CALM, z_toxic: float = Z_TOXIC) -> float:
    p = min(max(p_toxic, 0.0), 1.0)
    z = z_calm + (z_toxic - z_calm) * p
    return z * sigma_1s_bps * math.sqrt(exposure_s(profile, jitter_s))


def half_spread_bps(p: SymbolParams, mid: float, inv_units: float, sigma_1s_bps: float,
                    p_up: float, p_down: float, session_mult: float = 1.0,
                    maker_fee_bps: float = 0.0) -> tuple[float, dict]:
    tick_bps = p.tick / mid * 1e4 if mid else 0.0
    latency = latency_half_bps(max(p_up, p_down), sigma_1s_bps, profile_of(p.venue))
    glft = glft_half_bps(p, mid, inv_units, sigma_1s_bps)
    fee = 2.5 * maker_fee_bps
    floor = max(p.half_floor_bps, tick_bps, fee)
    half = max(floor, latency, glft) * session_mult
    # asymmetric widening: the side that is about to be run over gets pushed out
    if p_down >= p.toxic_down_thr:
        half_bid = half * (1.0 + 2.0 * (p_down - p.toxic_down_thr) / max(1e-9, 1 - p.toxic_down_thr))
    else:
        half_bid = half
    if p_up >= p.toxic_up_thr:
        half_ask = half * (1.0 + 2.0 * (p_up - p.toxic_up_thr) / max(1e-9, 1 - p.toxic_up_thr))
    else:
        half_ask = half
    return half, {"tick_bps": tick_bps, "latency": latency, "glft": glft,
                  "floor": floor, "half_bid": half_bid, "half_ask": half_ask}


VPIN_BUCKET_MIN_USD = 200.0     # floor: below this a bucket is a handful of prints
VPIN_BUCKET_MAX_USD = 20_000.0  # cap: above this the fuse reacts hours late
VPIN_BUCKET_MINUTES = 1.0       # one minute of average notional per bucket


def vpin_bucket_usd(daily_ntl: float, minutes: float = VPIN_BUCKET_MINUTES) -> float:
    """USD notional per VPIN bucket, sized from the symbol's own flow.

    A fixed bucket is the same mistake in both directions: 20 buckets of $2000 is
    ~40 s of BTC flow (the fuse fires on noise) and ~20 min of a thin RH equity
    (it fires after the move). Sizing a bucket at one minute of average notional
    makes the 20-bucket window ~20 minutes of trading on every market, and the
    relative threshold in `run_mm.VPIN` is then comparable across symbols.
    """
    if daily_ntl <= 0:
        return VPIN_BUCKET_MIN_USD
    return min(VPIN_BUCKET_MAX_USD, max(VPIN_BUCKET_MIN_USD,
                                        daily_ntl / 1440.0 * minutes))


def inventory_skew_bps(p: SymbolParams, inv_usd: float, sigma_1s_bps: float,
                       horizon_s: float = 5.0) -> float:
    """Reservation-price shift in bps: long inventory pushes quotes down."""
    if p.q_max_usd <= 0:
        return 0.0
    ratio = max(-1.0, min(1.0, inv_usd / p.q_max_usd))
    lam = 1.0 if abs(ratio) < 0.6 else (3.0 if abs(ratio) < 0.8 else 8.0)
    # expected adverse excursion over the inventory half-life, scaled by exposure
    return ratio * lam * sigma_1s_bps * math.sqrt(horizon_s)


# ---------------------------------------------------------------------- config
def save(params: dict[str, SymbolParams], path: str, meta: dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    blob = {"meta": meta or {}, "markets": {s: asdict(p) for s, p in params.items()}}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(blob, fh, indent=2, ensure_ascii=False)


def load(path: str) -> dict[str, SymbolParams]:
    blob = json.load(open(path, encoding="utf-8"))
    out = {}
    for sym, d in blob.get("markets", {}).items():
        d = dict(d)
        out[sym] = SymbolParams(**{k: v for k, v in d.items()
                                   if k in SymbolParams.__annotations__ and k != "extra"})
    return out


def quote_pair(p: SymbolParams, mid: float, inv_usd: float, sigma_1s_bps: float,
               p_up: float, p_down: float, session_mult: float = 1.0,
               best_bid: float = 0.0, best_ask: float = 0.0,
               maker_fee_bps: float = 0.0, inside_ticks: int = 1) -> dict:
    """Post-only quote pair. Returns prices, sizes and the binding constraint."""
    half, dbg = half_spread_bps(p, mid, inv_usd / max(p.q_max_usd, 1e-9), sigma_1s_bps,
                                p_up, p_down, session_mult, maker_fee_bps)
    skew = inventory_skew_bps(p, inv_usd, sigma_1s_bps)
    bid_px = mid * (1.0 - dbg["half_bid"] * 1e-4) - mid * skew * 1e-4
    ask_px = mid * (1.0 + dbg["half_ask"] * 1e-4) - mid * skew * 1e-4

    # post-only: never cross the touch
    if best_bid and best_ask:
        bid_px = min(bid_px, best_bid)
        ask_px = max(ask_px, best_ask)
        # price improvement: join the FRONT of the queue instead of the back.  Sitting at
        # the touch behind the existing size is why the first live round produced zero
        # fills with 346 prints in 11 minutes.
        if inside_ticks:
            bid_px = min(bid_px + inside_ticks * p.tick, best_ask - p.tick)
            ask_px = max(ask_px - inside_ticks * p.tick, best_bid + p.tick)
    bid_px = p.round_price(bid_px, "bid")
    ask_px = p.round_price(ask_px, "ask")
    if bid_px >= ask_px:
        bid_px = p.round_price(ask_px - p.tick, "bid")
    # Each side rests at its own limit price, and the venue validates the
    # notional at THAT price, so the two sides need different sizes when the
    # minimum binds.  Sizing on the mid (or sharing one size across both
    # sides) is what produced Lighter's "9.98 vs 10.00 -> 21706" rejection.
    size_bid = size_for_notional(p, bid_px, p.max_order_usd)
    size_ask = size_for_notional(p, ask_px, p.max_order_usd)
    return {"bid": bid_px, "ask": ask_px, "size_bid": size_bid, "size_ask": size_ask,
            "mid": mid, "half_bps": half, "skew_bps": skew, "debug": dbg,
            "notional_usd_bid": size_bid * bid_px, "notional_usd_ask": size_ask * ask_px}
