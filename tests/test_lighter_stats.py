"""Contract tests for the recording-derived statistics (book_replay helpers)."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_lighter_mm"))

from book_replay import quantile, sigma_1s_bps  # noqa: E402


def test_quantile_interpolates_and_handles_edges():
    assert quantile([], 0.5) == 0.0
    assert quantile([7.0], 0.9) == 7.0
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert quantile([1.0, 2.0], 0.5) == 1.5


def test_sigma_ignores_recorder_restart_holes():
    """A 52-second hole must not be treated as a one-second return.

    The recorder is stopped/restarted; scaling a multi-minute mid jump to "per sqrt
    second" is what produced sigma values 10x too large in the first pass.
    """
    one = [(i * 1000, 100.0 + (i % 2) * 0.01) for i in range(120)]
    # doubled price, doubled absolute step: same 1 bps oscillation, with a 60 s hole
    holey = one + [(i * 1000, 200.0 + (i % 2) * 0.02) for i in range(240, 360)]
    assert abs(sigma_1s_bps(one) - sigma_1s_bps(holey)) < 0.01 * sigma_1s_bps(one)
    # the same data with the hole treated as a one-second return (100 -> 200) is ~100x larger
    by_sec = {t // 1000: m for t, m in holey}
    ks = sorted(by_sec)
    rets = [math.log(by_sec[b] / by_sec[a]) * 1e4 for a, b in zip(ks, ks[1:])]
    mu = sum(rets) / len(rets)
    naive = (sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)) ** 0.5
    assert naive > 10 * sigma_1s_bps(holey)
    # the jump itself is excluded: the two series share the same consecutive seconds
    assert sigma_1s_bps(holey) > 0.0


def test_sigma_requires_enough_consecutive_seconds():
    short = [(i * 1000, 100.0 + i) for i in range(30)]
    assert sigma_1s_bps(short) == 0.0
    sparse = [(i * 5000, 100.0 + i) for i in range(200)]  # 5 s apart -> no 1 s pairs
    assert sigma_1s_bps(sparse) == 0.0


def test_vpin_bucket_scales_with_flow_and_clamps():
    from params import VPIN_BUCKET_MAX_USD, VPIN_BUCKET_MIN_USD, vpin_bucket_usd

    assert vpin_bucket_usd(0.0) == VPIN_BUCKET_MIN_USD          # unknown flow: floor
    assert vpin_bucket_usd(1440 * 100) == VPIN_BUCKET_MIN_USD   # $100/min: below floor
    assert vpin_bucket_usd(1440 * 100_000) == VPIN_BUCKET_MAX_USD
    assert abs(vpin_bucket_usd(1440 * 1200.0) - 1200.0) < 1e-9
    assert vpin_bucket_usd(1440 * 1200.0, minutes=5.0) > vpin_bucket_usd(1440 * 1200.0)


def test_latency_profile_prices_the_cancel_delay_not_the_taker_delay():
    import math

    import params as P

    assert P.profile_of("rh") == "rh-standard"
    assert P.profile_of("mainnet") == "mainnet-standard"
    assert P.exposure_s("rh-standard") == 0.25          # 200 ms cancel + 50 ms jitter
    assert P.exposure_s("mainnet-standard") == 0.35     # 300 ms cancel + 50 ms jitter
    assert P.exposure_s("rh-premium") == 0.05

    calm = 2.0
    rh = P.latency_half_bps(0.0, calm, "rh-standard")
    mn = P.latency_half_bps(0.0, calm, "mainnet-standard")
    assert abs(rh / mn - math.sqrt(0.25 / 0.35)) < 1e-12
    # toxicity widens the same exposure window instead of being a separate regime
    assert P.latency_half_bps(1.0, calm, "rh-standard") > rh
