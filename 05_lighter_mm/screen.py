"""Screen every market on both Lighter deployments and emit tradeable params.

Outputs
  params/params.json   machine config consumed by backtest.py / run_mm.py
  params/params.md     human table

Verdict rules (all must hold for TRADEABLE):

  measured_spread_bps >= max(6, 1.5 * latency_hurdle_bps)      # the RH 200 ms cancel can be absorbed
  daily_trades >= 500                                          # flow exists
  spread_pool_usd_day = notional_24h * spread_bps/1e4 >= 500    # the whole market pays this
  depth_top5_usd >= 5 * max_order_usd                          # you can quote 12 USDG without being the book
  min_quote_usd <= max_order_usd                               # venue minimum fits

`WATCH` keeps markets that fail one condition; `REJECT` misses two or more, or has
no depth at all.  A symbol whose measured spread is below the latency hurdle is a
structural loss regardless of volume, so it cannot be TRADEABLE.

Grading input: a single REST snapshot is one draw from a heavy-tailed distribution —
XAG was graded TRADEABLE by one snapshot and REJECT by another taken minutes apart.
When `data/raw/<venue>/<sym>/books-*.jsonl` exists for a market (>= 500 both-sided
events spanning >= 10 minutes), the verdict uses the MEDIAN of that recorded event
stream, p10/p90 are written next to it, and sigma_1s comes from the recorded
one-second mid returns instead of the 24h-change proxy.

The recorded median mixes sessions in frame proportion (mostly RTH, since that is what
has been recorded).  That is the right default for "is this symbol worth quoting at
all"; the per-session answer is `regime_report.py` (HOLIDAY spreads are *narrower* than
RTH, so grading on the blend is not optimistic).  Unrecorded markets keep
the snapshot grade and are labelled `src=snap`.

Note on sigma: without a candles API (see lighter_client.py) a 24h volatility proxy
is derived from |daily_change_pct| / sqrt(86400).  It is a proxy, labelled as such,
and replaced by the recorded sigma when a recording exists.

CLI:
  uv run --with numpy python 05_lighter_mm/screen.py --venues rh,mainnet --out params \
      [--recordings data/raw] [--no-recordings] [--resume]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import params as P  # noqa: E402
from book_replay import book_files, iter_books, quantile, sigma_1s_bps  # noqa: E402
from lighter_client import Forbidden, Market, Rest, VenueError, load_registry  # noqa: E402

SECONDS_PER_DAY = 86400.0
REC_MIN_EVENTS = 500      # both-sided book updates needed before a recording may grade a market
REC_MIN_SPAN_S = 600.0    # ... and it must cover at least 10 minutes of clock time


def measured_features(rest: Rest, m: Market) -> dict:
    out = {"spread_bps": 0.0, "depth_usd": 0.0, "levels": 0}
    try:
        book = rest.book(m.market_id, limit=10)
    except Forbidden:
        out["error"] = "403"
        return out
    except VenueError as e:
        out["error"] = str(e)[:80]
        return out
    bids, asks = book["bids"], book["asks"]
    if not bids or not asks:
        out["error"] = "empty_book"
        return out
    bb = max(float(b["price"]) for b in bids)
    ba = min(float(a["price"]) for a in asks)
    mid = (bb + ba) / 2.0
    out["bid"], out["ask"], out["mid"] = bb, ba, mid
    out["spread_bps"] = (ba - bb) / mid * 1e4 if mid else 0.0
    b5 = sum(float(b["price"]) * float(b["remaining_base_amount"]) for b in bids[:5])
    a5 = sum(float(a["price"]) * float(a["remaining_base_amount"]) for a in asks[:5])
    out["depth_usd"] = min(b5, a5)
    out["levels"] = min(len(bids), len(asks))
    return out


def sigma_proxy(m: Market) -> tuple[float, str]:
    """bps per sqrt(second). Firm floor = half a tick, because the grid itself
    imposes a minimum quote granularity that behaves like volatility."""
    tick_bps = m.tick_bps() if m.last_price else 0.0
    if m.daily_change_pct:
        proxy = abs(m.daily_change_pct) / 100.0 * 1e4 / math.sqrt(SECONDS_PER_DAY)
        return max(proxy, tick_bps * 0.5, 0.05), "proxy_24h_change"
    return max(tick_bps * 0.5, 0.05), "tick_only"


def recorded_features(root: str, venue: str, symbol: str, price_decimals: int) -> dict | None:
    """Time distribution of spread / top-5 depth / 1s vol from this repo's own books.

    Returns None when nothing was recorded.  `status` is "thin" when the recording is
    too short to grade a market (the caller falls back to the snapshot), else "ok".
    """
    files = book_files(root, venue, symbol)
    if not files:
        return None
    samples = []  # (ts, mid, spread_bps, depth5_usd, levels)
    stats: Counter = Counter()
    for r in iter_books(files, stats=stats):
        b, a = r["b"], r["a"]
        bb, ba = b[0][0], a[0][0]
        if ba <= bb or bb <= 0:
            continue
        mid = (bb + ba) / 2.0
        b5 = sum(p * s for p, s in b[:5])
        a5 = sum(p * s for p, s in a[:5])
        samples.append((r["ts"], mid, (ba - bb) / mid * 1e4, min(b5, a5), min(len(b), len(a))))
    if not samples:
        return None
    samples.sort(key=lambda x: x[0])
    span_s = (samples[-1][0] - samples[0][0]) / 1000.0
    # the recordings hold a 32-hour hole; grading on wall span would call 45 minutes of
    # data "33 hours". Coverage excludes holes > 5 min.
    cov_s, seg = 0.0, samples[0][0]
    for prev, cur in zip(samples, samples[1:]):
        if cur[0] - prev[0] > 300_000:
            cov_s += (prev[0] - seg) / 1000.0
            seg = cur[0]
    cov_s += (samples[-1][0] - seg) / 1000.0
    out = {"rows": len(samples), "span_h": round(span_s / 3600.0, 3),
           "coverage_h": round(cov_s / 3600.0, 3), "files": len(files),
           "snapshots": stats.get("snapshot", 0), "crossed": stats.get("crossed", 0),
           "dropped": stats.get("dropped_invalid", 0)}
    if len(samples) < REC_MIN_EVENTS or cov_s < REC_MIN_SPAN_S:
        out["status"] = "thin"
        return out

    spreads = sorted(s[2] for s in samples)
    depths = sorted(s[3] for s in samples)
    levels = sorted(s[4] for s in samples)
    mid_p50 = quantile(sorted(s[1] for s in samples), 0.5)
    sigma_1s = sigma_1s_bps((s[0], s[1]) for s in samples)
    out.update({
        "status": "ok",
        "mid": mid_p50,
        "spread_p10": quantile(spreads, 0.10),
        "spread_p50": quantile(spreads, 0.50),
        "spread_p90": quantile(spreads, 0.90),
        "depth_p50": quantile(depths, 0.50),
        "levels": int(quantile(levels, 0.5)),
        "tick_bps": (10.0 ** -price_decimals) / mid_p50 * 1e4 if mid_p50 > 0 else 0.0,
        "sigma_1s_bps": sigma_1s,
    })
    return out


def verdict_for_numbers(spread_bps: float, depth_usd: float, pool: float, daily_trades: int,
                        tick_bps: float, min_quote_usd: float, max_order_usd: float,
                        error: str | None = None) -> tuple[str, str, dict]:
    """The one verdict rule, shared by snapshot and recorded grading."""
    if error:
        return "REJECT", error, {"pool": pool}
    reasons = []
    if spread_bps < max(6.0, 1.5 * tick_bps):
        reasons.append(f"spread {spread_bps:.2f}bps below latency hurdle")
    if daily_trades < 500:
        reasons.append(f"only {daily_trades} prints/24h")
    if pool < 500:
        reasons.append(f"spread pool ${pool:.0f}/day")
    if depth_usd < 5 * max_order_usd:
        reasons.append(f"top5 depth ${depth_usd:.0f}")
    # the venue's minimum order is the larger of the notional floor and the base
    # floor; a configured order size below it is a fiction the venue overrides.
    floor = max(min_quote_usd, 0.0)
    if floor > max_order_usd:
        reasons.append(f"min order ${floor:.0f} > configured")

    if not reasons:
        return "TRADEABLE", "passes all gates", {"pool": pool}
    hard = [r for r in reasons if "latency hurdle" in r or "depth" in r or "no book" in r or "403" in r]
    return ("REJECT" if len(reasons) >= 2 or hard else "WATCH"), "; ".join(reasons), {"pool": pool}


def classify(m: Market, f: dict, max_order_usd: float) -> tuple[str, str, dict]:
    spread = f.get("spread_bps", 0.0)
    pool = m.daily_ntl * spread / 1e4
    tick_bps = m.tick_bps() if m.last_price else 0.0
    error = None if f.get("mid") else f.get("error", "no book")
    return verdict_for_numbers(spread, f.get("depth_usd", 0.0), pool, m.daily_trades,
                               tick_bps, m.min_quote_amount, max_order_usd, error)


def build_params(venue: str, m: Market, f: dict, sigma_1s: float, verdict: str,
                 reason: str, pool: float, max_order_usd: float,
                 dist: dict | None = None, sigma_source: str | None = None) -> P.SymbolParams:
    dist = dist or {}
    # recorded tick is measured against the recorded mid, so it wins when present:
    # the REST last_price can be stale relative to the distribution being graded.
    tick_bps = dist.get("tick_bps") or (m.tick_bps() if m.last_price else 0.0)
    spread = f.get("spread_bps", 0.0)
    profile = P.profile_of(venue)
    latency_floor = P.latency_half_bps(0.0, sigma_1s, profile)
    half_floor = max(tick_bps, P.latency_half_bps(0.5, sigma_1s, profile), 0.5 * spread, 0.5)
    return P.SymbolParams(
        venue=venue,
        symbol=m.symbol,
        market_id=m.market_id,
        market_type=m.market_type,
        price_decimals=m.price_decimals,
        size_decimals=m.size_decimals,
        tick_bps=tick_bps,
        min_quote_usd=m.min_quote_amount,
        min_base=m.min_base_amount,
        half_floor_bps=round(half_floor, 3),
        # the box has to hold at least one order (params.validate_sizing checks
        # this at startup); a fixed 200 was unrelated to the order size.
        q_max_usd=max(200.0, max_order_usd),
        max_order_usd=max_order_usd,
        cooldown_s=3.0,
        sigma_1s_bps=round(sigma_1s, 4),
        verdict=verdict,
        reason=reason,
        spread_pool_usd_day=round(pool, 2),
        daily_trades=m.daily_trades,
        measured_spread_bps=round(spread, 3),
        depth_usd=round(f.get("depth_usd", 0.0), 2),
        extra={
            "latency_floor_half_bps": round(latency_floor, 3),
            "latency_profile": profile,
            "exposure_s": round(P.exposure_s(profile), 3),
            "sigma_source": sigma_source,
            "measured_from": dist.get("measured_from", "snapshot"),
            "spread_p10_bps": round(dist["spread_p10"], 3) if dist.get("spread_p10") is not None else None,
            "spread_p90_bps": round(dist["spread_p90"], 3) if dist.get("spread_p90") is not None else None,
            "measured_events": dist.get("rows"),
            "measured_span_h": dist.get("span_h"),
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venues", default="rh,mainnet")
    ap.add_argument("--out", default="params")
    ap.add_argument("--max-order-usd", type=float, default=12.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all markets")
    ap.add_argument("--resume", action="store_true", help="reuse params/params.json entries")
    ap.add_argument("--recordings", default="data/raw",
                    help="root of books-*.jsonl recordings; graded markets skip the REST snapshot")
    ap.add_argument("--no-recordings", action="store_true",
                    help="ignore recordings and grade every market from one snapshot")
    ap.add_argument("--profile", default="",
                    help="force the account's latency profile "
                         "(rh-standard / rh-premium / mainnet-standard); "
                         "default = per-venue standard tier")
    a = ap.parse_args()
    try:
        P.set_profile_override(a.profile or None)
    except ValueError as e:
        ap.error(str(e))
    rec_root = None if a.no_recordings else a.recordings

    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "params.json")
    known: dict[str, P.SymbolParams] = {}
    if a.resume and os.path.exists(out_path):
        known = P.load(out_path)
        print(f"[screen] resuming with {len(known)} cached markets")

    all_params: dict[str, P.SymbolParams] = dict(known)
    rows = []
    n_rec = 0
    t0 = time.time()
    for venue in [v.strip() for v in a.venues.split(",") if v.strip()]:
        rest = Rest(venue)
        try:
            reg = load_registry(venue, rest)
        except Exception as e:
            print(f"[screen] venue {venue}: registry failed: {e}")
            continue
        print(f"[screen] venue={venue} markets={len(reg)}")
        items = sorted(reg.items(), key=lambda kv: -kv[1].daily_ntl)
        if a.limit:
            items = items[: a.limit]
        for i, (sym, m) in enumerate(items, 1):
            key = f"{venue}:{sym}"
            if key in all_params and a.resume:
                continue
            rec = recorded_features(rec_root, venue, sym, m.price_decimals) if rec_root else None
            if rec and rec.get("status") == "ok":
                spread = rec["spread_p50"]
                f = {"spread_bps": spread, "depth_usd": rec["depth_p50"],
                     "mid": rec["mid"], "levels": rec["levels"]}
                sigma_1s = rec["sigma_1s_bps"]
                src = "recorded_1s_returns"
                if sigma_1s <= 0:  # fewer than 60 one-second observations
                    sigma_1s, src = sigma_proxy(m)
                pool = m.daily_ntl * spread / 1e4
                verdict, reason, extra = verdict_for_numbers(
                    spread, f["depth_usd"], pool, m.daily_trades, rec["tick_bps"],
                    m.min_quote_amount, a.max_order_usd)
                dist = dict(rec, measured_from=f"recorded {rec['coverage_h']:.2f}h/{rec['rows']}ev")
                n_rec += 1
            else:
                f = measured_features(rest, m)
                sigma_1s, src = sigma_proxy(m)
                verdict, reason, extra = classify(m, f, a.max_order_usd)
                dist = {"measured_from": "snapshot"}
            p = build_params(venue, m, f, sigma_1s, verdict, reason, extra.get("pool", 0.0),
                             a.max_order_usd, dist=dist, sigma_source=src)
            all_params[key] = p
            rows.append({
                "venue": venue, "symbol": sym, "type": m.market_type,
                "src": "rec" if p.extra.get("measured_from", "").startswith("recorded") else "snap",
                "spread_bps": round(f.get("spread_bps", 0.0), 2),
                "spread_p10": round(dist["spread_p10"], 2) if dist.get("spread_p10") is not None else None,
                "spread_p90": round(dist["spread_p90"], 2) if dist.get("spread_p90") is not None else None,
                "tick_bps": round(p.tick_bps, 2),
                "half_floor_bps": p.half_floor_bps,
                "daily_ntl": m.daily_ntl, "trades": m.daily_trades,
                "pool_usd": round(extra.get("pool", 0.0), 0),
                "depth_usd": round(f.get("depth_usd", 0.0), 0),
                "verdict": verdict,
            })
            if i % 20 == 0 or i == len(items):
                P.save(all_params, out_path, meta={"screened_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                   "venues": a.venues})
                el = (time.time() - t0) / 60
                print(f"[screen] {venue} {i}/{len(items)} cached={len(all_params)} "
                      f"recorded={n_rec} elapsed={el:.1f}m")

    P.save(all_params, out_path, meta={"screened_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "venues": a.venues, "rules": "see screen.py docstring",
                                       "graded_from_recordings": n_rec})

    order = {"TRADEABLE": 0, "WATCH": 1, "REJECT": 2}
    rows.sort(key=lambda r: (order[r["verdict"]], -r["pool_usd"]))
    with open(os.path.join(a.out, "params.md"), "w", encoding="utf-8") as fh:
        fh.write("# Lighter market screen\n\n")
        fh.write(f"generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n\n")
        fh.write(f"graded from recordings: {n_rec}/{len(rows)} markets "
                 f"(spread/depth = recorded medians, p10/p90 shown); rest = single REST snapshot.\n\n")
        fh.write("| verdict | src | venue | symbol | type | spread p10 | spread p50 | spread p90 | tick bps | half floor | 24h ntl | prints | pool $/day | depth p50 $ |\n")
        fh.write("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            p10 = f"{r['spread_p10']:.2f}" if r["spread_p10"] is not None else "—"
            p90 = f"{r['spread_p90']:.2f}" if r["spread_p90"] is not None else "—"
            fh.write(f"| {r['verdict']} | {r['src']} | {r['venue']} | {r['symbol']} | {r['type']} | "
                     f"{p10} | {r['spread_bps']:.2f} | {p90} | "
                     f"{r['tick_bps']:.2f} | {r['half_floor_bps']:.2f} | "
                     f"{r['daily_ntl']:,.0f} | {r['trades']:,} | {r['pool_usd']:,.0f} | {r['depth_usd']:,.0f} |\n")

    counts: dict[str, int] = {}
    for p in all_params.values():
        counts[p.verdict] = counts.get(p.verdict, 0) + 1
    print(f"[screen] done {len(all_params)} markets in {(time.time()-t0)/60:.1f}m :: {counts}")
    print(f"[screen] wrote {out_path} and {a.out}/params.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
