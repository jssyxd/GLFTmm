"""Per-session spread / depth / vol from recordings — the "is it worth quoting now" question.

The sub-second cancel delay is a fixed cost, so a market's viability is a *session* question,
not a symbol question: RTH books sit at 1-4 bps on RH while the latency floor is
max(6, 1.5 x tick), so the same token can be a loss in RTH and a business at 02:00 ET
when no external anchor exists.  `regime.py` already classifies every recorded row;
this tool aggregates by that verdict so the claim can be checked instead of assumed.

For each (symbol, session) it reports the recorded spread p10/p50/p90, top-5 depth
median, the latency hurdle for that symbol, the share of events whose spread is above
the hurdle (event-time, not clock time — Lighter books update on change), and the
one-second volatility used by `params.latency_half_bps`.

CLI:
  uv run python 05_lighter_mm/regime_report.py --root data/raw --venue rh \
      [--symbols USO,INTC] [--min-rows 200] [--json data/regime_report.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import regime  # noqa: E402
from book_replay import book_files, iter_books, quantile, sigma_1s_bps  # noqa: E402

HURDLE_BPS = 6.0        # screen.py's fixed latency hurdle
DEPTH_ORDER_MULT = 5.0  # screen.py: top-5 depth must cover 5 x the order size


def symbol_tick(books: list[dict]) -> float:
    """Median smallest price step observed per book.

    Measured from the recordings instead of the market registry: no REST call, and a
    market whose tick is wrong in `orderBooks` cannot silently change the hurdle.
    """
    steps: list[float] = []
    for r in books:
        for side in ("b", "a"):
            px = sorted({p for p, _ in r[side]})
            gaps = [b - a for a, b in zip(px, px[1:]) if b > a]
            if gaps:
                steps.append(min(gaps))
    return quantile(sorted(steps), 0.5) if steps else 0.0


def summarise(rows: list[tuple[int, float, float, float]]) -> dict:
    spreads = sorted(s for _, s, _, _ in rows)
    depths = sorted(d for _, _, d, _ in rows)
    mids = [m for _, _, _, m in rows]
    mid_p50 = quantile(sorted(mids), 0.5)
    return {
        "rows": len(rows),
        "minutes": round((max(t for t, _, _, _ in rows) - min(t for t, _, _, _ in rows)) / 60000.0, 1),
        "spread_p10": round(quantile(spreads, 0.10), 2),
        "spread_p50": round(quantile(spreads, 0.50), 2),
        "spread_p90": round(quantile(spreads, 0.90), 2),
        "depth_p50": round(quantile(depths, 0.50)),
        "mid": mid_p50,
        "sigma_1s": round(sigma_1s_bps((t, m) for t, _, _, m in rows), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="spread/depth by US-session regime from recordings")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--venue", default="rh")
    ap.add_argument("--symbols", default="", help="comma separated; default = every recording")
    ap.add_argument("--min-rows", type=int, default=200)
    ap.add_argument("--max-order-usd", type=float, default=12.0)
    ap.add_argument("--min-minutes", type=float, default=5.0,
                    help="drop buckets shorter than this (1-minute buckets are noise)")
    ap.add_argument("--json", default="", help="write the full table here")
    a = ap.parse_args()

    base = os.path.join(a.root, a.venue)
    syms = [s.strip() for s in a.symbols.split(",") if s.strip()] or \
           sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    if not syms:
        print(f"[regime_report] no recordings under {base}")
        return 1

    out: list[dict] = []
    for sym in syms:
        files = book_files(a.root, a.venue, sym)
        books = list(iter_books(files)) if files else []
        if not books:
            continue
        tick = symbol_tick(books)
        by_session: dict[str, list] = defaultdict(list)
        for r in books:
            bb, ba = r["b"][0][0], r["a"][0][0]
            if ba <= bb or bb <= 0:
                continue
            mid = (bb + ba) / 2.0
            depth = min(sum(p * s for p, s in r["b"][:5]), sum(p * s for p, s in r["a"][:5]))
            by_session[regime.session_of(r["ts"], sym).name].append(
                (r["ts"], (ba - bb) / mid * 1e4, depth, mid))
        for name, rows in sorted(by_session.items()):
            if len(rows) < a.min_rows:
                continue
            s = summarise(rows)
            if s["minutes"] < a.min_minutes:
                continue
            tick_bps = tick / s["mid"] * 1e4 if s["mid"] else 0.0
            hurdle = max(HURDLE_BPS, 1.5 * tick_bps)
            above = sum(1 for _, sp, _, _ in rows if sp >= hurdle) / len(rows)
            rec = {"venue": a.venue, "symbol": sym, "session": name,
                   "tick_bps": round(tick_bps, 3), "hurdle_bps": round(hurdle, 2),
                   "share_above_hurdle": round(above, 3),
                   "passes": s["spread_p50"] >= hurdle and s["depth_p50"] >= DEPTH_ORDER_MULT * a.max_order_usd,
                   **s}
            out.append(rec)
            flag = "PASS" if rec["passes"] else "no"
            print(f"{a.venue}:{sym:10s} {name:10s} rows={s['rows']:6d} {s['minutes']:6.1f}min  "
                  f"spread {s['spread_p10']:6.2f}/{s['spread_p50']:6.2f}/{s['spread_p90']:6.2f}bps  "
                  f"hurdle={hurdle:5.2f}  above={above:5.1%}  depth=${s['depth_p50']:>8,}  "
                  f"tick={tick_bps:5.2f}  sigma1s={s['sigma_1s']:5.2f}  {flag}")

    if not out:
        print("[regime_report] nothing above --min-rows; record longer")
        return 0

    print("\nsession summary (symbols whose median spread clears the hurdle):")
    for name in regime.SESSIONS:
        rows = [r for r in out if r["session"] == name]
        if not rows:
            continue
        passing = [r for r in rows if r["passes"]]
        med = sorted(r["spread_p50"] for r in rows)[len(rows) // 2]
        print(f"  {name:10s} symbols={len(rows):2d} pass={len(passing):2d}  "
              f"median-of-medians={med:6.2f}bps  {', '.join(r['symbol'] for r in passing)}")

    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"generated": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",
                                                               __import__("time").gmtime()),
                       "hurdle_bps": HURDLE_BPS, "max_order_usd": a.max_order_usd,
                       "rows": out}, fh, indent=1, ensure_ascii=False)
        print(f"[regime_report] wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
