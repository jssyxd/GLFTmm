"""Throwaway: what in data/raw is trainable today. Replays every market's books,
samples the reconstructed touch 1/s, aggregates trades, and counts labelable rows."""
import glob, json, os, statistics as st, sys, time
from collections import Counter

sys.path.insert(0, "05_lighter_mm")
import lighter_client as lc

SAMPLE_MS = 1000
D5 = 5


def market_stats(books, trades):
    bk = lc.BookKeeper(max_levels=10)
    samples = []          # (ts, mid, half_spread_bps, bid_usd, ask_usd, depth5_usd)
    last = -1
    nframes = 0
    for f in books:
        with open(f) as fh:
            for line in fh:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                nframes += 1
                snap = lc.BookSnapshot(market_id=0, ts_ms=int(msg.get("ts") or 0),
                                       bids=sorted(((float(p), float(s)) for p, s in msg.get("b") or []), reverse=True),
                                       asks=sorted(((float(p), float(s)) for p, s in msg.get("a") or [])),
                                       is_snapshot=msg.get("sn") == 1,
                                       nonce=int(msg.get("n") or 0), offset=int(msg.get("of") or 0))
                b = bk.apply(snap, msg.get("sn") == 1)
                if b is None:
                    continue
                ts = b.ts_ms
                if ts - last < SAMPLE_MS:
                    continue
                last = ts
                bid = b.bids[0][0] if b.bids else None
                ask = b.asks[0][0] if b.asks else None
                if bid is None or ask is None:
                    samples.append((ts, None, None, 0.0, 0.0, 0.0))
                    continue
                mid = (bid + ask) / 2
                hs = (ask - bid) / 2 / mid * 1e4
                bu = sum(p * s for p, s in b.bids[:1])
                au = sum(p * s for p, s in b.asks[:1])
                d5 = sum(p * s for p, s in b.bids[:D5] + b.asks[:D5])
                samples.append((ts, mid, hs, bu, au, d5))

    two = [(t, m, h, bu, au, d5) for t, m, h, bu, au, d5 in samples if m is not None]
    out = {"frames": nframes, "samples": len(samples), "two_sided_pct": round(100 * len(two) / max(1, len(samples)), 2)}
    if two:
        hs = [s[2] for s in two]
        out["med_half_spread_bps"] = round(st.median(hs), 3)
        out["p90_half_spread_bps"] = round(sorted(hs)[int(0.9 * len(hs))], 3)
        out["med_top_bid_usd"] = round(st.median(s[3] for s in two), 1)
        out["med_top_ask_usd"] = round(st.median(s[4] for s in two), 1)
        out["med_depth5_usd"] = round(st.median(s[5] for s in two), 1)
        moves = [abs(b[1] - a[1]) / a[1] * 1e4 for a, b in zip(two, two[1:]) if a[1] and b[1]]
        if moves:
            out["med_1s_move_bps"] = round(st.median(moves), 3)
            out["p95_1s_move_bps"] = round(sorted(moves)[int(0.95 * len(moves))], 3)
        # labelable rows: mid exists now and 5 s / 60 s later
        ts = [s[0] for s in two]
        idx = {t: i for i, t in enumerate(ts)}
        def later(t, dt):
            i = idx.get(t)
            if i is None:
                return False
            j = i
            while j < len(ts) and ts[j] < t + dt:
                j += 1
            return j < len(ts)
        out["rows_y_5s"] = sum(1 for t in ts if later(t, 5000))
        out["rows_y_60s"] = sum(1 for t in ts if later(t, 60000))
        out["nonoverlap_60s_windows"] = len(ts) * 1000 // 60000

    tn = 0
    usd = 0.0
    sides = Counter()
    max_trade = 0.0
    for f in trades:
        with open(f) as fh:
            for line in fh:
                try:
                    tr = json.loads(line)
                except ValueError:
                    continue
                tn += 1
                usd += tr.get("usd") or 0.0
                sides[tr.get("side")] += 1
                max_trade = max(max_trade, tr.get("usd") or 0.0)
    out.update({"trades": tn, "trade_usd": round(usd, 1), "buy": sides["buy"], "sell": sides["sell"],
                "max_trade_usd": round(max_trade, 1)})
    return out


def main(root="data/raw", out="/tmp/ml_readiness.json"):
    res, t0 = {}, time.time()
    for venue in sorted(os.listdir(root)):
        base = os.path.join(root, venue)
        if not os.path.isdir(base) or venue == "raw_dualwriter":
            continue
        for sym in sorted(os.listdir(base)):
            books = sorted(glob.glob(f"{base}/{sym}/books-*.jsonl"))
            trades = sorted(glob.glob(f"{base}/{sym}/trades-*.jsonl"))
            if not books:
                continue
            st0 = time.time()
            s = market_stats(books, trades)
            s["hours"] = round((os.path.getsize(books[-1]) and 0) or 0, 2)  # placeholder
            key = f"{venue}:{sym.replace('_', '/')}"
            res[key] = s
            print(f"{key:22s} {time.time()-st0:5.1f}s {s['samples']:6d} smp "
                  f"hs={s.get('med_half_spread_bps')} two={s['two_sided_pct']}% "
                  f"tr={s['trades']}", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    sel = sys.argv[1:]
    if not sel:
        main()
    else:
        res = {}
        for k in sel:
            venue, sym = k.split(":", 1)
            d = sym.replace("/", "_")
            books = sorted(glob.glob(f"data/raw/{venue}/{d}/books-*.jsonl"))
            trades = sorted(glob.glob(f"data/raw/{venue}/{d}/trades-*.jsonl"))
            st0 = time.time()
            s_ = market_stats(books, trades)
            res[k] = s_
            print(f"{k:22s} {time.time()-st0:5.1f}s {s_['samples']:6d} smp "
                  f"hs={s_.get('med_half_spread_bps')} two={s_['two_sided_pct']}% tr={s_['trades']}", flush=True)
        json.dump(res, open("/tmp/ml_subset.json", "w"), indent=1)
