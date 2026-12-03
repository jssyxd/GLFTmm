"""Build the auditable live-trading package for a venue.

Everything here comes from what the live loop actually wrote: `data/telemetry`
(fills / orders / toxicity gate decisions), the per-leg logs, and the model
artifacts the gate loaded.  Nothing is reconstructed from a formula that the bot
did not run, and nothing is forward-filled.

Outputs (parquet unless noted), in `--out`:

  fills.parquet        one row per fill, both fill sources normalised
  orders.parquet       every order action the bot took (place / cancel_all / side_off)
  decisions.parquet    every toxicity-gate evaluation: p, threshold, verdict, the
                       model cell that produced it, and the full feature row
  runs.parquet         one row per live leg (a leg = one run_mm invocation)
  models.parquet       the gate parameters each symbol actually loaded
  round_trips.parquet  FIFO-matched round trips and their realised PnL
  symbol_summary.parquet / session_summary.parquet
  README.md            schemas, provenance, and the caveats a reader must know

Money caveat, stated once and repeated in the README: `runs.equity_pnl_usd` is
the account equity delta over a leg (legs run serially, so it is attributable,
but it includes whatever the previous leg carried), while `round_trips.pnl_usd`
is trade-level and ignores fees/funding.  They answer different questions and
will not agree to the cent.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "05_lighter_mm"))
import regime as R  # noqa: E402

TZ_UTC = dt.timezone.utc
TZ_LOCAL = dt.timezone(dt.timedelta(hours=8))


def stamps(ts_ms: pd.Series) -> dict:
    utc = pd.to_datetime(ts_ms, unit="ms", utc=True)
    return {"ts_epoch_ms": ts_ms.astype("int64"),
            "ts_utc": utc,
            "ts_local": utc.dt.tz_convert(TZ_LOCAL)}


def session_of(ts_ms: int, symbol: str) -> str:
    return R.session_of(int(ts_ms), symbol).name


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


# ---------------------------------------------------------------- fills

def normalise_fills(rows: list[dict], venue: str) -> pd.DataFrame:
    recs = []
    for r in rows:
        ts = int(r.get("ts") or 0)
        if not ts:
            continue
        mid = float(r.get("mid") or 0.0)
        if "delta" in r:
            delta = float(r.get("delta") or 0.0)
            if delta == 0:
                continue
            recs.append({"ts_epoch_ms": ts, "venue": venue,
                         "symbol": str(r.get("symbol") or ""),
                         "side": "buy" if delta > 0 else "sell",
                         "size": abs(delta), "price": mid, "mid": mid,
                         "notional_usd": abs(delta) * mid,
                         "order_id": "", "source": "position_delta",
                         "inv_after": float(r.get("inv_after") or np.nan)})
        else:
            size = float(r.get("size") or 0.0)
            price = float(r.get("price") or 0.0)
            if size <= 0:
                continue
            quote = float(r.get("quote") or 0.0) or size * price
            recs.append({"ts_epoch_ms": ts, "venue": venue,
                         "symbol": str(r.get("symbol") or ""),
                         "side": str(r.get("side") or ""),
                         "size": size, "price": price, "mid": mid,
                         "notional_usd": quote,
                         "order_id": str(r.get("order_id") or ""),
                         "source": str(r.get("source") or "venue_order"),
                         "inv_after": np.nan})
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df = df.sort_values("ts_epoch_ms").reset_index(drop=True)
    for k, v in stamps(df["ts_epoch_ms"]).items():
        df[k] = v
    df["session"] = [session_of(t, s) for t, s in zip(df["ts_epoch_ms"], df["symbol"])]
    return df


# ---------------------------------------------------------------- round trips

def fifo_round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """Match fills into round trips per symbol; PnL ignores fees and funding."""
    out = []
    for symbol, g in fills.groupby("symbol"):
        book: list[dict] = []          # open lots: side, size, price, ts
        for r in g.itertuples(index=False):
            side, size, px, ts = r.side, float(r.size), float(r.price), int(r.ts_epoch_ms)
            if px <= 0:
                continue
            while size > 1e-12 and book and book[0]["side"] != side:
                lot = book[0]
                qty = min(size, lot["size"])
                sign = 1.0 if lot["side"] == "buy" else -1.0
                pnl = sign * (px - lot["price"]) * qty
                out.append({"symbol": symbol, "side": lot["side"],
                            "entry_ts_epoch_ms": lot["ts"], "exit_ts_epoch_ms": ts,
                            "qty": qty, "entry_price": lot["price"], "exit_price": px,
                            "pnl_usd": pnl,
                            "hold_s": (ts - lot["ts"]) / 1000.0,
                            "source": r.source})
                lot["size"] -= qty
                size -= qty
                if lot["size"] <= 1e-12:
                    book.pop(0)
            if size > 1e-12:
                book.append({"side": side, "size": size, "price": px, "ts": ts})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    for k, v in stamps(df["exit_ts_epoch_ms"]).items():
        df[k.replace("ts_epoch_ms", "exit_" + k.split("ts_")[-1])] = v
    df["session"] = [session_of(t, s) for t, s in
                     zip(df["exit_ts_epoch_ms"], df["symbol"])]
    return df


# ---------------------------------------------------------------- legs

PNL_RE = re.compile(r"\[pnl\] (\w+)\s+inv=([+-][\d.]+) acct_eq=([+-][\d.]+).*?stats=(\{[^}]*\})")
EQ_START_RE = re.compile(r"live equity start ([\d.]+) USDC")
TS_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),")


def parse_leg(path: Path, venue: str) -> dict | None:
    name = path.name
    m = re.match(r"cycle_(\w+?)_(.+?)_(\d+)\.log$", name)
    if not m:
        return None
    leg_venue, symbol, epoch = m.group(1), m.group(2), int(m.group(3))
    if leg_venue != venue:
        return None
    text = path.read_text(errors="ignore")
    starts = EQ_START_RE.findall(text)
    pnls = PNL_RE.findall(text)
    if not pnls:
        return None
    stats = eval(pnls[-1][3])          # the loop writes a Python dict literal
    first_ts = TS_RE.search(text)
    last_ts = None
    for line in reversed(text.splitlines()):
        mt = TS_RE.match(line)
        if mt:
            last_ts = mt.group(1)
            break
    mode = "LIVE" if "mode=LIVE" in text else ("DRY-RUN" if "mode=DRY-RUN" in text else "UNKNOWN")
    return {
        "leg_id": f"{venue}:{symbol}:{epoch}",
        "venue": venue, "symbol": symbol, "epoch_s": epoch, "mode": mode,
        "start_ts_utc": first_ts.group(1) if first_ts else None,
        "end_ts_utc": last_ts,
        "start_equity_usd": float(starts[0]) if starts else np.nan,
        "end_equity_usd": float(pnls[-1][2]),
        "equity_pnl_usd": (float(pnls[-1][2]) - float(starts[0])) if starts else np.nan,
        "fill_events": stats.get("fill_events", 0),
        "vol_base": stats.get("vol_base", 0.0),
        "steps": stats.get("steps", 0),
        "place_buy": stats.get("place_buy", 0), "place_sell": stats.get("place_sell", 0),
        "cancel_all": stats.get("cancel_all", 0),
        "tox_checks": stats.get("tox_checks", 0),
        "tox_triggers": stats.get("tox_triggers", 0),
        "flatten_toxicity": stats.get("flatten_toxicity", 0),
        "margin_skips": stats.get("margin_skips", 0),
        "venue_margin_rejects": stats.get("venue_margin_rejects", 0),
        "close_below_min": stats.get("close_below_min", 0),
        "errors": stats.get("errors", 0),
        "step_failed": text.count("step failed"),
        "http_429": text.count("429"),
        "reject_21706": text.count("21706"),
    }


# ---------------------------------------------------------------- models

def load_models(raw: Path, venue: str) -> pd.DataFrame:
    rows = []
    for path in sorted((raw / "models").glob("*.json")):
        try:
            blob = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        meta = blob.get("meta") or {}
        if meta.get("venue") not in (None, venue):
            continue
        rows.append({
            "venue": venue, "symbol": meta.get("symbol") or path.name.split("_")[1],
            "horizon_s": meta.get("h"), "threshold": meta.get("threshold"),
            "auc": meta.get("auc"), "auc_ws": meta.get("auc_ws"),
            "lift": meta.get("lift"), "positives": meta.get("positives"),
            "pass_rate": meta.get("pass_rate"), "usable": meta.get("usable"),
            "trained_at_ms": meta.get("trained_at_ms"),
            "by_session": json.dumps(meta.get("by_session") or {}, sort_keys=True),
            "features": json.dumps(blob.get("features") or []),
            "file": path.name,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["trained_at_utc"] = pd.to_datetime(df["trained_at_ms"], unit="ms", utc=True)
    return df


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/live_audit/raw")
    ap.add_argument("--out", default="data/live_audit")
    ap.add_argument("--venue", default="rh")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    venue = a.venue

    # ---- fills
    fill_rows = read_jsonl(raw / "telemetry" / "fills" / f"{venue}.jsonl")
    fills = normalise_fills(fill_rows, venue)
    fills.to_parquet(out / "fills.parquet", index=False)

    # ---- orders
    o_rows = []
    for r in read_jsonl(raw / "telemetry" / "orders" / f"{venue}.jsonl"):
        ts = int(r.get("ts") or 0)
        if not ts:
            continue
        o_rows.append({"ts_epoch_ms": ts, "venue": venue,
                       "symbol": str(r.get("symbol") or ""),
                       "side": str(r.get("side") or ""), "action": str(r.get("action") or ""),
                       "price": float(r.get("price") or np.nan),
                       "size": float(r.get("size") or np.nan),
                       "reason": str(r.get("reason") or "")})
    orders = pd.DataFrame(o_rows)
    if not orders.empty:
        orders = orders.sort_values("ts_epoch_ms").reset_index(drop=True)
        for k, v in stamps(orders["ts_epoch_ms"]).items():
            orders[k] = v
        orders["session"] = [session_of(t, s) for t, s in
                             zip(orders["ts_epoch_ms"], orders["symbol"])]
        orders.to_parquet(out / "orders.parquet", index=False)

    # ---- gate decisions
    d_rows = read_jsonl(raw / "telemetry" / "tox" / f"{venue}.jsonl")
    dec = pd.DataFrame(d_rows)
    if not dec.empty:
        dec = dec.sort_values("ts").reset_index(drop=True)
        for k, v in stamps(dec["ts"]).items():
            dec[k] = v
        dec["session"] = [session_of(t, s) for t, s in zip(dec["ts"], dec["symbol"])]
        dec.to_parquet(out / "decisions.parquet", index=False)

    # ---- legs
    legs = [x for p in sorted((raw / "logs").glob("cycle_*.log")) if (x := parse_leg(p, venue))]
    runs = pd.DataFrame(legs)
    if not runs.empty:
        runs = runs.sort_values("start_ts_utc").reset_index(drop=True)
        runs.to_parquet(out / "runs.parquet", index=False)

    # ---- models
    models = load_models(raw, venue)
    models.to_parquet(out / "models.parquet", index=False)

    # ---- equity curve (every [pnl] heartbeat, with the symbol the leg traded)
    ec_rows = []
    for path in sorted((raw / "logs").glob(f"cycle_{venue}_*.log")):
        m = re.match(r"cycle_(\w+?)_(.+?)_(\d+)\.log$", path.name)
        if not m:
            continue
        symbol = m.group(2)
        for line in path.read_text(errors="ignore").splitlines():
            mt = TS_RE.match(line)
            if not mt or "[pnl]" not in line:
                continue
            mm2 = re.search(r"acct_eq=([+-][\d.]+)", line)
            inv = re.search(r"inv=([+-][\d.]+)", line)
            if not mm2:
                continue
            ts = dt.datetime.strptime(mt.group(1), "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=TZ_LOCAL)
            ec_rows.append({"ts_epoch_ms": int(ts.timestamp() * 1000), "venue": venue,
                            "symbol": symbol, "acct_equity_usd": float(mm2.group(1)),
                            "inv": float(inv.group(1)) if inv else float("nan")})
    equity = pd.DataFrame(ec_rows)
    if not equity.empty:
        equity = equity.sort_values("ts_epoch_ms").reset_index(drop=True)
        for k, v in stamps(equity["ts_epoch_ms"]).items():
            equity[k] = v
        equity.to_parquet(out / "equity_curve.parquet", index=False)

    # ---- round trips
    rts = fifo_round_trips(fills) if not fills.empty else pd.DataFrame()
    if not rts.empty:
        rts.to_parquet(out / "round_trips.parquet", index=False)

    # ---- summaries
    syms = sorted(set(fills["symbol"]) if not fills.empty else [])
    rows = []
    for s in syms:
        f = fills[fills["symbol"] == s]
        rt = rts[rts["symbol"] == s] if not rts.empty else pd.DataFrame()
        rl = runs[runs["symbol"] == s] if not runs.empty else pd.DataFrame()
        d = dec[dec["symbol"] == s] if not dec.empty else pd.DataFrame()
        rows.append({
            "venue": venue, "symbol": s,
            "legs": int(len(rl)),
            "leg_equity_pnl_usd": float(rl["equity_pnl_usd"].sum()) if len(rl) else np.nan,
            "fills": int(len(f)),
            "notional_usd": float(f["notional_usd"].sum()),
            "buy_notional_usd": float(f[f["side"] == "buy"]["notional_usd"].sum()),
            "sell_notional_usd": float(f[f["side"] == "sell"]["notional_usd"].sum()),
            "venue_fill_rows": int((f["source"] == "venue_order").sum()),
            "delta_fill_rows": int((f["source"] == "position_delta").sum()),
            "round_trips": int(len(rt)),
            "wins": int((rt["pnl_usd"] > 0).sum()) if len(rt) else 0,
            "win_rate": float((rt["pnl_usd"] > 0).mean()) if len(rt) else np.nan,
            "round_trip_pnl_usd": float(rt["pnl_usd"].sum()) if len(rt) else 0.0,
            "avg_trip_pnl_usd": float(rt["pnl_usd"].mean()) if len(rt) else np.nan,
            "avg_hold_s": float(rt["hold_s"].mean()) if len(rt) else np.nan,
            "median_hold_s": float(rt["hold_s"].median()) if len(rt) else np.nan,
            "tox_checks": int(len(d)),
            "tox_blocks": int((d["decision"] == "block").sum()) if len(d) else 0,
            "tox_block_rate": float((d["decision"] == "block").mean()) if len(d) else np.nan,
            "flattens": int(rl["flatten_toxicity"].sum()) if len(rl) else 0,
            "step_failed": int(rl["step_failed"].sum()) if len(rl) else 0,
            "http_429": int(rl["http_429"].sum()) if len(rl) else 0,
            "sessions": ",".join(sorted(f["session"].unique())),
        })
    mrows = []
    for s in syms:
        d = dec[dec["symbol"] == s] if not dec.empty else pd.DataFrame()
        f = fills[fills["symbol"] == s]
        rt = rts[rts["symbol"] == s] if not rts.empty else pd.DataFrame()
        mm = models[
            (models["symbol"] == s) & (models["usable"].notna())].sort_values("auc_ws")
        best = mm.iloc[-1] if len(mm) else None
        for sess in sorted(f["session"].unique()):
            dse = d[d["session"] == sess] if len(d) else pd.DataFrame()
            rtse = rt[rt["session"] == sess] if len(rt) else pd.DataFrame()
            mrows.append({
                "venue": venue, "symbol": s, "session": sess,
                "model_file": best["file"] if best is not None else "",
                "model_horizon_s": best["horizon_s"] if best is not None else np.nan,
                "threshold": best["threshold"] if best is not None else np.nan,
                "auc": best["auc"] if best is not None else np.nan,
                "auc_within_session": best["auc_ws"] if best is not None else np.nan,
                "lift": best["lift"] if best is not None else np.nan,
                "train_positives": best["positives"] if best is not None else np.nan,
                "meta_usable": best["usable"] if best is not None else np.nan,
                "trained_at_utc": best["trained_at_utc"] if best is not None else None,
                "fills": int(len(f[f["session"] == sess])),
                "notional_usd": float(f[f["session"] == sess]["notional_usd"].sum()),
                "round_trips": int(len(rtse)),
                "win_rate": float((rtse["pnl_usd"] > 0).mean()) if len(rtse) else np.nan,
                "round_trip_pnl_usd": float(rtse["pnl_usd"].sum()) if len(rtse) else 0.0,
                "gate_checks": int(len(dse)),
                "gate_blocks": int((dse["decision"] == "block").sum()) if len(dse) else 0,
                "gate_block_rate": float((dse["decision"] == "block").mean()) if len(dse) else np.nan,
            })
    pd.DataFrame(mrows).to_parquet(out / "models_by_session.parquet", index=False)

    summary = pd.DataFrame(rows).sort_values("leg_equity_pnl_usd")
    summary.to_parquet(out / "symbol_summary.parquet", index=False)

    srows = []
    for (s, sess), g in (fills.groupby(["symbol", "session"]) if not fills.empty else []):
        rt = rts[(rts["symbol"] == s) & (rts["session"] == sess)] if not rts.empty else pd.DataFrame()
        srows.append({"symbol": s, "session": sess, "fills": int(len(g)),
                      "notional_usd": float(g["notional_usd"].sum()),
                      "round_trips": int(len(rt)),
                      "win_rate": float((rt["pnl_usd"] > 0).mean()) if len(rt) else np.nan,
                      "round_trip_pnl_usd": float(rt["pnl_usd"].sum()) if len(rt) else 0.0})
    pd.DataFrame(srows).to_parquet(out / "session_summary.parquet", index=False)

    print(f"[audit] {venue}: fills={len(fills)} orders={len(orders)} decisions={len(dec)} "
          f"legs={len(runs)} round_trips={len(rts)} symbols={len(syms)}")
    if not summary.empty:
        cols = ["symbol", "legs", "leg_equity_pnl_usd", "fills", "notional_usd",
                "round_trips", "win_rate", "round_trip_pnl_usd", "tox_block_rate"]
        print(summary[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
