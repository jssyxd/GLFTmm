#!/usr/bin/env python3
"""Export VPS live-trading records into one parquet per symbol.

Sources (pulled from the VPS into data/live_records/raw/<host>/):
  telemetry/{fills,orders,tox}/<venue>.jsonl   structured fills / orders / gate decisions
  live/*.log, logs/*.log                        run_mm stdout: quote state, pnl, gate config
  run/<venue>_<epoch>.json                      per-run summary (fills, tox counters)
  run/tox_events_<venue>_<epoch>.jsonl          gate block events
  params/params.json                            per-market screening / pricing params
  artifacts/toxicity_models/<venue>_<SYM>_<h>.json   GBDT stumps = the model weights

Output (data/live_records/parquet/):
  <venue>_<SYMBOL>.parquet        all records of that symbol, unified schema
  <venue>_<SYMBOL>_model.parquet  that symbol's params + model tree weights
  index.parquet                   one row per symbol (counts, time range, model refs)

Timestamps: telemetry carries epoch ms; run_mm logs carry local wall clock
(+08:00, the VPS tz). Both are written as epoch ms plus UTC and +08:00 stamps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TZ_LOCAL = timezone(timedelta(hours=8))

# ---------------------------------------------------------------- log patterns

RE_MODE = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO mode=(?P<mode>\S+) venue=(?P<venue>\S+) symbols=\[(?P<symbols>[^\]]*)\]"
)
RE_HB = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO (?P<symbol>\S+)\s+"
    r"(?P<state>PRE|WEEKEND|OVERNIGHT|CONT\S*)\s+"
    r"mid=(?P<mid>\S+) inv=(?P<inv>[+-][\d.]+)\(\$(?P<inv_usd>[+-][\d.]+)\) "
    r"p_up=(?P<p_up>[\d.]+) p_down=(?P<p_down>[\d.]+) sig=(?P<sig>[\d.]+) "
    r"half=(?P<half>[\d.]+)bps bid=(?P<bid>\S+) ask=(?P<ask>\S+) "
    r"eq=(?P<eq>[+-][\d.]+) fills=(?P<fb>\d+)/(?P<fs>\d+)"
)
RE_PNL = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO \[pnl\] (?P<symbol>\S+)\s+"
    r"inv=(?P<inv>[+-][\d.]+)(?: cash=(?P<cash>[+-][\d.]+))? acct_eq=(?P<acct_eq>[+-][\d.]+) "
    r"ord=(?P<ord>\d+) cut=(?P<cut>[\d.]+)% tox=(?P<tox_allow>\d+)/(?P<tox_checks>\d+) stats=(?P<stats>\{.*\})$"
)
RE_GATE = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO (?P<symbol>\S+): toxicity gate "
    r"H=(?P<h>\d+)s thr=(?P<thr>[\d.]+) auc_ws=(?P<auc>[\d.]+) lift=(?P<lift>[\d.]+) n=(?P<n>\d+)"
)
RE_GATE_OFF = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO (?P<symbol>\S+): toxicity gate disabled"
)
RE_EQUITY = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) INFO live equity start (?P<eq>[\d.]+) USDC"
)
RE_FLATTEN = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) WARNING (?P<symbol>\S+) flatten: (?P<why>.+)$"
)

# ---------------------------------------------------------------- schema

TOX_FEATURES = [
    "side_sign", "log_usd", "ofi_1s", "ofi_5s", "ofi_30s", "n_tr_5s", "n_tr_30s",
    "bk_ofi_1s", "bk_ofi_5s", "bk_ofi_30s", "sig_park_15s", "sig_gk_15s", "sig_gk_60s",
    "rv_15s", "ret_1s", "ret_5s", "ret_30s", "spread_bps", "obi_top1", "obi_top5",
    "log_depth_ratio5", "since_trade_ms",
]

EVENT_SCHEMA = pa.schema(
    [
        pa.field("ts_epoch_ms", pa.int64()),
        pa.field("ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("ts_local", pa.timestamp("us", tz="+08:00")),
        pa.field("host", pa.string()),
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("record_type", pa.string()),
        pa.field("derivation", pa.string()),   # telemetry | log | derived
        pa.field("session_mode", pa.string()), # LIVE | DRY-RUN | UNKNOWN
        pa.field("session_id", pa.string()),     # host:file#k, one run_mm invocation
        pa.field("source_file", pa.string()),
        # fill
        pa.field("fill_side", pa.string()),
        pa.field("fill_delta", pa.float64()),
        pa.field("fill_inv_after", pa.float64()),
        pa.field("fill_mid", pa.float64()),
        pa.field("fill_notional_usd", pa.float64()),
        # order
        pa.field("order_side", pa.string()),
        pa.field("order_action", pa.string()),
        pa.field("order_price", pa.float64()),
        pa.field("order_size", pa.float64()),
        pa.field("order_reason", pa.string()),
        # toxicity gate decision (telemetry)
        pa.field("tox_p", pa.float64()),
        pa.field("tox_thr", pa.float64()),
        pa.field("tox_decision", pa.string()),
        pa.field("tox_side_sign", pa.float64()),
        pa.field("tox_log_usd", pa.float64()),
        pa.field("tox_event_usd", pa.float64()),
        pa.field("tox_event_side", pa.string()),
        *[
            pa.field(f"tox_{f}", pa.float64())
            for f in TOX_FEATURES
            if f not in ("side_sign", "log_usd")
        ],
        # quote state (log heartbeat)
        pa.field("state", pa.string()),
        pa.field("q_mid", pa.float64()),
        pa.field("q_inv", pa.float64()),
        pa.field("q_inv_usd", pa.float64()),
        pa.field("q_p_up", pa.float64()),
        pa.field("q_p_down", pa.float64()),
        pa.field("q_sigma", pa.float64()),
        pa.field("q_half_bps", pa.float64()),
        pa.field("q_bid", pa.float64()),
        pa.field("q_ask", pa.float64()),
        pa.field("q_equity", pa.float64()),
        pa.field("q_fill_buy", pa.int64()),
        pa.field("q_fill_sell", pa.int64()),
        # pnl snapshot
        pa.field("pnl_inv", pa.float64()),
        pa.field("pnl_cash", pa.float64()),
        pa.field("pnl_acct_eq", pa.float64()),
        pa.field("pnl_open_orders", pa.int64()),
        pa.field("pnl_cut_pct", pa.float64()),
        pa.field("pnl_tox_allow", pa.int64()),
        pa.field("pnl_tox_checks", pa.int64()),
        pa.field("pnl_stats_json", pa.string()),
        # gate config at session start
        pa.field("gate_h_s", pa.int64()),
        pa.field("gate_thr", pa.float64()),
        pa.field("gate_auc_ws", pa.float64()),
        pa.field("gate_lift", pa.float64()),
        pa.field("gate_n", pa.int64()),
        pa.field("gate_disabled", pa.bool_()),
        # account equity start / flatten
        pa.field("acct_equity_start", pa.float64()),
        pa.field("flatten_reason", pa.string()),
        # run summary
        pa.field("run_stats_json", pa.string()),
        pa.field("run_cut_ratio", pa.float64()),
        pa.field("run_blocked_ms", pa.float64()),
        pa.field("run_elapsed_ms", pa.float64()),
        pa.field("run_tox_triggers", pa.int64()),
        pa.field("run_tox_checks", pa.int64()),
    ]
)

MODEL_SCHEMA = pa.schema(
    [
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("kind", pa.string()),        # param | ml_param | model | feature | tree
        pa.field("key", pa.string()),
        pa.field("value_num", pa.float64()),
        pa.field("value_text", pa.string()),
        pa.field("feature_idx", pa.int64()),
        pa.field("feature_name", pa.string()),
        pa.field("threshold", pa.float64()),
        pa.field("left_leaf", pa.float64()),
        pa.field("right_leaf", pa.float64()),
        pa.field("model_set", pa.string()),   # which artifact dir the file came from
        pa.field("is_current", pa.bool_()),   # the set the live cycle loads today
        pa.field("host", pa.string()),
        pa.field("source_file", pa.string()),
        pa.field("source_mtime_utc", pa.timestamp("us", tz="UTC")),
        pa.field("source_sha256", pa.string()),
    ]
)

INDEX_SCHEMA = pa.schema(
    [
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("records_parquet", pa.string()),
        pa.field("model_parquet", pa.string()),
        pa.field("n_records", pa.int64()),
        pa.field("n_fills", pa.int64()),
        pa.field("n_orders", pa.int64()),
        pa.field("n_tox_decisions", pa.int64()),
        pa.field("n_quote_states", pa.int64()),
        pa.field("n_pnl", pa.int64()),
        pa.field("first_ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("last_ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("model_files", pa.string()),
        pa.field("params_source", pa.string()),
    ]
)


def log_ts_to_ms(ts: str) -> int:
    """'2026-11-30 21:36:47,907' (VPS local, +08:00) -> epoch ms."""
    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=TZ_LOCAL)
    return int(dt.timestamp() * 1000)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def blank_row() -> dict:
    return {f.name: None for f in EVENT_SCHEMA}


def rows_to_table(rows: list[dict]) -> pa.Table:
    cols = {f.name: [r.get(f.name) for r in rows] for f in EVENT_SCHEMA}
    return pa.Table.from_pydict(cols, schema=EVENT_SCHEMA)


def venue_from_name(name: str) -> str | None:
    low = name.lower()
    if "mainnet" in low:
        return "mainnet"
    if "rh" in low:
        return "rh"
    return None


# ---------------------------------------------------------------- telemetry

def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_telemetry(host: str, root: Path) -> list[dict]:
    rows: list[dict] = []
    tel = find_dir(root, "telemetry")
    if tel is None:
        return rows

    for kind, sub in (("fill", "fills"), ("order", "orders"), ("tox", "tox")):
        for path in sorted((tel / sub).glob("*.jsonl")) if (tel / sub).is_dir() else []:
            # per-file running position for venue-sourced fills (they carry the
            # filled size, not the position after it)
            running_inv: dict[str, float] = {}
            for rec in read_jsonl(path):
                ts = int(rec.get("ts") or 0)
                if not ts:
                    continue
                r = blank_row()
                r.update(
                    ts_epoch_ms=ts,
                    host=host,
                    venue=str(rec.get("venue") or ""),
                    symbol=str(rec.get("symbol") or ""),
                    source_file=str(path.relative_to(root)),
                )
                r["derivation"] = "telemetry"
                # only live_cycle.sh passes --tox-log/--order-log/--fill-log, and it
                # always runs with --live: telemetry rows are live by construction
                r["session_mode"] = "LIVE"
                if kind == "fill":
                    mid = float(rec.get("mid") or 0.0)
                    if "delta" in rec:
                        # position-delta source: the log records the change and the
                        # position after it
                        delta = float(rec.get("delta") or 0.0)
                        inv_after = float(rec.get("inv_after") or 0.0)
                        notional = abs(delta) * mid if mid else 0.0
                    else:
                        # venue order history (fill_collector): one record per
                        # order, with the filled size and its own price; the
                        # position after it is not reported, so it is accumulated
                        side = str(rec.get("side") or "")
                        size = float(rec.get("size") or 0.0)
                        delta = size if side == "buy" else -size
                        pos = running_inv.get(str(rec.get("symbol") or ""), 0.0) + delta
                        running_inv[str(rec.get("symbol") or "")] = pos
                        inv_after = pos
                        notional = float(rec.get("quote") or 0.0) or (
                            abs(delta) * float(rec.get("price") or mid or 0.0))
                    r.update(
                        record_type="fill",
                        fill_side="buy" if delta > 0 else ("sell" if delta < 0 else "flat"),
                        fill_delta=delta,
                        fill_inv_after=inv_after,
                        fill_mid=mid,
                        fill_notional_usd=notional,
                    )
                elif kind == "order":
                    r.update(
                        record_type="order",
                        order_side=str(rec.get("side") or ""),
                        order_action=str(rec.get("action") or ""),
                        order_price=_f(rec.get("price")),
                        order_size=_f(rec.get("size")),
                        order_reason=str(rec.get("reason") or ""),
                    )
                else:
                    r.update(
                        record_type="tox_gate",
                        tox_p=_f(rec.get("p")),
                        tox_thr=_f(rec.get("thr")),
                        tox_decision=str(rec.get("decision") or ""),
                        tox_side_sign=_f(rec.get("side_sign")),
                        tox_log_usd=_f(rec.get("log_usd")),
                    )
                    for f in TOX_FEATURES:
                        if f in ("side_sign", "log_usd"):
                            continue
                        r[f"tox_{f}"] = _f(rec.get(f))
                rows.append(r)
    return rows


def _f(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- run summaries

def load_run_summaries(host: str, root: Path) -> list[dict]:
    rows: list[dict] = []
    run_dir = find_dir(root, "run")
    if run_dir is None:
        return rows
    for path in sorted(run_dir.glob("*.json")):
        if path.name.startswith("tox_events"):
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        venue = path.name.split("_")[0]
        # file mtime is the run end; the run start is unknown -> use the epoch in the name
        stem = path.stem
        parts = stem.split("_")
        try:
            ts_ms = int(parts[-1]) * 1000
        except ValueError:
            ts_ms = int(path.stat().st_mtime * 1000)
        for sym, block in data.items():
            if not isinstance(block, dict):
                continue
            r = blank_row()
            r.update(
                ts_epoch_ms=ts_ms,
                host=host,
                venue=str(block.get("venue") or venue),
                symbol=str(sym),
                record_type="run_summary",
                derivation="log",
                session_mode="UNKNOWN",
                source_file=str(path.relative_to(root)),
                run_stats_json=json.dumps(block.get("stats") or {}, sort_keys=True),
                run_cut_ratio=_f(block.get("cut_ratio")),
                run_blocked_ms=_f(block.get("blocked_ms")),
                run_elapsed_ms=_f(block.get("elapsed_ms")),
                run_tox_triggers=int(block.get("tox_triggers") or 0),
                run_tox_checks=int(block.get("tox_checks") or 0),
            )
            rows.append(r)
    return rows


def load_tox_events(host: str, root: Path) -> list[dict]:
    rows: list[dict] = []
    run_dir = find_dir(root, "run")
    if run_dir is None:
        return rows
    for path in sorted(run_dir.glob("tox_events_*.jsonl")):
        venue = path.name[len("tox_events_"):].split("_")[0]
        for rec in read_jsonl(path):
            ts = int(rec.get("ts") or 0)
            if not ts:
                continue
            r = blank_row()
            r.update(
                ts_epoch_ms=ts,
                host=host,
                venue=venue,
                symbol=str(rec.get("symbol") or ""),
                record_type="tox_event",
                derivation="log",
                session_mode="UNKNOWN",
                source_file=str(path.relative_to(root)),
                tox_p=_f(rec.get("p")),
                tox_thr=_f(rec.get("thr")),
                tox_event_usd=_f(rec.get("usd")),
                tox_event_side=str(rec.get("side") or ""),
            )
            rows.append(r)
    return rows


# ---------------------------------------------------------------- logs

def find_dir(root: Path, *names: str) -> Path | None:
    """Locate a data dir on a host: either <root>/<name> or <root>/data/<name>."""
    for base in (root, root / "data"):
        for name in names:
            d = base / name
            if d.is_dir():
                return d
    return None


def load_logs(host: str, root: Path, live_only: bool = True) -> tuple[list[dict], dict, list[dict]]:
    """Parse run_mm stdout logs.

    A log file can hold several sessions; each 'mode=...' line starts one.
    Lines before the first mode line (the gate/warmup preamble) belong to the
    session that follows.  With live_only (the default) only mode=LIVE
    sessions are exported.
    """
    rows: list[dict] = []
    intervals: list[dict] = []
    stats = {"log_files": 0, "sessions": 0, "live_sessions": 0, "skipped_non_live": 0,
             "parsed_records": 0}
    log_dirs = [d for d in (find_dir(root, "live"), find_dir(root, "logs")) if d]
    seen: set[Path] = set()
    for d in log_dirs:
        if d.resolve() in seen:
            continue
        seen.add(d.resolve())
        for path in sorted(d.glob("*.log")):
            stats["log_files"] += 1
            file_venue = venue_from_name(path.name)
            try:
                fh = path.open(errors="replace")
            except OSError:
                continue

            buf: list[str] = []          # preamble lines, belong to the next session
            session: dict | None = None   # {"mode", "venue", "lines"}

            def close(sess: dict | None) -> None:
                if sess is None:
                    return
                stats["sessions"] += 1
                mode = sess["mode"]
                sess["id"] = f"{host}:{path.name}#{stats['sessions']}"
                if mode == "LIVE":
                    stats["live_sessions"] += 1
                elif live_only:
                    stats["skipped_non_live"] += 1
                    return
                venue = sess["venue"] or file_venue or ""
                sess_rows = []
                for text in sess["lines"]:
                    r = parse_log_line(text, host, venue, path, root, sess["mode"], sess["id"])
                    if r is not None:
                        sess_rows.append(r)
                        rows.append(r)
                        stats["parsed_records"] += 1
                if sess_rows:
                    intervals.append({
                        "host": host,
                        "venue": venue,
                        "mode": sess["mode"],
                        "symbols": sess.get("symbols", []),
                        "start_ms": min(r["ts_epoch_ms"] for r in sess_rows),
                        "end_ms": max(r["ts_epoch_ms"] for r in sess_rows),
                    })

            with fh:
                for line in fh:
                    line = line.rstrip("\n")
                    m = RE_MODE.match(line)
                    if m:
                        close(session)
                        session = {"mode": m.group("mode"), "venue": m.group("venue"),
                                   "symbols": [s.strip().strip("'\"") for s in m.group("symbols").split(",")
                                               if s.strip().strip("'\"")],
                                   "lines": buf}
                        buf = []
                        continue
                    if session is None:
                        buf.append(line)
                    else:
                        session["lines"].append(line)
            close(session)
            if session is None and buf and not live_only:
                # no mode marker at all: keep the lines under the file-name venue
                for text in buf:
                    r = parse_log_line(text, host, file_venue or "", path, root, "UNKNOWN",
                                       f"{host}:{path.name}#0")
                    if r is not None:
                        rows.append(r)
                        stats["parsed_records"] += 1
    return rows, stats, intervals


def parse_log_line(line: str, host: str, venue: str, path: Path, root: Path,
                    session_mode: str = "UNKNOWN", session_id: str = "") -> dict | None:
    m = RE_HB.match(line)
    if m:
        r = blank_row()
        r.update(
            ts_epoch_ms=log_ts_to_ms(m.group("ts")),
            host=host,
            venue=venue,
            symbol=m.group("symbol"),
            record_type="quote_state",
            derivation="log",
            session_mode=session_mode,
            session_id=session_id,
            source_file=str(path.relative_to(root)),
            state=m.group("state"),
            q_mid=_f(m.group("mid")),
            q_inv=_f(m.group("inv")),
            q_inv_usd=_f(m.group("inv_usd")),
            q_p_up=_f(m.group("p_up")),
            q_p_down=_f(m.group("p_down")),
            q_sigma=_f(m.group("sig")),
            q_half_bps=_f(m.group("half")),
            q_bid=_f(m.group("bid")),
            q_ask=_f(m.group("ask")),
            q_equity=_f(m.group("eq")),
            q_fill_buy=int(m.group("fb")),
            q_fill_sell=int(m.group("fs")),
        )
        return r

    m = RE_PNL.match(line)
    if m:
        stats_txt = m.group("stats")
        try:
            stats_obj = json.loads(stats_txt.replace("'", '"'))
        except json.JSONDecodeError:
            stats_obj = {}
        r = blank_row()
        r.update(
            ts_epoch_ms=log_ts_to_ms(m.group("ts")),
            host=host,
            venue=venue,
            symbol=m.group("symbol"),
            record_type="pnl",
            derivation="log",
            session_mode=session_mode,
            session_id=session_id,
            source_file=str(path.relative_to(root)),
            pnl_inv=_f(m.group("inv")),
            pnl_cash=_f(m.group("cash")),
            pnl_acct_eq=_f(m.group("acct_eq")),
            pnl_open_orders=int(m.group("ord")),
            pnl_cut_pct=_f(m.group("cut")),
            pnl_tox_allow=int(m.group("tox_allow")),
            pnl_tox_checks=int(m.group("tox_checks")),
            pnl_stats_json=json.dumps(stats_obj, sort_keys=True),
        )
        return r

    m = RE_GATE.match(line)
    if m:
        r = blank_row()
        r.update(
            ts_epoch_ms=log_ts_to_ms(m.group("ts")),
            host=host,
            venue=venue,
            symbol=m.group("symbol"),
            record_type="gate_config",
            derivation="log",
            session_mode=session_mode,
            session_id=session_id,
            source_file=str(path.relative_to(root)),
            gate_h_s=int(m.group("h")),
            gate_thr=_f(m.group("thr")),
            gate_auc_ws=_f(m.group("auc")),
            gate_lift=_f(m.group("lift")),
            gate_n=int(m.group("n")),
        )
        return r

    m = RE_GATE_OFF.match(line)
    if m:
        r = blank_row()
        r.update(
            ts_epoch_ms=log_ts_to_ms(m.group("ts")),
            host=host,
            venue=venue,
            symbol=m.group("symbol"),
            record_type="gate_config",
            derivation="log",
            session_mode=session_mode,
            session_id=session_id,
            source_file=str(path.relative_to(root)),
            gate_disabled=True,
        )
        return r

    m = RE_EQUITY.match(line)
    if m:
        r = blank_row()
        r.update(
            ts_epoch_ms=log_ts_to_ms(m.group("ts")),
            host=host,
            venue=venue,
            symbol="",
            record_type="account_equity_start",
            derivation="log",
            session_mode=session_mode,
            session_id=session_id,
            source_file=str(path.relative_to(root)),
            acct_equity_start=_f(m.group("eq")),
        )
        return r

    m = RE_FLATTEN.match(line)
    if m:
        r = blank_row()
        r.update(
            ts_epoch_ms=log_ts_to_ms(m.group("ts")),
            host=host,
            venue=venue,
            symbol=m.group("symbol"),
            record_type="flatten",
            derivation="log",
            session_mode=session_mode,
            session_id=session_id,
            source_file=str(path.relative_to(root)),
            flatten_reason=m.group("why").strip(),
        )
        return r
    return None


def derive_fills_from_log(rows: list[dict]) -> list[dict]:
    """Fills implied by the log's inventory changes.

    The fills telemetry only starts once --fill-log was wired up; before that
    the only trace of a trade is the inventory moving between two heartbeats.
    Those transitions are reconstructed here (one row per transition) and
    tagged derivation="derived" so they never masquerade as venue fills.

    A transition that falls inside the window the venue's fills telemetry
    already covers is dropped: the telemetry logged that same trade.
    """
    coverage: dict[tuple[str, str], tuple[int, int]] = {}
    for r in rows:
        if r["record_type"] != "fill":
            continue
        key = (r["venue"], r["symbol"])
        lo, hi = coverage.get(key, (r["ts_epoch_ms"], r["ts_epoch_ms"]))
        coverage[key] = (min(lo, r["ts_epoch_ms"]), max(hi, r["ts_epoch_ms"]))

    derived: list[dict] = []
    by_series: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["record_type"] != "quote_state" or r.get("q_inv") is None:
            continue
        key = (r["host"], r["venue"], r["symbol"], r.get("session_id") or r["source_file"])
        by_series.setdefault(key, []).append(r)
    for (host, venue, symbol, source_file), series in by_series.items():
        src_file = series[0].get("source_file", source_file)
        series.sort(key=lambda r: r["ts_epoch_ms"])
        cov = coverage.get((venue, symbol))
        prev = None
        for r in series:
            inv = r["q_inv"]
            if prev is not None and abs(inv - prev) > 1e-9:
                ts = r["ts_epoch_ms"]
                covered = cov is not None and cov[0] - 60_000 <= ts <= cov[1] + 60_000
                if not covered:
                    d = blank_row()
                    delta = inv - prev
                    d.update(
                        ts_epoch_ms=ts,
                        host=host,
                        venue=venue,
                        symbol=symbol,
                        record_type="fill_derived",
                        derivation="derived",
                        session_mode=r.get("session_mode") or "UNKNOWN",
                        source_file=src_file,
                        session_id=series[0].get("session_id"),
                        fill_side="buy" if delta > 0 else ("sell" if delta < 0 else "flat"),
                        fill_delta=delta,
                        fill_inv_after=inv,
                        fill_mid=r.get("q_mid"),
                        fill_notional_usd=delta * (r.get("q_mid") or 0.0),
                    )
                    derived.append(d)
            prev = inv
    return derived


# ---------------------------------------------------------------- models

def flatten_params(venue: str, symbol: str, block: dict) -> list[dict]:
    out = []
    for k, v in block.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out.append(_param_row(venue, symbol, f"{k}.{k2}", v2))
        else:
            out.append(_param_row(venue, symbol, k, v))
    return out


def _param_row(venue: str, symbol: str, key: str, value) -> dict:
    row = dict(
        venue=venue,
        symbol=symbol,
        kind="param",
        key=key,
        value_num=None,
        value_text=None,
        feature_idx=None,
        feature_name=None,
        threshold=None,
        left_leaf=None,
        right_leaf=None,
        model_set="params",
        is_current=True,
        host="",
        source_file="params/params.json",
        source_mtime_utc=None,
        source_sha256=None,
    )
    if isinstance(value, bool):
        row["value_text"] = "true" if value else "false"
    elif isinstance(value, (int, float)):
        row["value_num"] = float(value)
    elif value is None:
        row["value_text"] = ""
    else:
        row["value_text"] = str(value)
    return row


def load_model_rows(host: str, root: Path, venue: str, symbol: str,
                    params: dict | None) -> list[dict]:
    """Params + GBDT tree weights for one symbol, from every model set on the host.

    The live cycle loads artifacts/toxicity_models (is_current=True); the
    .bak-* and _nonrth dirs are kept so the weight history of a symbol can be
    replayed against the records it produced.
    """
    rows: list[dict] = []
    pdir = find_dir(root, "params")
    params_path = (pdir / "params.json") if pdir else (root / "params" / "params.json")
    if params is None and params_path.is_file():
        try:
            allp = json.loads(params_path.read_text())
            params = (allp.get("markets") or {}).get(f"{venue}:{symbol}")
        except json.JSONDecodeError:
            params = None
    if params:
        pmtime = datetime.fromtimestamp(params_path.stat().st_mtime, tz=timezone.utc)
        pdigest = sha256(params_path)
        for row in flatten_params(venue, symbol, params):
            row["host"] = host
            row["source_mtime_utc"] = pmtime
            row["source_sha256"] = pdigest
            rows.append(row)

    # walkforward hyper-parameters (gate thresholds) for this market
    for ml_path in sorted(root.glob("measurements/ml_params_*.json")):
        try:
            ml = json.loads(ml_path.read_text())
        except json.JSONDecodeError:
            continue
        block = (ml.get("markets") or {}).get(f"{venue}:{symbol}")
        if not block:
            continue
        mtime = datetime.fromtimestamp(ml_path.stat().st_mtime, tz=timezone.utc)
        digest = sha256(ml_path)
        for row in flatten_params(venue, symbol, block):
            row["kind"] = "ml_param"
            row["host"] = host
            row["model_set"] = ml_path.name
            row["source_file"] = str(ml_path.relative_to(root))
            row["source_mtime_utc"] = mtime
            row["source_sha256"] = digest
            rows.append(row)

    art = find_dir(root, "artifacts")
    if art is None:
        return rows
    for mdir in sorted(p for p in art.iterdir() if p.is_dir()):
        set_name = mdir.name
        is_current = set_name == "toxicity_models"
        for path in sorted(mdir.glob(f"{venue}_{symbol}_*.json")):
            try:
                model = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            digest = sha256(path)
            feats = model.get("features") or []
            common = dict(
                venue=venue,
                symbol=symbol,
                model_set=set_name,
                is_current=is_current,
                host=host,
                source_file=str(path.relative_to(root)),
                source_mtime_utc=mtime,
                source_sha256=digest,
            )
            rows.append(
                dict(
                    common,
                    kind="model",
                    key=path.name,
                    value_num=_f(model.get("f0")),
                    value_text=json.dumps(model.get("meta") or {}, sort_keys=True),
                    feature_idx=None,
                    feature_name=None,
                    threshold=None,
                    left_leaf=None,
                    right_leaf=None,
                )
            )
            for i, fname in enumerate(feats):
                rows.append(
                    dict(
                        common,
                        kind="feature",
                        key=f"{path.name}:{i}",
                        value_num=None,
                        value_text=fname,
                        feature_idx=i,
                        feature_name=fname,
                        threshold=None,
                        left_leaf=None,
                        right_leaf=None,
                    )
                )
            for i, tree in enumerate(model.get("trees") or []):
                f = tree.get("f")
                rows.append(
                    dict(
                        common,
                        kind="tree",
                        key=f"{path.name}:{i}",
                        value_num=None,
                        value_text="",
                        feature_idx=int(f) if f is not None else None,
                        feature_name=feats[f] if isinstance(f, int) and 0 <= f < len(feats) else None,
                        threshold=_f(tree.get("thr")),
                        left_leaf=_f(tree.get("l")),
                        right_leaf=_f(tree.get("r")),
                    )
                )
    return rows


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default="data/live_records/raw")
    ap.add_argument("--out", default="data/live_records/parquet")
    ap.add_argument("--include-dry-run", action="store_true",
                    help="also export log records from DRY-RUN sessions")
    ap.add_argument("--include-non-live", action="store_true",
                    help="keep rows that belong to no live session (e.g. dry-run summaries)")
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    log_stats: dict[str, dict] = {}
    live_windows: list[dict] = []
    for host_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        host = host_dir.name
        rows = load_telemetry(host, host_dir)
        rows += load_run_summaries(host, host_dir)
        rows += load_tox_events(host, host_dir)
        log_rows, stats, intervals = load_logs(host, host_dir, live_only=not args.include_dry_run)
        rows += log_rows
        all_rows += rows
        log_stats[host] = stats
        live_windows += [i for i in intervals if i["mode"] == "LIVE"]
        print(f"[{host}] telemetry+run rows={len(rows) - len(log_rows)} log rows={len(log_rows)} "
              f"log_files={stats['log_files']} live_sessions={stats['live_sessions']} "
              f"skipped_non_live={stats['skipped_non_live']}")

    # telemetry / run-summary rows carry no mode marker: label them by the live
    # session window they fall into
    for r in all_rows:
        if r.get("session_mode") not in (None, "UNKNOWN"):
            continue
        ts = r["ts_epoch_ms"]
        hit = None
        for w in live_windows:
            if w["host"] != r["host"]:
                continue
            if w["venue"] and r["venue"] and w["venue"] != r["venue"]:
                continue
            if w["symbols"] and r["symbol"] and r["symbol"] not in w["symbols"]:
                continue
            # containment, not proximity: a run summary is stamped at its end,
            # so allow a small tail but not a neighbouring session
            if w["start_ms"] - 60_000 <= ts <= w["end_ms"] + 300_000:
                hit = w
                break
        r["session_mode"] = "LIVE" if hit else "UNKNOWN"

    if not all_rows:
        print("no records found", file=sys.stderr)
        return 1

    derived = derive_fills_from_log(all_rows)
    all_rows += derived
    print(f"derived fills from log inventory transitions: {len(derived)}")

    if not args.include_non_live:
        before = len(all_rows)
        all_rows = [r for r in all_rows if r.get("session_mode") == "LIVE"]
        print(f"live-only filter: kept {len(all_rows)}/{before} rows "
              f"(dropped {before - len(all_rows)} non-live)")

    all_rows.sort(key=lambda r: (r["ts_epoch_ms"], r.get("venue") or "",
                                  r.get("symbol") or "", r.get("record_type") or ""))

    # one parquet per symbol (venue-qualified: rh:QQQ and mainnet:QQQ are different markets)
    index_rows = []
    params_by_host: dict[str, dict] = {}
    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in all_rows:
        grouped.setdefault((str(r.get("venue") or ""), str(r.get("symbol") or "")), []).append(r)

    for (ven, sym), grp in sorted(grouped.items()):
        if not sym:
            continue
        name = f"{ven}_{sym.replace('/', '-')}"
        rec_path = out_dir / f"{name}.parquet"
        for r in grp:
            ts = datetime.fromtimestamp(r["ts_epoch_ms"] / 1000, tz=timezone.utc)
            r["ts_utc"] = ts
            r["ts_local"] = ts.astimezone(TZ_LOCAL)
        table = pa.Table.from_pylist(grp, schema=EVENT_SCHEMA)

        # model params + weights for this symbol, from the host that traded it
        hosts = sorted({r["host"] for r in grp})
        model_rows: list[dict] = []
        model_files: set[str] = set()
        params_source = ""
        for h in hosts:
            hroot = raw_root / h
            if hroot not in params_by_host:
                pdir_h = find_dir(hroot, "params")
                ppath = (pdir_h / "params.json") if pdir_h else (hroot / "params" / "params.json")
                try:
                    params_by_host[hroot] = json.loads(ppath.read_text())
                except (OSError, json.JSONDecodeError):
                    params_by_host[hroot] = {}
            markets = params_by_host[hroot].get("markets") or {}
            block = markets.get(f"{ven}:{sym}")
            rows_m = load_model_rows(h, hroot, ven, sym, block)
            for r in rows_m:
                r["venue"] = ven
                r["symbol"] = sym
            model_rows += rows_m
            if block:
                params_source = f"{h}:params/params.json"
            model_files |= {r["source_file"] for r in rows_m if r["kind"] == "model"}

        model_path = out_dir / f"{name}_model.parquet"
        mtable = pa.Table.from_pylist(model_rows, schema=MODEL_SCHEMA)
        pq.write_table(mtable, model_path, compression="zstd")

        counts: dict[str, int] = {}
        for r in grp:
            counts[r["record_type"]] = counts.get(r["record_type"], 0) + 1
        ts_first = min(r["ts_utc"] for r in grp)
        ts_last = max(r["ts_utc"] for r in grp)
        index_rows.append(
            {
                "venue": ven,
                "symbol": sym,
                "records_parquet": rec_path.name,
                "model_parquet": model_path.name,
                "n_records": int(len(grp)),
                "n_fills": int(counts.get("fill", 0)),
                "n_orders": int(counts.get("order", 0)),
                "n_tox_decisions": int(counts.get("tox_gate", 0)),
                "n_quote_states": int(counts.get("quote_state", 0)),
                "n_pnl": int(counts.get("pnl", 0)),
                "first_ts_utc": ts_first,
                "last_ts_utc": ts_last,
                "model_files": ",".join(sorted(model_files)),
                "params_source": params_source,
            }
        )

        pq.write_table(
            table.replace_schema_metadata(
                {
                    b"venue": ven.encode(),
                    b"symbol": sym.encode(),
                    b"model_parquet": model_path.name.encode(),
                    b"params_source": params_source.encode(),
                    b"model_files": ",".join(sorted(model_files)).encode(),
                }
            ),
            rec_path,
            compression="zstd",
        )
        print(f"  {name}: {len(grp)} records -> {rec_path.name} (model rows={len(model_rows)})")

    index_rows.sort(key=lambda r: (r["venue"], r["symbol"]))
    itable = pa.Table.from_pylist(index_rows, schema=INDEX_SCHEMA)
    itable = itable.replace_schema_metadata(
        {b"generated_utc": datetime.now(tz=timezone.utc).isoformat().encode(),
         b"log_stats": json.dumps(log_stats, sort_keys=True).encode()}
    )
    pq.write_table(itable, out_dir / "index.parquet", compression="zstd")
    print(f"index -> {out_dir / 'index.parquet'} ({len(index_rows)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
