#!/usr/bin/env python3
"""Export the other live bots' records on the VPS into per-symbol parquet.

The Lighter market maker is exported by scripts/export_live_records.py. Two more
live daemons share these hosts and keep their own trade journals:

  pmm-mm   Polymarket maker (vps-evoxt, /var/lib/pmm/journal/*.jsonl)
           symbol = Polymarket market (condition_id); the journal is structured
  ant-arb  Hyperliquid-vs-OKX arbitrage (vps-trade, /opt/nautilus_cluster/ant_arb/ant_arb.err)
           symbol = xyz:ANT (one market, two legs); records live in a text log
           plus an OKX fill dump (okx_fills.json)

Output (data/live_records/parquet_other/):
  pmm/<condition_id>.parquet        per-market journal records
  pmm/pmm_service.parquet           bot-level cycles / heartbeats / alerts
  pmm/pmm_params.parquet            maker params + per-market fee history
  antarb/xyz-ANT.parquet            per-trade / per-decision records
  antarb/xyz-ANT_model.parquet      gating model trees (LightGBM dump) + params
  index.parquet                     one row per symbol
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TZ_LOCAL = timezone(timedelta(hours=8))

# ---------------------------------------------------------------- pmm

PMM_SCHEMA = pa.schema(
    [
        pa.field("ts_epoch_ms", pa.int64()),
        pa.field("ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("ts_local", pa.timestamp("us", tz="+08:00")),
        pa.field("host", pa.string()),
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("record_type", pa.string()),
        pa.field("derivation", pa.string()),
        pa.field("source_file", pa.string()),
        pa.field("dry_run", pa.bool_()),
        pa.field("leg", pa.string()),
        pa.field("side", pa.string()),
        pa.field("outcome", pa.string()),
        pa.field("price", pa.float64()),
        pa.field("size", pa.float64()),
        pa.field("notional", pa.float64()),
        pa.field("fee_bps", pa.float64()),
        pa.field("reason", pa.string()),
        pa.field("status", pa.string()),
        pa.field("token_id", pa.string()),
        pa.field("fill_id", pa.string()),
        pa.field("trade_id", pa.string()),
        pa.field("transaction_hash", pa.string()),
        pa.field("order_id", pa.string()),
        pa.field("balance", pa.float64()),
        pa.field("alert", pa.string()),
        pa.field("detail", pa.string()),
        pa.field("markets_count", pa.int64()),
        pa.field("targets", pa.int64()),
        pa.field("intents", pa.int64()),
        pa.field("placed", pa.int64()),
        pa.field("payload_json", pa.string()),
    ]
)


def _f(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pmm_ts_ms(rec: dict) -> int | None:
    ts = rec.get("ts")
    if isinstance(ts, (int, float)):
        # fill records carry epoch seconds
        return int(ts * 1000) if ts < 1e11 else int(ts)
    if isinstance(ts, str):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return None
        return int(dt.timestamp() * 1000)
    return None


def load_pmm(host: str, root: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    journal = root / "pmm" / "journal"
    params = {}
    ppath = root / "pmm" / "params.json"
    if ppath.is_file():
        try:
            params = json.loads(ppath.read_text())
        except json.JSONDecodeError:
            params = {}
    fees = {}
    fpath = journal / "fees.json"
    if fpath.is_file():
        try:
            fees = json.loads(fpath.read_text())
        except json.JSONDecodeError:
            fees = {}

    for path in sorted(journal.glob("*.jsonl")):
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts = pmm_ts_ms(rec)
                if ts is None:
                    continue
                kind = str(rec.get("kind") or "")
                payload = rec.get("payload") or {}
                row = {
                    "ts_epoch_ms": ts,
                    "host": host,
                    "venue": "polymarket",
                    "symbol": "",
                    "record_type": kind,
                    "derivation": "journal",
                    "source_file": str(path.relative_to(root)),
                    "dry_run": rec.get("dry_run"),
                    "reason": str(rec.get("reason") or ""),
                    "status": str(rec.get("status") or ""),
                    "alert": str(rec.get("alert") or ""),
                    "detail": str(rec.get("detail") or ""),
                    "balance": _f(rec.get("balance")),
                    "markets_count": int(rec["markets"]) if isinstance(rec.get("markets"), int) else None,
                    "targets": int(rec["targets"]) if isinstance(rec.get("targets"), int) else None,
                    "intents": int(rec["intents"]) if isinstance(rec.get("intents"), int) else None,
                    "placed": int(rec["placed"]) if isinstance(rec.get("placed"), int) else None,
                    "payload_json": json.dumps(rec, ensure_ascii=False, sort_keys=True),
                }
                if kind == "fill":
                    row.update(
                        symbol=str(rec.get("condition_id") or ""),
                        side=str(rec.get("side") or ""),
                        outcome=str(rec.get("outcome") or ""),
                        price=_f(rec.get("price")),
                        size=_f(rec.get("size")),
                        notional=_f(rec.get("notional")),
                        token_id=str(rec.get("token_id") or ""),
                        fill_id=str(rec.get("fill_id") or ""),
                        trade_id=str(rec.get("trade_id") or ""),
                        transaction_hash=str(rec.get("transaction_hash") or ""),
                        reason=str(rec.get("source") or ""),
                    )
                elif kind in ("order_intent", "order_skipped", "merge"):
                    cid = str(payload.get("condition_id") or "")
                    if kind == "order_skipped":
                        first = (rec.get("intents") or [{}])[0]
                        cid = str(first.get("condition_id") or "")
                        leg = str(first.get("leg") or "")
                        price = _f(first.get("price"))
                        size = _f(first.get("size"))
                    else:
                        leg = str(payload.get("leg") or "")
                        price = _f(payload.get("price"))
                        size = _f(payload.get("size"))
                    row.update(
                        symbol=cid,
                        leg=leg,
                        side=str(payload.get("side") or ""),
                        price=price,
                        size=size,
                        notional=_f(payload.get("notional")),
                    )
                elif kind in ("cancel", "order_ack", "order_reject"):
                    row["symbol"] = ""
                    resp = rec.get("response")
                    order_id = rec.get("order_id") or ""
                    if not order_id and isinstance(resp, dict):
                        order_id = resp.get("orderID") or ""
                    row["order_id"] = str(order_id)
                rows.append(row)

    # per-market fee history -> model/params rows
    fee_rows = []
    for cid, bps in fees.items():
        fee_rows.append({"market": cid, "fee_bps": _f(bps)})
    return rows, {"params": params, "fees": fee_rows}


PMM_PARAM_SCHEMA = pa.schema(
    [
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("key", pa.string()),
        pa.field("value_num", pa.float64()),
        pa.field("value_text", pa.string()),
        pa.field("source_file", pa.string()),
    ]
)


def pmm_param_rows(params: dict, fees: list[dict]) -> list[dict]:
    rows = []
    for k, v in params.items():
        rows.append({
            "venue": "polymarket",
            "symbol": "*",
            "kind": "param",
            "key": k,
            "value_num": float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None,
            "value_text": None if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v),
            "source_file": "pmm/params.json",
        })
    for f in fees:
        rows.append({
            "venue": "polymarket",
            "symbol": f["market"],
            "kind": "market_fee_bps",
            "key": "fee_bps",
            "value_num": f["fee_bps"],
            "value_text": None,
            "source_file": "pmm/journal/fees.json",
        })
    return rows


# ---------------------------------------------------------------- ant-arb

RE_ARB_TS = re.compile(r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) \[(?P<level>\w+)\]")
RE_ARB_FILL1 = re.compile(
    r"\[Leg 1 成交\] HL 成功买入 (?P<sz>[\d.]+) 股 @ \$(?P<px>[\d.]+) \(耗时 (?P<ms>[\d.]+)ms\)"
)
RE_ARB_FILL2 = re.compile(r"\[Leg 2 成交\] OKX 对冲成功！双腿闭环完成 \(耗时 (?P<ms>[\d.]+)ms\)")
RE_ARB_CLOSE = re.compile(
    r"\[同步平仓 第(?P<batch>\d+)批\] HL (?P<hl>[\d.]+) 股 \+ OKX (?P<okx>[\d.]+) 张 "
    r"\(剩余 HL (?P<hlr>[\d.]+) / OKX (?P<okr>[\d.]+)\)"
)
RE_ARB_HEDGE = re.compile(
    r"\[补腿-买 HL\] 裸敞口 \$(?P<naked>-?[\d.]+) 价差 (?P<spread>-?[\d.]+)bps → "
    r"买 (?P<qty>[\d.]+) 股 @ 限价 \$(?P<lim>[\d.]+) \| 成交 (?P<fillqty>[\d.]+) @ \$(?P<fillpx>[\d.]+)"
)
RE_ARB_WIDEN = re.compile(
    r"\[Leg 1 放宽终止\] 按限价 \$(?P<px>[\d.]+) 成交时净边际仅 (?P<net>-?[\d.]+)bps "
    r"\(毛 (?P<gross>-?[\d.]+) - 摩擦 (?P<fric>[\d.]+)\), 低于保留线 (?P<keep>[\d.]+)bps"
)
RE_ARB_FAIL = re.compile(
    r"\[Leg (?P<leg>\d) 失败/未撮合\] 滑点阶梯 (?P<step>\d+) 档全部未成交 \(尝试 \[(?P<tries>[^\]]*)\]"
)
RE_ARB_GATE = re.compile(
    r"\[开仓门禁-硬约束\] naked=(?P<naked>\w+) margin=(?P<margin>\w+) quota=(?P<quota>\w+)"
)
RE_ARB_NAKED = re.compile(
    r"\[裸敞口超限\] \|(?P<naked>-?[\d.]+)\| > 上限 (?P<limit>[\d.]+) → 禁止开仓"
)
RE_ARB_ORPHAN = re.compile(
    r"\[检测到单腿裸奔孤儿仓\] (?P<leg_side>HL|OKX) 已归零，(?P<other_side>HL|OKX) 仍持有 "
    r"(?P<pos>[+-]?[\d.]+) (?P<unit>股|张)(?P<dir>多头|空头)！"
)
RE_ARB_HEALTH = re.compile(
    r"\[全量健康巡检\] HL仓位: (?P<hl>-?[\d.]+)股 \(@\$(?P<hlpx>[\d.]+)\) \| OKX仓位: (?P<okx>-?[\d.]+)张 "
    r"\(@\$(?P<okxpx>[\d.]+)\) \| 净Delta\(USD\): \$(?P<delta>[+-][\d.]+) \((?P<dpct>[+-][\d.]+)% of leg\)"
)
RE_ARB_HB = re.compile(
    r"\[WS Heartbeat #(?P<n>\d+)\] HL: \$(?P<hlbid>[\d.]+)/\$(?P<hlask>[\d.]+) \| OKX: "
    r"\$(?P<okbid>[\d.]+)/\$(?P<okask>[\d.]+) \| 跨所价差: (?P<spread>-?[\d.]+)bps \| "
    r"偏离中枢: (?P<dev>-?[\d.]+)bps \(自适应门槛 (?P<thr>\d+)\) \| 方向: (?P<dir>[^|]+)\|"
)

ARBORB_SCHEMA = pa.schema(
    [
        pa.field("ts_epoch_ms", pa.int64()),
        pa.field("ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("ts_local", pa.timestamp("us", tz="+08:00")),
        pa.field("host", pa.string()),
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("record_type", pa.string()),
        pa.field("derivation", pa.string()),
        pa.field("source_file", pa.string()),
        pa.field("leg", pa.string()),
        pa.field("side", pa.string()),
        pa.field("size", pa.float64()),
        pa.field("price", pa.float64()),
        pa.field("notional", pa.float64()),
        pa.field("batch", pa.int64()),
        pa.field("hl_size", pa.float64()),
        pa.field("okx_size", pa.float64()),
        pa.field("hl_remaining", pa.float64()),
        pa.field("okx_remaining", pa.float64()),
        pa.field("naked_usd", pa.float64()),
        pa.field("spread_bps", pa.float64()),
        pa.field("net_margin_bps", pa.float64()),
        pa.field("gross_margin_bps", pa.float64()),
        pa.field("friction_bps", pa.float64()),
        pa.field("keep_bps", pa.float64()),
        pa.field("slippage_step", pa.int64()),
        pa.field("tries", pa.string()),
        pa.field("gate_naked", pa.string()),
        pa.field("gate_margin", pa.string()),
        pa.field("gate_quota", pa.string()),
        pa.field("hl_pos", pa.float64()),
        pa.field("okx_pos", pa.float64()),
        pa.field("delta_usd", pa.float64()),
        pa.field("delta_pct", pa.float64()),
        pa.field("hl_bid", pa.float64()),
        pa.field("hl_ask", pa.float64()),
        pa.field("okx_bid", pa.float64()),
        pa.field("okx_ask", pa.float64()),
        pa.field("deviation_bps", pa.float64()),
        pa.field("threshold_bps", pa.float64()),
        pa.field("direction", pa.string()),
        pa.field("fee", pa.float64()),
        pa.field("level", pa.string()),
        pa.field("message", pa.string()),
    ]
)


def arb_ts_ms(ts: str) -> int:
    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=TZ_LOCAL)
    return int(dt.timestamp() * 1000)


def load_antarb(host: str, root: Path, symbol: str = "xyz:ANT") -> list[dict]:
    rows: list[dict] = []
    base = root / "ant_arb" / "ant_arb"
    err = base / "ant_arb.err"
    if err.is_file():
        with err.open(errors="replace") as fh:
            for line in fh:
                m = RE_ARB_TS.match(line)
                if not m:
                    continue
                ts = arb_ts_ms(m.group("ts"))
                level = m.group("level")
                row = None
                if RE_ARB_FILL1.search(line):
                    g = RE_ARB_FILL1.search(line)
                    row = {
                        "record_type": "fill_hl", "leg": "leg1", "side": "buy",
                        "size": _f(g.group("sz")), "price": _f(g.group("px")),
                        "notional": (_f(g.group("sz")) or 0) * (_f(g.group("px")) or 0),
                    }
                elif RE_ARB_FILL2.search(line):
                    g = RE_ARB_FILL2.search(line)
                    row = {"record_type": "fill_okx", "leg": "leg2", "side": "sell"}
                elif RE_ARB_CLOSE.search(line):
                    g = RE_ARB_CLOSE.search(line)
                    row = {
                        "record_type": "close_batch", "leg": "both",
                        "batch": int(g.group("batch")),
                        "hl_size": _f(g.group("hl")), "okx_size": _f(g.group("okx")),
                        "hl_remaining": _f(g.group("hlr")), "okx_remaining": _f(g.group("okr")),
                    }
                elif RE_ARB_HEDGE.search(line):
                    g = RE_ARB_HEDGE.search(line)
                    row = {
                        "record_type": "hedge_buy_hl", "leg": "leg1", "side": "buy",
                        "size": _f(g.group("qty")), "price": _f(g.group("fillpx")),
                        "naked_usd": _f(g.group("naked")), "spread_bps": _f(g.group("spread")),
                    }
                elif RE_ARB_WIDEN.search(line):
                    g = RE_ARB_WIDEN.search(line)
                    row = {
                        "record_type": "decision_widen_stop", "leg": "leg1",
                        "price": _f(g.group("px")), "net_margin_bps": _f(g.group("net")),
                        "gross_margin_bps": _f(g.group("gross")), "friction_bps": _f(g.group("fric")),
                        "keep_bps": _f(g.group("keep")),
                    }
                elif RE_ARB_FAIL.search(line):
                    g = RE_ARB_FAIL.search(line)
                    row = {
                        "record_type": "decision_not_filled", "leg": f"leg{g.group('leg')}",
                        "slippage_step": int(g.group("step")), "tries": g.group("tries"),
                    }
                elif RE_ARB_GATE.search(line):
                    g = RE_ARB_GATE.search(line)
                    row = {
                        "record_type": "gate_block", "leg": "entry",
                        "gate_naked": g.group("naked"), "gate_margin": g.group("margin"),
                        "gate_quota": g.group("quota"),
                    }
                elif RE_ARB_NAKED.search(line):
                    g = RE_ARB_NAKED.search(line)
                    row = {
                        "record_type": "gate_block_naked", "leg": "entry",
                        "naked_usd": _f(g.group("naked")),
                    }
                elif RE_ARB_ORPHAN.search(line):
                    g = RE_ARB_ORPHAN.search(line)
                    row = {
                        "record_type": "orphan_rescue", "leg": g.group("other_side").lower(),
                        "side": g.group("dir"),
                        "size": _f(g.group("pos")),
                    }
                elif RE_ARB_HEALTH.search(line):
                    g = RE_ARB_HEALTH.search(line)
                    row = {
                        "record_type": "position_check",
                        "hl_pos": _f(g.group("hl")), "okx_pos": _f(g.group("okx")),
                        "delta_usd": _f(g.group("delta")), "delta_pct": _f(g.group("dpct")),
                    }
                elif RE_ARB_HB.search(line):
                    g = RE_ARB_HB.search(line)
                    row = {
                        "record_type": "quote_state",
                        "hl_bid": _f(g.group("hlbid")), "hl_ask": _f(g.group("hlask")),
                        "okx_bid": _f(g.group("okbid")), "okx_ask": _f(g.group("okask")),
                        "spread_bps": _f(g.group("spread")), "deviation_bps": _f(g.group("dev")),
                        "threshold_bps": _f(g.group("thr")), "direction": g.group("dir").strip(),
                    }
                if row is None:
                    continue
                row.update(
                    ts_epoch_ms=ts,
                    host=host,
                    venue="hyperliquid+okx",
                    symbol=symbol,
                    derivation="log",
                    source_file=str(err.relative_to(root)),
                    level=level,
                    message=line.strip(),
                )
                rows.append(row)

    # OKX venue fills (authoritative per-fill dump)
    fills_path = base / "okx_fills.json"
    if fills_path.is_file():
        try:
            data = json.loads(fills_path.read_text())
        except json.JSONDecodeError:
            data = {}
        for f in data.get("fills") or []:
            ts = int(f.get("fillTime") or f.get("ts") or 0)
            if not ts:
                continue
            size = _f(f.get("fillSz"))
            price = _f(f.get("fillPx"))
            rows.append({
                "ts_epoch_ms": ts,
                "host": host,
                "venue": "okx",
                "symbol": symbol,
                "record_type": "fill_okx",
                "derivation": "venue_dump",
                "source_file": str(fills_path.relative_to(root)),
                "leg": "leg2",
                "side": str(f.get("side") or ""),
                "size": size,
                "price": price,
                "notional": (size or 0) * (price or 0),
                "fee": _f(f.get("fee")),
                "message": json.dumps(f, sort_keys=True),
            })
    return rows


ARBORB_MODEL_SCHEMA = pa.schema(
    [
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("kind", pa.string()),   # param | model | feature | tree
        pa.field("key", pa.string()),
        pa.field("value_num", pa.float64()),
        pa.field("value_text", pa.string()),
        pa.field("feature_idx", pa.int64()),
        pa.field("feature_name", pa.string()),
        pa.field("threshold", pa.float64()),
        pa.field("left_child", pa.int64()),
        pa.field("right_child", pa.int64()),
        pa.field("leaf_value", pa.float64()),
        pa.field("leaf_count", pa.int64()),
        pa.field("source_file", pa.string()),
    ]
)


def parse_lgbm_dump(text: str) -> tuple[list[dict], dict]:
    """Flatten a LightGBM text dump into per-tree rows."""
    rows: list[dict] = []
    meta: dict = {}
    features: list[str] = []
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("feature_names="):
            features = line.split("=", 1)[1].split()
            continue
        if line.startswith(("version=", "num_class=", "num_tree_per_iteration=",
                            "label_index=", "max_feature_idx=", "objective=")):
            meta[line.split("=", 1)[0]] = line.split("=", 1)[1]
            continue
        if line.startswith("Tree="):
            cur = {"tree": int(line.split("=", 1)[1])}
            continue
        if cur is None:
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        cur[key] = val
        if key != "shrinkage":
            continue
        # tree block ends at shrinkage
        feats = features or [f"f{i}" for i in range(int(meta.get("max_feature_idx", 0)) + 1)]
        n_internal = len(cur.get("split_feature", "").split()) if cur.get("split_feature") else 0
        split_feat = [int(x) for x in cur.get("split_feature", "").split()] if n_internal else []
        thresholds = [float(x) for x in cur.get("threshold", "").split()] if n_internal else []
        left = [int(x) for x in cur.get("left_child", "").split()] if n_internal else []
        right = [int(x) for x in cur.get("right_child", "").split()] if n_internal else []
        leaf_val = [float(x) for x in cur.get("leaf_value", "").split()]
        leaf_cnt = [int(x) for x in cur.get("leaf_count", "").split()]
        common = dict(venue="hyperliquid+okx", symbol="xyz:ANT")
        rows.append(dict(
            common, kind="model", key=f"tree_{cur['tree']}",
            value_num=None, value_text=json.dumps(
                {k: v for k, v in cur.items() if k in ("num_leaves", "num_cat", "is_linear", "shrinkage")},
                sort_keys=True),
            feature_idx=None, feature_name=None, threshold=None,
            left_child=None, right_child=None, leaf_value=None, leaf_count=None,
        ))
        for i, f in enumerate(split_feat):
            rows.append(dict(
                common, kind="tree", key=f"tree_{cur['tree']}:node_{i}",
                value_num=None, value_text="",
                feature_idx=f, feature_name=feats[f] if 0 <= f < len(feats) else None,
                threshold=thresholds[i], left_child=left[i], right_child=right[i],
                leaf_value=None, leaf_count=None,
            ))
        for i, v in enumerate(leaf_val):
            rows.append(dict(
                common, kind="leaf", key=f"tree_{cur['tree']}:leaf_{i}",
                value_num=None, value_text="",
                feature_idx=None, feature_name=None, threshold=None,
                left_child=None, right_child=None, leaf_value=v,
                leaf_count=leaf_cnt[i] if i < len(leaf_cnt) else None,
            ))
        cur = None
    return rows, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default="data/live_records/raw")
    ap.add_argument("--out", default="data/live_records/parquet_other")
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_dir = Path(args.out)
    (out_dir / "pmm").mkdir(parents=True, exist_ok=True)
    (out_dir / "antarb").mkdir(parents=True, exist_ok=True)

    index_rows = []

    # ---- pmm ---------------------------------------------------------------
    pmm_host = "evoxt"
    pmm_root = raw_root / pmm_host
    pmm_rows, pmm_meta = load_pmm(pmm_host, pmm_root)
    per_market: dict[str, list[dict]] = {}
    service_rows: list[dict] = []
    for r in pmm_rows:
        if r["symbol"]:
            per_market.setdefault(r["symbol"], []).append(r)
        else:
            service_rows.append(r)
    print(f"[pmm] journal rows={len(pmm_rows)} markets={len(per_market)} service={len(service_rows)}")

    def pmm_table(rows: list[dict]) -> pa.Table:
        for r in rows:
            ts = datetime.fromtimestamp(r["ts_epoch_ms"] / 1000, tz=timezone.utc)
            r["ts_utc"] = ts
            r["ts_local"] = ts.astimezone(TZ_LOCAL)
        return pa.Table.from_pylist(rows, schema=PMM_SCHEMA)

    for cid, rows in sorted(per_market.items()):
        name = f"{cid}.parquet"
        pq.write_table(pmm_table(rows), out_dir / "pmm" / name, compression="zstd")
        index_rows.append({
            "venue": "polymarket", "symbol": cid,
            "records_parquet": f"pmm/{name}",
            "model_parquet": "pmm/pmm_params.parquet",
            "n_records": len(rows),
            "first_ts_utc": min(r["ts_utc"] for r in rows),
            "last_ts_utc": max(r["ts_utc"] for r in rows),
            "model_files": "pmm/params.json;pmm/journal/fees.json",
        })
    pq.write_table(pmm_table(service_rows), out_dir / "pmm" / "pmm_service.parquet",
                   compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(pmm_param_rows(pmm_meta["params"], pmm_meta["fees"]),
                             schema=PMM_PARAM_SCHEMA),
        out_dir / "pmm" / "pmm_params.parquet", compression="zstd")

    # ---- ant-arb -----------------------------------------------------------
    arb_host = "vps-trade"
    arb_root = raw_root / arb_host
    arb_rows = load_antarb(arb_host, arb_root)
    arb_rows.sort(key=lambda r: r["ts_epoch_ms"])
    print(f"[antarb] rows={len(arb_rows)}")
    for r in arb_rows:
        ts = datetime.fromtimestamp(r["ts_epoch_ms"] / 1000, tz=timezone.utc)
        r["ts_utc"] = ts
        r["ts_local"] = ts.astimezone(TZ_LOCAL)
    arb_table = pa.Table.from_pylist(arb_rows, schema=ARBORB_SCHEMA)
    pq.write_table(arb_table, out_dir / "antarb" / "xyz-ANT.parquet", compression="zstd")

    model_rows: list[dict] = []
    dump = arb_root / "ant_arb" / "ant_models" / "ant_gating_lgb.txt"
    if dump.is_file():
        trees, meta = parse_lgbm_dump(dump.read_text())
        for r in trees:
            r["source_file"] = str(dump.relative_to(arb_root))
        model_rows += trees
        model_rows.append({
            "venue": "hyperliquid+okx", "symbol": "xyz:ANT", "kind": "model",
            "key": "ant_gating_lgb.txt", "value_num": None,
            "value_text": json.dumps(meta, sort_keys=True),
            "feature_idx": None, "feature_name": None, "threshold": None,
            "left_child": None, "right_child": None, "leaf_value": None, "leaf_count": None,
            "source_file": str(dump.relative_to(arb_root)),
        })
    pq.write_table(pa.Table.from_pylist(model_rows, schema=ARBORB_MODEL_SCHEMA),
                   out_dir / "antarb" / "xyz-ANT_model.parquet", compression="zstd")

    arb_first = min((r["ts_utc"] for r in arb_rows), default=None)
    arb_last = max((r["ts_utc"] for r in arb_rows), default=None)
    index_rows.append({
        "venue": "hyperliquid+okx", "symbol": "xyz:ANT",
        "records_parquet": "antarb/xyz-ANT.parquet",
        "model_parquet": "antarb/xyz-ANT_model.parquet",
        "n_records": len(arb_rows),
        "first_ts_utc": arb_first,
        "last_ts_utc": arb_last,
        "model_files": "ant_arb/ant_models/ant_gating_lgb.txt",
    })

    index_schema = pa.schema([
        pa.field("venue", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("records_parquet", pa.string()),
        pa.field("model_parquet", pa.string()),
        pa.field("n_records", pa.int64()),
        pa.field("first_ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("last_ts_utc", pa.timestamp("us", tz="UTC")),
        pa.field("model_files", pa.string()),
    ])
    index_rows.sort(key=lambda r: (r["venue"], r["symbol"]))
    pq.write_table(pa.Table.from_pylist(index_rows, schema=index_schema),
                   out_dir / "index.parquet", compression="zstd")
    print(f"index -> {out_dir / 'index.parquet'} ({len(index_rows)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
