# 线上遥测导出（逐笔判断 / 下单撤单 / 成交推断）

`run_mm` 在实盘时写三类 JSONL（`--tox-log` / `--order-log` / `--fill-log`）：

```
data/telemetry/tox/<venue>.jsonl     每评估一笔 print：ts, symbol, p, thr, decision, 22 特征
data/telemetry/orders/<venue>.jsonl  place / cancel_all：ts, side, action, price, size, reason
data/telemetry/fills/<venue>.jsonl   2 s 持仓差分的推断成交：ts, delta, inv_after, mid
```

导出为 Parquet（按标的）：

```bash
cd data/pulled && ssh root@<host> 'cd /opt/lighter-mm && tar czf - data/telemetry data/live' | tar xzf -
uv run --quiet --with pandas --with numpy --with pyarrow python 05_lighter_mm/export_telemetry.py \
  --telemetry data/pulled/data/telemetry --raw data/raw --out data/pulled/parquet
```

产物：

| 文件 | 内容 |
|---|---|
| `live_decisions_<venue>_<sym>.parquet` | 线上逐笔判断（含特征与决策） |
| `live_orders_<venue>_<sym>.parquet` | 下单/撤单事件 |
| `live_fills_<venue>_<sym>.parquet` | 推断成交 + `markout_1s_bps / markout_5s_bps` |

**markout 计算**：用本地录制的 book 序列，取 `fill_ts + h` 之后第一次更新的 mid；
maker 买方收益 = `(mid1 - fill)/fill`，卖方取反。正数=赚钱。

局限：`fills` 来自 2 s 轮询的持仓差分（不是交易所成交回执），同一轮询窗口内的多笔成交会被合并；
成交价用当时的 mid 近似。要精确到逐笔，需要账户成交导出或私有 WS。
