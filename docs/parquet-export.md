# data/pulled —— 交易机数据的本地镜像与 Parquet 数据集

本目录由三部分组成：

```
artifacts/toxicity_models{,_nonrth}/   # 从交易机拉回的模型 JSON（含 meta）
data/run/                              # run_mm 的退出汇总 + 闸门触发事件
data/live/                             # 每腿的实盘日志（[pnl] 行含 cut/库存/账户权益）
parquet/                               # 由 05_lighter_mm/export_decisions.py 生成
```

## parquet/ 文件说明

| 文件 | 粒度 | 字段 |
|---|---|---|
| `models.parquet` | 每个模型一行 | `venue, symbol, horizon_s, threshold, k_bps, auc_ws, lift, positives, usable, n_trees, n_features, features, trained_at_ms` |
| `decisions_<venue>_<sym>.parquet` | **每一笔 recorded print 一行** | `ts, venue, symbol, horizon_s, p, threshold, decision(block/allow), 22 个特征, markout_<h>s, toxic_<h>s` |
| `legs_<venue>_<sym>.parquet` | 每腿每 15 s 一行（来自 `[pnl]`） | `log_ts, inv, acct_eq, ord, cut_pct, tox_triggers, tox_checks, st_*`（stats 里的计数） |
| `tox_events.parquet` | 实盘闸门每次触发一行 | `ts, symbol, p, thr, usd, side, source` |

### 与“真实成交”的关系

公共 key 拿不到交易所成交回执，所以：

- `legs_*.parquet` 里的 `st_vol_base / st_fill_events` 是**持仓 2 s 差分**得到的近似成交量/成交事件；
- 真实 PnL 只能由账户 `collateral` 的腿边界差给出（`leg_summary.py`）；
- `decisions_*.parquet` 是**逐笔判断依据**（特征 + 概率 + 阈值 + 决策），标签 `toxic_h/markout_h` 由录制数据回放得到。

## 复现

```bash
# 1) 从交易机拉取
cd data/pulled && ssh root@<host> 'cd /opt/lighter-mm && tar czf - \
  artifacts/toxicity_models artifacts/toxicity_models_nonrth data/run data/live' | tar xzf -

# 2) 生成 parquet（逐标的）
uv run --quiet --with pandas --with numpy --with pyarrow python 05_lighter_mm/export_decisions.py \
  --models data/pulled/artifacts/toxicity_models_nonrth --raw data/raw \
  --pulled data/pulled --out data/pulled/parquet
```

## 查询示例

```python
import pandas as pd
d = pd.read_parquet("data/pulled/parquet/decisions_rh_INTC.parquet")
print(d.groupby(["horizon_s", "decision"]).size())
print(d[["p", "threshold", "markout_5s"]].describe())

m = pd.read_parquet("data/pulled/parquet/models.parquet")
print(m[["symbol", "horizon_s", "auc_ws", "lift", "positives", "threshold"]])
```
