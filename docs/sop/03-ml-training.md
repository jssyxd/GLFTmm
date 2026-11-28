# SOP-03 ML 训练与参数（触价模型 + 毒性闸门）

## 1. 目的与产出
每标的产出两类模型：
1) `y_up/y_down`：未来 H 秒 mid 是否穿越 ±k（报价/撤单闸门）；
2) 毒性闸门：单笔 print 的 adverse markout 是否 ≥k（H 秒）。
产出：`artifacts/<venue>/<sym>/{y_up,y_down}.json + metrics.json`、
`artifacts/toxicity_models{,_nonrth}/*.json`。

## 2. 标准步骤
```
# 触价模型（时间序 70/30，purge H）
uv run --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue rh --symbols INTC
# 毒性（多视野 + 按会话训练）
uv run --with pandas --with numpy python 05_lighter_mm/toxicity.py --venue rh --symbols INTC   --horizons 1,5,15,30 --sessions "OVERNIGHT,PRE,POST,WEEKEND,CONT_24_7"   --save-models artifacts/toxicity_models_nonrth
# 全市场扫描与清单
bash 05_lighter_mm/toxicity_all.sh && python3 05_lighter_mm/toxicity_report.py
python3 05_lighter_mm/live_shortlist.py
```

## 3. 标签与特征（不变量）
- 标签严格用未来：`y_up = max(mid) ≥ mid+k`，`y_down = min(mid) ≤ mid−k`，`k=max(3×tick,3bps)`。
- 毒性标签：`markout = sign·(mid(t+H)/mid(t)−1)`，`mid(t+H)` 取**t+H 之后第一次更新**；
  禁止“t..t+H 内必须有更新”（会按未来活跃度筛选样本，AUC 虚高）。
- 特征 22 个，全部 `ts ≤ t`；`only-open-sessions` 过滤、`since_trade_ms` 用上一笔 print。
- 时间切分 70/30 + purge H；禁止随机打乱、禁止 bfill。

## 4. 门限
| 指标 | 门槛 | 说明 |
|---|---|---|
| AUC（会话内加权） | ≥0.65 | 池化 AUC 不可引用 |
| lift（precision/base） | ≥3× | 稀有事件用 lift |
| 测试正样本 | ≥30 | 否则噪声 |
| 通过率（cut） | <35 % | 否则等于停机 |
| 最小会话 AUC | ≥0.50 | 防止只在某一时段有效 |

## 5. 故障模式
| 现象 | 根因 | 处置 |
|---|---|---|
| AUC 0.94 | 用增量帧当盘口/网格重复行 | 必须过 BookKeeper；按事件采样 |
| 线上触发率远高于 offline | 短缓冲/过期 warm-up | 缓冲 ≥2000 本、warm-up 相对 now 截断 |
| 训练集 AUC 高、OOS 负 | 泄漏（bfill、未来窗口） | 见上三条不变量 |
| k 小于 1 tick | 标签退化 | `k≥3×tick` |

## 6. 验收清单
- [ ] `metrics.json` 里有 auc/brier/threshold/cut/usable
- [ ] 毒性模型 meta 里有 horizon/threshold/auc_ws/lift/positives
- [ ] 离线 `pass_rate` 与实盘 `triggers/checks` 同量级（±50 %）
- [ ] 特征消融可复现（`25-ablation-h1s.json`）
- [ ] 至少 3 个同类会话后再判定可用

## 7. 换所适配
特征与标签与交易所无关；只需保证 `parse_book/parse_trades` 的语义一致（taker_side 正确）。
费用非 0 的所把 maker_fee 计入 `half_spread_bps` 的下限。

## 8. 待补章节
特征重要性（SHAP）、分位数/ATR 版的毒性定义、跨所领先滞后特征、模型老化监控与自动重训。
