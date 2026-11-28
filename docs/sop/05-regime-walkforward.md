# SOP-05 市场状态与滚动训练/回测

## 1. 目的与产出
让模型与参数**随市场状态变化**，并把“训练—验证—回测”做成可重复的滚动流程。
产出：`walkforward.py` 的 fold 报告、`data/walkforward_summary.json`、`nt_backtest --walk-forward` 结果。

## 2. 状态定义（`regime.py`）
| 会话 | 时间（ET） | 价差乘数 | 库存乘数 | 允许报价 |
|---|---|---:|---:|---|
| PRE | 04:00–09:30（09:00 后 ×2.5） | 1.8 | 0.6 | 是 |
| RTH | 09:30–16:00（末 15 min ×2.0） | 1.0 | 1.0 | 是 |
| POST | 16:00–20:00（首 30 min ×2.0） | 2.0→1.5 | 0.6 | 是 |
| OVERNIGHT | 20:00–04:00 | 2.2 | 0.5 | 是 |
| WEEKEND/HOLIDAY | 全天 | 3.0 | 0.4 | 是 |
| CONT_24_7 | 加密/商品 | 1.0 | 1.0 | 是 |

不变量：会话判定用**交易所时区无关**的实现（ET + 假日表）；半价差下限随状态抬升；
库存上限随状态收缩；任一状态的行数 < 200 时不得单独评估。

## 3. 滚动训练
```
uv run --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue rh   --symbols INTC --train-min 20 --test-min 5 --purge-min 1 --horizon 5
```
- fold 只能在**连续段**内切（`contiguous_segments(ts, gap_ms=300_000)`），跨洞即断。
- 切分：训练 70 %、测试 30 %（或按 `--train-min/--test-min` 的时间窗滚动）；
  边界 purge = H + 撤单延迟。
- 阈值只在训练段尾部选，测试段只用，不许回看。

## 4. 滚动回测
```
uv run --with nautilus_trader python 05_lighter_mm/nt_backtest.py --venue rh --symbols INTC   --modes post_only,maker --sessions rth,pre,post,off --walk-forward
uv run --with numpy python 05_lighter_mm/backtest.py --venue rh --symbol INTC --fill-rule through
python3 05_lighter_mm/cross_check.py
```
- 两套引擎（Nautilus + 自有回放）结果必须能互相解释；差异写进 `artifacts/verify/`。
- `touch` 是上界、`through`/`queue_filter` 是下界；不得把上界当预期收益。

## 5. 验收清单
- [ ] 每个 fold 的 train/test 时间不重叠，且跨洞断开
- [ ] 报告含 per-fold AUC、cut、填充率区间、PnL 区间
- [ ] 同一参数在 ≥3 个 fold 上方向一致（否则视为噪声）
- [ ] 与实盘对比：cut 与真实触发率同量级
- [ ] 状态分桶报告（PRE/RTH/POST/OFF）齐全

## 6. 故障模式
| 现象 | 根因 | 处置 |
|---|---|---|
| OOS 掉到 0.5 | 单日单会话 | 等 ≥3 个同类会话 |
| 折叠跨洞 | 未按 gap 切段 | 用 `contiguous_segments` |
| 回测盈利、实盘亏 | 队列/延迟未建模 | 用 `through` + 255 ms 延迟 |
| 阈值漂移 | 状态基准率不同 | 按会话分别选阈值 |

## 7. 换所适配
`regime.py` 的会话表按新所的交易时钟替换；其余（切段、purge、双引擎）不变。

## 8. 待补章节
状态识别（HMM/波动分层）、参数随权益缩放、在线漂移检测、跨所相关性风控。
