# SOP-05 市场状态与滚动训练 / 滚动回测

> 目的：让模型与参数随“市场状态”变化，并把“训练→验证→回测”做成可重复的滚动流程，
> 避免用单日单会话的结果自我说服。

---

## 1. 状态定义（`05_lighter_mm/regime.py`）

时间基准：America/New_York（自动处理 EST/EDT 与假日、提前收盘）。

| 会话 | 时间（ET） | 价差乘数 | 库存乘数 | 允许报价 |
|---|---|---:|---:|---|
| PRE | 04:00–09:30（09:00 后 ×2.5） | 1.8 | 0.6 | 是 |
| RTH | 09:30–16:00（末 15 min ×2.0） | 1.0 | 1.0 | 是 |
| POST | 16:00–20:00（首 30 min ×2.0，之后 ×1.5） | 2.0→1.5 | 0.6 | 是 |
| OVERNIGHT | 20:00–04:00 | 2.2 | 0.5 | 是 |
| WEEKEND / HOLIDAY | 全天 | 3.0 | 0.4 | 是 |
| CONT_24_7 | 加密/商品 | 1.0 | 1.0 | 是 |

**注意**：`allow` 全部为 True（周末也允许报价，只是更宽更小），所以“周末不交易”是策略选择，
不是代码默认。若某所要禁止某时段，必须显式把 `allow=False`。

`BUCKETS = PRE/RTH/POST/OFF`：OFF 聚合 OVERNIGHT/WEEKEND/HOLIDAY/CONT_24_7，
用于把稀疏状态合并成可评估的桶（每桶行数 <200 时不单独评估）。

---

## 2. 滚动训练

```bash
uv run --quiet --with pandas --with numpy python 05_lighter_mm/walkforward.py \
  --venue rh --symbols INTC --train-min 20 --test-min 5 --purge-min 1 --horizon 5
```

规则：

1. **只在连续段内切**：`contiguous_segments(ts, gap_ms=300_000)`；跨 >5 min 的洞即断开。
   本仓数据有 1 h（suspend）+ 4 段 5–28 min（连接）的洞，不切段就会把不同“行情块”混进一个 fold。
2. 边界 purge ≥ H + 撤单延迟（RH p50 255 ms，取 1 s 足够）。
3. 阈值只在训练段尾部选，测试段只用；**禁止**回看测试段再改阈值。
4. 每个 fold 记录：`train_rows / test_rows / base_rate / auc / cut / fills`。

### 2.1 fold 判定

| 指标 | 合格线 |
|---|---|
| 每 fold 测试行数 | ≥200 |
| 每 fold 正样本 | ≥20 |
| 方向一致性 | 同一参数在 ≥3 个 fold 方向一致 |
| OOS AUC | 会话内加权 ≥0.65（见 SOP-03） |

单 fold 的 AUC 摆 ±0.07 属于样本不足的噪声，不是信号。

---

## 3. 滚动回测

两套引擎，必须能互相解释：

```bash
# Nautilus（官方撮合 + maker/taker 语义）
uv run --quiet --with nautilus_trader python 05_lighter_mm/nt_backtest.py \
  --venue rh --symbols INTC --modes post_only,maker --sessions rth,pre,post,off --walk-forward

# 自有回放（可切换填充规则）
uv run --quiet --with numpy python 05_lighter_mm/backtest.py \
  --venue rh --symbol INTC --fill-rule through      # 或 touch

# 逐笔对账
python3 05_lighter_mm/cross_check.py
```

解读规则：

- `touch` = 上界（触碰即成交），`through` + `queue_filter` = 下界（穿过才成交）。
- 两者差距 70–96 %（`05_lighter_mm/ANALYSIS.md` §6）：**只能给区间，不能给单点**。
- NT 回报与自有回放的差异 >容差就视为 bug，先修再谈收益。
- 绝对成交率不可信（逐笔是抽样，见 SOP-01）；只用同向相对比较。

---

## 4. 与实盘的闭环

每一腿实盘结束后，用 `05_lighter_mm/leg_summary.py`（账户 collateral 边界）得到：

```
leg  start  end  pnl  fills  vol$  turn/h$  x本金  cut%  flatten
```

回灌到滚动复盘里回答三个问题：

1. `cut` 与离线 `pass_rate` 是否同量级？差 >2× → 特征一致性/阈值问题（SOP-03 §6）。
2. `fills` 与回测的 `touch/through` 区间是否吻合？低于下界 → 队列/延迟建模缺失。
3. 同一参数在 RTH 与 WEEKEND 的 PnL 方向是否相反？相反就按会话分参数，不要用全局。

---

## 5. 本仓踩过的坑

| # | 现象 | 根因 | 处置 |
|---|---|---|---|
| 1 | fold 跨越数据洞 | 未按 gap 断段 | `contiguous_segments` |
| 2 | 周末 fold 行数为 0 | 股票周末无成交 | 用 OFF 桶或直接跳过 |
| 3 | 会话标签错误（EST/EDT） | 用固定 UTC 偏移 | `ZoneInfo("America/New_York")` |
| 4 | 21:00 后仍判为 RTH | 忽略提前收盘（13:00 半日市） | 假日/半日市表 |
| 5 | 回测盈利、实盘亏损 | 用 `touch` 当预期 | 只用 `through` 下界做决策 |
| 6 | 同一参数在两个会话结论相反 | 基准率不同 | 按会话分别选阈值 |
| 7 | 阈值写入模型后不再变 | 缺少滚动重训 | 每 ≥3 个同类会话重训一次并归档 |

---

## 6. 验收清单

- [ ] fold 的 train/test 时间不重叠，且每个 fold 都在连续段内
- [ ] 报告含 per-fold AUC、cut、填充率区间、PnL 区间
- [ ] 两个引擎的差异有书面解释（`audit_reports/`）
- [ ] 会话分桶报告（PRE/RTH/POST/OFF）齐全
- [ ] 实盘 legs 的 `cut` 与离线 `pass_rate` 同量级
- [ ] 每 ≥3 个同类会话重训一次，旧模型归档可回滚

---

## 7. 换交易所

`05_lighter_mm/regime.py` 的会话表按新所的交易时钟替换（例如 24/7 所可保留 CONT_24_7，但把
US 股市的锚点只用于“信息环境”分桶）。切段、purge、双引擎对账与阈值纪律不变。

新增一家所的验收：同一套 fold 逻辑在该所能跑通，且 `cross_check` 两引擎差异可解释。
