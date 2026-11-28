# SOP-02 标的筛选（横截面 EV 与可交易性）

## 1. 目的与产出
从全市场里筛出“值得做市、且我们有证据”的标的，输出结构化清单（含淘汰原因）。
产出：`docs/measure/*-sweep.json`、`docs/candidates_51.csv`、`live_shortlist.json`。

## 2. 标准步骤
1) 全市场快照：`python 05_lighter_mm/screen.py --venues rh,mainnet`（347/347 可解析市场）。
2) 用**录制中位数**重判（单快照不可信）：`screen.py --recordings data/raw`。
3) EV 估算：`python 05_lighter_mm/mm_ev.py --top 30`，公式
   `EV ≈ p_fill·(spread/2 − 冲击 − 费用) − 库存风险溢价`。
4) 深度/价差/波动三件套：`readiness.py`（1 s 采样）给出 `hs_bps / depth5$ / 1s_move`。
5) 合成清单：`live_shortlist.py` 合并“模型闸门 + 经济性”。

## 3. 判定阈值
| 指标 | 入池下限 | 说明 |
|---|---|---|
| 半价差 | ≥ 0.25 bps 且 ≥ 1.0× 中位 1 s 跳动 | 边缘至少覆盖常见跳动 |
| 5 档深度 | ≥ $10k | 低于此单量无法匿踪 |
| 24 h 成交 | ≥ 1500 笔（1 s 采样 ≥3000 点） | 否则样本无统计意义 |
| 模型 | lift ≥3×、会话内 AUC ≥0.65、正样本 ≥30 | 缺一不可 |
| EV | > 0（含费用与 255 ms 撤单延迟） | 负 EV 一律淘汰 |

## 4. 不变量
- **禁止**用单点快照给标的定级（XAG 曾在一小时内 TRADEABLE/REJECT 各一次）。
- 池子（全市场点差）与个体（我们的捕获率）分开算；EV 为正不等于日收入可观。
- 淘汰必须写明原因码（`hs_low / depth_low / auc_low / lift_low / pos_low / ev_neg / no_market_id`）。

## 5. 故障模式
| 现象 | 根因 | 处置 |
|---|---|---|
| 同一标的两次判级不同 | 采样时刻不同 | 用录制中位数，不用单快照 |
| EV 高但实盘 0 成交 | 队列优先权 | 见 SOP-04 的 inside-ticks 与 requote |
| AUC 0.9 但实盘无成交 | 池化 AUC 被时段基准率放大 | 只看会话内 AUC |
| 深度虚高 | 快照被截断/单边 | 只用双边样本，且 depth 取 5 档 |

## 6. 验收清单
- [ ] 清单里每个标的四列齐全：模型指标 / 半价差 / 深度 / 真实或纸面 PnL
- [ ] 淘汰表含原因码与时间戳
- [ ] 与 GLFTmm 的 `ANALYSIS.md` §3 数字一致（同口径）
- [ ] 任何“上线”标的都有 ≥1 次 dry-run 的成交证据

## 7. 换所适配
`screen.py` 依赖 REST 的 market/orderbook 端点；新增交易所需提供 `markets()` 与
`orderbook(market)` 两个函数，其余阈值与流程不变。

## 8. 待补章节
横截面回归（以 spread 与深度预测 PnL）、分层抽样、流动性季节分解、费用模型（taker/maker 非 0 的所）。
