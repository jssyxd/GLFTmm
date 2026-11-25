# Lighter / Lighter-on-RH 做市研究：全标的筛选、逐标的 ML、300 ms 回测、适配层

生成时间 2026-11-25（UTC）。**所有数字都来自本机实测**：`api.rh.lighter.xyz`、
`mainnet.zklighter.elliot.ai` 的实时返回，或本仓库录制/训练/回测的真实产物。
仓库代码在 `05_lighter_mm/`，命令见该目录 `README.md`。

---

## 1. 交付物

| 文件 | 作用 | 状态 |
|---|---|---|
| `05_lighter_mm/lighter_client.py` | REST+WS 客户端；限速/429/403 处理；channel→market_id 解析；`BookKeeper` 帧合并 | 已跑通 |
| `05_lighter_mm/book_replay.py` | 离线帧合并（快照/增量/删除/交叉判废）+ 数据体检 | 已跑通；`tests/test_lighter_book_replay.py` 8 条 |
| `05_lighter_mm/regime.py` | RTH/PRE/POST/OVERNIGHT/WEEKEND/HOLIDAY/CONT_24_7 状态机 + 2026–27 休市/半日市表 | 已跑通 |
| `05_lighter_mm/recorder.py` | 原样落盘 WS 帧（完整快照 + 未截断增量，带 `"sn"`）+ 逐笔 | 已跑通（6 标的 ≈ 1.1 万帧/10 min） |
| `05_lighter_mm/features.py` | 因果特征（19 维）+ 方向拆分标签 + 会话 one-hot；含实时单行特征 | 已跑通 |
| `05_lighter_mm/gbdt.py` | 无依赖梯度提升（stump），JSON 产物 | 已跑通（合成数据 AUC 0.787） |
| `05_lighter_mm/trainer.py` | 逐标的训练 up/down 两个模型；样本不足即拒绝；`--backend numpy\|lightgbm` | 已跑通 |
| `05_lighter_mm/params.py` | 唯一报价内核（tick 地板 + 300 ms 延迟项 + GLFT 稳态项 + 库存平移）；A/k 标定 | 已跑通 |
| `05_lighter_mm/screen.py` | 全市场扫描 → `params/params.json` + `params.md`；有录制时用时间分布判级 | 已跑通 |
| `05_lighter_mm/backtest.py` | 300 ms 撤单延迟回放 + `through` 成交规则 + 逐笔 markout 归因 | 已跑通 |
| `05_lighter_mm/run_mm.py` | 干跑/实盘主循环（VPIN、会话门控、库存箱体、毒性门控） | 干跑已跑通 |
| `05_lighter_mm/signer.py` | `DryRunSigner` / `LighterSdkSigner`（后者未经实盘验证） | 桩边界清晰 |
| `params/params.json` | 每个标的的可执行参数（半价差地板、q_max_usd、阈值、verdict） | 已跑通（见 §3） |
| `artifacts/<venue>/<sym>/*.json` | 每标的两个模型 + metrics（含 `usable` 闸门） | 仅 2 个标的的 10 分钟冒烟（§4.3） |

---

## 2. 交易所事实（决定了整套方法论）

| 项 | 结论 | 证据 |
|---|---|---|
| RH 链市场 | **102** = 29 现货 + 73 永续（USDG 计价） | `/api/v1/markets` |
| 主网市场 | **490**（USDC 计价） | `/api/v1/exchangeStats` |
| 费率 | maker **0** / taker **0**，且 `is_*_fee_enabled=true` | `orderBookDetails` |
| 撤单延迟 | 标准账户 **300 ms**（文档口径，未实测） | Lighter Docs |
| **历史 L2/逐笔** | **拿不到**：`/trades`、`/candles`、`/fundings`、`/export` 全部 `400 invalid param`；官方 Nautilus 文档亦写 *history Not supported by Lighter* | 实测 + 官方文档 |
| 可用实时数据 | `order_book/{id}`（快照=完整盘口，增量=仅变化档位）、`trade/{id}`、`recentTrades?limit<=100` | 实测 |
| 两个坑 | ① WS 的 book 消息**不带 market_id**，只能从 `channel:"order_book:2054"` 解析；② **增量帧不是盘口**（见 §3.1） | 实测 |

**推论：任何"拉历史数据训练"的方案在两套 Lighter 上都不成立，必须常驻录制。**
这也是为什么下面所有模型的样本量都很小，以及为什么我不把它们的 AUC 当作结论。

---

## 3. 全市场筛选（`screen.py`）

判定门槛（全部满足才 TRADEABLE）：实测全价差 ≥ max(6 bps, 1.5×延迟缓冲)、24h ≥ 500 笔、
点差收入池（名义额×全价差）≥ $500/天、前 5 档深度 ≥ 5×下单额。

扫描完成：**347 个有盘口的市场**（RH 101 + 主网 246；另有 13 个市场无任何挂单，
按构造不可做市）。**TRADEABLE 35 / WATCH 35 / REJECT 277**。

按"点差收入池/天"排序的前 16（这是整个市场每天付给所有做市商的钱，不是你一个人的）：

| 市场 | 全价差 bps | 24h 笔数 | 收入池 $/天 | 前5档深度 $ | 半价差地板 |
|---|---:|---:|---:|---:|---:|
| mainnet:SOXL | 10.80 | 29,707 | 23,710 | 2,547 | 5.40 |
| mainnet:PRL | 41.05 | 30,137 | 8,999 | 480 | 20.53 |
| mainnet:SKHYNIXUSD | 9.58 | 11,324 | 8,349 | 131,484 | 4.79 |
| mainnet:XTEN | 59.13 | 7,068 | 6,661 | 206 | 29.57 |
| mainnet:ANSEM | 359.35 | 2,383 | 6,396 | 2,900 | 179.67 |
| mainnet:DRV | 11.42 | 20,996 | 5,936 | 2,291 | 5.71 |
| **rh:AMD** | 8.63 | 15,396 | 5,420 | 22,989 | 4.32 |
| rh:ANTHROPIC | 22.98 | 10,086 | 4,642 | 659 | 11.49 |
| **rh:MU** | 6.16 | 20,339 | 4,520 | 36,501 | 4.20 |
| mainnet:IREN | 38.82 | 1,611 | 3,003 | 1,494 | 19.41 |
| **rh:USO** | 10.12 | 3,771 | 2,548 | 6,975 | 5.06 |
| mainnet:VVV | 13.59 | 6,627 | 2,400 | 1,211 | 6.79 |
| rh:SKHY | 6.72 | 11,048 | 2,165 | 18,371 | 3.42 |
| **rh:INTC** | 7.86 | 10,053 | 1,971 | 14,573 | 3.93 |
| mainnet:ANTHROPIC | 18.82 | 5,062 | 1,544 | 50,105 | 9.41 |
| rh:SNDK | 9.94 | 6,013 | 1,467 | 54,457 | 4.97 |

被 REJECT 的高量标的（点差被卷到延迟风险以下，量再大也不能做）：
`mainnet:BTC` 0.50 bps / 46.5 万笔、`mainnet:ETH` 0.73、`mainnet:SOL` 1.19、`mainnet:HYPE` 3.49、
`rh:NVDA` 2.04、`rh:SPY` 0.85、`rh:QQQ` 2.42。

### 3.1 单次快照不可信 —— 以及第一版把"帧"当成"盘口"（重要修正，2026-11-26）

`screen.py` 的单点采样会把同一个标的判成完全不同的等级（XAG 曾一小时内 TRADEABLE / REJECT 各一次）。
但把录制数据回灌后，先暴露出一个更基础的问题：**WS 的 `update/order_book` 帧不是盘口。**

直连实测（`wss://api.rh.lighter.xyz`，INTC market 30）：

| | 内容 |
|---|---|
| `subscribed/order_book` | 完整盘口，248 档买 / 627 档卖，**没有 0 量档位** |
| `update/order_book` | **只有变化的档位**，`size` 是绝对数量，`size=0` = 删除；平均 3.7 档/帧，40–110 ms/帧 |

第一版 recorder 把每帧截断到 20 档当整本写盘，`features.py`/`screen.py`/`backtest.py` 又把每行当成
整本读，于是"买一"取到的是**变化档位里最高的那个价位**。用同一批原始数据对比两种读法：

| 标的 | 错误读法 点差中位 | 正确重放 点差中位 | 虚高 |
|---|---:|---:|---:|
| rh:OPENAI | 13.92 | 4.96 | **2.81x** |
| rh:LIT | 11.40 | 4.09 | **2.78x** |
| rh:SPY | 2.27 | 1.00 | **2.27x** |
| rh:ANTHROPIC | 27.94 | 12.14 | 2.30x |
| rh:NVDA | 4.84 | 2.77 | 1.75x |
| rh:INTC | 7.95 | 5.81 | 1.37x |
| rh:AMD | 5.00 | 3.96 | 1.26x |
| rh:SOXL | 11.63 | 11.57 | 1.01x |

（旧格式文件在录制进程重启处必然丢更新，重放后有一段买一 > 卖一，那段数据判废；所以同一标的
出现两行时重放行数明显更少。）

修复：`lighter_client.BookKeeper` / `book_replay.iter_books()` 是唯一读盘口入口（快照整本替换、
增量按价位覆盖、0=删除、交叉盘口判废直到下一个快照）；recorder 从此写**完整快照 + 未截断增量**，
并带 `"sn"` 标记。旧录制隔离到 `data/raw_legacy_v1/`，只用于本节对照，**不用于训练、不用于判级**。
回归测试：`tests/test_lighter_book_replay.py`（8 条）。

#### 修正后的 RH 时间分布（10 分钟连续录制，2026-11-26 12:28 ET / RTH）

| 标的 | 点差 p10 / 中位 / p90 (bps) | 前5档深度中位 | tick (bps) | σ_1s (bps) | 与 6 bps 延迟门槛 |
|---|---|---|---:|---:|---:|---|
| rh:USO | 5.76 / **7.92** / 11.53 | $10,583 | 0.72 | 0.84 | 中位之上，可做 |
| rh:INTC | 1.95 / **3.91** / 5.87 | $64,599 | 1.95 | 3.37 | 中位之下，只有 p90 附近可做 |
| rh:XAG | 1.78 / **3.27** / 5.29 | $46,144 | 0.25 | 2.39 | 不可做 |
| rh:NVDA | 0.69 / **2.08** / 3.48 | $53,106 | 0.69 | 2.51 | 不可做 |
| rh:QQQ | 0.65 / **1.61** / 2.42 | $56,624 | 0.16 | 1.56 | 不可做 |
| rh:SPY | 0.28 / **0.99** / 1.83 | $62,614 | 0.14 | 1.06 | 不可做 |

深度那一列同时被修正了：旧表 $1.6k–$27k，真实是 $10k–$65k（同样是把变化档位当整本的后果）。

**结论变化**：RTH 期间美股代币化永续的盘口只有 1–4 bps，而 300 ms 撤单模型要求
`max(6, 1.5×tick)` bps 的地板——在 RTH 用 300 ms 标准账户报价，这些标的全部不成立。旧表说
"INTC 稳定可做（中位 9.71）"是解析错误 + 时段（09–10 ET 盘前点差宽）两个因素叠加的假象。
窗口只有 10 分钟且只覆盖 RTH，盘前/盘后/周末的宽点差时段必须另外录（`regime.py` 已分桶）。

---

## 4. 逐标的 ML（问题一的落地）

### 4.1 方法

- **不是预测涨跌**，是"给定过去盘口/成交流，未来 H 秒内 mid 是否会被打穿 ±k"。
- 方向拆分：`y_up = max(mid over (t,t+H]) ≥ mid+k`，`y_down = min(...) ≤ mid−k`，
  两个独立模型。旧 SNDK 模型用 `|ret|>5bps`，无法区分买卖方向，却被当成 `P(toxic_down)/P(toxic_up)` 用。
- 特征 19 维（全部严格用 t 之前的数据）：`spread_bps, micro_dev_bps, obi_top1, obi_top5,
  log_depth_ratio, depth_usd_min, slope_bid_bps, slope_ask_bps, slope_asym, ofi_1s/5s/30s,
  n_trades_1s/5s, rv_15s_bps, ret_1s/5s/30s_bps, since_trade_ms` + 7 个会话 one-hot。
- **会话 regime 必须进特征并分组评估**：同一个盘口在 09:30 ET（外部锚点活着）与
  周六凌晨（纯链上自治）是两个不同的市场。`regime.py` 覆盖 RTH / PRE / POST / OVERNIGHT /
  WEEKEND / HOLIDAY，含 2026–27 休市与 13:00 半日市；加密/金属/外汇标的走 `CONT_24_7`。
- 训练/验证：按时间 70/30 切分，不做随机打乱；正样本 < 50 或行数 < 2000 时**拒绝训练**。
- 阈值：在 OOS 上取"precision ≥ 0.45 且 recall ≥ 0.20"的最小切点，而不是魔法常数 0.60。

### 4.2 两个已修掉的方法论缺陷（都会让 AUC 虚高）

1. **固定 250 ms 网格 + 稀疏盘口 = 泄漏**。USO 的 book 只有 ~27 次更新/分钟，网格采样会把
   同一状态重复成几十行，而标签由下一次更新决定 → 模型从"这行是重复行"就能预测标签。
   实测 AUC 0.944/0.982。改成**按 book 事件采样**后回落到 0.85/0.69（样本 313 行，仍是噪声）。
2. **k 小于一个 tick 时标签退化**。INTC 一个 tick = 1.9 bps，旧默认 k=1.5 bps → 正样本率 0.84/0.89。
   改为 `k = max(3×tick_bps, 3.0)` 后降到 0.85/0.68（INTC）、0.83/0.68（XAG）。

### 4.3 当前模型（第一版 21 个已作废；现有 2 个仅为冒烟）

**作废原因**：第一版 21 个模型（AUC 0.46–0.94 那张表）训练数据来自把 WS 增量帧当盘口的
`features.py`，特征里的 `spread_bps / obi / depth_usd / slope_*` 全部是错的（§3.1），
模型文件已删除，不要复用。

现在的状态：干净录制 10 分钟后重训了 2 个标的，`--allow-small`，按 book 事件采样、
`k = max(3×tick, 3)`、时间序 70/30 切分：

| 标的 | 行数 | y_up AUC | y_down AUC | up/dn usable | 判读 |
|---|---:|---:|---:|---|---|
| rh:INTC | 2,419 | 0.440 | 0.819 | Y/Y | 上侧无信号、下侧 0.82，样本 10 分钟 → **噪声** |
| rh:USO | 544 | 0.603 | 0.538 | Y/Y | 样本太少，无结论 |

`usable` 闸门（保留）：**精度门槛没过，或会把 >35% 的时间判成"不可报价"的模型不允许进入实盘**
——否则就是一个静默停机的开关（USO 第一版阈值落在 cut=0.974，照抄等于 97% 时间不报价）。
`trainer.py` 写 `usable`，`run_mm.py` 加载时拒绝 `usable=false` 的模型并打日志。

读法不变：**10 分钟样本的 AUC 只说明"代码跑通了"，不说明任何信号**。同一标的两次训练
AUC 摆动 ±0.07 的方差本身就说明样本量不够（第一版 0.628→0.694 的摆动同样来自样本不足）。

要得到可决策的模型：**每标的 ≥ 14 天连续录制，且 RTH/盘后/周末/假日各 ≥ 3 天**。
按当前速率（6 个标的约 1.1 万帧/10 分钟）14 天约 2,300 万帧/标的，JSONL 约 1.5–2 GB/标的，
建议先按天切到 parquet；`features.py` 可直接吃 JSONL，但日切片会快得多。

---

## 5. 300 ms 延迟回测（`backtest.py`）

规则：报价在 `t` 决定，撤单在 `t+300ms` 才生效；成交要求打印价**穿过**挂单价（队尾假设）；
手续费 0；逐笔记录 1 s / 5 s markout。

**第一版表格已作废**：那批回测把 WS 增量帧当盘口（§3.1），报价的 mid/点差、`through` 判定用的
打印价与盘口的关系全部错位，NET 数字不能引用。重放修好后，10 分钟干净录制的样本只有 3–4 笔成交：

| 标的 | 半价差 | 成交/h | 点差捕捉 | 5s markout | **NET/笔** | 毒性成交 |
|---|---:|---:|---:|---:|---:|---:|
| rh:INTC | 1 bps | 50.7 | +$0.0068 | −$0.0039 | +0.96 bps | 0.67 |
| rh:INTC | 2 bps | 67.6 | +$0.0107 | −$0.0223 | −2.92 bps | 0.75 |
| rh:INTC | 4 bps | 50.7 | +$0.0126 | −$0.0097 | +0.97 bps | 0.67 |
| rh:INTC | 8 bps | 0 | — | — | — | — |

读法：**3–4 笔成交什么都不能说明**（`through` 规则下 8 bps 已经拿不到成交，与 3.91 bps 的自然
点差一致）。这张表只证明"回测路径在干净数据上跑得通"。

**执行层实测到的第二个硬约束（干跑发现）**：每 200 ms 重算目标价、只要变化 ≥1 tick 就
撤单重挂，在 XAG 上产生 **98 次交易/分钟**（撤+挂各算一笔）。Lighter 的签名交易要占用
16 笔的 nonce 窗口（官方 Nautilus 文档：`cancellation occupies one slot in the 16-transaction
nonce window`），这个速率会打满配额并让 300 ms 撤单排队。已加两个闸门：
改单价差死区 ≥ 2 tick + 单侧最小改单间隔 1200 ms（`--requote-min-ms`）。

方向性结论要等 14 天录制：现在的点差分布（§3.1）已经说明 RTH 的美股代币化永续只有 1–4 bps，
300 ms 地板主要来自 `max(6, 1.5×tick)`，不是自然点差——所以"能不能做"取决于实际撤单延迟，
而不是回测出来的 NET。

---

## 6. NautilusTrader：官方适配器已存在，且是稳定版

来源：https://nautilustrader.io/docs/latest/integrations/lighter/ （2026-11 抓取）

- 集成表里 **`LIGHTER`** 与 **`LIGHTER_ROBINHOOD`** 均为 **stable**，官方文档给出同一份指南；
  Rust crate `nautilus-lighter`，Python 侧暴露 config/factory/integrator revoke。
- 组件：`LighterRawHttpClient`、`LighterHttpClient`、`LighterWebSocketClient`、
  `LighterDataClient`（instruments/trades/quotes/L2 MBP）、`LighterExecutionClient`
  （私有流、下单/改单/撤单、对账）、两个 factory。
- 部署/环境：Lighter mainnet `chain ID 304`/USDC；RH mainnet `466324`/USDG；两个 testnet 都是 300
  （且明确说明"这些是 L2 签名域 ID，不是 EVM chain id"）。
- 符号：`SNDK-PERP.LIGHTER_ROBINHOOD`、`SNDK/USDG-SPOT.LIGHTER_ROBINHOOD`、`BTC-PERP.LIGHTER`。
- 支持 `post_only`（映射到 venue 的 post-only TIF）；`LIMIT/MARKET/STOP_*/…IF_TOUCHED`；
  GTC/GTD/DAY/IOC；**无 FOK**；条件单仅永续（现货不支持）。
- 私有流：`account_all_orders/trades/positions/assets`、`account_tx`、`user_stats`。
- 限制（对我们的策略有直接影响）：
  - 数据侧 **order book history 不支持**（与 §2 的实测一致）；
  - `CancelAllOrders` 是按 15 笔一批的逐单撤，不是单笔原子全撤；
  - 成交历史受 venue lookback 限制，账户历史可走 `historical-data` 导出端点。
- 接入流程（官方）：`curl ".../api/v1/accountsByL1Address"` 取 account index；
  API key index 必须落在 `[4,254]`（RH 另保留 157）；`/api/v1/apikeys` 校验；零费 integrator 归因。

**建议架构**：生产执行用官方 `LIGHTER_ROBINHOOD` 适配器（签名、对账、断线恢复都是 Rust 侧已验证的），
本包的 `screen.py`/`trainer.py`/`params.py` 负责"做哪些标的、半价差地板、q_max、毒性阈值"，
`run_mm.py` 只作为无 Nautilus 时的独立参考实现。Nautilus 也解决了本包 `run_mm.py --live` 缺的
成交/仓位回填（订阅 `account_all_trades` / `account_all_positions`）。

---

## 7. 旧仓库业绩为什么不能平移

| 维度 | Hyperliquid `xyz:SNDK`（旧实盘） | Lighter / RH |
|---|---|---|
| 手续费 | maker 1.5 bps（双边 3 bps） | **0**（`is_fee_enabled=true` 但值为 0） |
| 撤单延迟 | 无强制延迟 | **300 ms** |
| 标的数 | 1 | 102 / 490 |
| 点差水平 | SNDK 8 bps 起（自设地板） | 0.5–40 bps，多数 < 5 bps |
| 历史数据 | 有（数据湖 W:\） | **无**，必须录制 |
| 实际业绩 | 247 笔 / 159 分钟：净 −0.6217 USDC，38.6% 胜率，均盈 +0.0087 / 均亏 −0.0131 | 尚无 |

唯一可迁移的是风控结构（USDG 计价库存箱体、单边切断、冷却），费率与延迟必须重算：
`fee=0` 会让旧公式 `max(min_spread/2, 2×fee)` 退化成常数，等于把 300 ms 风险当 0 处理。

---

## 8. 还需要什么数据、怎么拿

| 需求 | 现状 | 获取方式 |
|---|---|---|
| 全市场盘口/成交量 | 已完成 181/592（脚本继续跑） | `screen.py` |
| 每标的 14 天 L2+逐笔 | 只有 ~12 分钟 | `recorder.py` 常驻（建议单独一台低延迟 VPS，日本/美西） |
| 正股/指数参考价（RTH 期间的领先滞后、基差） | 缺 | Yahoo chart v8 / Stooq CSV；或 Nasdaq realtime（需 key） |
| 主流所行情（crypto perp 的外部冲量触发预撤单） | 缺 | Binance/Coinbase WS |
| 链上历史成交（绕开无历史 API） | 缺 | Robinhood Chain RPC 回放 `Trade` 事件（工程量大） |
| 自己的账户成交历史 | 缺 | `https://apidocs.lighter.xyz/docs/historical-data`（省略 start/end 导出全部） |

---

## 9. 待办（按价值排序）

1. 录制跑满 14 天/标的（当前只覆盖 RTH 前 10 分钟），再重训；期间的模型一律标记为 smoke。
   每次录制后先跑 `python 05_lighter_mm/book_replay.py --root data/raw --venue rh`，
   `crossed`/`dropped` 不为 0 就说明中间断了；断了要重录，不要拿半截数据训练。
2. `run_mm.py` 接 `account_all_trades` 回填库存（或用 Nautilus 适配器直接接管执行）。
3. VPIN 阈值已改为自适应（`max(0.80, 自身历史 P95)`，否则薄盘/趋势行情下会持续熔断——
   实测 XAG 在固定 0.70 阈值下每 15 秒熔断一次，等于静默关闭报价）；**桶大小仍需按标的
   日均名义额缩放**（当前固定 $2000）。
4. `params.json` 里 `q_max_usd` 目前统一 200，应按资金与标的波动率分配（组合层面做预算）。
5. 训练集加"外部冲量"特征（参考价 1s 变化），这是 300 ms 世界里唯一有效的事前门控。
6. ~~把录制的点差/深度时间分布回灌 `params.json`~~ 已完成（`screen.py --recordings`，
   无录制或录制 <10 分钟时回退到单快照并标 `measured_from=snapshot`）。
7. 用修正后的 300 ms 地板重跑判级后，RH 上 RTH 时段基本没有可做的标的（§3.1）；
   下一步必须解释盘前/盘后/周末（`PRE/POST/OVERNIGHT/WEEKEND` 分桶）的点差是否够宽，
   否则 300 ms 标准账户在两套 Lighter 上的做市假设不成立，应先测实际撤单延迟。
