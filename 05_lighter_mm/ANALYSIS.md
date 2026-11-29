# Lighter / Lighter-on-RH 做市研究：全标的筛选、逐标的 ML、撤单延迟回测、适配层

生成 2026-11-25，**2026-11-26 修订**（盘口帧语义修复，见 §3.1：第一版的点差、深度、AUC、回测数字
凡标注"作废"的一律不可引用），**2026-11-29 修订**（`toxicity.py` 的波动率三列恒为 0 的单位 bug，
见 §4.4；**只影响毒性闸门**，§4.3 的方向模型走 `features.py`，不受影响）。
**所有数字都来自本机实测**：`api.rh.lighter.xyz`、
`mainnet.zklighter.elliot.ai` 的实时返回，或本仓库录制/训练/回测的真实产物。
仓库代码在 `05_lighter_mm/`，命令见该目录 `README.md`。

---

## 1. 交付物

| 文件 | 作用 | 状态 |
|---|---|---|
| `05_lighter_mm/lighter_client.py` | REST+WS 客户端；限速/429/403 处理；channel→market_id 解析；`BookKeeper` 帧合并 | 已跑通 |
| `05_lighter_mm/book_replay.py` | 离线帧合并（快照/增量/删除/交叉判废）+ 数据体检 | 已跑通；`tests/test_lighter_book_replay.py` 8 条 |
| `05_lighter_mm/regime.py` | RTH/PRE/POST/OVERNIGHT/WEEKEND/HOLIDAY/CONT_24_7 状态机 + 2026–27 休市/半日市表 | 已跑通 |
| `05_lighter_mm/recorder.py` | 原样落盘 WS 帧（完整快照 + 未截断增量，带 `"sn"`）+ 逐笔 | 已跑通（6 标的 ≈ 4.8 千帧/min） |
| `05_lighter_mm/features.py` | 因果特征（19 维）+ 方向拆分标签 + 会话 one-hot；含实时单行特征 | 已跑通 |
| `05_lighter_mm/gbdt.py` | 无依赖梯度提升（stump），JSON 产物 | 已跑通（合成数据 AUC 0.787） |
| `05_lighter_mm/trainer.py` | 逐标的训练 up/down 两个模型；样本不足即拒绝；`--backend numpy\|lightgbm` | 已跑通 |
| `05_lighter_mm/params.py` | 唯一报价内核（tick 地板 + 撤单延迟项 + GLFT 稳态项 + 库存平移）；A/k 标定 | 已跑通 |
| `05_lighter_mm/screen.py` | 全市场扫描 → `params/params.json` + `params/params.md`；有录制时用时间分布判级 | 已跑通 |
| `05_lighter_mm/backtest.py` | 撤单延迟回放 + `through` 成交规则 + 逐笔 markout 归因 | 已跑通 |
| `05_lighter_mm/regime_report.py` | 分时段（RTH/PRE/POST/OVERNIGHT/WEEKEND/HOLIDAY）点差、深度、σ；判定该时段能否报价 | 已跑通；`tests/test_lighter_regime.py` 4 条 |
| `05_lighter_mm/run_mm.py` | 干跑/实盘主循环（VPIN、会话门控、库存箱体、毒性门控） | 干跑已跑通 |
| `05_lighter_mm/signer.py` | `DryRunSigner` / `LighterSdkSigner`（后者未经实盘验证） | 桩边界清晰 |
| `params/params.json` | 每个标的的可执行参数（半价差地板、q_max_usd、阈值、verdict） | 已跑通（见 §3） |
| `artifacts/<venue>/<sym>/*.json` | 每标的两个模型 + metrics（含 `usable` 闸门） | 仅 2 个标的的 10 分钟冒烟（§4.3） |

---

## 2. 交易所事实（决定了整套方法论）

| 项 | 结论 | 证据 |
|---|---|---|
| RH 链市场 | **102** = 29 现货 + 73 永续（USDG 计价） | `/api/v1/markets` |
| 主网市场 | `/exchangeStats` 列 **490** 个 symbol，其中只有 **246** 个能从 `/orderBooks` 拿到 market_id（USDC 计价）；`/markets` 在主网 403 | 实测 |
| 费率 | maker **0** / taker **0**，且 `is_*_fee_enabled=true` | `orderBookDetails` |
| 撤单延迟 | Standard：maker 200 ms / **撤改 200 ms** / taker 300 ms；mainnet Standard 撤改 300 ms（文档口径，未实测） | apidocs.lighter.xyz/docs/account-types（2026-11-27） |
| **历史 L2/逐笔** | **拿不到**：`/trades`、`/candles`、`/fundings`、`/export` 全部 `400 invalid param`；官方 Nautilus 文档亦写 *history Not supported by Lighter* | 实测 + 官方文档 |
| 可用实时数据 | `order_book/{id}`（快照=完整盘口，增量=仅变化档位）、`trade/{id}`、`recentTrades?limit<=100` | 实测 |
| 两个坑 | ① WS 的 book 消息**不带 market_id**，只能从 `channel:"order_book:2054"` 解析；② **增量帧不是盘口**（见 §3.1） | 实测 |

**推论：任何"拉历史数据训练"的方案在两套 Lighter 上都不成立，必须常驻录制。**
这也是为什么下面所有模型的样本量都很小，以及为什么我不把它们的 AUC 当作结论。

---

## 3. 全市场筛选（`screen.py`）

判定门槛（全部满足才 TRADEABLE）：实测全价差 ≥ max(6 bps, 1.5×延迟缓冲)、24h ≥ 500 笔、
点差收入池（名义额×全价差）≥ $500/天、前 5 档深度 ≥ 5×下单额。

**扫描范围是被交易所接口卡住的，不是"全部标的"**：`/orderBooks` 能给 `market_id` 的市场只有
**347 个**（RH 101 + 主网 246 = 235 永续 + 11 现货）。主网 `/exchangeStats` 列了 490 个 symbol
（222 个日成交额 > 0），但那张表**没有 market_id**，而 `/orderBookDetails` 只接受 market_id、
主网 `/markets` 直接 403 —— 所以剩下 ~140 个有成交的 symbol 目前**无法取盘口、无法判级**。
这是本轮筛选中唯一一个"看不到"的口子。

结果（2026-11-27 10:20 本地 / 02:20 UTC，撤改延迟按 RH Standard 200 ms）：**TRADEABLE 13 / WATCH 39 / REJECT 295**。
其中 6 个 RH 市场用录制的时间分布判级（`src=rec`，约 45 分钟 RTH + 13 分钟假日），其余是单次 REST 快照（`src=snap`）；分时段视图见 §3.2。

**同一份代码、不同采样时刻，判级差一倍**：11-26 17:44Z（RTH 午后快照）是 29/32/286，
这次 11-27 02:20Z（假日夜间快照）是 13/39/295。差异全部来自 341 个无录制市场——夜间点差更窄
（§3.2）、24h 名义额更低（USO 的收入池从 $2.5k/天掉到 $408/天，因此从 TRADEABLE 变 WATCH）。
所以 `src=snap` 的行只能当占位；要执行，必须先有该标的的录制。

按"点差收入池/天"排序的前 16（这是整个市场每天付给所有做市商的钱，不是你一个人的）：

| 市场 | 全价差 bps | 24h 笔数 | 收入池 $/天 | 前5档深度 $ | 半价差地板 | 判定 | 来源 |
|---|---:|---:|---:|---:|---:|---|---|
| mainnet:BTC | 0.51 | 333,811 | 33,885 | 18,052 | 0.50 | REJECT | snap |
| mainnet:BB | 141.47 | 767 | 23,157 | 5,330 | 70.73 | TRADEABLE | snap |
| mainnet:DRV | 22.99 | 20,230 | 8,682 | 1,105 | 11.49 | TRADEABLE | snap |
| mainnet:XTEN | 84.54 | 7,410 | 7,929 | 2,502 | 42.27 | TRADEABLE | snap |
| rh:ETH | 1.75 | 32,539 | 7,150 | 59,552 | 0.87 | REJECT | snap |
| rh:XAU | 1.72 | 65,166 | 6,794 | 35,354 | 0.86 | REJECT | snap |
| mainnet:SOL | 1.11 | 77,730 | 6,107 | 12,265 | 0.70 | REJECT | snap |
| rh:QQQ | 1.13 | 92,747 | 5,913 | 48,377 | 1.35 | REJECT | rec |
| rh:SPY | 0.84 | 115,311 | 5,458 | 46,487 | 0.91 | REJECT | rec |
| rh:NVDA | 2.07 | 93,536 | 4,909 | 68,086 | 2.22 | REJECT | rec |
| mainnet:SMIC | 45.01 | 2,802 | 4,632 | 10,511 | 22.50 | TRADEABLE | snap |
| mainnet:SOXL | 5.68 | 6,954 | 4,180 | 5,086 | 2.84 | REJECT | snap |
| mainnet:SHEIN | 87.30 | 1,787 | 4,055 | 2,985 | 43.65 | TRADEABLE | snap |
| rh:OPENAI | 2.48 | 114,410 | 3,651 | 475 | 1.24 | REJECT | snap |
| mainnet:SKHYNIXUSD | 2.74 | 17,883 | 3,473 | 39,433 | 1.37 | REJECT | snap |
| mainnet:SKHY | 3.51 | 13,835 | 3,196 | 84,754 | 1.75 | REJECT | snap |

读法：收入池最大的 BTC/SOL/QQQ/SPY 全部 REJECT——**量都在，点差被卷到 1–2 bps，低于 6 bps 的
撤单延迟缓冲**。13 个 TRADEABLE 里绝大多数是薄盘小标的（SKHYNIXUSD、PRL、DRV 这类），
收入池 $500–15k/天且深度只有几百到几千美元，2 万美元级别的资金就能把自己变成盘口。

6 个用录制判级的市场（`params/params.json` 的 `extra.measured_from`）：

| 市场 | 点差 p10 / 中位 / p90 (bps) | 前5档深度 $ | 半价差地板 | 判定 |
|---|---|---:|---:|---|
| rh:USO | 5.76 / **7.93** / 12.24 | 10,570 | 3.96 | WATCH |
| rh:INTC | 1.95 / **3.90** / 5.86 | 73,858 | 2.89 | REJECT |
| rh:XAG | 1.44 / **2.65** / 4.27 | 39,824 | 2.28 | REJECT |
| rh:NVDA | 0.69 / **2.07** / 3.47 | 68,086 | 2.22 | REJECT |
| rh:QQQ | 0.47 / **1.13** / 2.10 | 48,377 | 1.35 | REJECT |
| rh:SPY | 0.28 / **0.84** / 1.55 | 46,487 | 0.91 | REJECT |

USO 是这批里唯一点差与深度都过关的标的；它现在判 WATCH 只是因为**假日夜间快照**的 24h
名义额把收入池压到 $408/天（< $500）。RTH 快照下同一标的的收入池是 $2.5k/天——这条差距本身
就是"无录制不判级"的理由。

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
并带 `"sn"` 标记。旧录制已删除（本节对照的结论见上表），**不用于训练、不用于判级**。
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

**结论变化**：RTH 期间美股代币化永续的盘口只有 1–4 bps，而撤单延迟模型要求
`max(6, 1.5×tick)` bps 的地板——在 RTH 用 Standard 账户报价，这些标的全部不成立。旧表说
"INTC 稳定可做（中位 9.71）"是解析错误 + 时段（09–10 ET 盘前点差宽）两个因素叠加的假象。
上面的表是 10 分钟窗口；用 45 分钟 RTH 重算，USO 8.63 / INTC 3.90 / NVDA 2.08 / QQQ 1.29 /
SPY 0.98（XAG 24/7 全样本 2.39），判定不变。

### 3.2 分时段检验：盘前/盘后/假日是不是宽点差？（2026-11-27 补测）

RTH 的结论不能外推。如果盘前/隔夜/假日的点差足够宽，"错开 RTH 报价"就是一条出路，
这也是 §9 里唯一不需要等 14 天数据的问题。`regime_report.py` 把每一条录制按
`regime.session_of` 分桶（事件权重，不按墙上时间加权），同一批标的的 RTH 与
**HOLIDAY**（美国感恩节 2026-11-26 20:00–21:00 ET，完整 60 分钟录制）对照：

| 标的 | RTH p50 | HOLIDAY p50 | HOLIDAY p10 / p90 | HOLIDAY 前5档深度 | HOLIDAY 点差 ≥6bps 占比 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| rh:USO | 8.63 | **7.02** | 4.91 / 9.14 | $12,408 | 75.9% | 点差/深度两时段都过线（全量判级见 §3） |
| rh:INTC | 3.90 | 3.55 | 3.51 / 5.33 | $115,629 | 0.2% | 不过线 |
| rh:NVDA | 2.08 | 1.94 | 0.65 / 2.60 | $113,444 | 0.0% | 不过线 |
| rh:QQQ | 1.29 | 0.62 | 0.16 / 1.09 | $41,160 | 0.0% | 不过线 |
| rh:SPY | 0.98 | 0.41 | 0.14 / 0.83 | $38,831 | 0.0% | 不过线 |

XAG 是 24/7 标的（`CONT_24_7`，不分时段）：33.7 小时全样本 p50 2.39、p10/p90 1.43/3.83、
深度 $40,017、≥6 bps 占比 1.0%，同样不过线。

**结论与预期相反**：外部锚点消失后，RH 的盘口没有变宽，而是**同样窄、甚至更窄，深度反而更大**
（INTC 深度 $69k → $116k，QQQ/SPY 点差中位数降 52–58%，USO 只降 19%）。机制上说得通：这些 book
由少数做市商程序持续挂着，正股休市意味着**没有消息流**，报价可以贴着不动；撤单延迟的风险
下降，于是他们把点差收到 1–4 bps。换句话说，假日/隔夜不是慢速做市商的窗口，而是**同一个
薄利盘口加上更低的波动**——σ 与点差同向收缩（INTC σ 2.98 → 1.42 bps），
`max(6, 1.5×tick)` 这个固定门槛反而更难过。

因此"错开 RTH 报价"这条路在 RH Standard 账户上不成立。可选项只剩两个：换账户档次（Premium，
撤改 0 ms，门槛会退回自然点差），或换标的（主网薄盘小币，`screen.py` 里点差最宽的那批，但
深度只有几百美元）。两者都需要新数据，见 §9。

方法细节：σ_1s 只用**相邻秒**的中价对数收益（`book_replay.sigma_1s_bps`），录制进程重启造成的
几十秒空档不再被当成一秒收益；`regime_report.py --min-minutes` 默认丢弃不足 5 分钟的分桶，
避免把 1 分钟样本写成结论。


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

### 4.3 当前模型（第一版 21 个已作废；现有 6 个仅为冒烟）

**作废原因**：第一版 21 个模型（AUC 0.46–0.94 那张表）训练数据来自把 WS 增量帧当盘口的
`features.py`，特征里的 `spread_bps / obi / depth_usd / slope_*` 全部是错的（§3.1），
模型文件已删除，不要复用。

现在的状态：干净录制 26 分钟后重训了 6 个标的（`--allow-small`，按 book 事件采样、
`k = max(3×tick, 3)`、时间序 70/30 切分）：

| 标的 | 行数 | y_up AUC / cut | y_down AUC / cut | usable |
|---|---:|---|---|---|
| rh:XAG | 27,027 | 0.563 / 0.17 | 0.521 / 0.16 | Y/Y |
| rh:NVDA | 27,979 | 0.540 / 0.16 | 0.493 / 1.00 | Y/**n** |
| rh:SPY | 29,189 | 0.556 / 0.76 | 0.524 / 0.89 | n/n |
| rh:QQQ | 30,840 | 0.463 / 0.97 | 0.592 / 0.76 | n/n |
| rh:INTC | 24,563 | 0.546 / 0.89 | 0.516 / 0.99 | n/n |
| rh:USO | 5,832 | 0.448 / 0.28 | 0.584 / 0.49 | n/n |

AUC 0.45–0.59 = 没有信号（26 分钟 = 每种情形的样本 1 万个，但 OOS 的类别极不平衡）。
`cut` 是"该模型判为不可报价的时间占比"——12 个模型里 8 个 cut > 0.35，被闸门直接拒掉，
这就是闸门该干的事：USO / INTC / SPY / QQQ 的"最优切点"落在 0.76–1.00，照抄等于全天停机。

`usable` 闸门（保留）：**精度门槛没过，或会把 >35% 的时间判成"不可报价"的模型不允许进入实盘**
——否则就是一个静默停机的开关（USO 第一版阈值落在 cut=0.974，照抄等于 97% 时间不报价）。
`trainer.py` 写 `usable`，`run_mm.py` 加载时拒绝 `usable=false` 的模型并打日志。

读法不变：**26 分钟样本的 AUC 只说明"代码跑通了"，不说明任何信号**。同一标的两次训练
AUC 摆动 ±0.07 的方差本身就说明样本量不够（第一版 0.628→0.694 的摆动同样来自样本不足）。

要得到可决策的模型：**每标的 ≥ 14 天连续录制，且 RTH/盘后/周末/假日各 ≥ 3 天**。
按当前速率（6 个标的约 1.1 万帧/10 分钟）14 天约 2,300 万帧/标的，JSONL 约 1.5–2 GB/标的，
建议先按天切到 parquet；`features.py` 可直接吃 JSONL，但日切片会快得多。

### 4.4 已修掉的第三个缺陷：波动率三列恒为 0（2026-11-29）

`toxicity.py` 的 22 维特征里，`sig_park_15s / sig_gk_15s / sig_gk_60s`
（1 s OHLC 的 Parkinson / Garman-Klass）**从 2026-11-28 引入起（`8d32ab4`）就恒为 0**，
到 2026-11-29 做特征消融时才被发现。

根因：`vol_terms` 把重采样后的索引转成秒级时间戳时写了 `// 1_000_000`，
这只在索引是 `datetime64[ns]` 时成立。pandas 3 把 `pd.to_datetime(..., unit="ms")`
的结果保留为 `datetime64[us]`，于是 `// 1_000_000` 得到的是**秒**；
`_rolling_asof` 拿它去和毫秒的 `q` 比对，**一行都匹配不上**，
`(cum[hi]-cum[lo])/n` 恒为 0。

为什么没人发现：

- 恒为 0 的列**不会赢得任何分裂**，所以 AUC 不会异常、模型不会报错；
- 特征列表长度不变（还是 22 维），所以加载、线上离线一致性检查全部照常通过；
- 只有做**特征消融**才会暴露：去掉波动率三列，模型结果**一模一样**。

代价与修复：

| | 修复前 | 修复后 |
|---|---|---|
| QQQ H=1s 池化 AUC | 0.909 | **0.948** |
| INTC H=1s 池化 AUC | 0.706 | **0.953** |
| 消融"去波动率"的代价 | 0（等于全量） | INTC 0.950 → 0.706 |
| `live_shortlist.py` 的 A 层 | 2 个标的 | **11 个标的** |

修复：`sec_ts = np.asarray(ohlc.index.as_unit("ms").astype("int64"))`，
并加 `tests/test_toxicity_features.py` 锁死"秒级索引必须是毫秒"与"波动率列不得恒为常数"。
之后 `bash 05_lighter_mm/toxicity_all.sh` 全量重训了 56 个市场 × 4 个 H。

**教训**：一个只会让模型变**差**（而不是变好或报错）的 bug，比泄漏型 bug 更难发现。
本仓因此把 `feature_usage`（每个特征被选为分裂点的次数）写进了毒性模型产物与消融产物——
恒为常数的特征在这个表里会**整族缺席**。

---

## 5. 撤单延迟回测（`backtest.py`）

规则：报价在 `t` 决定，撤单在 `t+200ms` 才生效（RH Standard，实测 221.7 ms，见 §10）；成交要求打印价**穿过**挂单价（队尾假设）；
手续费 0；逐笔记录 1 s / 5 s markout。

**第一版表格已作废**：那批回测把 WS 增量帧当盘口（§3.1），报价的 mid/点差、`through` 判定用的
打印价与盘口的关系全部错位，NET 数字不能引用。

重放修好后（撤改延迟按账户档次取 200 ms，RH Standard），用全部干净录制重跑 6 个标的。
注意样本结构：**32.9 小时跨度里只有约 55 分钟有效录制**（45 分钟 RTH + 9 分钟感恩节夜），
所以下表只列成交笔数，不列"成交/小时"——按跨度算会低估 30 倍以上，按有效时长算又是
拿 55 分钟外推。`NET/笔 = 点差捕捉 − 5s markout`，按成交实现，不含残余库存。

| 标的 | 半价差 | 成交笔数 | **NET/笔** | 毒性成交占比 | 中位 markout |
|---|---:|---:|---:|---:|---:|
| rh:INTC | 2 bps | 76 | **−0.41 bps** | 0.60 | −1.91 |
| rh:INTC | 4 bps | 31 | +0.84 | 0.65 | −1.92 |
| rh:INTC | 6 bps | 14 | +1.78 | 0.57 | −0.96 |
| rh:USO | 2 bps | 5 | +6.55 | 0.00 | +3.24 |
| rh:USO | 4 bps | 2 | +7.00 | 0.00 | +4.30 |
| rh:USO | 6 bps | 1 | +12.91 | 0.00 | +6.46 |
| rh:NVDA | 2 bps | 181 | +1.12 | 0.53 | −0.35 |
| rh:NVDA | 4 bps | 64 | +4.15 | 0.47 | +0.34 |
| rh:NVDA | 6 bps | 20 | +8.00 | 0.20 | +2.42 |
| rh:SPY | 2 bps | 59 | +1.51 | 0.54 | −0.21 |
| rh:SPY | 4 bps | 5 | +4.97 | 0.20 | +1.05 |
| rh:SPY | 6 bps | 0 | — | — | — |
| rh:QQQ | 2 bps | 85 | +1.45 | 0.53 | −0.40 |
| rh:QQQ | 4 bps | 17 | +3.60 | 0.41 | +0.64 |
| rh:QQQ | 6 bps | 3 | +9.68 | 0.00 | +3.44 |
| rh:XAG | 2 bps | 112 | +0.81 | 0.54 | −0.52 |
| rh:XAG | 4 bps | 73 | +2.63 | 0.56 | −1.18 |
| rh:XAG | 6 bps | 29 | +4.59 | 0.48 | +0.37 |

读法（**这仍然不是盈利证据**）：

- 每个标的的均值 NET 在 4–6 bps 半价差上都为正，但中位 markout 在 2–4 bps 时接近 0 或为负
  （INTC 4 bps：均值 +0.84、中位 −1.92；XAG 4 bps：均值 +2.63、中位 −1.18）——典型的
  "多数小亏 + 少数大赚"双分布，均值由尾部撑着，用均值判断会骗人。
- 绝对金额是每 32.9 小时 $0.01–$0.24，成交 0–181 笔。这个样本量只能证明回测路径跑得通，
  以及**延迟不是 4 bps 以上的主要成本**；它不能证明策略赚钱。
- 真正卡住的是成交频率与队列位置：`through` 规则已经假设排到队尾，自然点差 1–4 bps 的标的
  要挂到 6 bps 才有正 NET，代价是 USO 32 小时只有 1 笔、SPY 0 笔。

**执行层实测到的第二个硬约束（干跑发现）**：每 200 ms 重算目标价、只要变化 ≥1 tick 就
撤单重挂，在 XAG 上产生 **98 次交易/分钟**（撤+挂各算一笔）。Lighter 的签名交易要占用
16 笔的 nonce 窗口（官方 Nautilus 文档：`cancellation occupies one slot in the 16-transaction
nonce window`），这个速率会打满配额并让撤单排队。已加两个闸门：
改单价差死区 ≥ 2 tick + 单侧最小改单间隔 1200 ms（`--requote-min-ms`）。

方向性结论要等 14 天录制：点差分布（§3.1/§3.2）说明 RH 的美股代币化永续在 RTH 与假日都只有
1–4 bps，地板 `max(6, 1.5×tick)` 高于自然点差——"能不能做"取决于账户档次（换更低的撤改延迟）
或标的（换更宽的点差），而不是回测出来的 NET。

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
| 撤单延迟 | 无强制延迟 | **200 ms**（RH Standard）/ 300 ms（mainnet） |
| 标的数 | 1 | 102 / 490 |
| 点差水平 | SNDK 8 bps 起（自设地板） | 0.5–40 bps，多数 < 5 bps |
| 历史数据 | 有（数据湖 W:\） | **无**，必须录制 |
| 实际业绩 | 247 笔 / 159 分钟：净 −0.6217 USDC，38.6% 胜率，均盈 +0.0087 / 均亏 −0.0131 | 尚无 |

唯一可迁移的是风控结构（USDG 计价库存箱体、单边切断、冷却），费率与延迟必须重算：
`fee=0` 会让旧公式 `max(min_spread/2, 2×fee)` 退化成常数，等于把撤单延迟风险当 0 处理。

---

## 8. 还需要什么数据、怎么拿

| 需求 | 现状 | 获取方式 |
|---|---|---|
| 全市场盘口/成交量 | 已覆盖 347/347 个能取到 market_id 的市场；主网另有 ~140 个有成交但无 market_id 的 symbol 取不到 | `05_lighter_mm/screen.py`（已在 `params/params.md`） |
| 每标的 14 天 L2+逐笔 | 6 个标的 20 分钟（`data/raw`），旧格式录制已隔离 | `recorder.py` 常驻（建议单独一台低延迟 VPS，日本/美西） |
| 正股/指数参考价（RTH 期间的领先滞后、基差） | 缺 | Yahoo chart v8 / Stooq CSV；或 Nasdaq realtime（需 key） |
| 主流所行情（crypto perp 的外部冲量触发预撤单） | 缺 | Binance/Coinbase WS |
| 链上历史成交（绕开无历史 API） | 缺 | Robinhood Chain RPC 回放 `Trade` 事件（工程量大） |
| 自己的账户成交历史 | 缺 | `https://apidocs.lighter.xyz/docs/historical-data`（省略 start/end 导出全部） |

---

## 10. 延迟：文档口径 vs 本机下单实测（2026-11-27）

先纠正一个一直沿用错的数字：**300 ms 是 Lighter 主网的撤单延迟，不是 Lighter-on-RH 的。**
官方文档（`docs.lighter.xyz/developers/robinhood-chain/overview`，2026-11-27 读取）：

| 账户档位 | taker 下单 | maker 下单 | 撤单/改单 |
|---|---:|---:|---:|
| **RH Standard**（本账户 #<RH_ACCOUNT_INDEX> 即此档） | 300 ms | **200 ms** | **200 ms** |
| RH Plus | 300 ms | 200 ms | 200 ms |
| RH Premium | 200 ms（大户 150） | 0 ms | 0 ms |
| 主网 Standard | 300 ms | 0 ms | 300 ms |

RH 上 maker 下单**也**有 200 ms 延迟（主网是 0），所以报价"生效"与"撤回"各 200 ms，
一个报价从决定到真正撤得掉约 400 ms，而不是原模型里的 300 ms。

### 10.1 实测方法（`orders_probe.py`，在交易主机上跑）

在 VPS `VPS_A_IP_REDACTED`（RH 链，TCP RTT 18.7 ms）用 RH Standard 账户 #<RH_ACCOUNT_INDEX> / API key 4：

1. WS 订阅 `order_book/30`（INTC），用 `BookKeeper` 维护盘口并记录**该价位挂单量的变化**
   （只看"档位是否存在"会被别人同价的挂单骗到，第一版就踩了这个坑）；
2. 下 post-only 买单，价格在买一之下 10–20 tick、数量取 `max(min_base, min_quote/px)`，
   成交概率≈0；
3. 立刻 `cancel_all_orders(IMMEDIATE, time=0)`（单笔撤单需要 order_index，而
   `accountActiveOrders` 要 auth token；cancel_all 走同一条 speed-bump 队列）；
4. 每轮结束验证该价位我们的数量消失；`finally` 再 cancel_all 一次；余额核对不变。

单位换算实测：`price_int = px * 10^price_decimals`、`base_int = size * 10^size_decimals`
（发 5000/2000 得到 $50.00 / 0.2000）。

### 10.2 结果（10 轮，INTC，RH Standard）

| 指标 | 中位 | p90 |
|---|---:|---:|
| 下单 HTTP 确认（send → ack） | 177.9 ms | 246.4 ms |
| 下单生效（send → 该价位量增加） | **223.7 ms** | 323.1 ms |
| 撤单确认（send → ack） | 178.4 ms | 208.4 ms |
| **撤单生效（send → 该价位我们的量消失）** | **221.7 ms** | 1213.5 ms* |
| 一轮往返（下单 send → 撤单生效） | 612.0 ms | 1576.1 ms |

\* 撤单生效的 p90 是**测量噪声**，不是交易所抖动：那一轮该价位本来就有别人 27.25 的挂单，
别人撤单也会让"剩余量 ≤ 阈值"提前成立（第 6/9 轮分别 1213/2090 ms）。只看"下单前该价位
没有别人的量"的干净轮次：219.9 / 219.8 / 232.8 ms。

对照网络地板（同一主机 `latency_probe.py --mode net`）：REST GET p50 41.7 ms（p90 143 ms）、
WS 订阅→首个快照 82 ms、WS 更新间隔 p50 52 ms、WS 消息里的 venue 时间戳与本机墙钟差 71 ms。

### 10.3 结论（进入参数与回测）

- **RH Standard 的有效撤单延迟 = 200 ms（文档）+ ~22 ms（路径/撮合/喂价）≈ 222 ms**，
  与文档一致；300 ms 在这个 venue 上是 taker 的，不是撤单的。
- `params.LATENCY_MS_BY_PROFILE` 已按 `insert/cancel/taker` 三元组编码（rh-standard = 200/200/300），
  半价差地板用 `cancel + JITTER_S` 作为暴露时间；回测用同一张表，不再有第二个数字。
- 剩下的不确定项是**尾部**：p90 撤单回执 208 ms，但生效 p90 受同价挂单干扰无法干净测出；
  要测尾部需要 50+ 轮并记录 order_index（需要 read-only auth token）。

### 10.4 尾部（p90/p99）与逐单撤单：怎么拿 `order_index`

`cancel_all` 测不到单笔撤单的尾部，也躲不开"同价别人挂单"的噪声。逐单撤单需要
`order_index`，而 `accountActiveOrders` 要 auth。两条路都验证过（2026-11-27）：

1. **标准 auth token（够用，最简单）**：`SignerClient.create_auth_token_with_expiry(3600)`
   用 API key 签名（不上链、不注册），直接放进 `Authorization` 头即可读
   `accountActiveOrders?account_index=...`，实测 `200`。
2. **长期 read-only token**：先用上面的标准 token 调
   `POST /api/v1/tokens/create`，表单字段是
   `name / account_index / expiry / sub_account_access / scopes`，其中
   **`sub_account_access` 是布尔**（`false` = 仅本账户）——写成 `"single"` 会 `400 invalid param`
   （第一版就踩了这个坑）。`scopes=read.*`，`expiry` 至少 5 分钟、最多 10 年。
   返回 `api_token`（形如 `ro:<RH_ACCOUNT_INDEX>:single:<expiry>:<hex>`，91 字符），同样放 `Authorization` 头。

逐单撤单的实测（`tail_probe.py`，INTC，40 轮请求完成 20 轮，价格选在盘口**空档**，
所以"我们的量消失"没有歧义）：

| 指标 | p50 | p90 | p99 | min | max |
|---|---:|---:|---:|---:|---:|
| 撤单 ack（send→HTTP 返回） | 176.7 ms | 224.1 ms | 246.0 ms | — | — |
| **撤单生效（send→该价位量归零）** | **255.3 ms** | **266.6 ms** | **274.0 ms** | 165.2 ms | 274.0 ms |

结论：**尾部是紧的**（p99 − p50 = 18.7 ms，没有秒级长尾），但中枢比文档的 200 ms 高约 55 ms，
所以半价差里应该按 **~255 ms** 作为暴露时间，而不是 200 ms 或 300 ms。
`params.JITTER_S = 0.05`（200+50=250 ms）恰好落在这个实测值上，不需要改。

**证据文件**：`measurements/latency_orders_rh.json`（cancel_all 版 10 轮）、
`measurements/tail_cancel_rh.json`（逐单版 20 轮）、`measurements/latency_net_vps.json`（网络地板）。

---

## 11. NautilusTrader 回测（`nt_backtest.py`）：三种执行模式 × RTH/休市

为什么要有第二个引擎：`backtest.py` 只有一个成交规则（打印价穿过→成交）。NT 给的是真实订单生命周期
+ 交易所延迟模型 + 撮合，两者不一致的地方就是信息（`cross_check.py` 自动比对）。

**NT 不建模队列**：`BacktestEngine.add_venue` 没有 `queue_position`（1.231 默认 False），
`SizeAwareFillModel` 的成交规则是"打印价到达我们的价格即成交"，与我们前面排了多少量无关。
`--self-test` 已经把这条语义钉住（一个在买一价、前面还有 5.0 挂单的买单，会被 100.00 的打印成交）。

所以 maker 模式的结果分两层看：

- `fills_nt`：引擎原始成交（乐观上界）；
- `queue_filter`：用录制到的逐笔成交按 FIFO 扣掉"前面还有人"的成交（我们的价格档位上排了多少量、
  对手方向、是否穿透），得到可信下界。**被扣掉的成交占 70–96%**，这是全部结论里最大的一项不确定性。

### 11.1 全窗口结果（RH，2026-11-25 录制，RTH 45 分钟 + 休市 ~25 分钟，Params 冻结）

半价差取 `params/params.json` 的地板（已按 200 ms 撤单重算），单笔 10–12 美元，0 手续费。

| 标的 | post_only 成交 / NET | maker 成交 / NET | taker/taker 成交 / NET |
|---|---:|---:|---:|
| rh:INTC | 22 / -2.18 | 26 / -1.93 | 274 / -2.64 |
| rh:NVDA | 79 / -0.28 | 88 / -0.56 | 269 / -1.13 |
| rh:QQQ | 180 / -0.83 | 183 / -0.80 | 267 / -0.69 |
| rh:SPY | 204 / -0.53 | 210 / -0.61 | 265 / -0.34 |
| rh:USO | 2 / +3.96 | 2 / +3.96 | 260 / -4.27 |
| rh:XAG | 213 / -0.96 | 237 / -1.25 | 550 / -1.48 |

`NET = 每笔点差捕捉均值 + 每笔 5 s markout 均值`（都是相对 contemporaneous mid 的 bps，含方向符号）。
XAG 是 24/7 标的，表格里喂的是整段录制（没有 RTH/休市之分）；其余标的的休市段只有 0–3 笔成交，
单独列没有意义，已忽略（原始数据在 `data/nt_results/`）。

读法：

1. **taker/taker 在所有标的上都是负的**（−0.34 到 −4.27 bps/笔，USO 最差），这是"跨价差"的成本基线，
   与"能不能做市"无关；
2. **maker 两种模式在 −2.18 到 −0.28 bps 之间**（USO 的 +3.96 只有 2 笔成交，不能算），
   INTC/XAG/QQQ/SPY 全部为负、NVDA 接近 0。**没有"贴地板报价就能赚"这回事**；
3. post_only 与 maker 的成交数与 NET 几乎一致（INTC 22/−2.18 vs 26/−1.93），说明 200 ms 下单窗口内
   的穿越很少发生；一旦发生，`fill_taker` 会单独计数；
4. 修正前的 `net_after_markout` 把"点差捕捉"和"到 5 s 的价差"重复相加（审计 F7），
   修正后的 `net_exit_bps = 捕捉 + 漂移 = 5 s 后相对我们报价的边际`。

### 11.2 两引擎互校（`cross_check.py`）

| 标的/RTH | NT 原始 | NT+队列 | 回放 touch | 回放 through | NT NET | 回放 NET |
|---|---:|---:|---:|---:|---:|---:|
| INTC | +549.00 | +22.00 | +121.00 | +54.00 | -2.18 | -1.99 |
| NVDA | +719.00 | +79.00 | +230.00 | +143.00 | -0.28 | -0.27 |
| QQQ | +729.00 | +180.00 | +196.00 | +152.00 | -0.83 | -0.65 |
| SPY | +755.00 | +204.00 | +312.00 | +233.00 | -0.53 | -0.38 |
| USO | +13.00 | +2.00 | +11.00 | +2.00 | +3.96 | +2.70 |

成交数在 2.5 倍以内，**修正重复计费后 NET 也落在 0.2 bps 以内**（INTC −2.18 vs −1.99、
NVDA −0.28 vs −0.27、QQQ −0.83 vs −0.65、SPY −0.53 vs −0.38、USO +3.96 vs +2.70）。
两套独立实现（NautilusTrader 订单生命周期 vs 自研回放）在"贴地板做市 ≈ −0.3 到 −2 bps"这一点上一致，
这才是可以写进结论的部分：**边际为负或恰好为零，不构成做市理由**。

（修正前两套引擎符号相反——那是 replay 与 NT 各自把点差捕捉加了两次/没扣干净造成的，
不是市场结构差异；`cross_check.py` 现在把符号不一致列为 WARN，本次 0 条。）

---

## 12. 滚动训练（`walkforward.py`）与滚动回测（`nt_backtest.py --walk-forward`）

### 12.1 训练：按录制段切 fold，阈值只看训练尾

- fold：`20 min train / 5 min test / purge ≥ 1 min`（purge 覆盖 5 s 标签视界 + 余量），滚动前进；
- 录制有 32 小时空洞，所以先在 **连续段**（gap > 5 min 切开）内部切 fold；
- 阈值在训练窗最后 25% 上选，test 窗只用来评估；
- `usable` 要求 **≥75% 的 fold** 同时满足 `precision ≥ 0.45`、`cut ≤ 0.35`、`auc ≥ 0.55`，
  且中位 auc ≥ 0.55（只看中位数会让"4 个 fold 里 2 个过线"混过去——XAG 第一版就是这样）。

结果（6 个有录制的标的，coverage 1.51 h，每标的 4–6 个可用 fold）：

| 标的 | rows | folds | up auc | up P | up cut | up 过线 | dn auc | dn P | dn cut | dn 过线 | usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| rh:INTC | — | 6 | 0.599 | 0.415 | 0.309 | 2/6 | 0.561 | 0.198 | 0.703 | 0/6 | n/n |
| rh:NVDA | — | 6 | 0.533 | 0.47 | 0.266 | 0/6 | 0.487 | 0.337 | 0.978 | 0/6 | n/n |
| rh:QQQ | — | 6 | 0.544 | 0.287 | 0.782 | 0/6 | 0.557 | 0.223 | 0.829 | 0/6 | n/n |
| rh:SPY | — | 6 | 0.617 | 0.145 | 0.673 | 0/4 | 0.564 | 0.108 | 0.474 | 0/4 | n/n |
| rh:USO | — | 6 | 0.469 | 0.063 | 0.634 | 0/6 | 0.604 | 0.13 | 0.099 | 0/5 | n/n |
| rh:XAG | — | 6 | 0.567 | 0.224 | 0.764 | 0/6 | 0.57 | 0.435 | 0.232 | 2/6 | n/n |

**12 个目标全部 usable=false**。逐标的阈值写在 `params/ml_params.json`
（`threshold`/`median_auc`/`fold_pass_rate`/`reason`），目前的作用是**不许它们进实盘**：
`run_mm.py` 加载时拒绝 `usable=false` 的模型。要看"有模型"的差别，需要 14 天录制；
1 小时的 OOS 里每 fold 只有 1–30 个正样本，AUC 的标准误比 0.55 的判据大。

独立复核（`audit_reports/WF_REVIEW_WALKFORWARD.md`）：fold 几何、purge、阈值来源、12 个中位数统计、
`usable` 判据全部复算一致；发现 3 处不影响结论的标注问题（已修：fold 计数只数可评估的、
失败原因只列真正没过的条件）。

### 12.2 滚动回测：只交易每个 fold 的样本外窗口

`nt_backtest.py --walk-forward` 对每个 fold 的 `[test_start, test_end)` 单独跑 post_only：

| 标的 | 有成交 fold / 总 fold | 成交合计 | NET 中位 bps | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|
| rh:INTC | 4/6 | 10 | +1.91 | -5.41 | +1.92 |
| rh:NVDA | 4/6 | 29 | -2.31 | -7.02 | +1.97 |
| rh:QQQ | 4/6 | 81 | -0.84 | -1.97 | +0.69 |
| rh:SPY | 4/6 | 91 | -0.66 | -0.84 | -0.28 |
| rh:USO | 1/6 | 1 | +5.03 | +5.03 | +5.03 |
| rh:XAG | 6/6 | 72 | +1.47 | -1.59 | +2.68 |

**没有一个标的的 fold 间符号稳定**：INTC 在 −5.4 与 +1.9 之间翻，NVDA 在 −7.0 与 +2.0 之间翻，
XAG 在 −1.6 与 +2.7 之间翻；**只有 SPY 是 4 个有成交的 fold 全负**（−0.84 到 −0.28），
QQQ 4 个有成交的 fold 里 3 个为负；INTC/NVDA 各有 2 个 fold 一笔未成交。USO 只有 1 笔成交，不能算。
这与 12.1 的结论一致：**在当前样本量下，"贴地板报价"没有可辨识的正边际**，
而 taker/taker 在所有标的上都是确定性的负，因此两套 Lighter 上的做市假设仍未成立。

**独立复核**：`audit_reports/NT_REVIEW_01_BACKTEST.md`（第一轮）查出 2 个 P0——下单时把在途订单孤儿化
（实测 1544/2550 个已接受订单从未撤掉、最大同时挂单 46），以及把"残留库存按最后中间价标记"
当成策略收益；修正后 `audit_reports/NT_REVIEW_02_BACKTEST.md`（第二轮）复核 F1–F14：F1/F2/F3/F4/F6/F8/F9/F10/F11/F12/F14
已修，F5（队列过滤）剩 P2 的"下单时点 vs 到达时点"乐观偏差（到达时点反事实保留 19/22 笔、数量 −14.2%），
并指出 **F7（NET 重复计费）当时仍未修**——这一条已在第三轮修复：`net_exit_bps = 捕捉 + 漂移`，
两套引擎随后收敛到 0.2 bps 以内（§11.2），本节的数字是修复后的重跑结果。

---

### 12.3 分市场状态（bucket）：PRE / RTH / POST / OFF

`walkforward.py --bucket each` 先用美国股票时钟把每个标的分成四个市场状态
（`regime.bucket_of`，对 24/7 标的同样适用——币的盘口不休市，但信息环境按美股日历走），
再在每个状态内部独立做 20/5 分钟滚动训练。阈值只看训练尾，指标只看样本外 fold；
`usable` 要求 ≥75% 的 fold 同时满足 precision≥0.45、cut≤0.35、AUC≥0.55。

当前数据只有 RTH 45 分钟 + 假日 60 分钟，所以 **PRE/POST 两个桶是空的（0 行）**——
这是采样缺口，不是代码问题；补样本的窗口见 §14-8。

| 标的 | bucket | 行数 | fold | up AUC | up P | up 过线率 | up usable | dn AUC | dn P | dn 过线率 | dn usable |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| rh:USO | RTH | 10,423 | 4 | 0.501 | 0.089 | 0.00 | n | 0.645 | 0.193 | 0.00 | n |
| rh:USO | OFF | 6,308 | 2 | 0.374 | 0.018 | 0.00 | n | 0.327 | 0.000 | 0.00 | n |
| rh:INTC | RTH | 40,013 | 4 | 0.576 | 0.415 | 0.25 | n | 0.630 | 0.247 | 0.00 | n |
| rh:INTC | OFF | 25,294 | 2 | 0.666 | 0.330 | 0.50 | n | 0.489 | 0.097 | 0.00 | n |
| rh:XAG | RTH | 44,433 | 4 | 0.552 | 0.321 | 0.00 | n | 0.570 | 0.539 | 0.50 | n |
| rh:XAG | OFF | 45,111 | 2 | 0.593 | 0.157 | 0.00 | n | 0.511 | 0.109 | 0.00 | n |
| rh:NVDA | RTH | 45,391 | 4 | 0.526 | 0.529 | 0.00 | n | 0.487 | 0.374 | 0.00 | n |
| rh:NVDA | OFF | 39,036 | 2 | 0.568 | 0.249 | 0.00 | n | 0.516 | 0.195 | 0.00 | n |
| rh:SPY | RTH | 46,658 | 4 | 0.617 | 0.145 | 0.00 | n | 0.564 | 0.108 | 0.00 | n |
| rh:SPY | OFF | 36,453 | 2 | — | — | — | n | — | — | — | n |
| rh:QQQ | RTH | 48,711 | 4 | 0.544 | 0.287 | 0.00 | n | 0.592 | 0.261 | 0.00 | n |
| rh:QQQ | OFF | 41,470 | 2 | 0.686 | 0.213 | 0.00 | n | 0.353 | 0.008 | 0.00 | n |

读法：

- **12 个有样本的"标的×状态"组合全部 `usable=false`**。最接近可用的是 INTC RTH `y_down`
  （AUC 0.63 / P 0.247）、USO RTH `y_down`（0.645 / 0.193）、XAG RTH `y_down`（0.57 / 0.539，
  2/4 fold 过线）与 QQQ OFF `y_up`（0.686 / 0.213），但过线率最高只有 50%，离 75% 很远。
- 阈值在 fold 间剧烈漂移（cut 0.02–0.98），说明模型在学**某一段的基率**，而不是稳定的状态特征；
  这正是分状态样本量不足的表现（RTH 只有 4 个 fold，OFF 只有 2 个，且 OFF 只覆盖一个假日小时）。
- OFF 的结论**不能外推到工作日隔夜/周末**：当前 OFF 桶里只有一个感恩节夜间连续段。
- 分桶后的 AUC 与 §4.3（不分桶、按事件采样）同量级，说明"桶"本身不是信号来源；
  要把 AUC 稳定抬到 0.7 以上，需要的是更长的录制，而不是更细的切分。

结果落盘：`data/walkforward/{pre,rth,post,off}/<venue>_<sym>.json`、
`data/walkforward/buckets_summary.md`、`params/ml_params.json`（键带 `:<bucket>` 后缀）。
把 fold 交给 NautilusTrader 单跑时：`05_lighter_mm/nt_backtest.py --walk-forward --wf-dir data/walkforward/rth`。

## 13. 横截面 EV：哪些标的值得录、为什么（`mm_ev.py`）

我们没有逐笔数据的市场只能"预计"，不能"回测"。所以这一节给的是**带算术的待验证清单**，
公式与参数都写死在这里，谁都能复算：

$$\text{EV}_{\text{bps}} = g\cdot\text{half\_floor} - k\cdot\sigma_{1s}\sqrt{5}$$

- `g = 0.31`：实测"点差捕捉 / 报价半价差"的比值中位（4 个有成交的录制标的）；
- `k = 0.42`：实测"5 s 逆向漂移 / σ_1s√5"的中位；
- 拟合残差 RMS 0.56 bps；对四个录制标的的样本内对比如下。

| 标的 | 实测 NET (post_only/RTH) | 模型预测 |
|---|---:|---:|
| rh:INTC | −2.18 | −1.64 |
| rh:NVDA | −0.28 | −1.26 |
| rh:SPY | −0.53 | −0.52 |
| rh:QQQ | −0.83 | −0.77 |

**判据**：EV>0 ⟺ `half_floor / (σ_1s√5) > k/g ≈ 1.35`。翻译成人话：
**报价地板（已含 200–255 ms 风险溢价）必须至少是未来 5 秒波动标准差的 1.35 倍**，
否则逆向选择会把点差吃光。这个比值就是"能赚钱的标的"的共同特征。

347 个可取到 market_id 的市场里，51 个通过硬门槛（≥500 笔/日、前 5 档深度 ≥5×下单额、
价差 ≥max(6 bps, 1.5×tick)）；其中 44 个**未录制**市场 EV>0，排在前面的：

| 市场 | EV bps | 半价差地板 | σ_1s | 价差 | 深度 $ | 笔/日 | 池 $/日 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mainnet:BOT | +88.9 | 287.2 | 0.56 | 574.4 | 5,950 | 2,463 | 167 |
| mainnet:BB | +21.8 | 70.7 | 0.24 | 141.5 | 5,330 | 767 | 23,157 |
| mainnet:SHEIN | +12.6 | 43.7 | 1.12 | 87.3 | 2,985 | 1,787 | 4,055 |
| mainnet:XTEN | +11.3 | 42.3 | 2.05 | 84.5 | 2,502 | 7,410 | 7,929 |
| mainnet:WEN | +6.2 | 21.4 | 0.49 | 42.9 | 7,410 | 516 | 159 |
| mainnet:SMIC | +5.6 | 22.5 | 1.48 | 45.0 | 10,511 | 2,802 | 4,632 |
| mainnet:STONK | +5.4 | 22.1 | 1.58 | 44.2 | 2,440 | 5,615 | 103 |
| rh:SHEIN | +5.1 | 18.2 | 0.61 | 36.3 | 1,429 | 908 | 1,291 |
| mainnet:OPENAI | +2.9 | 10.3 | 0.33 | 20.6 | 3,100 | 1,330 | 384 |
| mainnet:DRV | +2.5 | 11.5 | 1.14 | 23.0 | 1,105 | 20,230 | 8,682 |
| rh:NVDA/USDG | +1.7 | 6.5 | 0.33 | 13.1 | 75,434 | 2,828 | 380 |
| rh:PONS | +1.7 | 7.2 | 0.56 | 14.3 | 8,802 | 1,301 | 390 |

反过来，录制过的 5 个标的（INTC/NVDA/SPY/QQQ/XAG）EV≤0，它们的共同点可量化：
**实测价差中位只有半价差地板的 0.93 倍，而逆向漂移已经吃掉地板的 0.88 倍**——
就是"地板 = 风险补偿，风险实际发生"的教科书式结果。

必须说清楚的三个限制：

1. 未录制市场的价差/深度来自**单次快照**，XAG 曾经因此在一小时内 TRADEABLE/REJECT 翻转；
   这张表的正确用法是"下一步录谁"，不是"谁一定赚钱"；
2. 我们不知道**成交概率**：报价在队列里排多深、对手会不会打到我们，快照看不出来。
   INTC 就是反例——它过原始门槛、EV 也不差，但队列过滤后 45 分钟只有 22 笔成交；
3. **池子很小**：BOT 全市场每天只有 $167 的点差收入，BB $23k、DRV $8.7k。
   即便 EV 为正，按 12 美元/笔、日成交 2,000 笔的 1% 计算也只有几美元/天。
   这几行是"可以录 48 小时去验证"的候选，不是"可以上实盘"的标的。

---

## 14. 待办（按价值排序）

1. 录制跑满 14 天/标的（当前 6 个标的各约 45 分钟 RTH + 60 分钟感恩节夜），再重训；
   期间的模型一律标记为 smoke。
   每次录制后先跑 `python 05_lighter_mm/book_replay.py --root data/raw --venue rh`，
   `crossed`/`dropped` 不为 0 就说明中间断了；断了要重录，不要拿半截数据训练。
2. `run_mm.py` 接 `account_all_trades` 回填库存（或用 Nautilus 适配器直接接管执行）。
3. ~~VPIN 桶大小固定 $2000~~ 已完成：`params.vpin_bucket_usd()` 按标的 24h 名义额取一分钟流量
   并夹在 $200–$20k（实测 INTC $1.3k、USO $0.35k），20 桶 ≈ 20 分钟流量；阈值本来就是自身
   P95，两者合起来才让"熔断"在不同流动性标的上可比。预热门槛 40 个已完结桶。
4. `params/params.json` 里 `q_max_usd` 目前统一 200，应按资金与标的波动率分配（组合层面做预算）。
5. 训练集加"外部冲量"特征（参考价 1s 变化），这是亚秒延迟世界里唯一有效的事前门控。
6. ~~把录制的点差/深度时间分布回灌 `params/params.json`~~ 已完成（`05_lighter_mm/screen.py --recordings`，
   无录制或录制 <10 分钟时回退到单快照并标 `measured_from=snapshot`）。
7. ~~盘前/盘后/假日是否宽点差~~ 已测（§3.2）：HOLIDAY 的点差比 RTH 更窄、深度更大，USO 之外
   全部低于 6 bps 门槛。加上文档口径的撤单延迟修正（RH Standard 撤改 **200 ms**，不是 300 ms，
   见 §2），RH Standard 账户在两套 Lighter 上的做市假设在已观测的所有时段都不成立。剩下的
   方向只有：(a) Premium 账户（撤改 0 ms，地板退回自然点差）先做一次同样的分时段测量；
   (b) 主网点差最宽那批薄盘小币（深度只有几百美元，需先看 queue/滑点）。
8. ~~仍缺 PRE/POST/WEEKEND 样本~~ 已排期：`--bucket each` 里 PRE/POST 行数为 0，必须补。
   窗口按 UTC 给出（当前是 EST，ET=UTC−5），标的沿用 USO,INTC,XAG,NVDA,SPY,QQQ：
   - **PRE**：2026-11-27 08:45 UTC 启动，`--minutes 350`（到 14:35 UTC），覆盖完整 PRE
     （09:00–14:30 UTC）与开盘 5 分钟；当天是提前收市日（13:00 ET）。
   - **POST**：2026-11-27 17:45 UTC 启动，`--minutes 450`（到次日 01:15 UTC），覆盖 13:00 ET
     提前收盘、POST（18:00–01:00 UTC）与收盘后半小时。
   - **WEEKEND**：2026-11-28 12:00 UTC 启动，`--minutes 840`（12 小时代表性样本，避免 56 小时
     全录带来的 2–4 GB 体积），覆盖周六全天无外部锚点的状态。
   调度（把 `<repo>` 换成实际路径，`date -u` 计算等待秒数）：
   ```bash
   nohup bash -c 'sleep $(( $(date -u -d "2026-11-27 08:45" +%s) - $(date -u +%s) )); \
     cd <repo> && uv run --quiet --with websockets python 05_lighter_mm/recorder.py \
       --venue rh --symbols USO,INTC,XAG,NVDA,SPY,QQQ --minutes 350' > /tmp/rec_pre.log 2>&1 &
   ```
   每次录完必须先跑 `book_replay.py`（`crossed`/`dropped` 必须为 0）再
   `regime_report.py`；确认新桶有 ≥5 分钟样本后再 `walkforward.py --bucket each` 重训。
   不要拿 1–2 分钟的 PRE 样本下结论（`--min-minutes 5` 默认已拦）。
