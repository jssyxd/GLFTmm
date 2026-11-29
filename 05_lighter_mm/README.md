# 05_lighter_mm — Lighter / Lighter-on-Robinhood 适配层、筛选、训练与回测

这是一个**可运行的**研究与执行骨架，和 `02_rwa_tokenized_equity_mm`（Hyperliquid `xyz:SNDK`）
并列，但针对两套 Lighter 部署重新做了微结构假设。它不是把旧引擎改个 URL：费率、延迟、
标的数量、盘口协议、历史数据可得性全部不同（见 §1）。

```
 Lighter REST/WS ──► recorder.py ──► data/raw/<venue>/<sym>/*.jsonl
                                            │
                                            ├──► features.py ──► data/features/*.parquet
                                            │                        │
                                            │                        └──► trainer.py ──► artifacts/<venue>/<sym>/{y_up,y_down}.txt + metrics.json
                                            │
                                            ├──► backtest.py (撤单延迟 + 逐笔 markout 归因)
                                            │
 live books ──► run_mm.py ◄── params/params.json ◄── screen.py (347 个可取到 market_id 的盘口)
                    │
                    └──► signer.py: DryRunSigner | LighterSdkSigner
```

## 1. 已实测的交易所事实（不是文档抄写）

| 事实 | 值 | 证据 |
|---|---|---|
| RH 链市场数 | **102**（29 现货 + 73 永续） | `GET https://api.rh.lighter.xyz/api/v1/markets` |
| 主网市场数 | **490** | `GET https://mainnet.zklighter.elliot.ai/api/v1/exchangeStats` |
| 标准账户费率 | maker 0 / taker 0，且 `is_*_fee_enabled=true` | `orderBookDetails` 字段 |
| 延迟（Standard） | maker 下单 200 ms / 撤改 **200 ms** / taker 300 ms；mainnet 撤改 300 ms | apidocs.lighter.xyz/docs/account-types（2026-11-27）；本仓库 `params.LATENCY_MS_BY_PROFILE` 建模，未经实测 |
| 历史 L2 / 逐笔 | **不可得**：`/api/v1/trades`、`/candles`、`/fundings`、`/export` 在本机一律 `400 invalid param`；官方 Nautilus 文档亦称 order book history *Not supported by Lighter* | 实测 + 官方文档 |
| 可用 REST | `markets`(仅 RH)、`orderBooks`、`orderBookDetails`、`orderBookOrders`、`recentTrades?limit<=100`、`exchangeStats`、`accountsByL1Address`、`apikeys` | 实测 |
| 可用 WS | `order_book/{market_id}`、`trade/{market_id}` 两个频道；`trades` 与 `market_stats` 频道不存在 | 实测 |
| **盘口帧语义** | `subscribed/order_book` = **完整盘口**（INTC 248 档买 / 627 档卖，无 0 量）；`update/order_book` = **只有变化的档位**，`size` 是该价位的**绝对值**，`size=0` 表示删除；平均 3.7 档/帧，40–110 ms/帧 | 2026-11-26 直连 WS 实测。**行不是盘口**：拿 `b[0][0]` 当买一，点差会虚高 2–4 倍（见 §1.1） |
| WS 归属 | 消息体里的 book **没有** `market_id`，只能从 `channel: "order_book:2054"` 解析 | 实测（这是原 recorder 第一版丢数据的原因） |
| 计价 | RH = USDG，主网 = USDC | 官方文档 + 盘口 |

**结论：任何"从交易所拉历史数据训练"的方案在两套 Lighter 上都不可行，必须自建录制。**

### 1.1 盘口帧 → 盘口（唯一入口 `book_replay.py`）

`recorder.py` 原样落盘 WS 帧（`"sn":1` 为订阅快照、`"sn":0` 为增量），一个字都不截断。
用户态/研究态读盘口必须走 `lighter_client.BookKeeper` 或 `book_replay.iter_books()`：

```python
from book_replay import iter_books
for book in iter_books(book_replay.book_files("data/raw", "rh", "INTC")):
    bb, ba = book["b"][0][0], book["a"][0][0]     # 这里是真正的买一/卖一
```

合并规则与失效边界：

| 情况 | 处理 |
|---|---|
| `sn=1`（订阅/重连快照） | 整本替换 |
| `sn=0` 且该价位 `size>0` | 覆盖该价位数量 |
| `sn=0` 且 `size=0` | 删除该价位 |
| 还没有快照就来的增量 | 丢弃（无法知道基准盘口） |
| 合并后买一 > 卖一 | 说明中间丢了更新（旧格式文件在录制进程重启处必然发生），该标的判废，一直丢到下一个快照 |

第一条规则就是之前那批数据的问题根源：旧 recorder 把每帧**截断到 20 档再当整本写盘**，
于是增量行的 `b[0]` 只是"变化档位里最高的那个"，用它算点差会把 INTC 的 3.98 bps 记成 7.96 bps。
旧格式录制已删除（`data/` 不入库），不再用于对照、训练或判级。

## 2. 与 NautilusTrader 官方适配器的关系（重要）

官方适配器**已经存在且为 stable**，两套部署都覆盖：

- 文档：https://nautilustrader.io/docs/latest/integrations/lighter/
- venue / ClientId：`LIGHTER`（主网，签名域 chain ID 304）与 `LIGHTER_ROBINHOOD`（RH 链，466324）
- 组件：`LighterRawHttpClient` / `LighterHttpClient` / `LighterWebSocketClient` /
  `LighterDataClient` / `LighterExecutionClient` + 两个 factory；Rust crate `nautilus-lighter`，
  签名在 Rust 侧（Schnorr over ECgFp5），无 Python 私钥往返
- 品种符号：`SNDK-PERP.LIGHTER_ROBINHOOD`、`SNDK/USDG-SPOT.LIGHTER_ROBINHOOD`、`BTC-PERP.LIGHTER`
- `post_only` 支持；`LIMIT/MARKET/STOP_*/…IF_TOUCHED`；GTC/GTD/DAY/IOC；无 FOK
- 私有流：`account_all_orders / account_all_trades / account_all_positions / account_all_assets /
  account_tx / user_stats`；下单、改单、撤单、对账齐备
- 已知限制：cancel-all 是按 15 笔一批的逐单撤；下单/成交历史受 venue lookback 限制；
  `query_account` 回放缓存状态

**所以生产执行应当用官方适配器，而不是本包的 `signer.py`。** 本包的定位是：
筛选（全市场点差/深度/成交收入池）、录制、按标的训练毒性模型、延迟回测——
这些官方适配器不做，而它们恰好决定"该不该在某个标的上报价"。两者组合方式：

```python
# 生产：官方适配器负责连接/签名/对账；本包负责参数与门控
from nautilus_trader.adapters.lighter import LighterDataClientConfig, LighterExecutionClientConfig
# venue="LIGHTER_ROBINHOOD", account_index/api_key_index/private_key 来自 RH 的 apikeys 页面
# 本包产出的 params/params.json 提供 half_floor_bps / q_max_usd / toxic 阈值
```

若坚持不引入 Nautilus，本包的 `run_mm.py --live` 走 `LighterSdkSigner`；该路径**未经实盘验证**。

## 3. 参数与定价内核（唯一事实源：`params.py`）

一个报价半价差取三个约束的最大值：

$$\delta_{\text{half}} \ge \max\Big(\underbrace{\max(\text{half\_floor},\ \text{tick\_bps})}_{\text{网格}},\
\underbrace{z(p_{\text{toxic}})\,\sigma_{1s}\sqrt{0.25+0.05}}_{\text{撤单延迟 200 ms 暴露}},\
\underbrace{\tfrac1\gamma\ln(1+\gamma/k)}_{\text{GLFT 稳态}}\Big)\times m_{\text{session}}$$

- `z` 从 1.65（无毒性）线性插到 2.58（毒性=1）——这是把撤单延迟变成**价格**，而不是靠撤单。
- `tick_bps` 不可省：NVDA 1 美分 = 0.68 bps，任何低于它的"硬地板"都是假的。
- 库存不进半价差，而是平移保留价格：`skew_bps = (q/q_max)·λ·σ_1s·√horizon`，λ=1/3/8 三段。
- `k_bps`、`A_per_s` 由 `params.calibrate_glft()` 从录制成交流水拟合（log 强度对距离回归）；
  数据不足时退回默认值并在 `source` 里标注。

`params/params.json` 每个标的包含：`half_floor_bps / q_max_usd / max_order_usd / cooldown_s /
sigma_1s_bps / toxic_up_thr / toxic_down_thr / verdict / reason / spread_pool_usd_day`。
`verdict` 由 `screen.py` 的四条硬门槛决定（价差 ≥ max(6, 1.5×延迟缓冲)、≥500 笔/日、
点差收入池 ≥ $500/日、前 5 档深度 ≥ 5×下单额）。

## 4. 运行方式

依赖按需注入（仓库不引入 requirements.txt，避免与 GLFTmm 现有环境冲突）：

```bash
# 1) 录制（每标的每 UTC 小时一个文件；这是唯一的训练数据来源；行=帧，不是盘口）
uv run --with websockets python 05_lighter_mm/recorder.py \
    --venue rh --symbols USO,XAG,INTC,NVDA,NVDA/USDG --minutes 1440

# 1b) 数据体检：帧数 / 快照数 / 交叉盘口 / 判废丢弃 / 有效跨度（每次录制后先跑这个）
python 05_lighter_mm/book_replay.py --root data/raw --venue rh

# 1c) 分时段点差/深度（RTH / PRE / POST / OVERNIGHT / WEEKEND / HOLIDAY）：
#     延迟门槛是固定的，值不值得报价是时段问题，不是标的问题
python 05_lighter_mm/regime_report.py --root data/raw --venue rh \
    --json data/regime_report.json

# 2) 全市场筛选 -> params/params.json + params/params.md（约 1 req/s，347 个市场 ≈ 14 min）
uv run --with numpy python 05_lighter_mm/screen.py --venues rh,mainnet

# 3) 特征 + 标签（方向拆分，会话 regime 一并入列）
uv run --with pandas --with numpy --with pyarrow python 05_lighter_mm/features.py \
    --venue rh --symbol USO --horizon-s 5 --k-bps 1.5

# 4) 训练两个模型（up/down），门槛不达标会拒绝训练
uv run --with pandas --with numpy --with lightgbm python 05_lighter_mm/trainer.py \
    --venue rh --symbols USO,XAG,INTC

# 5) 延迟回测（半价差扫描 + 逐笔 markout 归因）
uv run --with numpy python 05_lighter_mm/backtest.py \
    --venue rh --symbol USO --sweep 1,2,4,8 --fill-rule through

# 6) 干跑（默认；不下单、不签名）
uv run --with websockets --with numpy python 05_lighter_mm/run_mm.py \
    --venue rh --symbols USO,XAG --minutes 60

# 7) 延迟：无凭证只能测到网络地板；下单法测撤单要 key（见 §7）
uv run --with websockets python 05_lighter_mm/latency_probe.py --mode net --rounds 6

# 8) 滚动训练（按录制段切 fold，purge = 标签视界）→ params/ml_params.json
uv run --with pandas --with numpy python 05_lighter_mm/walkforward.py \
    --venue rh --symbols all --train-min 20 --test-min 5
# 8b) 分市场状态训练：PRE / RTH / POST / OFF 各一个模型（美国时钟，对 24/7 标的同样适用）
uv run --with pandas --with numpy python 05_lighter_mm/walkforward.py \
    --venue rh --symbols all --bucket each

# 9) NautilusTrader 回测：post_only / maker / taker × rth / pre / post / off（US 时钟分桶）
uv run --with nautilus_trader --with pandas --with pyarrow python 05_lighter_mm/nt_backtest.py \
    --symbols INTC,USO --modes post_only,maker,taker --sessions rth,off
python 05_lighter_mm/nt_backtest.py --self-test          # 下单/撤单/成交语义自检

# 9a) 分状态回测（每桶独立，PRE/POST 需要先补样本）
uv run --with nautilus_trader --with pandas --with pyarrow python 05_lighter_mm/nt_backtest.py \
    --symbols USO,INTC,XAG,NVDA,SPY,QQQ --modes post_only --sessions rth,off \
    --out data/nt_results_buckets

# 9b) 滚动回测：只交易 walkforward.py 每个 fold 的样本外窗口
uv run --with nautilus_trader python 05_lighter_mm/nt_backtest.py \
    --symbols INTC,USO,QQQ --modes post_only --walk-forward --out data/nt_wf_results

# 9c) 真下单的延迟实测（需要 API key；在交易主机上跑，不在本机）
LH_ACCOUNT=... LH_KEY_IDX=... LH_KEY=... \
uv run --with lighter-sdk --with websockets python 05_lighter_mm/orders_probe.py \
    --rounds 10 --i-know-this-places-orders

# 9d) 尾部延迟：逐单撤单（Auth token 由 API key 现签；tokens/create 的
#     sub_account_access 是布尔，写 "single" 会 400）
uv run --with lighter-sdk --with websockets python 05_lighter_mm/tail_probe.py \
    --rounds 40 --i-know-this-places-orders

# 11) 横截面 EV 排行：哪些标的值得录（公式与拟合参数打印在输出里）
uv run --with numpy python 05_lighter_mm/mm_ev.py --top 25

# 10) 两个回测引擎互相校验（只能更严，不能矛盾）
python 05_lighter_mm/cross_check.py

# 12) 已入库的证据快照（只整形，不重新判级）
python3 scripts/export_measure.py --params params/params.json \
  --tox-report artifacts/toxicity_all/report.json

# 13) 特征消融（每个特征集在同一批事件上训练）
uv run --with pandas --with numpy python 05_lighter_mm/toxicity.py \
    --venue rh --symbols QQQ,NVDA,INTC --horizons 1 --ablate \
    --ablate-out docs/measure/25-ablation-h1s.json
```

## 5. 数据需求（"需要什么额外数据、怎么拿"）

必须自建，且按用途分三档：

| 用途 | 数据 | 时长 | 怎么拿 |
|---|---|---|---|
| 微结构筛选 | 时间中位数（有录制）+ 单次快照兜底 + 24h 统计 | 14 min | `screen.py`（已完成，347 个市场；主网另有 ~140 个 symbol 无 market_id 取不到盘口） |
| 延迟回测 | 全深度 book + prints | ≥ 3 天/标的 | `recorder.py`（WS，本包） |
| 每标的毒性模型 | 同上 | ≥ 14 天/标的（含 RTH/休市/周末/假日各 ≥ 3 天） | 同上，常驻录制 |
| GLFT 的 A/k 标定 | 同上 | ≥ 1 天 | `params.calibrate_glft()` |

外部数据（可选，但对跨市场毒性判断很有价值，需另配）：

1. **正股/指数参考价**：Nasdaq/Yahoo chart API、Stooq CSV，用于计算"链上价 − 参考价"的基差
   与 RTH 期间的领先滞后；本包目前只用 Lighter 自身盘口，故 RTH 期间的门控偏保守。
2. **主流行情源**（Binance/Coinbase WS）：对 crypto perp 做同样的"外部冲量触发预撤单"，
   这是唯一能在撤单延迟内真正防住知情单的办法。
3. **Robinhood Chain 链上事件**：成交在链上结算，可从 RPC 回溯 `Trade` 事件重建历史逐笔
   （工程量大，但它绕开了"无历史 API"的限制）。
4. **账户成交导出**：`https://apidocs.lighter.xyz/docs/historical-data`（省略 start/end 可导出
   全部账户成交）——只解决"自己的成交"，不解决全市场 L2。

## 6. 与旧仓库业绩的关系

`02_rwa_tokenized_equity_mm/backtest/sndk_real_fills_20261102.csv`：247 笔、159 分钟、净 **−0.6217 USDC**、
38.6% 胜率、均盈 +0.0087 / 均亏 −0.0131（Hyperliquid，1.5 bps maker 费）。
这些数字**不能**平移到 Lighter：费率不同（0 vs 1.5 bps）、延迟不同（撤单 200 ms 起 vs 无）、
盘口深度不同、标的不同。唯一可迁移的是"库存箱体 + 单边切断"这套风控结构。

## 7. 已验证 / 未验证

已验证（本机跑通）：
`lighter_client`（REST+WS，含 channel→market_id 解析、`BookKeeper` 帧合并）、
`book_replay.py`（离线帧合并 + 数据体检；8 个单测在 `tests/test_lighter_book_replay.py`）、
`regime.py` 日历、`recorder.py`（真实录制，完整快照 + 未截断增量）、
`features.py`（因果特征+方向标签）、`trainer.py`（LightGBM，metrics/artifacts 落盘，样本不足时拒绝）、
`backtest.py`（按账户档次的撤单延迟 + `through` 成交规则 + markout 归因）、
`run_mm.py`（干跑循环：报价/撤单/VPIN/会话门控/库存箱体，已经由 `BookKeeper` 取盘口）、
`screen.py`（全市场，录制优先于单点快照）、
`regime_report.py`（分时段点差/深度/σ，`tests/test_lighter_stats.py` 覆盖分位与 σ 的空洞处理）、

未验证：
- `signer.py --live`（无 API key；SDK 方法签名按文档编写，会显式报错而非静默失败）；
- ~~撤单延迟的实际观测值~~ 已实测（交易主机，RH Standard，10 轮）：下单 send→生效 223.7 ms、撤单 send→生效 221.7 ms（中位），见 `measurements/latency_orders_rh.json` 与 ANALYSIS §10；尾部（p90/p99）仍缺 read-only token 做逐单撤单；
- 实盘成交上报：`run_mm.py` 干跑用 prints 模拟成交，实盘需订阅 `account_all_trades` 并回填库存
  （官方 Nautilus 适配器已实现，故推荐生产用官方适配器）；
- 每标的模型的实际判别力：录制 1 小时只够冒烟（`--allow-small`），不可用于决策。

## 8. 已知缺口（按优先级）

1. `run_mm.py --live` 缺成交/仓位回填：接 `account_all_trades` + `account_all_positions`。
2. ~~VPIN 桶大小固定 $2000~~ 已按标的日均名义额缩放：`params.vpin_bucket_usd(24h 名义额)`
   取一分钟流量并夹在 $200–$20k，20 桶 ≈ 20 分钟流量；阈值本来就是该标的自身 P95，
   两者合起来才让"熔断"在不同流动性标的上可比。预热门槛是 40 个已完结桶。
3. `backtest.py` 的成交规则假定队尾（`through`）；接入真实队列位置需要按 order_id 的撮合回放。
4. 训练数据需要连续录制；仓库不应长期提交 `data/`（已在 `.gitignore`）。
5. 分时段判级目前只有 RTH 有 45 分钟样本 + HOLIDAY 一次 60 分钟录制；
   PRE/POST/WEEKEND 仍需各录一次（`regime_report.py` 直接给出结果，不需要重训模型）。
