# SOP-02 标的筛选：从全市场到“有正 PnL 证据”的清单

> 目标不是“找出所有能做市的市场”，而是**证明哪些市场值得用真钱去试**，并留下淘汰理由。
> 本文所有阈值都来自本仓实测，不是拍脑袋。

---

## 1. 产出

```
docs/measure/rh-sweep.json         # RH 链全市场横截面（含淘汰原因）
docs/measure/mainnet-sweep.json     # 主网全市场横截面
docs/candidates.csv                 # 初筛清单（快照级）
artifacts/toxicity_all/report.*     # 模型闸门（SOP-03）
artifacts/live_shortlist.json       # 最终 A/B/C 清单
```

`docs/measure/` 与 `docs/candidates.csv` 是**已入库的证据快照**，
由 `scripts/export_measure.py` 从 `params/params.json` 重新导出（只做整形，不重新判级）：

```bash
python3 05_lighter_mm/screen.py --venues rh,mainnet --recordings data/raw
python3 scripts/export_measure.py --params params/params.json
```

每一行必须能回答三个问题：**模型有没有用？经济性够不够？真钱有没有验证过？**

---

## 2. 流程（五步，顺序不能换）

### 2.1 全市场快照

```bash
python3 05_lighter_mm/screen.py --venues rh,mainnet
```

- RH 102 个市场、主网 490 个 symbol（仅 246 个能解析出 `market_id`）。
- 快照只用来**发现**市场，不能用来**定级**（见 §4 坑 1）。

### 2.2 用录制中位数重判

```bash
python3 05_lighter_mm/screen.py --venue rh --recordings data/raw
python3 05_lighter_mm/screen.py --venue mainnet --recordings data/raw
```

单点快照的偏差极大：XAG 曾在一小时内被判为 TRADEABLE 与 REJECT 各一次。
用每标的 ≥30 分钟的 `spread/depth/1s-move` 中位数替代。

### 2.3 数据可用性（1 s 采样）

```bash
uv run --quiet --with pandas --with numpy python 05_lighter_mm/readiness.py \
  --root data/raw --out /tmp/ml_readiness.json
```

给出每个市场的 `med_half_spread_bps / med_depth5_usd / med_1s_move_bps / samples / trades`。
`samples < 3000` 或 `trades < 1500` 的市场**没有统计意义**，直接排除。

### 2.4 模型闸门

```bash
bash 05_lighter_mm/toxicity_all.sh
python3 05_lighter_mm/toxicity_report.py --root artifacts/toxicity_all
```

门限沿用 SOP-03：`lift ≥3×`、会话内 `AUC ≥0.65`、正样本 ≥30、`cut <35%`。

### 2.5 合成清单

```bash
python3 05_lighter_mm/live_shortlist.py \
  --tox artifacts/toxicity_all/report.json --readiness /tmp/ml_readiness.json
```

分层规则：

| 层 | 条件 | 含义 |
|---|---|---|
| A | 模型 ≥2 个 H 过闸（或单 H 且 n≥100）且经济性达标 | 可上实盘 |
| B | 单 H 过闸、n=30–99、经济性达标 | 只做纸上/小仓 |
| C | 过闸但经济性差，或模型接近门槛 | 观察，不交易 |
| reject | 其余 | 记录原因码 |

---

## 3. 阈值（写死在脚本默认值里，可覆盖）

| 指标 | 下限 | 依据 |
|---|---:|---|
| 半价差 | ≥0.25 bps 且 ≥1.0× 中位 1 s 跳动 | 边缘要覆盖常见跳动；SPY 0.274、QQQ 0.308、NVDA 0.97 |
| 5 档深度 | ≥$10k | 低于此无法匿踪；BOT 15k 属擦边 |
| 样本 | 1 s 点 ≥3000，逐笔 ≥1500 | 统计下限 |
| EV | >0（含 255 ms 撤单延迟与费用） | 负 EV 不试 |
| 模型 | lift≥3、AUC_ws≥0.65、n≥30 | SOP-03 |

### 3.1 真实分层结果（2026-11-29）

由 `live_shortlist.py --tox artifacts/toxicity_all/report.json --readiness /tmp/ml_readiness.json`
产出（完整表在 `artifacts/live_shortlist.json`）：

| 层 | 标的 | 说明 |
|---|---|---|
| A | `rh:SPY` `rh:XAG` `mainnet:CRWV` `rh:INTC` `rh:NVDA` `rh:QQQ` `rh:CRWV` `mainnet:PENGU` `mainnet:SEI` `rh:NEAR` `mainnet:BOT` | 模型过闸 ≥2 个 H（或单 H 且 n≥100）且经济性达标 |
| B | 无 | 本轮没有"单 H 过闸、n=30–99、经济性达标"的标的 |
| C | `mainnet:VARIATIONAL` `mainnet:KAITO` `mainnet:SHEIN` `mainnet:rhSPY_USDC` | 过闸但经济性不过（深度 2.1k/3.6k < $10k、无 readiness 行） |

读表注意：

1. **A 层的 `positives` 是"最佳 H 上的"正样本数**，门槛用的是各通过 H 的**最大值**。
   `rh:SPY` 的 `positives=2` 但 `max_positives=75`（15 s H 上），所以仍进 A 层——
   它的 H=15 才是真正的信号点，`run_mm` 会自己挑最短且过闸的那个。
2. **这批数字随毒性模型重训而变**。2026-11-29 修复了 GK/Parkinson 波动率特征的
   时间戳单位 bug（见 §4 坑 9），修复前那三列恒为 0，A 层只有 2 个标的。
3. 池化 AUC 会跨时段放大，**只看会话内 AUC**（`auc_ws`）；`lift` 是稀有事件的正确刻度。

---

## 4. 本仓踩过的筛选坑

| # | 现象 | 根因 | 处置 |
|---|---|---|---|
| 1 | 同一标的两次判级相反 | 单点快照 | 一律用录制中位数 |
| 2 | 池化 AUC 0.81，实盘按它上线 | 时段基准率漂移（PRE 0.8 % vs RTH 18 %） | 只用会话内 AUC |
| 3 | 高基准率市场（XTEN 67.8 %）AUC≈0.5 | `k=3 bps` 对它们无区分度 | 改 ATR/分位数定义毒性 |
| 4 | EV 高但 0 成交 | 报价在 touch 的队尾 | 见 SOP-04 的 `inside-ticks` |
| 5 | 深度看着很大，实际是单边 | 快照仅单边/被截断 | 只用双边样本，depth 取 5 档 |
| 6 | 逐笔极少的市场被判“可做” | 只看了盘口 | 加逐笔下限 1500 |
| 7 | 正样本 16 的 SPY 被排进 A | 只看 AUC 与 lift | 加 `positives ≥30` 硬闸 |
| 8 | 同一标的在 rh 与 mainnet 重复计数 | key 用 symbol | key 一律 `venue:symbol` |
| 9 | A 层从 2 个标的跳到 11 个 | GK/Parkinson 波动率三列恒为 0（pandas 3 把重采样索引变成 `datetime64[us]`，`// 1_000_000` 得到的是**秒**而不是毫秒，as-of join 匹配不到任何东西） | 用 `as_unit("ms")` 显式取毫秒；`tests/test_toxicity_features.py` 锁死这个行为 |

---

## 5. 验收清单

- [ ] 清单每行含：`venue:symbol / H* / AUC_ws / lift / positives / hs_bps / depth5$ / trades`
- [ ] 淘汰表含原因码与采样时间
- [ ] 与 `05_lighter_mm/ANALYSIS.md` §3 的数字同口径（差 <5 %）
- [ ] A 级标的至少有 1 次 dry-run 的成交证据
- [ ] A 级标的在实盘 ≥2 小时后，用账户 collateral 差复核 PnL
- [ ] 任何“模型过闸但经济性不过”的标的都在 C 级，不得交易

---

## 6. 换交易所

筛选层依赖两个 REST 端点：`markets()` 与 `orderbook(market_id)`。新增交易所时：

1. 在 `lighter_client` 增加解析，保证 `Market` 字段齐全（`tick`、`min_base`、`min_quote`、`daily_ntl`）。
2. `05_lighter_mm/readiness.py` 的逐市场回放逻辑不变（只依赖 `iter_books`）。
3. 费用模型：maker/taker ≠ 0 的所，必须把费用加进 `half_spread` 下限，否则 EV 全为正的假象。

新所验收：同一套阈值在该所能筛出 ≥1 个 A 级标的，且 dry-run 有成交。
