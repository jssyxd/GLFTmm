# SOP-03 ML 训练与参数：触价模型与毒性闸门

> 两类模型，一个目的：**决定现在能不能报价、挂了要不要立刻撤**。
> 本文只写可复现的做法与踩过的坑；实验数字见 `docs/measure/22-horizon-scan.json`（H 扫描）
> 与 `docs/measure/25-ablation-h1s.json`（特征消融）。

---

## 1. 模型清单

| 模型 | 标签 | 用途 | 产物 |
|---|---|---|---|
| `y_up` / `y_down` | 未来 H 秒 mid 是否上/下穿 `mid ± k` | 报价方向闸门（`run_mm` 的 `p_up/p_down`） | `artifacts/<venue>/<sym>/{y_up,y_down}.json` |
| 毒性闸门 `toxic_h` | 单笔 print 后 `markout_h ≥ k` | 成交后 maker 是否被打穿 → 冻结报价 | `artifacts/toxicity_models{,_nonrth}/<venue>_<sym>_<h>s.json` |

`k = max(3×tick, 3 bps)`；`tick` 由录制中位价反推（`features._infer_tick`）。

---

## 2. 特征（22 维，全部 `ts ≤ t`）

```
side_sign, log_usd, ofi_1s, ofi_5s, ofi_30s, n_tr_5s, n_tr_30s,
bk_ofi_1s, bk_ofi_5s, bk_ofi_30s,            # Cont-Kukanov-Stoikov 一档 OFI（逐事件增量）
sig_park_15s, sig_gk_15s, sig_gk_60s,        # 1 s OHLC 的 Parkinson / Garman-Klass
spread_bps, obi_top1, obi_top5, log_depth_ratio5, rv_15s,
ret_1s, ret_5s, ret_30s, since_trade_ms
```

不变量：

1. 所有窗口都是 `(t−w, t]`，用 `searchsorted` 实现，**不许** bfill / 居中窗口 / 未来行。
2. 事件采样（按 print），**不要**固定时间网格：稀疏盘口下网格会重复同一状态，标签由下一次更新决定，
   模型可以靠“这行是重复行”预测标签（实测 AUC 0.944）。
3. `since_trade_ms` = 距**上一笔** print 的时间；线上单点查询时不能用 `q[:-1]`（会恒为 0）。

### 2.1 特征消融结论（H=1 s，池化 AUC）

数据源：`docs/measure/25-ablation-h1s.json`
（`toxicity.py --venue rh --symbols QQQ,NVDA,INTC --horizons 1 --ablate`）。
每个特征集在**同一批事件**上训练，测试段相同（70/30 时间切分，purge 1 s）。

| 特征集 | QQQ | NVDA | INTC |
|---|---:|---:|---:|
| 全量 | 0.948 | 0.890 | 0.950 |
| 去盘口 OFI | 0.947 | 0.890 | 0.950 |
| 去盘口 OFI + 波动率 | 0.903 | 0.884 | 0.706 |
| 仅盘口 OFI | 0.909 | 0.886 | 0.706 |
| 仅波动率 | 0.947 | 0.890 | 0.952 |

结论：

1. **GK/Parkinson 波动率是真正的增量**。去掉它，INTC 的 AUC 从 0.950 掉到 0.706，
   QQQ 从 0.948 掉到 0.903。产物里带 `feature_usage`（每个特征被选为分裂点的次数）：
   波动率特征占据 QQQ 的前两名（`sig_park_15s` 23 次、`sig_gk_15s` 9 次）。
2. **盘口 OFI 与已有特征高度冗余**。去掉 `bk_ofi_*` 三个特征，三个标的的 AUC 变化
   ≤0.001（INTC 甚至 +0.0001）。不要在这上面继续投入。
3. **"仅盘口 OFI"与"仅波动率"不是同一件事**：前者丢掉了波动率，AUC 塌回 0.706–0.909；
   后者保留了波动率，几乎等于全量。

> ⚠️ 这三列曾经**恒为 0**：pandas 3 把重采样索引变成 `datetime64[us]`，
> `vol_terms` 里的 `// 1_000_000` 得到的是**秒**而不是毫秒，as-of join 匹配不到任何行。
> 恒为 0 的列不会赢得任何分裂，所以 AUC 不会报错、也不会变差——只是特征白带了。
> 修复见 `tests/test_toxicity_features.py`。

---

## 3. 标签与时间尺度

```
y_up   = 1 if max(mid over (t, t+H]) >= mid(t) + k
y_down = 1 if min(mid over (t, t+H]) <= mid(t) - k
markout_h = sign · (mid(t+H)/mid(t) − 1) · 1e4     sign=+1 buy / −1 sell
toxic_h   = markout_h >= k
```

`mid(t+H)` 取 **t+H 之后第一次盘口更新**（不是“t+H 之前最后一次”，也不是“t 到 t+H 内必须有更新”）。
后两种会分别引入滞后与**按未来活跃度筛选样本**，让 AUC 虚高。

### 3.1 H 扫描（真实结果，2026-11-29）

数据源：`docs/measure/22-horizon-scan.json`（由 `scripts/export_measure.py` 从
`artifacts/toxicity_all/report.json` 整形导出；池化 AUC / lift）。

| 市场 | H=1s | H=5s | H=15s | H=30s |
|---|---|---|---|---|
| rh:QQQ | **0.950 / 20.5×** | 0.719 / 14.8× | 0.651 / 15.1× | 0.600 / 5.7× |
| rh:NVDA | **0.893 / 19.7×** | 0.738 / 7.7× | 0.647 / 1.6× | 0.592 / 1.1× |
| rh:INTC | **0.953 / 34.2×** | 0.845 / 8.5× | 0.704 / 3.2× | 0.678 / 3.3× |
| mainnet:BOT | **0.747 / 3.8×** | 0.747 / 3.8× | 0.649 / 1.6× | 0.659 / 1.6× |

结论：**越短越好**。与 RH 撤单实测 p50 = 255 ms 一致；5 s 已偏长，30 s 基本无信息。
`run_mm` 因此在 `{1,5,15,30}s` 中挑**最短且过闸**的模型。

---

## 4. 切分、训练与门限

```bash
# 触价模型（时间序 70/30，purge H）
uv run --quiet --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue rh --symbols INTC

# 毒性（多视野 + 按会话）
uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py --venue rh --symbols INTC \
  --horizons 1,5,15,30 --sessions "OVERNIGHT,PRE,POST,WEEKEND,CONT_24_7" \
  --save-models artifacts/toxicity_models_nonrth

# 全市场 + 清单
bash 05_lighter_mm/toxicity_all.sh
python3 05_lighter_mm/toxicity_report.py --root artifacts/toxicity_all
python3 05_lighter_mm/live_shortlist.py --tox artifacts/toxicity_all/report.json --readiness /tmp/ml_readiness.json
```

| 门限 | 数值 | 理由 |
|---|---:|---|
| 会话内加权 AUC | ≥0.65 | 池化 AUC 会被时段基准率放大 |
| 最小会话 AUC | ≥0.50 | 防止只在某一时段有效 |
| lift（precision/base） | ≥3× | 稀有事件用 lift，不用绝对值 |
| 测试正样本 | ≥30（加载处 ≥20 并记日志） | 低于此全是噪声 |
| 通过率 cut | <35 % | 否则等于半停机 |

**绝对 precision ≥0.45 对稀有事件不适用**：QQQ 基准率 1.8 % 时它永远达不到；
用 lift 表达同一个约束。

---

## 5. 模型格式与加载

`gbdt.StumpBooster`（numpy，无 scipy）：`{"kind":"gbdt-stumps","f0":…,"features":[…],"trees":[{"f","thr","l","r"}…]}`
meta 里带 `threshold / h / k_bps / auc_ws / lift / positives / usable`。

`run_mm` 加载逻辑（`load_models`）：

1. `--no-tox` → 直接跳过（不 import pandas）。
2. 否则在 `--tox-models` 目录里按 `1,5,15,30` 顺序找满足
   `lift≥3 and auc_ws≥0.65 and positives≥20` 的模型，取 AUC 最高的那个。
3. 找不到 → 打 WARN，闸门关闭（允许报价，但没有毒性保护）。

---

## 6. 线上/离线一致性（本仓最贵的 bug 来源）

| 现象 | 根因 | 修复 |
|---|---|---|
| 线上触发率 58 %，离线 pass_rate 5 % | 缓冲只有 400 本 ≈47 s，30/60 s 窗口被截断 | 缓冲升到 **2000 本 / 5000 笔** |
| 同一 print、同一时间戳 p=0.074 vs 0.0069 | 短缓冲/刚重连后的窗口为空 | **warm-up guard**：≥200 本且 ≥60 s 才评估 |
| 重启后 cut 一度 33 % | 预热门件是 1 小时前的，盘口过期 | warmup 以 **now−900 s** 截断 |
| `tox=0/0` 永远不触发 | `live_row` 里 `q` 单点而 `tdf` 全量 → ValueError 打断 stream | 逐事件取“q 之前最后一笔” |
| `since_trade_ms` 线上恒 0 | 单点 `q[:-1]` 为空 | 用上一笔 print 的时间差 |

**验收方法**：同一时间戳分别用离线全量与线上缓冲算特征，比较 p。
两者应在 0.01 量级内一致；否则先修一致性，不要调阈值。

---

## 7. 训练集与评估的纪律

1. 时间切分 70/30，边界 purge ≥ H + 撤单延迟。
2. 跨洞必须断开（SOP-05 的 `contiguous_segments`，gap 300 s）。
3. 单类/行数不足 → 拒绝训练（`insufficient positives`），不要用 `--allow-small` 造模型。
4. 同一标的 ≥3 个同类会话（例如 3 个 RTH 下午）才允许谈可用性。
5. 阈值只在训练段尾部选，测试段只用。

---

## 8. 故障字典

| 症状 | 根因 | 处置 |
|---|---|---|
| AUC 0.94+ | 增量帧当盘口 / 网格重复 | 按事件采样；过 BookKeeper |
| AUC 0.9 但实盘无成交 | 池化 AUC 跨时段放大 | 只看会话内 AUC |
| 高基准率市场 AUC≈0.5 | `k=3bps` 对它们无区分度 | 改 ATR/分位数定义 k |
| cut 35 %+ | 阈值与本会话不匹配 | 用当天 warm-up 分位数重标阈值 |
| 模型 meta 里 `usable=false` | precision 未达 0.45 | 按 lift 体系重训或换 H |
| **某一族特征在 `feature_usage` 里从不出现** | 该列恒为常数（最常见：时间戳单位错，as-of join 匹配不到） | 打印 `g[col].nunique()`；常数列对模型完全不可见，AUC 不会报警 |

---

## 9. 复现清单

- [ ] `toxicity.py --horizons 1,5,15,30` 在同一份共同样本上训练（`valid &= good`）
- [ ] `artifacts/<venue>/<sym>/metrics.json` 含 auc/brier/threshold/cut/usable
- [ ] 毒性 meta 含 h/threshold/auc_ws/lift/positives
- [ ] 消融可复现（`docs/measure/25-ablation-h1s.json`）
- [ ] 线上 `triggers/checks` 与离线 `pass_rate` 同量级（±50 %）
- [ ] 模型目录与 `run_mm --tox-models` 一致

---

## 10. 换交易所

特征与标签与交易所无关；只需保证：
- `parse_trades` 的 `taker_side` 正确（maker 方向反推）。
- 费用非 0 时，`k` 的下限加 `maker_fee_bps`（否则把费用算成 alpha）。
- 交易时钟不同（24/7 vs 股票时段）时，`--sessions` 的取值集合要相应调整。
