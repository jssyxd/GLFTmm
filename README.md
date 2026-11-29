# GLFTmm → Lighter / Robinhood-Chain 做市研究仓

本仓库是**可复现的做市研究流水线**：录制 → 筛选 → 训练 → 部署 → 市场状态与滚动验证。
代码在 `05_lighter_mm/`；证据在 `05_lighter_mm/ANALYSIS.md`、`05_lighter_mm/measurements/`、
`artifacts/`（不入库）；对话记录在 `docs/dialogue/`。

> **安全规则（硬性）**
> - 仓库内**不得**出现私钥、API key、助记词、账户索引、VPS 公网 IP。历史已用 `git-filter-repo` 清洗。
> - 运行期凭证只放目标机 `/root/.lighter-*.env`（`chmod 600`），由 `EnvironmentFile=` 注入。
> - 任何曾被写入公开仓库的密钥都必须**吊销并重建**（见 `docs/SECURITY-RUNBOOK.md`）。
> - `data/`、`artifacts/`、`params/`、`*.log`、`.env` 已在 `.gitignore`。

## 1. 快速部署（新环境，30 分钟）

```bash
# 0) 依赖：python3.11+、uv；目标机需能访问 venue API（地域限制见下）
git clone https://github.com/jssyxd/GLFTmm.git && cd GLFTmm

# 1) 只读录制（无需密钥）
uv run --quiet --with websockets python 05_lighter_mm/recorder.py \
  --venue rh --symbols-file 05_lighter_mm/candidates/rh.txt --minutes 1440

# 2) 体检 + 覆盖率 + 洞
python3 05_lighter_mm/book_replay.py --root data/raw --venue rh

# 3) 训练（逐标的 y_up/y_down + 毒性闸门）
uv run --quiet --with pandas --with numpy python 05_lighter_mm/walkforward.py --venue rh --symbols INTC
uv run --quiet --with pandas --with numpy python 05_lighter_mm/toxicity.py --venue rh \
  --symbols INTC --horizons 1,5 --sessions "OVERNIGHT,PRE,POST,WEEKEND" \
  --save-models artifacts/toxicity_models_nonrth

# 4) 预热缓冲（用录制数据，避免在线 warm-up）
uv run --quiet --with pandas --with numpy python 05_lighter_mm/make_warmup.py \
  --venue rh --symbols INTC --seconds 900 --out warmup

# 5) dry-run
uv run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
  python 05_lighter_mm/run_mm.py --venue rh --symbols INTC --minutes 30 \
  --tox-models artifacts/toxicity_models_nonrth --warmup warmup

# 6) 实盘（凭证见 §2）
install -m 644 05_lighter_mm/deploy/lighter-mm-intc.service /etc/systemd/system/
systemctl enable --now lighter-mm-intc.service
```

### 地域限制（踩过的坑）

`api.rh.lighter.xyz` / `mainnet.zklighter.elliot.ai` 对下单做**地域校验**：受限机房的机器会返回
`code=20558 restricted jurisdiction`（只读可用、下单必拒）。部署前先用
`05_lighter_mm/flat.py <venue> <sym>` 或一笔最小 post-only 单验证；不允许下单的机器只跑录制/训练。

## 2. 凭证与环境

```
/root/.lighter-rh.env          LIGHTER_ACCOUNT_INDEX / LIGHTER_API_KEY_INDEX / LIGHTER_API_PRIVATE_KEY
/root/.lighter-mainnet.env     同上（主网账户）
```
`chmod 600`，不进 git、不进日志。代码只读 `os.environ`。

## 3. 标的筛选：只保留**有正 PnL 证据**的标的

1. `05_lighter_mm/screen.py --recordings data/raw`：用录制中位数重算 half-spread / depth / 1 s move，
   淘汰深度 < $10k、半价差 < 0.25 bps 或 24 h 无成交的市场。
2. `05_lighter_mm/mm_ev.py`：按 `EV ≈ p_fill · (spread/2 − 冲击) − 费用` 重排；`EV ≤ 0` 的标的不入池。
3. `05_lighter_mm/toxicity.py`：闸门必须满足 `lift ≥ 3×`、`会话内 AUC ≥ 0.65`、测试正样本 ≥ 30，
   否则该标的**不允许进入实盘报价**（可以录、可以训，不能交易）。
4. `05_lighter_mm/live_shortlist.py`：把模型闸门与经济性合并成 A/B/C 清单；只有 A 级进实盘。
5. 实盘后以**账户 collateral 差**（真钱）复核；任何一腿为负且非噪声（≥3 腿同向），降级该标的。

验收：清单里每个标的都能给出“模型指标 + 经济性指标 + 真实 PnL”三列证据，缺一列不得上线。

**已入库的证据快照**：`docs/candidates.csv`（初筛清单）、`docs/measure/rh-sweep.json` 与
`docs/measure/mainnet-sweep.json`（全市场横截面）、`docs/measure/22-horizon-scan.json`（H 扫描）、
`docs/measure/25-ablation-h1s.json`（特征消融）、`docs/measure/26-vps-dryrun.md`（VPS dry-run）。
它们由 `scripts/export_measure.py` 从 `params/params.json` 与 `artifacts/toxicity_all/report.json`
整形导出——**只整形，不重新判级**，所以入库的数字不会和机器人实际交易用的参数打架。

## 4. 换交易所 / 换标的

抽象边界在 `05_lighter_mm/lighter_client.py`：

| 概念 | 需要实现 |
|---|---|
| `VENUES[venue]` | `rest`、`ws`、`chain_id`、tick/精度来源 |
| `parse_book/parse_trades` | 把该所帧规整成 `BookSnapshot` / `{ts_ms, price, size, usd, taker_side}` |
| `stream()` | 订阅 + 重连；`on_book/on_trade` 可以是 sync 或 async |
| `05_lighter_mm/signer.py` | `place/cancel/cancel_all`（数量/价格按 10^decimals 取整）、`reduce_only` 平仓 |
| `05_lighter_mm/regime.py` | 该市场的交易时段与乘数 |
| `05_lighter_mm/params.py` | 费用、tick、`min_quote_amount`、库存上限 |

其余模块（特征、毒性、回测、SOP）与交易所无关。新增一家所只需实现这 6 个接缝，
仓库根目录 `tests/` 里的回放/合并/闸门测试可以直接复用。

验收：新所在 `05_lighter_mm/book_replay.py` 下 `crossed=0 / dropped=0`，`run_mm --minutes 5`（dry）能出成交。
