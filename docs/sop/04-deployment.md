# SOP-04 部署上线：从 dry-run 到无人值守实盘

> 本文件是操作手册，不是设计文档。每一步都给出命令、期望输出、失败时的判定与处置。
> 所有数字来自本仓 2026-11-25 至 11-29 的真实运行（Lighter 主网 / Lighter-on-Robinhood）。

---

## 0. 术语与边界

| 术语 | 含义 |
|---|---|
| venue | 交易场所：`rh`（Lighter on Robinhood Chain）、`mainnet`（Lighter 主网） |
| 腿（leg） | 一个 `run_mm` 进程，通常只交易一个标的，跑固定分钟数 |
| 闸门（gate） | 用 ML 模型在每笔 print 上判断“maker 是否会被打穿”，触发即冻结报价 |
| cut | 被闸门冻结的**壁钟时间**占运行时间的比例（不是决策数占比） |
| 预热（warmup） | 用录制数据回填 live 缓冲区，使 60 s 窗口在 t=0 就是满的 |

**边界**：本 SOP 只覆盖“单账户、单进程、单标的/少数标的”的 maker-first 部署。
多账户、跨所对冲、组合风控不在本文范围（见 SOP-05 与后续文档）。

---

## 1. 上线前的六道闸门（缺一不可）

### 1.1 该机房能否下单

Lighter 对下单做地域校验。受限机房**只读可用、下单必拒**：

```
HTTP response body: code=20558 message='You are accessing Lighter from a restricted jurisdiction.'
```

最小验证（不需要真实挂单成交，post-only 挂一笔远价再撤即可）：

```bash
cd /opt/lighter-mm && set -a && . /root/.lighter-rh.env && set +a
uv run --quiet --with lighter-sdk python - <<'PY'
import asyncio, os, time, sys
sys.path.insert(0, "05_lighter_mm")
import lighter
from lighter_client import VENUES, load_registry
async def main():
    m = load_registry("rh")["INTC"]
    c = lighter.SignerClient(VENUES["rh"]["rest"], int(os.environ["LIGHTER_ACCOUNT_INDEX"]),
                             {int(os.environ["LIGHTER_API_KEY_INDEX"]): os.environ["LIGHTER_API_PRIVATE_KEY"]})
    px = int(round(m.last_price * 0.7 * 10 ** m.price_decimals)) if hasattr(m, "last_price") else 3000
    tx, resp, err = await c.create_order(
        m.market_id, int(time.time() * 1000) % 2**31,
        int(round(m.min_base_amount * 10 ** m.size_decimals)), px, 0,
        c.ORDER_TYPE_LIMIT, c.ORDER_TIME_IN_FORCE_POST_ONLY,
        reduce_only=False, trigger_price=0, order_expiry=-1)
    print("err:", err)
    await c.cancel_all_orders(getattr(c, "CANCEL_ALL_TIF_IMMEDIATE", 0), 0, cancel_all_market_index=m.market_id)
asyncio.run(main())
PY
```

- `err: None` → 该机房可以交易。
- `20558` → 只能录制/训练，实盘必须换机房。**不要把“只读通了”当成“能交易”。**

### 1.2 账户余额与保证金

```bash
curl -s "https://api.rh.lighter.xyz/api/v1/account?by=index&value=$RH_ACCOUNT_INDEX" | jq '.accounts[0] | {collateral, available_balance}'
```

RH 股票 `initial_margin_fraction = 50.00`。可用经验公式：

```
单标的双边报价需要的保证金 ≈ 2 × max_order_usd × 0.5 + q_max_usd × 0.5
```

$20 账户、双边 $10.5、库存上限 $10.5 ≈ $15.75 保证金，可行；
**三个标的并行会 `21739 not enough margin`**（实测），所以小账户用“单标的轮转”。

### 1.3 凭证只在目标机

```
/root/.lighter-rh.env          LIGHTER_ACCOUNT_INDEX / LIGHTER_API_KEY_INDEX / LIGHTER_API_PRIVATE_KEY
/root/.lighter-mainnet.env     同上
```

`chmod 600`，**不进 git、不进日志、不进对话导出**。systemd 用 `EnvironmentFile=` 注入。
仓库里只允许出现变量名。

### 1.4 模型与门限

```bash
python3 -c "import json;print(json.load(open('artifacts/toxicity_models_nonrth/rh_INTC_5s.json'))['meta'])"
```

必须满足：`lift >= 3`、`auc_ws >= 0.65`、`positives >= 20`（SOP-03 的门限）。
`run_mm` 会在 `{1,5,15,30}s` 里挑**最短且过闸**的模型；没有则闸门关闭并在日志里 WARN：
`no toxicity model passing the gate under ... -> gate off`。

### 1.5 预热文件必须是“新鲜的”

```bash
python3 - <<'PY'
import json,time
f="warmup/rh/INTC.jsonl"
last=0
for line in open(f):
    last=max(last, json.loads(line)["ts"])
print("warmup age (min):", round((time.time()*1000-last)/60000,1))
PY
```

`load_warmup` 以 **now − 900 s** 为界；超过 15 分钟的预热会被整段丢弃（这是修过的坑：
旧预热让 30/60 s 窗口为空，闸门在空窗口上触发，cut 一度飙到 33 %）。

### 1.6 内存预算

单个 `run_mm`（含 pandas）≈ 250–300 MB。960 MB 机器 + 一个 collector 时，
**只能同时跑一个 MM 进程**。要并行两个：BOT 侧用 `--no-tox`（不 import pandas）省 ~120 MB，
或者换 ≥2 GB 的机器。

---

## 2. 首次部署（从零到 dry-run）

```bash
# 代码（目标机没有 rsync）
tar czf - --exclude='__pycache__' 05_lighter_mm params/params.json \
  artifacts/toxicity_models_nonrth warmup | ssh root@HOST 'tar xzf - -C /opt/lighter-mm'

# 冒烟（不需要密钥）
cd /opt/lighter-mm && uv run --quiet --with websockets --with numpy --with pandas \
  python 05_lighter_mm/run_mm.py --venue rh --symbols INTC --minutes 2 \
  --tox-models artifacts/toxicity_models_nonrth --warmup warmup
```

期望日志（顺序固定）：

```
INTC: toxicity gate H=5s thr=... auc_ws=... lift=... n=...
INTC: warmup 1464 books / 18 prints from /opt/lighter-mm/warmup/rh/INTC.jsonl
mode=DRY-RUN venue=rh symbols=['INTC'] loop=200ms latency_model=200ms
[pnl] INTC inv=+0.0000 acct_eq=+0.0000 ord=0 cut=0.0% tox=0/53 ...
```

dry-run 判定：`place_buy/place_sell > 0`、`tox_checks > 0`、无 `step failed`。

---

## 3. 实盘服务单元（推荐形态）

> **线上实跑的是 `05_lighter_mm/deploy/lighter-mm-cycle.service`**（`live_cycle.sh`）：
> A 层名单 + INTC 的**轮转**，一条腿一个标的，腿尾强制平仓（$20 账户只够一组双边报价）。
> 单标的常驻形态（`lighter-mm-intc.service`）见下。

轮转的标的与各自的报价宽度（`live_cycle.sh` 的 `LEGS`）：

| 腿 | 场所/标的 | 报价策略 | 毒性闸门 |
|---|---|---|---|
| 1 | rh:CRWV | `--inside-ticks 1` | H=5s（auc_ws 0.883 / lift 10.5 / n=31） |
| 2 | rh:NVDA | `--inside-ticks 1` | H=1s（0.889 / 19.9 / 234） |
| 3 | rh:XAG | `--inside-ticks 1` | H=1s（0.960 / 61.0 / 20） |
| 4 | rh:INTC | `--inside-ticks 0 --pad-ticks 1`（报价放到 touch 外一 tick） | H=5s（0.905 / 8.2 / 21） |
| 5 | mainnet:VARIATIONAL | `--inside-ticks 1` | H=1s（0.900 / 136.8 / 24） |

两条硬规则：

- **没有过闸门的标的不做**：`mainnet:CRWV`（测试段正样本 3/8）和 `mainnet:rhSPY/USDC`
  （正样本 1/18，模型被拒训）都不在轮转里——没有闸门就没有逆向选择保护，
  等于裸做市。
- **INTC 的点差低于延迟门槛**（3.51 bps，筛选器判 REJECT），所以它的报价比地板再宽一 tick：
  `--inside-ticks 0`（不贴 touch 抢队列）+ `--pad-ticks 1`（挂到 touch 外一 tick），
  成交需要真实的价格移动才发生。


```ini
[Unit]
Description=Lighter MM live rh:INTC (toxicity gate, 1-tick price improvement)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/lighter-mm
EnvironmentFile=/root/.lighter-rh.env
ExecStart=/root/.local/bin/uv run --quiet --with websockets --with numpy --with pandas --with lighter-sdk \
    python 05_lighter_mm/run_mm.py --venue rh --symbols INTC \
    --minutes 1440 --live \
    --max-order-usd 10.5 --q-max-usd 10.5 --max-loss-usd 4 \
    --simple-requote --inside-ticks 1 --requote-min-ms 2000 \
    --tox-gate-ms 1500 \
    --tox-models /opt/lighter-mm/artifacts/toxicity_models_nonrth \
    --warmup /opt/lighter-mm/warmup
Restart=always
RestartSec=20
ExecStopPost=/root/.local/bin/uv run --quiet --with lighter-sdk python 05_lighter_mm/flat.py rh INTC
TimeoutStopSec=40
MemoryMax=420M
StandardOutput=append:/opt/lighter-mm/data/live/intc_service.log
StandardError=append:/opt/lighter-mm/data/live/intc_service.log

[Install]
WantedBy=multi-user.target
```

安装与验证：

```bash
install -m 644 05_lighter_mm/deploy/lighter-mm-intc.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now lighter-mm-intc.service
systemctl show -p ActiveState -p SubState -p NRestarts -p MemoryCurrent lighter-mm-intc
```

期望：`ActiveState=active`、`NRestarts=0`、`MemoryCurrent < 420M`。

---

## 4. 运行期必须成立的 15 条不变量

1. **启动先清场**：`run_mm` 在 `run()` 里先对每个 market `cancel_all`。
   否则上一次进程的挂单会累积（实测 4 笔堆积，导致重复成交风险）。
2. **退出必平仓**：`ExecStopPost=flat.py`；`05_lighter_mm/flat.py` 先 `cancel_all` 再 reduce-only IOC 平仓。
3. **IOC 的 `order_expiry` 必须为 0**；post-only 用 `-1`。传错会 `OrderExpiry is invalid`，
   而且**不会抛异常给策略**（订单被静默拒），退出时就会留仓。
4. **平仓价必须穿价**：买用 `best_ask×1.01`，卖用 `best_bid×0.99`。
   方向写反会让单子挂在本方价位、IOC 直接过期（实战踩过两次）。
5. **单量必须按限价算，且向上取整到场地网格**：场地校验的是**订单自身限价下的名义额**，
   不是 mid 下的名义额。按 mid 定量再挂到 touch 外的 bid 上，就会算出 9.98 < 10.00 而撞出
   `21706 invalid order base or quote amount`（Lighter）/ `2066 NotionalBelowMinimum`（GRVT，
   错误文案明确 "try again with a higher price or size"）。
   唯一实现是 `params.size_for_notional()`：**先满足名义额下限与最小合约数下限，再向上取整到
   `10^-size_decimals` 网格**。向下取整就是撞下限的原因。
   两侧限价不同 → **两侧单量不同**（`quote_pair` 返回 `size_bid` / `size_ask`）。
6. **价格/数量是整数**：`price × 10^price_decimals`、`size × 10^size_decimals`，
   `trigger_price` 传 int 0；否则 `TypeError: 'float' object cannot be interpreted as an integer`。
7. **库存来自账户轮询**：每 2 s 拉 `/api/v1/account`，`position` 带 `sign`，`open_order_count` 才是真实挂单数
   （账户级 `pending_order_count` 是桩，恒 0）。
8. **止损是硬闸**：`--max-loss-usd`，权益低于起始 −X 就 `cancel_all` + 平仓 + 退出。
9. **失效安全**：WS 30 s 无帧即重连（指数退避上限 60 s）；进程崩溃由 `Restart=always` 拉起。
10. **保证金只卡加仓方向**：减仓单必须永远放行。持仓的保证金吃掉可用余额后，
    如果减仓单也被同一个 `available < price×size×0.6` 拦住，机器人就**既不能报价也不能减仓**，
    仓位卡死（实测 rh:INTC 卡住 9.6 h：`+0.4455`、盘口 0 挂单、`margin_skips` 每秒递增）。
    见 `run_mm.order_adds_inventory`。
11. **`--max-order-usd` 必须真的生效**：`quote_pair()` 按 `p.max_order_usd` 定单量，
    命令行只传进 `SymbolState` 的话这个参数是死的，实际每张报价按 `params.json` 的 12 美元发，
    保证金门槛也跟着按 12 算（实测 `$12` 而非 `$10.5`，门槛 $7.20 vs 可用 $6.67 → 全部跳过）。
    现在 `--max-order-usd` 默认 0（= 用 `params.json`），给了就覆盖 `p.max_order_usd`。
12. **账户档位（latency profile）必须与账户实际档位一致**：`--profile` 决定定价内核用的
    撤单延迟（`params.LATENCY_MS_BY_PROFILE`）。默认按场所取 standard 档；
    账户买了 Premium 就必须显式传 `--profile rh-premium`，否则报价是按一个账户并不具备的
    延迟定价的（撤单延迟进价差公式，`params.exposure_s`）。
    未知档位名直接报错退出，不会静默回退到 standard。
13. **成交记录必须来自交易所**：`--fills-from-venue` 打开后，`telemetry/fills/*.jsonl` 记的是
    交易所自己的订单成交（`accountInactiveOrders`，含 `price`/`filled_base_amount`/`timestamp`），
    而不是 2 秒轮询的净仓位变化。后者**看不见同一窗口内开仓又平仓的往返**：
    实测漏检 20%（INTC 58%、QQQ 88%），即每笔成交经济性都算不准。
    该模式需要 `--live` 与 `--fill-log`，并会自行开启 `--auth-poll`（订单历史要签名 token）。
14. **库存箱按"成交后"判定，且减仓方向永不拦截**：`params.inventory_allows()` 判的是
    **这笔单成交后**的持仓，不是现在的持仓。旧判法（`inv_usd < q_max_usd`）会授权
    **恰好撑破箱子的那一笔**：cap $12、订单 $10.5 时，空仓放单 → 成交到 $10.5 →
    `10.5 < 12` 又成立 → 再下一笔 → 持仓 $21 对 $12 的箱子。
    减仓方向永不拦截（否则仓位无法缩小，见第 10 条的死锁）。
    容差取**恰好一个网格步长的名义额**（向上取整的舍入上界），否则 cap 等于单量时箱子不可达、
    bot 会静默地永不报价。
15. **启动期校验单量与库存箱**：`params.validate_sizing()` 检查
    `max_order_usd ≥ 场地最小单` 且 `q_max_usd ≥ max_order_usd`。
    违反时 **live 模式拒绝启动**（exit 2）——带着无法执行的配置上线等于用真钱试错。
    Lighter 的 $10 最小单对 $20 账户就是这种情形（单仓 = 半个账户，结构性）。

### 4.1 场地的下单约束（Lighter vs GRVT）

实测数据见 `05_lighter_mm/measurements/grvt_instruments_20261201.json`
（生产环境 `POST https://market-data.grvt.io/lite/v1/instruments` 读取）。

| | Lighter | GRVT（RWA 永续） |
|---|---|---|
| 最小订单名义额 | **$10**（`min_quote_amount`） | **$5**（`min_notional`，99 只股票 + 15 只商品全是 $5） |
| 最小合约数 | `min_base_amount`（每标的） | `min_size`（同时是**步长**，错误码 2065） |
| 名义额校验价 | 订单自身限价 | 订单自身限价（错误码 2066 文案明确） |
| 数量网格 | `10^-size_decimals` | `10^-base_decimals`（RWA 为 9） |
| 持仓硬上限 | 无 | `max_position_size`（错误码 2081/2083） |
| 最小单例外 | — | BTC $100、ETH/LTC/LINK/BCH $20 |

**这决定了"单仓位 = 半个账户"在两个场所的答案**：
$20 账户在 Lighter 上最小仓位是 $10（50%，结构性，加钱或换场所才可解）；
在 GRVT 上是 $5（25%，可行）。这是迁移评估里最实质的一个变量。

GRVT 的最小额例外只有加密币（BTC $100 等），RWA 标的全是 $5。

### 4.2 `--profile` 与 `--fills-from-venue` 的用法

```bash
# Premium 账户：撤单延迟 0 ms，定价内核随之变宽
python 05_lighter_mm/run_mm.py --venue rh --symbols NVDA --live \
    --profile rh-premium --fills-from-venue --fill-log data/telemetry/fills ...

# 筛选也要用同一档，否则筛出来的 hurdle 与实盘报价不一致
python 05_lighter_mm/screen.py --venues rh --profile rh-premium
```

---

## 5. 故障字典（症状 → 根因 → 处置）

| 症状 | 根因 | 处置 |
|---|---|---|
| `20558 restricted jurisdiction` | 机房受限 | 换机房；只读用途保留 |
| `21739 not enough margin` | 双边报价/多标的超保证金 | 单标的轮转；降 `q-max-usd` |
| `21706 invalid order base or quote amount` | 名义额 < min_quote，或数量取整方向错 | 用 `params.size_for_notional()`：按**限价**算名义额、**向上**取整到网格（不变量 5） |
| `2066 NotionalBelowMinimum`（GRVT） | 同上 | 同上；GRVT RWA 最小额 $5 |
| `2067 PositionClosingNotionalBelowMinimum`（GRVT） | 平仓单名义额低于最小额 | 仓位太小无法用普通单平掉；避免留下小于最小单的残仓 |
| `2065 InvalidContractGrainSize`（GRVT） | 数量不是 `min_size` 的整数倍 | 按 `min_size` 对齐（Lighter 是 `10^-size_decimals`） |
| `2081 MaximumPositionSizeExceeded`（GRVT） | 超过 `max_position_size` | 减仓；该上限由品种规定，不可调 |
| 启动即退出（exit 2）、日志有 `sizing config:` | 单量/库存箱与场地最小额不匹配 | 按不变量 15 修 `max_order_usd` / `q_max_usd` |
| 持仓超过 `q_max_usd` | 旧版按"当前持仓"判箱，放行了撑破箱子的那一笔 | 已修为按"成交后"判定（不变量 14） |
| `OrderExpiry is invalid` | IOC 用了 `-1` | IOC 用 `0` |
| `SDK signature mismatch` | 旧 SDK 签名 | `(url, account, {idx: key})` |
| `no running event loop` | signer 在 `asyncio.run` 外构造 | 在 `run()` 内构造 |
| 下单 0 成交但 `place_*` 增长 | 报价贴 touch，队列末尾 | `--inside-ticks 1..2`；减少 `cancel_all` |
| 退出后仍有持仓 | 平仓失败/被拒 | 查 `close position failed`；跑 `05_lighter_mm/flat.py` |
| 挂单越跑越多 | 启动未清场 | 启动 `cancel_all`（已内置） |
| 同一标的两个进程 | 手工启动未停服务 | `pgrep -af run_mm.py`；只用 systemd |
| `Restart` 频繁 | 参数/凭证错、OOM | `journalctl -u ... -n 100`；看 `MemoryMax` |
| 持仓卡住不动、盘口 0 挂单、`margin_skips` 疯涨 | 减仓单被保证金预检一起拦了 | 保证金只约束加仓方向（`order_adds_inventory`）；`systemctl restart` → `ExecStopPost` 平仓 |
| `margin_skips` 持续增长但 `available` 看着够 | 单量按 `params.json` 的 12 美元算，不是命令行给的 | `--max-order-usd` 生效（见不变量 11） |
| 报价宽度明显小于 `half_floor_bps` | `--inside-ticks` 的价格改进把报价拉到贴 touch，地板被越过 | 用 `params.json` 的 `half_floor_bps` 对账；必要时 `--inside-ticks 0` |

---

## 6. 监控（最小可用）

每 15 s 心跳行（已内置）：

```
[pnl] INTC inv=-0.2127 acct_eq=+19.9391 ord=1 cut=0.8% tox=120/577 stats={...}
```

必须盯的四个量：

1. `acct_eq` 相对起始的回撤（> max_loss 应已触发止损）。
2. `ord`：长期 0 说明根本没在报价；长期 >4 说明清场失效。
3. `cut`：>35 % 等于半停机（闸门阈值/模型不匹配当前会话）。
4. `fill_events / vol_base`：有成交才有意义；为 0 时先查 `inside-ticks` 与队列。

外部对账（每 5 分钟）：

```bash
curl -s "https://api.rh.lighter.xyz/api/v1/account?by=index&value=$RH_ACCOUNT_INDEX" \
 | jq '.accounts[0] | {collateral, positions: [.positions[] | select(.position != "0.0000") | {symbol, position, unrealized_pnl, open_order_count}]}'
```

---

## 7. 上线验收清单（逐项打勾）

- [ ] 最小 post-only 单成功，账户回到 `orders=0 / pos=[]`
- [ ] dry-run 2 分钟：闸门加载、warmup 加载、无 `step failed`
- [ ] live 首 10 分钟：`ord ∈ {1,2,3,4}`、`|inv|×mid ≤ q_max×1.2`
- [ ] 停止服务：`open_order_count=0`、`position=0`
- [ ] `05_lighter_mm/leg_summary.py` 能复算该腿 PnL（用账户 collateral 边界）
- [ ] 连续运行 ≥2 小时 `NRestarts=0`、内存稳定
- [ ] 日志里没有 `Traceback`（除可控的 margin skip）
- [ ] 凭证文件 600，仓库与日志中无密钥

---

## 8. 变更与回滚

- 改参数：编辑 unit → `daemon-reload` → `restart`（**不要**手工再起一个进程）。
- 回滚模型：把 `artifacts/toxicity_models_nonrth` 换回上一版 → `restart`。
- 完全停机：`systemctl disable --now lighter-mm-intc`，然后手工 `05_lighter_mm/flat.py` 复核一次。
- 版本固定：部署前记录 `git rev-parse HEAD` 到日志首行；回滚即 checkout 该 commit 的 `05_lighter_mm/`。

---

## 9. 本例的真实记录（供对照）

| 时间 | 事件 |
|---|---|
| 11-28 17:05 | 交易 VPS 被 `20558` 拒单 → 换机房 |
| 1 7:08 | 首次真实挂单成功（post-only） |
| 17:10 | 四腿轮转 0 成交（touch 队列） |
| 18:05 | 加 `--inside-ticks 1`，单腿 3 次成交 ≈ $36 |
| 18:50 | 三腿接力 + BOT 并行：RH 13 次成交 / $144 / 14.4×本金/小时 |
| 19:05 | `05_lighter_mm/deploy/lighter-mm-intc.service` 常驻，2.5 h 后 39 次成交 / $468 / 9.4×本金/小时 / cut 0.8 % |

---

## 10. 与其它 SOP 的接口

- 上游：SOP-03 产出的模型与门限、SOP-01 产出的预热数据。
- 下游：SOP-05 的滚动复盘（按腿的 `cut` 与真实 PnL 反过来修订阈值）。
- 换交易所：只需替换 `05_lighter_mm/signer.py`（下单/撤单/平仓）与 `05_lighter_mm/flat.py`，其余不变。
