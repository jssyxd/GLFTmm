# SOP-04 部署上线（dry-run → live）

## 1. 目的与产出
把通过 SOP-02/03 的标的变成一台**可无人值守**的做市服务。
产出：`/opt/lighter-mm`、systemd 单元、`data/live/*.log`、`leg_summary` 报表。

## 2. 前置检查（缺一不可）
1) 目标机能下单：最小 post-only 单成功（受限机房返回 `20558`）。
2) 凭证：`/root/.lighter-*.env`（600），`LIGHTER_ACCOUNT_INDEX/API_KEY_INDEX/API_PRIVATE_KEY`。
3) 模型：`artifacts/toxicity_models_nonrth/<venue>_<sym>_{1,5,15,30}s.json`，且 meta 过门限。
4) 预热：`make_warmup.py --seconds 900` 产物已同步（**必须**是最近 15 分钟内的）。
5) 内存：单进程 ≈250–300 MB；960 MB 机器只能跑一个。

## 3. 启动
```
install -m 644 05_lighter_mm/deploy/lighter-mm-intc.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now lighter-mm-intc.service
journalctl -u lighter-mm-intc -f
```
单元要点：`Restart=always`、`RestartSec=20`、`MemoryMax=420M`、`ExecStopPost=flat.py`、
`EnvironmentFile`、`--simple-requote --inside-ticks 1 --requote-min-ms 2000`。

## 4. 运行期不变量
- 退出/崩溃/止损都必须 `cancel_all` + reduce-only IOC 平仓（`flat.py`）。
- 启动时先 `cancel_all`，否则上一次的挂单会累积（实测残留 4 笔）。
- 库存来自 2 s 账户轮询；`--q-max-usd` 与 `--max-loss-usd` 是硬闸。
- 订单 notional ≥ `min_quote_amount×1.05`，否则 `21706`。
- IOC 的 `order_expiry` 必须为 0（否则 `OrderExpiry is invalid`）。

## 5. 故障模式
| 现象 | 根因 | 处置 |
|---|---|---|
| `20558 restricted jurisdiction` | 机房受限 | 换可下单机房；录制/训练可留在原地 |
| `21739 not enough margin` | 双边报价超保证金 | 单标的轮转；降 `q_max_usd` |
| 0 成交 | 在 touch 队尾 | `inside-ticks=1..2`，减少全撤 |
| 退出后留仓 | IOC 被拒/未平 | `flat.py` + 检查 `order_expiry` |
| 挂单堆叠 | 启动未清场 | 启动 `cancel_all` |

## 6. 验收清单
- [ ] dry-run 30 min：`crossed=0`，`cut` 有值，`fill_events` 可解释
- [ ] live 首 10 min：`ord=1–2`、`inv` 不超 `q_max`、权益回撤 < `max-loss`
- [ ] 停止服务后：`open_order_count=0`、`position=0`
- [ ] `leg_summary` 能复算每腿 PnL（账户 collateral 边界）

## 7. 换所适配
`signer.py` 需实现 `place/cancel/cancel_all`（async 或 sync 由 `lighter_client.stream` 适配）；
`flat.py` 的 `cancel_all` 与 IOC 语义要按新所重写。

## 8. 待补章节
监控与告警（Prometheus/Telegram）、灰度与回滚、多标的并行调仓、跨所对冲、审计留痕。
