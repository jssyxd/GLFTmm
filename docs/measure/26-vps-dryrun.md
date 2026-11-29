# 26 — VPS dry-run：传输、起服务、看什么

> 编号 26 的测量：**在交易 VPS 上跑 dry-run** 的完整操作与该机房的网络实测。
> 面向执行者，命令可直接复制；每条都给出期望输出与不满足时的处置。
> 相关文档：部署手册 `docs/sop/04-deployment.md`、单元模板 `05_lighter_mm/deploy/`。
> 上游：SOP-03 的毒性模型、SOP-01 的录制与预热缓冲。

---

## 1. 边界

| 项 | 值 |
|---|---|
| 目标机 | 交易 VPS，1 vCPU / 960 MB（`vps-trade`），**没有 rsync** |
| 代码位置 | `/opt/lighter-mm`（仓库的一份拷贝，不是 git 工作树） |
| 凭证 | 只在目标机：`/root/.lighter-rh.env`（600）、`/root/.lighter-mainnet.env`（600） |
| dry-run | 不签名、不下单、不需要凭证：`run_mm.py` 不带 `--live` |
| 一次只跑一个 MM 进程 | 单进程含 pandas ≈ 250–300 MB，collector 已占 ~700 MB |

**dry-run 的意义**：在目标机上用**真实行情**跑真实的特征与闸门，只是不发单。
它验证三件事——盘口帧能不能在 VPS 上正确合并、毒性模型能不能加载并触发、
报价与撤单循环会不会崩。它**不**验证签名、保证金、成交。

---

## 2. 传输（没有 rsync，用 tar over ssh）

```bash
# 在开发机（仓库根目录）执行
tar czf - --exclude='__pycache__' --exclude='.git' \
  05_lighter_mm params/params.json \
  artifacts/toxicity_models_nonrth warmup \
  | ssh root@HOST 'tar xzf - -C /opt/lighter-mm'
```

要点：

1. **只传三样**：`05_lighter_mm/`（代码）、`params/params.json`（参数）、
   `artifacts/toxicity_models_nonrth/`（闸门模型）。`data/` 不传（几 GB，且目标机自己录）。
2. **凭证绝不在这条命令里**。`params/params.json` 不含密钥，凭证只在目标机的 env 文件。
3. 传完**校验版本**，否则后面所有数字都不知道对应哪次提交：

   ```bash
   ssh root@HOST 'cd /opt/lighter-mm && git rev-parse HEAD 2>/dev/null; ls -la 05_lighter_mm/params.py'
   ```

   目标机不是 git 工作树时，用本地 `git rev-parse HEAD` 记到部署记录里（SOP-04 §8）。
4. 传完**先做一次语法自检**，避免起服务后才发现半个文件没传完：

   ```bash
   ssh root@HOST 'cd /opt/lighter-mm && uv run --quiet --with numpy --with pandas \
     python -c "import sys; sys.path.insert(0,\"05_lighter_mm\"); import run_mm, toxicity, screen; print(\"imports ok\")"'
   ```

---

## 3. 起 dry-run

### 3.1 先手工跑 2 分钟

```bash
ssh root@HOST 'cd /opt/lighter-mm && uv run --quiet --with websockets --with numpy --with pandas \
  python 05_lighter_mm/run_mm.py --venue rh --symbols INTC --minutes 2 \
  --tox-models artifacts/toxicity_models_nonrth --warmup warmup'
```

期望日志（顺序固定）：

```
INTC: toxicity gate H=5s thr=... auc_ws=... lift=... n=...
INTC: warmup ... books / ... prints from /opt/lighter-mm/warmup/rh/INTC.jsonl
mode=DRY-RUN venue=rh symbols=['INTC'] loop=200ms latency_model=200ms
[pnl] INTC inv=+0.0000 acct_eq=+0.0000 ord=0 cut=0.0% tox=0/53 ...
```

判定：`place_buy/place_sell > 0`、`tox_checks > 0`、**无 `step failed`**。
`cut` 全程为 0 说明闸门根本没评估（多半是模型没加载或 warmup 是空的）。

### 3.2 再交给 systemd

```bash
install -m 644 05_lighter_mm/deploy/lighter-mm-dry.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now lighter-mm-dry.service
systemctl show -p ActiveState -p SubState -p NRestarts -p MemoryCurrent lighter-mm-dry
journalctl -u lighter-mm-dry.service -f
```

单元要点（`05_lighter_mm/deploy/lighter-mm-dry.service`）：
`MemoryMax=380M`、`Restart=on-failure`、`RestartSec=30`、无 `EnvironmentFile=`（dry 不需要凭证）。

---

## 4. 该机房的网络实测（`latency_net_vps`）

在 VPS 上跑 `05_lighter_mm/latency_probe.py --mode net`，实测值见
`05_lighter_mm/measurements/latency_net_vps.json`：

| 指标 | rh | mainnet |
|---|---:|---:|
| REST RTT p50 / p90 | 41.7 / 143.1 ms | 117.8 / 193.6 ms |
| WS connect | 287.3 ms | 249.7 ms |
| subscribe → 首个快照 | 82.3 ms | 80.3 ms |
| update 间隔 p50 / p90 | 52.3 / 299.4 ms | 50.1 / 56.0 ms |
| **VPS 比本机慢**（p50 / p10） | **71.4 / 50.9 ms** | **50.3 / 45.0 ms** |

读法：

1. **VPS 的 REST p50 只有 41.7 ms（rh）**，比本机同口径测量（`data/latency_net.json`，约 1.5 s p50）
   好一个数量级——本机那台机器当时网络拥塞，**不要拿本机数字给 VPS 定价**。
2. **WS 帧间隔 p50 ≈ 50 ms**，与本机同量级；rh 的 p90 299 ms 说明偶发丢包/抖动，
   这部分会吃掉一部分 255 ms 的撤单暴露预算。
3. **慢 50–71 ms 是单向网络代价**，它作用在"收到成交 → 撤单生效"这条链上，
   已经包含在 `measurements/tail_cancel_rh.json` 实测的 255 ms 中位暴露里；
   做参数标定时不要重复加。
4. **update p90 299 ms > 撤单 p99 274 ms**：个别帧的间隔比撤单还慢，
   意味着这些时刻我们看到的是**过期盘口**。这是 `run_mm` 漂移闸（8.5 bps）与
   毒性闸（1.5 s）存在的原因，不是可以调掉的噪声。

---

## 5. dry-run 的验收清单

- [ ] 传输后 `imports ok`
- [ ] 2 分钟手工 dry-run：模型加载行出现、`warmup` 行出现、无 `step failed`
- [ ] `ord` 不恒为 0（恒 0 = 没在报价）；`cut` 不是恒 0（恒 0 = 闸门没评估）
- [ ] systemd：`ActiveState=active`、`NRestarts=0`、`MemoryCurrent < 380M`
- [ ] `journalctl` 里没有 `Traceback`
- [ ] 目标机上没有明文凭证（`grep -R "PRIVATE_KEY" /opt/lighter-mm` 应为空）

---

## 6. 从 dry-run 切到 live

dry-run 全绿之后：

1. 写 `/root/.lighter-rh.env`（600）：`LIGHTER_ACCOUNT_INDEX` / `LIGHTER_API_KEY_INDEX` /
   `LIGHTER_API_PRIVATE_KEY`；
2. 用 `05_lighter_mm/deploy/lighter-mm-intc.service`（它带 `EnvironmentFile=`、`--live`、
   `ExecStopPost=flat.py rh INTC`、`MemoryMax=420M`），**先只跑一个标的、`--minutes 5`**
   （SOP-04 §3 的形态）；
3. 按 SOP-04 §4 的 9 条运行期不变量与 §7 的验收清单逐项打勾。

**回滚**：`systemctl disable --now lighter-mm-intc` → 手工跑一次 `flat.py` 复核
`position=0`、`open_order_count=0`。

---

## 7. 已知坑

| 症状 | 根因 | 处置 |
|---|---|---|
| `step failed` 刷屏 | 目标机上的代码没传全（半个文件） | 重传 + §2 的 import 自检 |
| 闸门恒不触发 | `--tox-models` 目录在目标机上不存在，或模型 `usable=false` | 查模型目录；`usable=false` 的模型**不接生产**（SOP-03 门限） |
| `cut` 恒 0 | warmup 文件为空或已过期（>900 s 被整段丢弃） | 重生成 warmup（SOP-04 §1.5） |
| `21739 not enough margin` | 双边报价金额超保证金 | 降 `--max-order-usd` / `--q-max-usd`；小账户用单标的轮转 |
| `20558 restricted jurisdiction` | 机房受限，**只读可用、下单必拒** | 换机房（dry-run 可以继续留在原机房） |
| 服务被 OOM kill | 与 collector 并行超 960 MB | 只保留一个 MM 进程；BOT 侧用 `--no-tox` 省 ~120 MB |
| 撤单后仍有挂单 | 启动未清场 | `run_mm` 已在 `run()` 里 `cancel_all`；确认用的是最新代码 |
