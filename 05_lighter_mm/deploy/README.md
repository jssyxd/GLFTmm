# deploy/ — VPS 运行单元（dry-run 默认，live 需人工确认）

本目录放 `systemd` 单元模板，目标机为交易 VPS（`vps-evoxt`，1 vCPU / 960 MB）。
**默认是 dry-run**：`run_mm.py` 不带 `--live` 只做纸面成交，不发送任何真实订单。

本分支是 **Lighter 主网线**（`--venue mainnet`，chain 304）。
Robinhood 链的单元（`--venue rh`，`/root/.lighter-rh.env`）在 `lrh` 分支。

## 安装（dry-run）

```bash
# 代码在 /opt/lighter-mm（见 docs/measure/26-vps-dryrun.md 的传输方式，主机没有 rsync）
install -m 644 05_lighter_mm/deploy/lighter-mm-dry.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now lighter-mm-dry.service
journalctl -u lighter-mm-dry.service -f
```

## 切到 live（不要在没有确认的情况下执行）

1. `/root/.lighter-mainnet.env`（权限 600）写入：
   `LIGHTER_ACCOUNT_INDEX` / `LIGHTER_API_KEY_INDEX` / `LIGHTER_API_PRIVATE_KEY`
2. 单元里加 `EnvironmentFile=/root/.lighter-mainnet.env`，`ExecStart` 追加 `--live`。
3. 先只跑 **一个标的、`--minutes 5`、`--max-order-usd 12`**，核对：订单回报是否与 `orders` 推送一致、
   撤单是否 < 350 ms、库存是否被 `q_max_usd` 卡住。
4. 确认后再扩展到 3 个标的；`MemoryMax=380M` 与 `nt-collector` 共存时不要取消。

## 已知限制

- 单进程约 250–300 MB；与 `nt-collector` 同时跑时只剩 ~200 MB 余量，**不要并行两个 run_mm**。
- 闸门模型来自 `artifacts/toxicity_models/*.json`；14:30 的本地 pipeline 会刷新它们，
  刷新后需要重新 `tar` 到 VPS 并 `systemctl restart lighter-mm-dry`。
- `cut` 指标是**时间占比**（`tox_blocked_ms / elapsed`），不是决策数占比。
