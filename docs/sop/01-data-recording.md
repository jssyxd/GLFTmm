# SOP-01 数据录制（L2 增量 + 逐笔 + 数据治理）

## 1. 目的与产出
产出一份可复现、可审计的市场数据底座，供筛选、训练、回测、实盘预热共用。
产出：`data/raw/<venue>/<SYM>/{books,trades}-YYYYMMDD-HH.jsonl`、`data/coverage.json`、
`data/update_rates.json`、录制服务单元、录制日志。

## 2. 环境与依赖
- 主机：能访问 venue REST/WS 的任意机器（录制**不需要**密钥，也不需要能下单）。
- 依赖：`uv`、`websockets`；时间同步（chrony/ntp）必须开启，否则 fd 时间戳漂移。
- 磁盘：51 标的 ≈ 1.9 GB/24 h；预留 3 倍。

## 3. 标准步骤
1) 生成候选清单：`05_lighter_mm/candidates/{rh,mainnet_a,mainnet_b}.txt`，每个标的一行。
2) 单测连通：`uv run --with websockets python 05_lighter_mm/recorder.py --venue rh --symbols QQQ --minutes 2`
   确认出现 `rows=` 且持续增长。
3) 常驻：
```
systemd-inhibit --what=sleep --mode=block   uv run --quiet --with websockets python 05_lighter_mm/recorder.py   --venue rh --symbols-file 05_lighter_mm/candidates/rh.txt --registry params/params.json --minutes 1440
```
   用 `systemd-inhibit` 包住：suspend 会制造整点缺口（实测丢 1 小时）。
4) 体检：`python3 05_lighter_mm/book_replay.py --root data/raw --venue rh`
5) 覆盖率：pipeline 的 `1b/5` 步骤，输出 `data/coverage.json`（逐标的覆盖率与 >5 min 的洞）。

## 4. 关键参数
| 参数 | 含义 | 建议 |
|---|---|---|
| `--symbols-file` | 分组清单 | 每连接 ≤20 标的，避免单连接静默 |
| `--minutes` | 录制时长 | 常驻用 1440，崩了由 systemd 拉起 |
| `--registry` | market_id 映射 | 必须显式给，缺 market_id 的 symbol 录不到 |
| `max_levels`（回放） | 合并档位 | ≥20；快照只有 10/20 档 |

## 5. 不变量
- 每帧必须落 **原始增量**（`sn:0` 为增量，`sn:1` 为快照），**禁止**在录制端合并。
- 快照只在订阅/重连时出现；合并必须在消费端（`BookKeeper`）。
- 逐笔只存 venue 给到的字段，缺失用 `null`，不许推断买卖方向。
- 同一 `(venue,symbol,hour)` 只允许**一个写者**；双写会产生时间戳倒序（实测 USO 7,655 行倒序）。

## 6. 故障模式与处置
| 现象 | 根因 | 处置 |
|---|---|---|
| 整点文件缺失且所有标的同一小时 | 主机 suspend | `systemd-inhibit`；已发生的无法回补 |
| 多标的同时静默 6–30 min | 连接被 venue 静默挂起 | 30 s 无帧即断，指数退避（上限 60 s），收到首帧才复位 |
| 单标的时间戳倒序 | 双写 | 隔离该小时到 `data/raw_dualwriter/`，只保留一个写者 |
| 覆盖率 < 80 % | 停顿/洞 | 用 `coverage.json` 定位；训练/回测按 5 min 断段 |
| 主网逐笔极稀（<1500 笔/日） | venue 逐笔抽样 | 只能做相对比较；绝对成交率需账户成交导出 |

## 7. 验收清单
- [ ] 每个标的有 ≥24 h 数据，覆盖率 ≥90 %（周末可豁免）
- [ ] `book_replay` 报告 `crossed=0`，`dropped_invalid` 占比 <1 %
- [ ] 每个标的的快照数 ≥ 20（订阅/重连次数合理）
- [ ] `coverage.json` 里的洞都有解释（suspend / 连接 / venue）
- [ ] 逐笔与盘口时间戳同源，无 >5 s 的系统偏移
- [ ] 录制服务 `NRestarts=0` 或重启有日志归因

## 8. 换交易所适配
只需实现 `lighter_client.VENUES[venue]`（ws 地址）与 `parse_book/parse_trades`；
`recorder.py` 的落盘格式（`{ts,b,a,sn,n,of}` 与 `{ts,p,s,usd,side}`）保持不变，
下游 `book_replay/features/toxicity` 无需改动。

## 9. 本仓证据
`05_lighter_mm/recorder.py`、`book_replay.py`、`docs/measure/21-data-readiness.md`、
`docs/measure/26-vps-dryrun.md`（覆盖率与洞的实测）。

## 10. 待补章节（达成 20 万字所需的展开）
录制协议细节（逐所帧样本）、异常注入测试矩阵、多机房时钟对齐、长期归档与 parquet 分层、
逐笔抽样率的统计检验、数据质量周报模板。
