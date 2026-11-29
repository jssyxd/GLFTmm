# SOP-01 数据录制：L2 增量、逐笔、数据治理与覆盖率

> 目的：产出一份**可复现、可审计、可被训练/回测/预热共用**的市场数据底座。
> 本文件记录 2026-11-25 至 11-29 实际运行中遇到的每一个坑。

---

## 1. 产出物

```
data/raw/<venue>/<SYM>/books-YYYYMMDD-HH.jsonl     # 每行一帧（snapshot 或 delta）
data/raw/<venue>/<SYM>/trades-YYYYMMDD-HH.jsonl    # 每行一笔（venue 抽样后）
data/rec_<group>.log                               # 录制进程日志（含 idle= 与 WARN）
data/coverage.json                                 # 逐标的覆盖率与 >5min 的洞
data/update_rates.json                             # 逐标的帧率（死报价体检）
data/raw_dualwriter/<venue>/<SYM>/                  # 被隔离的双写文件（不参与训练）
```

**格式约定（不得更改）**

```jsonc
// books 行：快照
{"ts":1795798799125,"b":[[0.057307,1046993.0],...],"a":[[0.057523,13803.0],...],"sn":1,"n":29081925196,"of":260346}
// books 行：增量（b/a 只含变化的价位，size=0 表示删除）
{"ts":1795798799329,"b":[[0.057307,1046993.0]],"a":[],"sn":0,"n":29081925501,"of":260348}
// trades 行
{"ts":1795795246603,"p":0.057678,"s":8838.0,"usd":509.758164,"side":"buy"}
```

不变量：

1. **录制端绝不合并**。`sn:0` 是“变化的价位+绝对 size”，不是一档盘口；
   任何把 `b[0]` 当 best bid 的代码都会得到错误特征（本仓踩过，AUC 虚高到 0.944）。
2. 合并只在消费端做（`book_replay.iter_books` → `BookKeeper`），并且**盘口交叉即该 market 作废**，
   直到下一次快照。
3. 快照只在订阅/重连时出现；实测每小时 20–25 个快照，7.88 M 帧里只有 1 256 个快照。
4. 快照被截断：订阅时 10 档、增量合并上限 20 档（`MAX_LEVELS`）——深度特征最多到 20 档。
5. 同一 `(venue, symbol, hour)` **只允许一个写者**。

---

## 2. 环境与依赖

- 任意能访问 venue WS 的机器（录制**不需要密钥**，也不需要能下单）。
- `uv`、`websockets`；系统时钟需 NTP/chrony 同步（时间戳来自 venue，但文件切分按本机 UTC 小时）。
- 磁盘：51 标的 ≈ **1.9 GB / 24 h**；建议 3 倍余量。
- 目标机没有 `rsync` 时用 `tar czf - … | ssh host 'tar xzf - -C /opt/…'`。

---

## 3. 标准操作

### 3.1 单标的连通性

```bash
uv run --quiet --with websockets python 05_lighter_mm/recorder.py \
  --venue rh --symbols INTC --minutes 2
```

期望：`[recorder] 0.3m rows=… idle=0.0s INTC:…`，且 `books-INTC` 与 `trades-INTC` 都在长。

### 3.2 分组与常驻

候选清单（每行一个 symbol）：

```
05_lighter_mm/candidates/rh.txt          # 11–16 个（含 SPY/QQQ/NVDA/INTC/XAG）
05_lighter_mm/candidates/mainnet_a.txt   # 20 个
05_lighter_mm/candidates/mainnet_b.txt   # 19 个
```

单元（`systemd --user` 或 systemd）：

```ini
ExecStart=/usr/bin/systemd-inhibit --what=sleep --who=lighter-recorder --mode=block \
  /home/da/.local/bin/uv run --quiet --with websockets python 05_lighter_mm/recorder.py \
  --venue rh --symbols-file 05_lighter_mm/candidates/rh.txt \
  --registry params/params.json --minutes 1440
```

为什么要 `systemd-inhibit`：本机 suspend 一次就制造了**整点缺失 1 小时**（UTC 12 点全部标的没有文件），
事后无法回补。实测那 1 小时里 51 个标的全部缺该 UTC 小时的 `books-*.jsonl` 与 `trades-*.jsonl`。

### 3.3 健康检查（每次启动 / 每天）

```bash
python3 05_lighter_mm/book_replay.py --root data/raw --venue rh
```

看四项：`rows`、`snapshot`、`crossed`、`dropped_invalid`。
`crossed > 0` 表示合并出了交叉盘口（数据或合并逻辑有问题）；`dropped_invalid` 占比应 <1 %。

### 3.4 覆盖率与洞

pipeline 的 `1b/5` 步骤等价于：

```bash
# 逐标的：覆盖率 = 相邻帧间隔 ≤5min 的时间总和 / 首末跨度
python3 - <<'PY'
import glob, json, os
GAP=300_000; out={}
for venue in os.listdir("data/raw"):
    for sym in sorted(os.listdir(f"data/raw/{venue}")):
        fs=sorted(glob.glob(f"data/raw/{venue}/{sym}/books-*.jsonl"))
        if not fs: continue
        ts=[]
        for f in fs:
            for line in open(f):
                try: ts.append(int(line[6:line.index(",",6)]))
                except ValueError: pass
        ts.sort(); cov=0; seg=ts[0]; holes=[]
        for a,b in zip(ts,ts[1:]):
            if b-a>GAP: cov+=a-seg; holes.append((a,b)); seg=b
        cov+=ts[-1]-seg
        out[f"{venue}:{sym}"]={"coverage_h":round(cov/3.6e6,2),
                               "wall_h":round((ts[-1]-ts[0])/3.6e6,2),
                               "holes":len(holes)}
json.dump(out, open("data/coverage.json","w"), indent=1)
print("markets", len(out))
PY
```

判定：`coverage_h / wall_h ≥ 0.9` 为合格；每个洞都要能归因（suspend / 连接停顿 / venue 维护）。

### 3.5 预热文件（供实盘使用）

```bash
uv run --quiet --with pandas --with numpy python 05_lighter_mm/make_warmup.py \
  --venue rh --symbols INTC --seconds 900 --out warmup
```

产物 `warmup/<venue>/<SYM>.jsonl`，每行 `{"k":"b"|"t", ...}`。
**只保留最近 900 s**；`run_mm` 加载时以 `now-900s` 截断，更早的整段丢弃（防“过期盘口喂进窗口”）。

---

## 4. 我们实际踩过的坑（逐条）

| # | 现象 | 根因 | 处置 / 现状 |
|---|---|---|---|
| 1 | 所有标的同时缺整点文件 | 主机 suspend | `systemd-inhibit --what=sleep`；已发生的无法回补 |
| 2 | 4 次 6–28 min 静默（三组进程同时） | venue 对我们的长连接静默挂起 | `stream()` 30 s 无帧即按死连接处理；退避 1→60 s，**收到首帧才复位** |
| 3 | 旧退避逻辑让 28 min 洞里发生 ~50 次重连 | 连上就重置 backoff | 已改：只有收到数据才重置 |
| 4 | USO 出现 7 655 行时间戳倒序 | 我的组与用户的 PRE 任务同时写同一小时文件 | 隔离到 `data/raw_dualwriter/rh/USO/`，并从我的组移除 USO；**一写者规则** |
| 5 | 快照只有 10/20 档，深度特征算不到 | 交易所截断 | 特征只用前 5/10 档，文档写明 |
| 6 | 逐笔数量异常少（DOGE 1 996 笔/11.6 h） | venue 对 trade 频道抽样 | 禁止用逐笔算绝对成交率；只能相对比较 |
| 7 | “缺失 06/07/08” 假警报 | 文件名切片 `[6:19]` 把 `.j` 也算进去 | 切片用 `[6:17]`；报告改为按 ts 计算 |
| 8 | 覆盖率 100 % 但训练全是洞 | 覆盖率按“首末跨度”算，洞被平均掉 | 覆盖率与 `holes` 分开报告 |
| 9 | 关机/重启后进程没了 | 手工 nohup | 改用 systemd 单元 + `Restart=always` |
| 10 | 目标机没有 rsync | 基础镜像精简 | `tar | ssh` |

---

## 5. 数据质量验收（可勾选）

- [ ] `book_replay`：`crossed = 0`，`dropped_invalid / rows < 1 %`
- [ ] 每标的 `coverage_h / wall_h ≥ 0.90`
- [ ] 每标的快照数 15–30（异常多 = 频繁重连，要查）
- [ ] `data/update_rates.json`：无标的 < 60 帧/小时（死报价）
- [ ] 逐笔与盘口时间戳同源，偏移 < 5 s
- [ ] `data/raw_dualwriter/` 非空时，对应标的必须从训练集排除
- [ ] 录制服务 `NRestarts=0`；重启必须有日志归因

---

## 6. 换交易所适配

录制器与交易所的接缝只有两处：

1. `lighter_client.VENUES[venue]`：`ws` 地址（以及 REST 用于 registry）。
2. `parse_book(msg) -> BookSnapshot`、`parse_trades(msg) -> [{ts_ms, price, size, usd, taker_side, market_id}]`。

要求：
- `taker_side` 必须由 maker 方向反推（`is_maker_ask=True` → taker 买）。
- 若该所不提供 `usd`，用 `price*size` 现算并在解析层标注。
- 若快照带 `market_id` 就填，否则用 `market_id_from_msg` 从 channel 解析。

新增一家所的验收：`book_replay` 的 `crossed=0`、`dropped_invalid<1%`、连续 10 分钟行数稳定。

---

## 7. 附录：本仓真实数字（2026-11-28 01:55 时点）

| 项 | 值 |
|---|---|
| 市场数 | 56（rh 17 + mainnet 39） |
| book 帧 / 快照 / 逐笔 | 7,880,793 / 1,256 / 200,118 |
| 体积 | 1.1 GB（11.6 h） |
| 1 s 网格可标注行 | 1,043,793 |
| 双侧报价覆盖 | 56/56 = 100 % |
| 半价差中位 | 4.44 bps（<1：3 个；<2：6；<5：31；≥10：8） |
| 洞 | 1 个 1 h（suspend）+ 4 个 5.6–28 min（连接） |

下游消费方：SOP-02（筛选）、SOP-03（训练）、SOP-04（预热）。
