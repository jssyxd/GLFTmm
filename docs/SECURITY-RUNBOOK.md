# SECURITY-RUNBOOK — 凭证轮换与泄露处置

> `README.md` §安全规则 与 `SECURITY.md` 的**操作手册**：哪些凭证、怎么吊销重建、
> 轮换后如何验证仓库与目标机、什么情况下必须改写 git 历史。
> 仓库里**只允许出现变量名**，永远不出现密钥本身。

---

## 1. 凭证清单（本仓涉及的全部活跃凭证）

| # | 凭证 | 环境变量 | 存放位置 | 状态 |
|---|---|---|---|---|
| 1 | Lighter RH 链账户 | `LIGHTER_ACCOUNT_INDEX` / `LIGHTER_API_KEY_INDEX` / `LIGHTER_API_PRIVATE_KEY` | 目标机 `/root/.lighter-rh.env`（600） | 运行中 |
| 2 | Lighter 主网账户 | 同上 | 目标机 `/root/.lighter-mainnet.env`（600） | 运行中 |
| 3 | Hyperliquid API agent | `HL_AGENT_PRIVATE_KEY` | 目标机 env | **曾以明文进过 git 历史，已作废** |
| 4 | OKX API key / secret / passphrase | `OKX_API_KEY` / `OKX_SECRET_KEY` / `OKX_PASSPHRASE` | 目标机 env | **曾以明文进过 git 历史，已作废** |
| 5 | Kaggle token | `KAGGLE_USERNAME` / `KAGGLE_KEY` | 研究机 env | **仍在 `main` 的源码里（见 §3）** |
| 6 | HuggingFace token | `HF_TOKEN` | 研究机 env | 早期提交被 push protection 拦截，**已吊销** |
| 7 | CryptoHFTData API key | `CRYPTOHFTDATA_API_KEY` | 研究机 env | **仍在 `main` 的源码里（见 §3）** |

外部还有一个**不在仓库内**的凭证文件：仓库上一级目录的 `secrets/env交易所交易api.txt`
（权限 600，手工维护）。里面是 Lighter 的账户索引 / API 密钥索引 / 私钥，
**永远不要复制进仓库，也不要提交**。

---

## 2. 轮换 Lighter 凭证（本仓主力流程）

Lighter 的凭证是**按账户**的：账户索引 → API 密钥索引 → 私钥，三者是一个组合。
换掉私钥但保留索引号会让旧私钥失效、新私钥生效，这正是我们要的粒度。

### 2.1 生成新密钥

1. Lighter 前端 → 目标账户 → **API Keys** → 新建一个 key（权限：交易 / 提现最小化）。
   记录新 key 的 **密钥索引号**（不是账户索引号）。
2. 私钥导出后**只**写进目标机 env 文件：

   ```bash
   # 在目标机上，用编辑器写入（不要用 echo，避免进 shell history）
   vi /root/.lighter-rh.env
   chmod 600 /root/.lighter-rh.env
   ```

   文件内容形如（值全部占位）：

   ```
   LIGHTER_ACCOUNT_INDEX=<账户索引>
   LIGHTER_API_KEY_INDEX=<新密钥索引>
   LIGHTER_API_PRIVATE_KEY=<新私钥>
   ```

3. **不要**在本地仓库目录里放这个文件的副本；不要 `scp` 到研究机的仓库目录。

### 2.2 切换并验证

```bash
systemctl restart lighter-mm-intc
journalctl -u lighter-mm-intc -n 50 | grep -iE "order|error|auth|signature"
```

必须看到下单回报（`Placed BUY/SELL`）且**没有** `SDK signature mismatch`。
若报签名错误，多半是私钥与密钥索引号配错了（不是密钥内容错）。

### 2.3 吊销旧密钥

新密钥确认能下单**之后**，回到前端把旧密钥禁用/删除。
顺序很重要：先建新的并验证，再删旧的。否则中间有一段无凭证可用。

### 2.4 同步 `secrets/env交易所交易api.txt`

仓库外那个文件是**备份清单**，轮换后必须手工更新，否则下次换机器会拿到已吊销的密钥。
更新时同样用编辑器，并保持 600 权限。

---

## 3. 处理仍在源码里的两个密钥

以下两处**明文凭证曾在 `main` 上**：

| 文件 | 行 | 内容 |
|---|---|---|
| `kaggle_pipeline/kaggle_trainer_bridge.py` | 16 | `DEFAULT_KAGGLE_KEY`（`ac40…0d40`，由 KGAT token 提取） |
| `scripts/ingest_90d_deep_lake.py` | 23 | `API_KEY`（CryptoHFTData） |

处置步骤（**顺序不可换**）：

1. **先吊销**：去 Kaggle / CryptoHFTData 后台作废这两个 key，重新生成。
2. **再改代码**：改成读环境变量，缺变量就报错退出，不要留默认值：

   ```python
   API_KEY = os.environ["CRYPTOHFTDATA_API_KEY"]   # 不再有默认值
   ```

   `kaggle_trainer_bridge.py` 同理：`api_token` 改为构造参数必填或读 `KAGGLE_KEY`。
3. **补 `.env.example`**：仓库里只放变量名与空值，例如

   ```
   KAGGLE_USERNAME=
   KAGGLE_KEY=
   CRYPTOHFTDATA_API_KEY=
   ```

4. **验证**：`grep -rn "***REMOVED_KAGGLE_KEY***\|6f75700e28fdef57106d923117b2b83a5" .`
   必须无输出（`.git` 目录除外）。

5. **改写历史**：轮换之后旧字符串已是无效载荷，可以不改写历史；
   若要让仓库公开，再做一次 `git filter-repo --replace-text`（见 §5）。

**当前状态（2026-12-01）**：第 2、3、4 步**已执行**。

- 两个脚本都改成读环境变量且**没有默认值**，缺变量即 `KeyError` 退出。
- `.env.example` 已提交，只含变量名与空值。
- 工作树里已无这两个明文串（`grep` 只命中本手册自己的说明文字）。
- **第 1 步（吊销）尚未做，需要仓库拥有者操作**：本仓在 GitHub 上是 **public**，
  且这两个 key 仍在 git 历史里（`git log --all -S ...` 能查到）。
  在吊销之前，这两个 key 应视为已泄露。
- 第 5 步（改写历史）也尚未做。吊销之后旧串即为无效载荷，不改写历史也可以；
  若要让仓库保持公开，改写历史只解决历史里的字面量，不解决已泄露的事实。

> 本仓不为此加 `.gitignore` 条目——加 ignore 不会让已提交的密钥消失。

---

## 4. 轮换后的仓库自检

```bash
# 1) 工作树里不应有任何硬编码凭证
grep -rnE "PRIVATE_KEY\s*=\s*[\"'][^\"']+|api_key\s*=\s*[\"'][A-Za-z0-9]{16,}" --include=*.py . | grep -v "os.environ"

# 2) 提交历史里查已知的旧串（命中即说明历史未清干净）
git log --all -p -S "***REMOVED_KAGGLE_KEY***" --oneline | head

# 3) 确认凭证文件不在版本控制里
git ls-files | grep -E "\.env$|secrets/"     # 必须无输出

# 4) 确认 .gitignore 覆盖
git check-ignore -v .env params/params.json artifacts/verify/x.json
```

---

## 5. 什么情况下必须改写 git 历史

| 情形 | 处置 |
|---|---|
| 凭证**仍有效**且在公开仓库里 | 立刻吊销 → 再 `git filter-repo --replace-text` |
| 凭证**已吊销** | 不用改写历史（旧串已是死载荷）。改写会破坏所有 clone 与 PR |
| 凭证只在本机 env 文件里、从未进过 git | 不用改写 |
| 仓库要转公开 | 无论是否吊销，都建议 `git filter-repo --replace-text` 扫一遍 |

`git filter-repo` 会改写所有 commit 的 SHA。执行前：

```bash
git clone --mirror <repo-url> ../GLFTmm-backup.git   # 备份
```

---

## 6. 日常纪律

1. **凭证只进 env 文件**，不进源码、不进日志、不进对话导出。
2. `git add` 之前先 `git diff --cached` 看一遍有没有长十六进制串。
3. 对话/日志导出前先过掩码（`scripts/export_omp_dialogue.py` 会做，但仍要人眼确认）。
4. 目标机 env 文件权限必须 600；systemd 用 `EnvironmentFile=` 注入，不写进 unit 文件。
5. **凭据不是备份**：私钥丢了就在前端新建一个，不要试图从别处恢复。

---

## 7. 事故响应时间线

| 阶段 | 动作 | 时限 |
|---|---|---|
| 发现泄露 | 吊销该凭证（不是删除，是禁用） | 立即 |
| 之后 | 生成新凭证 → 写入目标机 env → 重启服务 → 验证下单 | 同日 |
| 之后 | 更新仓库外 `secrets/` 备份清单 | 同日 |
| 之后 | 清理源码里的硬编码（§3） | 一周内 |
| 之后 | 若需公开仓库，改写历史（§5） | 发布前 |

历史事实：2026-11-09 审计发现 HL / OKX / Kaggle / HF 四类凭证曾以明文进入历史；
当前工作树已清零（明文替换为 `<*_FROM_ENV>` 占位符），但**§3 的两个凭证是后加的**，
尚未处理。
