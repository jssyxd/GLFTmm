"""Export an omp session JSONL into a self-contained, secret-masked HTML transcript.

What is kept: every user message, assistant text, thinking block, tool call and tool
result, in order, with timestamps.  Anything that looks like a credential (private
keys, API keys, bearer tokens, passwords, IP addresses, user:pass URLs) is masked in
the middle with `*` so the transcript stays readable but not usable.

Usage:
  python scripts/export_omp_dialogue.py \
      --session ~/.omp/agent/sessions/<project>/<session>.jsonl \
      --out 20261127对话-主会话.html \
      --title "GLFTmm → Lighter 迁移（主会话）"
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
from collections import Counter

# ---------------------------------------------------------------- masking
# A 64-hex key (Ethereum-style, what the credential file holds) and a 128-hex key
# (Lighter-style) must both be masked; the optional second group keeps the
# \b anchor from matching only the first half of a 128-hex key.
_PRIVATE_KEY = re.compile(r"\b0x[0-9a-fA-F]{64}(?:[0-9a-fA-F]{64})?\b")
_HEX64 = re.compile(r"\b(?<!0x)[0-9a-fA-F]{64}\b")
_ADDR = re.compile(r"\b0x[0-9a-fA-F]{40}\b")
_BEARER = re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9._\-]{8,})")
_ENV_SECRET = re.compile(
    r"(?i)(\b[A-Z0-9_]*(?:API[_]?KEY|SECRET|PASSWORD|PASSWD|TOKEN|PRIVATE[_]?KEY|SEED|MNEMONIC)[A-Z0-9_]*\s*[=:]\s*)"
    r"(['\"]?)([^\s'\"]{4,})\2")
_URL_CRED = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^/\s:@]+):([^/\s@]+)@")
_IPV4 = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
# account indexes: the repo rule (README, commit b7542aa) forbids them in any tracked
# file, and they are per-account identifiers that pin a live trading account.
# Forms seen in transcripts: "#<idx>", "账户索引号：#<idx>", "账户 #<idx>",
# "account_index=<idx>", "AccountIndex":<idx>, "LH_ACCOUNT=<idx>", "Account <idx>",
# "value=<idx>" (Lighter REST), "ro:<idx>:single:<expiry>:<hex>" (auth token).
# The gap between keyword and digits is restricted to separators, so prose like
# "account has 100000" is not touched.
_ACCOUNT_INDEX = re.compile(
    r"(?i)((?:账户索引|账户|account[\s_]?index|accountindex|account|lh_account|rh_account)"
    r"[\s\"'=:：#,号\[\]]{0,4}?)(\d{4,9})\b")
_ACCOUNT_HASH = re.compile(r"(?i)((?:by=index&value=|value=|ro:|index=|\"index\":)\s*)(\d{4,9})\b")
_IPV6 = re.compile(r"\b([0-9a-fA-F]{1,4}):([0-9a-fA-F]{1,4}:[0-9a-fA-F:]{4,})\b")
_EMAIL = re.compile(r"\b([A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]*@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
_SSH_CRED = re.compile(
    r"(?<![\w:/])([A-Za-z0-9._\-]{1,32})@([A-Za-z0-9*\-]+(?:\.[A-Za-z0-9*\-]+)+|(?:\d{1,3}\.\*){3})")
_CLOUD_TOKEN = re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|KGAT_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b")
_LONG_TOKEN = re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9]{16,}\b")


def _mask_middle(value: str, keep_head: int = 4, keep_tail: int = 2) -> str:
    if len(value) <= keep_head + keep_tail:
        return "*" * len(value)
    return value[:keep_head] + "*" * max(4, len(value) - keep_head - keep_tail) + value[-keep_tail:]


def mask_secrets(text: str) -> str:
    """Mask credentials/addresses, leaving enough shape to read the transcript.

    Order matters: addresses are masked before `user@host`, and emails before the SSH
    pattern, otherwise the generic `user@domain` rule eats the address and leaves the
    last octet visible.
    """
    if not text:
        return text
    text = _PRIVATE_KEY.sub(lambda m: "0x" + _mask_middle(m.group(0)[2:], 4, 4), text)
    text = _ADDR.sub(lambda m: "0x" + _mask_middle(m.group(0)[2:], 4, 4), text)
    text = _HEX64.sub(lambda m: _mask_middle(m.group(0)), text)
    text = _IPV4.sub(lambda m: f"{m.group(1)}.*.*.*", text)
    text = _IPV6.sub(lambda m: f"{m.group(1)}:" + "*" * 8, text)
    text = _EMAIL.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", text)
    text = _URL_CRED.sub(lambda m: f"{m.group(1)}{_mask_middle(m.group(2), 2, 1)}:{_mask_middle(m.group(3), 1, 1)}@", text)
    text = _ACCOUNT_INDEX.sub(lambda m: f"{m.group(1)}<RH_ACCOUNT_INDEX>", text)
    text = _ACCOUNT_HASH.sub(lambda m: f"{m.group(1)}<RH_ACCOUNT_INDEX>", text)
    text = _SSH_CRED.sub(lambda m: f"{m.group(1)}@{m.group(2)[:4] + '***'}", text)
    text = _BEARER.sub(lambda m: f"{m.group(1)} " + _mask_middle(m.group(2), 3, 2), text)
    text = _ENV_SECRET.sub(lambda m: m.group(1) + m.group(2) + _mask_middle(m.group(3), 3, 2) + m.group(2), text)
    text = _CLOUD_TOKEN.sub(lambda m: _mask_middle(m.group(0), 4, 2), text)
    text = _LONG_TOKEN.sub(lambda m: m.group(0)[:3] + "*" * 12, text)
    return text


# ---------------------------------------------------------------- html
CSS = """
:root{--fg:#1d2129;--muted:#5f6672;--bg:#f7f8fa;--card:#fff;--border:#dfe3e9;
      --user:#0b62c4;--assistant:#0f7b45;--tool:#8a5a00;--system:#6b4fa0;}
@media (prefers-color-scheme:dark){:root{--fg:#e6e8ec;--muted:#9aa1ad;--bg:#14161a;--card:#1c1f25;
      --border:#2c313a;--user:#6cb2ff;--assistant:#58d68d;--tool:#e8b44a;--system:#b79df0;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.65 -apple-system,"Segoe UI",
     "Noto Sans CJK SC",system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--border);
       padding:14px 20px}
h1{font-size:16px;margin:0 0 4px}
.meta{color:var(--muted);font-size:12px}
main{max-width:1080px;margin:0 auto;padding:18px 20px 60px}
.turn{background:var(--card);border:1px solid var(--border);border-radius:10px;
      padding:12px 14px;margin:12px 0}
.turn.user{border-left:4px solid var(--user)}
.turn.assistant{border-left:4px solid var(--assistant)}
.turn.toolResult{border-left:4px solid var(--tool);opacity:.95}
.turn.system{border-left:4px solid var(--system);background:transparent;border-style:dashed}
.role{font-size:12px;font-weight:600;letter-spacing:.02em;text-transform:uppercase}
.user .role{color:var(--user)} .assistant .role{color:var(--assistant)}
.toolResult .role{color:var(--tool)} .system .role{color:var(--system)}
.ts{color:var(--muted);font-size:11px;margin-left:8px;font-weight:400;text-transform:none}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0;font:12.5px/1.5 ui-monospace,
    "SF Mono",Menlo,Consolas,monospace}
details{margin:6px 0}
summary{cursor:pointer;color:var(--muted);font-size:12px}
summary:hover{color:var(--fg)}
.thinking{border-left:2px solid var(--border);padding-left:10px;color:var(--muted);font-style:italic}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0}
td,th{border:1px solid var(--border);padding:2px 6px}
"""

BLOCK_LABEL = {"text": "text", "thinking": "thinking", "toolCall": "tool call"}


def _esc(text: str) -> str:
    return html.escape(mask_secrets(text), quote=False)


def render_blocks(content, role: str) -> str:
    out = []
    if isinstance(content, str):
        return f"<pre>{_esc(content)}</pre>"
    for block in content or []:
        if not isinstance(block, dict):
            out.append(f"<pre>{_esc(str(block))}</pre>")
            continue
        btype = block.get("type")
        if btype == "text":
            out.append(f"<pre>{_esc(block.get('text', ''))}</pre>")
        elif btype == "thinking":
            body = _esc(block.get("thinking", ""))
            out.append(f'<details><summary>thinking</summary><pre class="thinking">{body}</pre></details>')
        elif btype == "toolCall":
            name = html.escape(str(block.get("name", "tool")))
            args = json.dumps(block.get("arguments", {}), ensure_ascii=False, indent=1)
            out.append(f'<details><summary>tool call · {name}</summary><pre>{_esc(args)}</pre></details>')
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    records = []
    with open(a.session, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue

    title = a.title
    for r in records:
        if r.get("type") == "title" and not title:
            title = r.get("title") or ""
    turns = []
    counts = Counter()
    first_ts, last_ts = None, None
    for r in records:
        ts = r.get("timestamp")
        if ts:
            first_ts = first_ts or ts
            last_ts = ts
        rtype = r.get("type")
        if rtype == "custom_message":
            body = r.get("content") or ""
            if not body:
                continue
            turns.append(("system", "system note", ts, f"<pre>{_esc(body)}</pre>"))
            counts["system"] += 1
            continue
        if rtype != "message":
            continue
        msg = r.get("message") or {}
        role = msg.get("role")
        if role not in ("user", "assistant", "toolResult"):
            continue
        if role == "toolResult":
            name = msg.get("toolName") or "result"
            body = render_blocks(msg.get("content"), role)
            label = f"tool result · {html.escape(str(name))}"
            turns.append((role, label, ts, body))
        else:
            turns.append((role, role, ts, render_blocks(msg.get("content"), role)))
        counts[role] += 1

    stamp = time.strftime("%Y-%m-%d %H:%M")
    parts = [f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title or os.path.basename(a.session))}</title><style>{CSS}</style></head><body>
<header><h1>{html.escape(title or os.path.basename(a.session))}</h1>
<div class="meta">session {html.escape(os.path.basename(a.session))} · exported {stamp} ·
{counts['user']} user / {counts['assistant']} assistant / {counts['toolResult']} tool results ·
credentials and addresses masked with <code>*</code></div></header><main>"""]
    for role, label, ts, body in turns:
        when = ""
        if ts:
            try:
                when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts / 1000))
            except (TypeError, ValueError, OSError):
                when = str(ts)
        parts.append(f'<div class="turn {role}"><div class="role">{html.escape(label)}'
                     f'<span class="ts">{html.escape(when)}</span></div>{body}</div>')
    parts.append("</main></body></html>")
    out = "\n".join(parts)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(out)
    print(f"[export] {a.out} · {len(turns)} turns · {len(out)/1024/1024:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
