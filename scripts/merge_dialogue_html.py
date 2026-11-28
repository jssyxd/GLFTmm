"""Merge legacy dialogue HTML exports into one de-duplicated, secret-masked document.

Two exports of the same research thread (2026-11-01, 2026-11-02) overlap heavily: the
second one re-quotes the first.  This script:

  * extracts text blocks in document order from each file,
  * normalises whitespace and drops blocks whose normalised text was already emitted
    (exact and near duplicates: same first 120 chars + same length bucket),
  * masks credentials/addresses,
  * writes one self-contained HTML with section headings per source.

CLI: python scripts/merge_dialogue_html.py A.html B.html -o merged.html
"""
from __future__ import annotations

import argparse
import hashlib
import html
import re

TAG_BLOCK = re.compile(r"<(p|div|li|h[1-6]|pre|td)[^>]*>(.*?)</\1>", re.S | re.I)
TAG_STRIP = re.compile(r"<[^>]+>")

# same masking rules as scripts/export_omp_dialogue.py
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
# account indexes: forbidden in tracked files by the repo rule (README, commit b7542aa).
# Same forms, same placeholders and same separator restriction as
# scripts/export_omp_dialogue.py.
_ACCOUNT_INDEX = re.compile(
    r"(?i)((?:账户索引|账户|account[\s_]?index|accountindex|account|lh_account|rh_account)"
    r"[\s\"'=:：#,号\[\]]{0,4}?)(\d{4,9})\b")
_ACCOUNT_HASH = re.compile(r"(?i)((?:by=index&value=|value=|ro:|index=|\"index\":)\s*)(\d{4,9})\b")
_EMAIL = re.compile(r"\b([A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]*@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")


def _mask(v: str, head: int = 4, tail: int = 2) -> str:
    if len(v) <= head + tail:
        return "*" * len(v)
    return v[:head] + "*" * max(4, len(v) - head - tail) + v[-tail:]


def mask(text: str) -> str:
    text = _PRIVATE_KEY.sub(lambda m: "0x" + _mask(m.group(0)[2:], 4, 4), text)
    text = _BEARER.sub(lambda m: f"{m.group(1)} {_mask(m.group(2))}", text)
    text = _ENV_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}{_mask(m.group(3))}{m.group(2)}", text)
    text = _ADDR.sub(lambda m: "0x" + _mask(m.group(0)[2:], 4, 4), text)
    text = _HEX64.sub(lambda m: _mask(m.group(0)), text)
    text = _IPV4.sub(lambda m: f"{m.group(1)}.*.*.*", text)
    text = _URL_CRED.sub(lambda m: f"{m.group(1)}{m.group(2)}:***@", text)
    text = _ACCOUNT_INDEX.sub(lambda m: f"{m.group(1)}<RH_ACCOUNT_INDEX>", text)
    text = _ACCOUNT_HASH.sub(lambda m: f"{m.group(1)}<RH_ACCOUNT_INDEX>", text)
    text = _EMAIL.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", text)
    return text


def blocks(path: str):
    raw = open(path, encoding="utf-8", errors="replace").read()
    for m in TAG_BLOCK.finditer(raw):
        inner = TAG_STRIP.sub(" ", m.group(2))
        text = html.unescape(inner)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) >= 20:
            yield text


def fingerprint(text: str) -> str:
    return hashlib.sha1((text[:120] + "|" + str(len(text) // 40)).encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="GLFT/Lighter 研究对话（合并去重）")
    a = ap.parse_args()

    seen: set[str] = set()
    kept: list[tuple[str, str]] = []
    per_file = {}
    for path in a.inputs:
        n_in = n_out = 0
        for text in blocks(path):
            n_in += 1
            fp = fingerprint(text)
            if fp in seen:
                continue
            seen.add(fp)
            kept.append((path, text))
            n_out += 1
        per_file[path] = (n_in, n_out)

    parts = [f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>{html.escape(a.title)}</title>
<style>
body{{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px/1.65 -apple-system,"Noto Sans CJK SC",sans-serif;color:#1a1a1a}}
h1{{font-size:1.5rem}} h2{{margin-top:2.5rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}}
.blk{{margin:.7rem 0;padding:.6rem .8rem;border-left:3px solid #e5e5e5;background:#fafafa;white-space:pre-wrap}}
.meta{{color:#666;font-size:.9rem}}
</style></head><body><h1>{html.escape(a.title)}</h1>"""]
    parts.append("<p class='meta'>来源：" + "、".join(html.escape(p) for p in a.inputs) +
                 "。已按块去重并屏蔽私钥/IP/邮箱/凭证。</p>")
    cur = None
    for path, text in kept:
        if path != cur:
            cur = path
            n_in, n_out = per_file[path]
            parts.append(f"<h2>{html.escape(path)} <span class='meta'>({n_out}/{n_in} 块保留)</span></h2>")
        parts.append(f"<div class='blk'>{html.escape(mask(text))}</div>")
    parts.append("</body></html>")
    open(a.out, "w", encoding="utf-8").write("\n".join(parts))

    total_in = sum(v[0] for v in per_file.values())
    print(f"blocks in={total_in} kept={len(kept)} -> {a.out}")
    for p, (i, o) in per_file.items():
        print(f"  {p}: {i} -> {o}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
