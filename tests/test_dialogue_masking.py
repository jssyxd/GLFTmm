"""Contract tests for the dialogue-export masking rules.

The repo rule (README, commit b7542aa) is that no tracked file may contain
credentials, IPs or account indexes.  Two tools enforce it on transcripts:

  scripts/export_omp_dialogue.py   masks a live session while exporting it
  scripts/merge_dialogue_html.py   masks while merging/de-duplicating exports

They must agree, otherwise a transcript exported by one and merged by the other
would leak whatever only one of them masks.
"""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_merge = _load("merge_dialogue_html", os.path.join(ROOT, "scripts", "merge_dialogue_html.py"))
_export = _load("export_omp_dialogue", os.path.join(ROOT, "scripts", "export_omp_dialogue.py"))


def _both(text):
    return _merge.mask(text), _export.mask_secrets(text)


def test_account_indexes_are_masked():
    """Every observed spelling of an account index must be replaced."""
    for text in (
        "账户索引号：#900002",
        "本账户 #900001 即此档",
        "account_index=900001",
        '"account_index":900001',
        '"AccountIndex":900001',
        "LH_ACCOUNT=900001 LH_KEY_IDX=4",
        "Account 900001 on RH: available",
        "Mainnet Lighter account #900002: API key index 4",
        "ro:900001:single:1700000000:abcdef",
        "account?by=index&value=900001",
        '"index":900001',
    ):
        merged, exported = _both(text)
        assert "900001" not in merged and "900002" not in merged, text
        assert "900001" not in exported and "900002" not in exported, text
        assert "RH_ACCOUNT_INDEX" in merged, text
        assert "RH_ACCOUNT_INDEX" in exported, text


def test_unrelated_numbers_survive_masking():
    """Masking must not eat ordinary figures: prices, counts, ids, key indices."""
    for text in (
        "account has 100000 USD",
        "price 12345.6",
        "rows=2375423",
        "API key index 4",
        "api_key_index=4",
        "market_id=30",
        "2026-11-28T09:41:37Z",
    ):
        merged, exported = _both(text)
        assert merged == text, text
        assert exported == text, text


def test_both_tools_mask_identically():
    """The two tools must not drift apart on any sample."""
    for text in (
        "账户索引号：#900002",
        "本账户 #900001",
        "account_index=900001",
        "value=900001",
        "ro:900001:single:abc",
        '"index":900001',
        "account has 100000 USD",
        "API key index 4",
    ):
        merged, exported = _both(text)
        assert merged == exported, text


def test_credentials_and_addresses_stay_masked():
    """The pre-existing rules must keep working alongside the new ones."""
    merged, exported = _both("host 203.0.113.9 key 0x" + "a" * 64)
    assert "203.0.113.9" not in merged and "203.0.113.9" not in exported
    assert "a" * 64 not in merged and "a" * 64 not in exported


def test_both_key_lengths_and_addresses_are_masked():
    """A 64-hex key, a 128-hex key and a 40-hex address must all be masked.

    The credential file holds all three shapes; the two tools previously covered
    different subsets, so a transcript could leak depending on which tool ran.
    """
    for raw in ("0x" + "ab" * 32, "0x" + "cd" * 64, "0x" + "ef" * 20):
        merged, exported = _both("value " + raw)
        for body in (raw[2:],):
            assert body not in merged, raw
            assert body not in exported, raw
        assert "0x" in merged and "0x" in exported, raw
