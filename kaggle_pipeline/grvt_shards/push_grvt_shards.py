"""Package the trainer and push N sharded GRVT matrix kernels.

The full 109-symbol tape is long enough that one CPU session can hit the 12 h
cap.  Each shard owns symbols ``i::N``, streams its child's stdout, and rewrites
the venue index after every symbol.  ``merge_matrix.py`` rebuilds the final index
from the downloaded per-symbol matrices, so a shard that dies still contributes.

Usage:
  python kaggle_pipeline/grvt_shards/push_grvt_shards.py --shards 6 --dry-run
  KAGGLE_USERNAME=<user> python ... --shards 6          # create dataset + push
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CODE = REPO / "05_lighter_mm"
BUILD = HERE / "build"
DATASET_ID = "grvt-mm-code-v3"


def notebook(shard_index: int, shard_count: int,
             recording: str = "grvt-market-recording") -> dict:
    def cell(kind: str, source: str) -> dict:
        body = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
        if kind == "code":
            body.update({"execution_count": None, "outputs": []})
        return body

    setup = f'''import json
import os
import shutil
import subprocess
import sys
import time

WORK = "/kaggle/working"
CODE = os.path.join(WORK, "code", "05_lighter_mm")
RAW = os.path.join(WORK, "raw", "grvt")
OUT = os.path.join(WORK, "matrix")
SHARD_INDEX = {shard_index}
SHARD_COUNT = {shard_count}
BACKEND = os.environ.get("BACKEND", "lightgbm")
TARGET_POS_RATE = os.environ.get("TARGET_POS_RATE", "0.10")
MIN_ROWS_TOX = os.environ.get("MIN_ROWS_TOX", "300")

for path in (WORK, os.path.join(WORK, "code"), CODE, RAW, OUT):
    os.makedirs(path, exist_ok=True)
print("input datasets:", sorted(os.listdir("/kaggle/input")))
print(f"shard {{SHARD_INDEX}}/{{SHARD_COUNT}} backend={{BACKEND}}")
'''

    link = '''def _find_dir(name):
    """Kaggle mounts datasets at /kaggle/input/<slug> or /kaggle/input/datasets/<slug>."""
    direct = os.path.join("/kaggle/input", name)
    if os.path.isdir(direct):
        return direct
    nested = os.path.join("/kaggle/input", "datasets", name)
    if os.path.isdir(nested):
        return nested
    for base, dirs, _files in os.walk("/kaggle/input"):
        if name in dirs:
            return os.path.join(base, name)
    raise FileNotFoundError(f"{name} not found under /kaggle/input: "
                            f"{sorted(os.listdir('/kaggle/input'))}")


def _marker_dir(root, marker):
    if os.path.exists(os.path.join(root, marker)):
        return root
    for base, _dirs, files in os.walk(root):
        if marker in files:
            return base
    return root


code_src = _marker_dir(_find_dir("grvt-mm-code-v3"), "model_matrix.py")
for name in os.listdir(code_src):
    src = os.path.join(code_src, name)
    if os.path.isfile(src):
        shutil.copy(src, os.path.join(CODE, name))
print("code modules:", len([n for n in os.listdir(CODE) if n.endswith(".py")]))

recording_dir = _find_dir("__RECORDING__")
entries = sorted(d for d in os.listdir(recording_dir)
                 if os.path.isdir(os.path.join(recording_dir, d)))
if not entries:
    # the recording is one archive per symbol; descend if they sit one level down
    for base, dirs, _files in os.walk(recording_dir):
        if dirs:
            entries = sorted(dirs)
            recording_dir = base
            break
print(f"{len(entries)} symbol directories in the recording")

linked = 0
for entry in entries:
    outer = os.path.join(recording_dir, entry)
    inner = os.path.join(outer, entry)
    source = inner if os.path.isdir(inner) else outer
    target = os.path.join(RAW, entry)
    if not os.path.exists(target):
        os.symlink(source, target)
    linked += 1
print(f"linked {linked} symbols into {RAW}")
'''

    run = '''cmd = [
    sys.executable, "-u", os.path.join(CODE, "model_matrix.py"),
    "--root", os.path.join(WORK, "raw"),
    "--venue", "grvt",
    "--symbols", "all",
    "--out", OUT,
    "--horizons", "1,5,15,30",
    "--params-file", os.path.join(CODE, "params_grvt.json"),
    "--shard-index", str(SHARD_INDEX),
    "--shard-count", str(SHARD_COUNT),
    "--backend", BACKEND,
    "--k-mode", "rate",
    "--target-pos-rate", TARGET_POS_RATE,
    "--min-rows-tox", MIN_ROWS_TOX,
    "--min-pos-tox", "30",
]
print(" ".join(cmd), flush=True)
started = time.time()
# Stream the child's stdout: a timeout then leaves a readable log instead of an
# empty cell. capture_output=True was why the previous run showed no progress.
proc = subprocess.Popen(cmd, cwd=WORK, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print(f"exit {rc} in {time.time() - started:.1f}s", flush=True)
'''

    summary = '''venue_matrix = os.path.join(OUT, "grvt", "matrix.json")
if os.path.exists(venue_matrix):
    blob = json.load(open(venue_matrix))
    print("symbols:", len(blob["symbols"]))
    print("summary:", json.dumps(blob["summary"], indent=1))
    usable = []
    for symbol, entry in blob["symbols"].items():
        for cell in entry["cells"]:
            if cell.get("usable"):
                usable.append((symbol, cell["kind"], cell["state"],
                               cell["horizon_s"], cell.get("usable_sides")))
    print(f"usable cells: {len(usable)}")
    for row in usable:
        print("  ", row)
else:
    print("the venue matrix was not written:", venue_matrix)
'''

    link = link.replace("__RECORDING__", recording)
    return {
        "cells": [
            cell("markdown", "# GRVT model matrix (sharded)\n\n"
                             "One cell per symbol, market state, kind and horizon. This shard runs "
                             "a disjoint slice of the 109 symbols; the venue index is rewritten "
                             "after every symbol.\n"),
            cell("code", setup),
            cell("code", link),
            cell("code", run),
            cell("code", summary),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python", "version": "3.12.0"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def which_kaggle() -> str:
    exe = shutil.which("kaggle")
    if not exe:
        raise SystemExit("kaggle CLI not found on PATH")
    return exe


def run(cmd: list[str], dry: bool) -> None:
    print("$", " ".join(cmd))
    if dry:
        return
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME", ""))
    ap.add_argument("--dry-run", action="store_true",
                    help="write the notebook/metadata trees but do not upload")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--recording", default="grvt-market-recording")
    a = ap.parse_args()
    if not a.user and not a.dry_run:
        raise SystemExit("set --user or KAGGLE_USERNAME")

    kaggle = which_kaggle()
    if BUILD.exists():
        shutil.rmtree(BUILD)
    code_dir = BUILD / DATASET_ID
    code_dir.mkdir(parents=True)
    for path in sorted(CODE.glob("*.py")):
        shutil.copy(path, code_dir / path.name)
    shutil.copy(CODE / "params" / "params_grvt.json", code_dir / "params_grvt.json")
    (code_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": "GRVT matrix trainer code",
        "id": f"{a.user}/{DATASET_ID}" if a.user else f"<user>/{DATASET_ID}",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2), encoding="utf-8")
    print(f"code dataset: {len(list(code_dir.glob('*.py')))} modules -> {code_dir}")

    if not a.skip_dataset:
        # create() fails when the dataset already exists; version() then adds a
        # new revision instead of overwriting one the running kernels may read.
        listing = subprocess.run([kaggle, "datasets", "list", "--user", a.user,
                                  "--page-size", "100", "--format", "json"],
                                 capture_output=True, text=True).stdout
        try:
            refs = {row.get("ref") for row in json.loads(listing or "[]")}
        except json.JSONDecodeError:
            refs = set()
        if f"{a.user}/{DATASET_ID}" in refs:
            run([kaggle, "datasets", "version", "-p", str(code_dir),
                 "-m", "trainer: shard, 3-way split, per-side usable, rate k"], a.dry_run)
        else:
            run([kaggle, "datasets", "create", "-p", str(code_dir), "--dir-mode", "zip"],
                a.dry_run)

    for i in range(a.shards):
        slug = f"grvt-model-matrix-shard-{i}"
        kdir = BUILD / slug
        kdir.mkdir(parents=True)
        (kdir / "grvt-model-matrix-training.ipynb").write_text(
            json.dumps(notebook(i, a.shards, a.recording), indent=1), encoding="utf-8")
        (kdir / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{a.user}/{slug}" if a.user else f"<user>/{slug}",
            "title": slug,
            "code_file": "grvt-model-matrix-training.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{a.user}/{a.recording}",
                                f"{a.user}/{DATASET_ID}"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }, indent=2), encoding="utf-8")
        run([kaggle, "kernels", "push", "-p", str(kdir)], a.dry_run)

    print(f"generated {a.shards} shards under {BUILD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
