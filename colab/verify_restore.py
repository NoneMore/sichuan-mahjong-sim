"""Prove a restored VM holds the same artifacts as the snapshot source.

Re-verifies the prepared cache and re-evaluates the restored `best.pt`, then
compares the result with the metrics the source VM recorded before snapshotting
(`bc-run-mlp/eval-before.json`, produced by `colab/eval_before.py`).

Run with `colab exec --timeout 400 -s <name> -f colab/verify_restore.py`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

WORK_DIR = "/content"
CACHE = "/content/bc-cache"
CHECKPOINT = "/content/bc-run-mlp/best.pt"
BEFORE = "/content/bc-run-mlp/eval-before.json"
AFTER = "/content/eval-after.json"


def find_binary(name: str) -> str:
    for candidate in (
        f"/content/bin/{name}",
        shutil.which(name),
        f"/content/sichuan-mahjong-sim/target/release/{name}",
    ):
        if candidate and os.path.isfile(candidate):
            return candidate
    print(f"FAILED: {name} not found; run colab/restore.py or colab/bootstrap.py first", flush=True)
    sys.exit(2)


def capture(cmd: list[str], **kwargs) -> str:
    print("\n$ " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    print((result.stdout or "").strip()[-1500:], flush=True)
    if result.returncode != 0:
        print((result.stderr or "").strip()[-2000:], flush=True)
        sys.exit(result.returncode)
    return result.stdout


def installed_commit() -> str:
    manifest = "/content/bin/manifest.json"
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as handle:
            commit = json.load(handle).get("commit")
            if commit:
                return commit
    try:
        import mahjong_eval

        commit = mahjong_eval.compiled_source()["extension"].get("git_commit")
        if commit:
            return commit
    except Exception:
        pass
    if os.path.isdir("/content/sichuan-mahjong-sim/.git"):
        return capture(["git", "-C", "/content/sichuan-mahjong-sim", "rev-parse", "HEAD"]).strip()
    return "unknown"


def main() -> int:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prepare = find_binary("bc-prepare")
    verify = capture([prepare, "verify", "--cache", CACHE], cwd=WORK_DIR)
    print("commit:", installed_commit(), flush=True)

    if not os.path.exists(BEFORE):
        print(f"FAILED: {BEFORE} is missing; it must be recorded before snapshotting", flush=True)
        return 2

    capture(
        [
            sys.executable,
            "-m",
            "mahjong_bc",
            "evaluate",
            "--dataset",
            CACHE,
            "--checkpoint",
            CHECKPOINT,
            "--split",
            "validation",
            "--device",
            device,
            "--output",
            AFTER,
        ],
        cwd=WORK_DIR,
    )

    with open(BEFORE, encoding="utf-8") as handle:
        before = json.load(handle)
    with open(AFTER, encoding="utf-8") as handle:
        after = json.load(handle)

    print("\ncache:", verify.strip().splitlines()[-1], flush=True)
    print("dataset identity equal:", before["dataset_identity"] == after["dataset_identity"], flush=True)
    print("nll equal:", before["metrics"]["nll"] == after["metrics"]["nll"], flush=True)
    print("top1 equal:", before["metrics"]["top1"] == after["metrics"]["top1"], flush=True)
    print("decisions equal:", before["metrics"]["decisions"] == after["metrics"]["decisions"], flush=True)
    print("nll:", after["metrics"]["nll"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
