"""Record the frozen checkpoint's validation metrics before snapshotting.

`verify_restore.py` compares a restored VM against this file, so run it once per
training run that matters, before `snapshot.py`.

Run with `colab exec --timeout 400 -s <name> -f colab/eval_before.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys

WORK_DIR = "/content"
CACHE = "/content/bc-cache"
CHECKPOINT = "/content/bc-run-mlp/best.pt"
OUT = "/content/bc-run-mlp/eval-before.json"


def main() -> int:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("$ mahjong_bc evaluate", CHECKPOINT, flush=True)
    result = subprocess.run(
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
            OUT,
        ],
        cwd=WORK_DIR,
    )
    if result.returncode != 0:
        return result.returncode

    with open(OUT, encoding="utf-8") as handle:
        metrics = json.load(handle)["metrics"]
    print("nll:", metrics["nll"], "| top1:", metrics["top1"], "| decisions:", metrics["decisions"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
