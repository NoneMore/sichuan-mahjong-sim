"""Compare a frozen `best.pt` against the native heuristic teacher.

`--seeds` must belong to the frozen split, so validation seeds are derived from
the extension's own split function rather than reused from the 50k-corpus
examples. The comparison needs only the checkpoint: no dataset, no run directory.

Run with `colab exec --timeout 900 -s <name> -f colab/online_compare.py`.
"""

from __future__ import annotations

import subprocess
import sys
from itertools import count, islice

WORK_DIR = "/content"
CHECKPOINT = "/content/bc-run-mlp/best.pt"
OUT = "/content/online-eval-smoke"
SEED_COUNT = 2


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    with subprocess.Popen(cmd, cwd=WORK_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(line.rstrip("\n"), flush=True)
        if code := process.wait():
            raise SystemExit(code)


def main() -> int:
    import torch

    import mahjong_eval

    device = "cuda" if torch.cuda.is_available() else "cpu"
    validation_seeds = (seed for seed in count() if mahjong_eval.seed_split(seed) == "validation")
    seeds = ",".join(map(str, islice(validation_seeds, SEED_COUNT)))

    run(
        [
            sys.executable,
            "-m",
            "mahjong_eval",
            "compare",
            "--checkpoint",
            CHECKPOINT,
            "--split",
            "validation",
            "--seeds",
            seeds,
            "--out",
            OUT,
            "--batch-size",
            "64",
            "--concurrent-games",
            "6",
            "--device",
            device,
        ]
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
