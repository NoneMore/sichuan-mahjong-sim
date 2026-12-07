"""Compare a frozen `best.pt` against the native heuristic teacher.

`--seeds` must belong to the frozen split, so validation seeds are derived from
the extension's own split function rather than reused from the 50k-corpus
examples. The comparison needs only the checkpoint: no dataset, no run directory.

Run with `colab exec --timeout 900 -s <name> -f colab/online_compare.py`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

WORK_DIR = "/content"
CHECKPOINT = "/content/bc-run-mlp/best.pt"
OUT = "/content/online-eval-smoke"
SEED_COUNT = 2


def run(cmd: list[str], **kwargs) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, **kwargs
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip("\n"), flush=True)
    code = process.wait()
    if code != 0:
        print(f"FAILED ({code}): {' '.join(cmd)}", flush=True)
        sys.exit(code)
    return code


def main() -> int:
    import torch

    import mahjong_eval

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds: list[int] = []
    seed = 0
    while len(seeds) < SEED_COUNT:
        if mahjong_eval.seed_split(seed) == "validation":
            seeds.append(seed)
        seed += 1
    print("validation seeds:", seeds, flush=True)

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
            ",".join(str(value) for value in seeds),
            "--out",
            OUT,
            "--batch-size",
            "64",
            "--concurrent-games",
            "6",
            "--device",
            device,
        ],
        cwd=WORK_DIR,
    )

    with open(os.path.join(OUT, "summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    print(
        "\nneural mean: {:.3f} | heuristic mean: {:.3f} | delta: {:.3f} (se {:.3f})".format(
            summary["neural_mean"],
            summary["heuristic_mean"],
            summary["delta"],
            summary["delta_se"] or 0.0,
        ),
        flush=True,
    )
    print("files:", sorted(os.listdir(OUT)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
