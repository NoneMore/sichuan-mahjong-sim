"""Train MLP and suit/rank ResNet BC policies on the prepared mmap cache."""

from __future__ import annotations

import os
import subprocess
import sys

WORK_DIR = "/content"
CACHE = "/content/bc-cache"
RUN_MLP = "/content/bc-run-mlp"
RUN_RESNET = "/content/bc-run-resnet"
EPOCHS = os.environ.get("MAHJONG_EPOCHS", "2")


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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("ADAPTATION: no CUDA device; training on cpu", flush=True)

    bc = [sys.executable, "-m", "mahjong_bc"]
    transfer = ["--batch-transfer", "cuda-prefetch", "--pinned-limit-mib", "64"] if device == "cuda" else []

    run(
        bc
        + [
            "train",
            "--dataset",
            CACHE,
            "--output",
            RUN_MLP,
            "--seed",
            "7",
            "--epochs",
            EPOCHS,
            "--batch-size",
            "64",
            "--learning-rate",
            "0.001",
            "--device",
            device,
        ]
    )
    run(
        bc
        + [
            "train",
            "--dataset",
            CACHE,
            "--output",
            RUN_RESNET,
            "--architecture",
            "suit-rank-resnet",
            "--state-hidden",
            "256",
            "--scorer-hidden",
            "128",
            "--activation",
            "relu",
            "--seed",
            "7",
            "--epochs",
            "1",
            "--batch-size",
            "64",
            "--learning-rate",
            "0.001",
            "--weight-decay",
            "0.01",
            "--device",
            device,
            *transfer,
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
