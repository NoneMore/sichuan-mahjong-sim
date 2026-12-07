"""Train and evaluate on the Colab GPU with this VM's storage constraints.

Two runs, both seeded and both selected by validation mean NLL:

- flat MLP with the default synchronous batch transfer (the BC control model);
- suit/rank ResNet with `cuda-prefetch`, the recipe shape used for real runs.

The baseline recipe's `--data-storage ram --ram-limit-mib 14336` cannot fit a
T4's 12.7 GiB, so storage stays on `mmap` (which requires `--num-workers 0`,
the default) and prefetch uses a small pinned budget.

Run with `colab exec --timeout 900 -s <name> -f colab/train_eval.py`.
`MAHJONG_EPOCHS` overrides the MLP epoch count (default 2).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

WORK_DIR = "/content"
CACHE = "/content/bc-cache"
RUN_MLP = "/content/bc-run-mlp"
RUN_RESNET = "/content/bc-run-resnet"
EPOCHS = os.environ.get("MAHJONG_EPOCHS", "2")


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


def summarise(run_dir: str) -> None:
    with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as handle:
        record = json.load(handle)
    summary = record["summary"]
    print(f"\n== {os.path.basename(run_dir)}", flush=True)
    print("device:", record["device_type"], "| transfer:", json.dumps(record["batch_transfer"]), flush=True)
    print("best epoch:", summary["best_epoch"], "| best val NLL:", summary["best_validation_nll"], flush=True)
    for entry in summary["history"]:
        print(
            f"  epoch {entry['epoch']}: train_nll {entry['train_nll']:.6f}, "
            f"val_nll {entry['best_validation_nll']:.6f}, samples {entry['samples']}",
            flush=True,
        )


def main() -> int:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("ADAPTATION: no CUDA device; training on cpu", flush=True)

    bc = [sys.executable, "-m", "mahjong_bc"]
    run(bc + ["cache-info", "--dataset", CACHE], cwd=WORK_DIR)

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
        ],
        cwd=WORK_DIR,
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
            "--batch-transfer",
            "cuda-prefetch",
            "--pinned-limit-mib",
            "64",
        ],
        cwd=WORK_DIR,
    )

    for run_dir in (RUN_MLP, RUN_RESNET):
        run(
            bc
            + [
                "evaluate",
                "--dataset",
                CACHE,
                "--checkpoint",
                os.path.join(run_dir, "best.pt"),
                "--split",
                "validation",
                "--device",
                device,
            ],
            cwd=WORK_DIR,
        )
        summarise(run_dir)

    print("\ntrain+eval ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
