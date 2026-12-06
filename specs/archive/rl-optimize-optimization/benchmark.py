"""Paired fresh-process CUDA Optimize timing from copies of common anchors."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

ARMS = ("baseline", "exact", "eager", "graphs")


def rebind(directory, mode):
    """Benchmark copies only: change source and backend, not learned state or RNG."""
    from mahjong_rl.config import TrainConfig
    from mahjong_rl.recovery import compatibility, read_commit, write_commit

    commit = read_commit(directory)
    if mode != "baseline":
        commit["config"]["optimize_cuda"] = "eager" if mode == "foreach" else mode
        for name, optimizer in commit["optimizers"].items():
            settings = commit["config"][f"{name}_optimizer"]
            settings.pop("fused", None)
            settings.pop("capturable", None)
            if mode == "foreach":
                settings["foreach"] = True
            if mode != "exact":
                for slot in optimizer["state"].values():
                    for key, value in slot.items():
                        if value.ndim == 4:
                            slot[key] = value.contiguous()
    config = TrainConfig.from_dict(commit["config"])
    commit["config"] = config.to_dict()
    if mode != "baseline":
        for name, optimizer in commit["optimizers"].items():
            group = optimizer["param_groups"][0]
            settings = commit["config"][f"{name}_optimizer"]
            for option in ("foreach", "fused", "capturable"):
                group[option] = settings[option]
    commit["compatibility"] = compatibility(config)
    write_commit(directory, commit)
    return commit, config


def worker_env(root):
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(root.resolve() / name) for name in ("online", "python", "rl")
        ),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }


def worker(source, directory, arm):
    import torch
    from mahjong_rl import run

    torch.use_deterministic_algorithms(True)
    shutil.copytree(source, directory)
    commit, config = rebind(directory, arm)
    device = config.device
    optimize_owner = run if arm == "baseline" else run.OptimizeRuntime
    original_write = run.write_commit
    original_optimize = optimize_owner.optimize
    end, starts = [], []
    before = commit["progress"]["version"]

    def measured_optimize(*args, **kwargs):
        started = perf_counter()
        metrics = original_optimize(*args, **kwargs)
        starts.append(perf_counter() - started)
        return metrics

    def measured_write(path, state):
        original_write(path, state)
        torch.cuda.synchronize(device)
        end.append(perf_counter())

    with (
        patch.object(run, "write_commit", measured_write),
        patch.object(optimize_owner, "optimize", measured_optimize),
    ):
        report = run.resume(directory, iteration_limit=3)
    assert report["progress"]["version"] == before + 3 and len(end) == len(starts) == 3
    print(
        json.dumps(
            {
                "iteration_ms": [(b - a) * 1000 for a, b in pairwise(end)],
                "optimize_ms": [t * 1000 for t in starts[1:]],
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path, default=Path.cwd())
    parser.add_argument(
        "--anchors", type=Path, help="contains det-anchor-7 and det-anchor-17"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--worker", nargs=3, metavar=("ANCHOR", "DIRECTORY", "ARM"))
    args = parser.parse_args()
    if args.worker:
        source, directory, arm = args.worker
        worker(Path(source), Path(directory), arm)
        return
    if (
        not args.anchors
        or not args.out
        or ("baseline" in args.arms and not args.baseline)
    ):
        parser.error("provide --anchors, --out and --baseline when timing main")
    if len(args.arms) < 2 or len(set(args.arms)) != len(args.arms):
        parser.error("choose at least two distinct timing arms")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {}

    def trial(seed, name, arm):
        root = args.baseline if arm == "baseline" else args.candidate
        folder = args.out / f"{seed}-{name}-{arm}"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str((args.anchors / f"det-anchor-{seed}").resolve()),
            str(folder.resolve()),
            arm,
        ]
        completed = subprocess.run(
            command, env=worker_env(root), check=True, stdout=subprocess.PIPE, text=True
        )
        result = json.loads(completed.stdout)
        print(seed, name, arm, result, flush=True)
        return result

    def drift(a, b, key):
        return abs(sum(a[key]) - sum(b[key])) / sum(a[key])

    for seed in (7, 17):
        calibration = {
            arm: [trial(seed, f"drift{i}", arm) for i in range(2)]
            for arm in dict.fromkeys((args.arms[0], "eager"))
            if arm in args.arms
        }
        blocks = []
        for i in range(3):
            order = args.arms if i % 2 == 0 else reversed(args.arms)
            blocks.append({arm: trial(seed, f"pair{i}", arm) for arm in order})
        manifest[seed] = {
            "calibration": calibration,
            "blocks": blocks,
            "drift": {
                arm: {key: drift(*pair, key) for key in ("iteration_ms", "optimize_ms")}
                for arm, pair in calibration.items()
            },
            "paired_reduction": {
                f"{base}-{candidate}": {
                    key: [
                        1 - sum(block[candidate][key]) / sum(block[base][key])
                        for block in blocks
                    ]
                    for key in ("iteration_ms", "optimize_ms")
                }
                for base, candidate in (
                    ("baseline", "exact"),
                    ("baseline", "eager"),
                    ("baseline", "graphs"),
                    ("eager", "graphs"),
                )
                if base in args.arms and candidate in args.arms
            },
            "median_ms": {
                arm: {
                    key: median(sum(block[arm][key]) / 2 for block in blocks)
                    for key in ("iteration_ms", "optimize_ms")
                }
                for arm in args.arms
            },
        }
        (args.out / "results.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
