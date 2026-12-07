"""Train or resume PPO, export the committed policy, and compare it with BC."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from itertools import count, islice
from pathlib import Path

WORK = Path("/content")
BC_CHECKPOINT = Path(os.environ.get("MAHJONG_BC_CHECKPOINT", WORK / "bc-run-resnet/best.pt"))
RL_RUN = Path(os.environ.get("MAHJONG_RL_RUN_DIR", WORK / "rl-run-smoke"))
RL_EXPORT = Path(os.environ.get("MAHJONG_RL_EXPORT", WORK / "rl-policy-smoke.pt"))
ARENA_OUT = Path(os.environ.get("MAHJONG_ARENA_OUT", WORK / "arena-rl-vs-bc"))


def run(cmd, env: dict[str, str]) -> None:
    print("\n$ " + " ".join(map(str, cmd)), flush=True)
    with subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as process:
        for line in process.stdout:
            print(line.rstrip("\n"), flush=True)
        if code := process.wait():
            raise SystemExit(code)


def main() -> None:
    resume = os.environ.get("MAHJONG_RL_RESUME") == "1"
    ppo_iterations = os.environ.get("MAHJONG_RL_PPO_ITERS") or None
    no_graphs = os.environ.get("MAHJONG_RL_NO_CUDA_GRAPHS") == "1"
    seed_count = int(os.environ.get("MAHJONG_ARENA_SEEDS", "2"))
    if resume and not (RL_RUN / "rl_last.pt").is_file():
        raise SystemExit(f"no RL recovery commit in {RL_RUN}")
    if not resume and RL_RUN.exists():
        raise SystemExit(f"RL run already exists: {RL_RUN}; resume it or choose a new directory")
    if not BC_CHECKPOINT.is_file():
        raise SystemExit(f"missing BC checkpoint for Arena: {BC_CHECKPOINT}")
    if RL_EXPORT.resolve() == BC_CHECKPOINT.resolve():
        raise SystemExit("RL export must not overwrite the BC checkpoint")
    if ARENA_OUT.exists():
        raise SystemExit(f"Arena output already exists: {ARENA_OUT}; choose a new directory")
    if seed_count < 1:
        raise SystemExit("MAHJONG_ARENA_SEEDS must be positive")

    import mahjong_eval
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Recovery checks thread settings against those in the original run.
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rl = [sys.executable, "-m", "mahjong_rl"]
    if resume:
        cmd = [*rl, "resume", "--run-dir", RL_RUN]
        if ppo_iterations is not None:
            cmd.extend(["--ppo-iterations", ppo_iterations])
        if no_graphs:
            cmd.append("--no-cuda-graphs")
        run(cmd, env)
    else:
        config = {
            "device": device,
            "games_per_iteration": int(os.environ.get("MAHJONG_RL_GAMES_PER_ITER", "4")),
            "concurrent_games": int(os.environ.get("MAHJONG_RL_CONCURRENT_GAMES", "16")),
            "batch_size": int(os.environ.get("MAHJONG_RL_BATCH_SIZE", "16")),
        }
        if ppo_iterations is not None:
            config["ppo_iterations"] = int(ppo_iterations)
        if warmup := os.environ.get("MAHJONG_RL_WARMUP"):
            config["warmup_iterations"] = int(warmup)
        if no_graphs and device == "cuda":
            config.update(rollout_cuda_graphs=False, optimize_cuda="eager")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "rl-config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            run([*rl, "train", "--checkpoint", BC_CHECKPOINT, "--run-dir", RL_RUN, "--config", path], env)

    run([*rl, "export", "--run-dir", RL_RUN, "--out", RL_EXPORT], env)
    validation_seeds = (seed for seed in count() if mahjong_eval.seed_split(seed) == "validation")
    seeds = ",".join(map(str, islice(validation_seeds, seed_count)))
    run([sys.executable, "-m", "mahjong_eval", "arena",
         "--policy", f"rl=checkpoint:{RL_EXPORT}", "--policy", f"bc=checkpoint:{BC_CHECKPOINT}",
         "--matchup", "2v2", "--split", "validation", "--seeds", seeds, "--out", ARENA_OUT,
         "--batch-size", "64", "--concurrent-games", "6", "--device", device], env)


if __name__ == "__main__":
    main()
