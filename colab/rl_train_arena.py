"""Run recoverable PPO self-play and a 2v2 Arena matchup (RL vs BC) on Colab.

Requires a compatible `suit-rank-resnet` BC checkpoint (for example produced by
`colab/train_eval.py` at `/content/bc-run-resnet/best.pt`) and `mahjong_rl`
installed by `colab/bootstrap.py`.

Run with `colab exec --timeout 1800 -s <name> -f colab/rl_train_arena.py`.
Environment overrides:
- `MAHJONG_BC_CHECKPOINT`: initial BC checkpoint (default `/content/bc-run-resnet/best.pt`)
- `MAHJONG_RL_RUN_DIR`: RL run directory (default `/content/rl-run-smoke`)
- `MAHJONG_RL_RESUME`: set `1` to resume an existing run directory
- `MAHJONG_RL_GAMES_PER_ITER`: games per iteration (default `4`)
- `MAHJONG_RL_WARMUP`: critic warmup iterations (default `1`)
- `MAHJONG_RL_PPO_ITERS`: total PPO iterations (default `2`)
- `MAHJONG_RL_NO_CUDA_GRAPHS`: set `1` to disable Rollout/Optimize CUDA Graphs
- `MAHJONG_ARENA_SEEDS`: validation seed count for `mahjong-eval arena` (default `2`)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK_DIR = "/content"
BC_CHECKPOINT = Path(os.environ.get("MAHJONG_BC_CHECKPOINT", "/content/bc-run-resnet/best.pt"))
RL_RUN_DIR = Path(os.environ.get("MAHJONG_RL_RUN_DIR", "/content/rl-run-smoke"))
RL_CONFIG = Path("/content/rl-config.json")
RL_EXPORT = Path(os.environ.get("MAHJONG_RL_EXPORT", "/content/rl-policy-smoke.pt"))
ARENA_OUT = Path(os.environ.get("MAHJONG_ARENA_OUT", "/content/arena-rl-vs-bc"))

RESUME = os.environ.get("MAHJONG_RL_RESUME", "0") == "1"
GAMES_PER_ITER = int(os.environ.get("MAHJONG_RL_GAMES_PER_ITER", "4"))
CONCURRENT_GAMES = int(os.environ.get("MAHJONG_RL_CONCURRENT_GAMES", "16"))
BATCH_SIZE = int(os.environ.get("MAHJONG_RL_BATCH_SIZE", "16"))
WARMUP_ITERS = int(os.environ.get("MAHJONG_RL_WARMUP", "1"))
PPO_ITERS = int(os.environ.get("MAHJONG_RL_PPO_ITERS", "2"))
NO_CUDA_GRAPHS = os.environ.get("MAHJONG_RL_NO_CUDA_GRAPHS", "0") == "1"
ARENA_SEED_COUNT = int(os.environ.get("MAHJONG_ARENA_SEEDS", "2"))


def stable_env() -> dict[str, str]:
    # Keep CPU thread counts fixed across invocations as required by RL recovery.
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    process = subprocess.Popen(
        cmd,
        cwd=WORK_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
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

    try:
        import mahjong_rl  # noqa: F401
    except ImportError as exc:
        print(f"FAILED: mahjong_rl is not installed ({exc}); update prebuilt bundle or install ./rl", flush=True)
        return 2

    if not BC_CHECKPOINT.is_file():
        print(f"FAILED: missing BC ResNet checkpoint {BC_CHECKPOINT}; run colab/train_eval.py first", flush=True)
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("ADAPTATION: no CUDA device; running RL and Arena on cpu", flush=True)

    env = stable_env()
    rl_cmd = [sys.executable, "-m", "mahjong_rl"]

    if RESUME and (RL_RUN_DIR / "rl_last.pt").is_file():
        cmd = rl_cmd + ["resume", "--run-dir", str(RL_RUN_DIR), "--ppo-iterations", str(PPO_ITERS)]
        if NO_CUDA_GRAPHS:
            cmd.append("--no-cuda-graphs")
        run(cmd, env=env)
    else:
        if RL_RUN_DIR.exists():
            print(f"removing stale RL run dir: {RL_RUN_DIR}", flush=True)
            shutil.rmtree(RL_RUN_DIR)
        config: dict[str, object] = {
            "device": device,
            "games_per_iteration": GAMES_PER_ITER,
            "concurrent_games": CONCURRENT_GAMES,
            "batch_size": BATCH_SIZE,
            "warmup_iterations": WARMUP_ITERS,
            "ppo_iterations": PPO_ITERS,
            "epochs": 2,
            "minibatch_size": 128,
        }
        if NO_CUDA_GRAPHS:
            config["rollout_cuda_graphs"] = False
            if device.startswith("cuda"):
                config["optimize_cuda"] = "eager"
        RL_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        run(
            rl_cmd
            + [
                "train",
                "--checkpoint",
                str(BC_CHECKPOINT),
                "--run-dir",
                str(RL_RUN_DIR),
                "--config",
                str(RL_CONFIG),
            ],
            env=env,
        )

    if RL_EXPORT.exists():
        RL_EXPORT.unlink()
    run(rl_cmd + ["export", "--run-dir", str(RL_RUN_DIR), "--out", str(RL_EXPORT)], env=env)

    seeds: list[int] = []
    seed = 0
    while len(seeds) < ARENA_SEED_COUNT:
        if mahjong_eval.seed_split(seed) == "validation":
            seeds.append(seed)
        seed += 1
    print("validation seeds:", seeds, flush=True)

    if ARENA_OUT.exists():
        print(f"removing stale Arena dir: {ARENA_OUT}", flush=True)
        shutil.rmtree(ARENA_OUT)

    run(
        [
            sys.executable,
            "-m",
            "mahjong_eval",
            "arena",
            "--policy",
            f"rl=checkpoint:{RL_EXPORT}",
            "--policy",
            f"bc=checkpoint:{BC_CHECKPOINT}",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            ",".join(str(value) for value in seeds),
            "--out",
            str(ARENA_OUT),
            "--batch-size",
            "64",
            "--concurrent-games",
            "6",
            "--device",
            device,
        ],
        env=env,
    )

    summary = json.loads((ARENA_OUT / "summary.json").read_text(encoding="utf-8"))
    for pid, stats in summary["policies"].items():
        print(
            f"{pid}: deal_mean={stats['deal_mean']:.3f}, win_rate={stats['win_rate']:.3f}",
            flush=True,
        )
    for pair in summary.get("pairwise", []):
        h2h = pair["head_to_head"]
        print(
            f"head-to-head ({pair['policy_a']} - {pair['policy_b']}): "
            f"mean_diff={h2h['mean_diff']:.3f}, se={h2h['deal_se']}",
            flush=True,
        )
    print("\nrl+arena ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
