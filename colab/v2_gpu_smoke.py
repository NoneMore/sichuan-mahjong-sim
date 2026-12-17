"""End-to-end Encoding v2 Mahjong Transformer PPO GPU smoke test for Colab T4.

Run on a bootstrapped Colab T4 VM:
    colab exec -s mahjong --timeout 900 -f colab/v2_gpu_smoke.py

Or locally on any CUDA machine:
    MAHJONG_SMOKE_DIR=./runs/v2-gpu-smoke python colab/v2_gpu_smoke.py
"""

import json
import os
import subprocess
import sys
from itertools import count, islice
from pathlib import Path


def _run(work: Path, module: str, *args) -> str:
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("\n$ " + " ".join(cmd), flush=True)
    result = subprocess.run(
        cmd, cwd=work, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        stdout=subprocess.PIPE, text=True, encoding="utf-8", check=True,
    )
    print(result.stdout.rstrip(), flush=True)
    return result.stdout


def smoke_config(device: str):
    from mahjong_rl.config import TrainConfig

    settings = {"device": device, "concurrent_games": 16, "batch_size": 32,
                "minibatch_size": 64, "history_capacity": 2}
    if path := os.environ.get("MAHJONG_RL_CONFIG_JSON"):
        settings = {**settings, **json.loads(Path(path).read_text(encoding="utf-8"))}
    return TrainConfig.from_dict(settings)


def main() -> int:
    import mahjong_eval
    import torch
    from mahjong_bc import TransformerConfig
    from mahjong_eval.inference import FrozenPolicy

    cfg = smoke_config("cuda:0" if torch.cuda.is_available() else "cpu")
    device = cfg.device
    if device == "cpu" and os.environ.get("MAHJONG_ALLOW_CPU") != "1":
        raise SystemExit("CUDA GPU is required (set MAHJONG_ALLOW_CPU=1 to run on CPU)")
    gpu_name = torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"
    print(f"Device: {device} ({gpu_name}) | PyTorch {torch.__version__}", flush=True)

    work = Path(os.environ.get("MAHJONG_SMOKE_DIR", "/content/v2-gpu-smoke")).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(
            f"smoke output directory is not empty: {work}; remove it or set MAHJONG_SMOKE_DIR"
        )
    work.mkdir(parents=True, exist_ok=True)

    run_dir = work / "rl-run"
    profile_dir = work / "profile"
    export_path = work / "v2-policy.pt"
    arena_dir = work / "arena-vs-teacher"
    config_path = work / "rl-config.json"
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    checkpoint = os.environ.get("MAHJONG_V2_CHECKPOINT")
    model = os.environ.get("MAHJONG_MODEL_CONFIG_JSON")
    if checkpoint and model:
        raise SystemExit("choose MAHJONG_V2_CHECKPOINT or MAHJONG_MODEL_CONFIG_JSON, not both")
    if checkpoint:
        init_args = ["--checkpoint", Path(checkpoint).resolve()]
    else:
        model_path = Path(model).resolve() if model else work / "model-config.json"
        if not model:
            model_path.write_text(json.dumps(TransformerConfig().to_dict()), encoding="utf-8")
        init_args = ["--model-config", model_path]

    total = cfg.warmup_iterations + cfg.ppo_iterations
    _run(work, "mahjong_rl", "train", *init_args, "--config", config_path,
         "--run-dir", run_dir, "--iteration-limit", 1)
    _run(work, "mahjong_rl", "resume", "--run-dir", run_dir, "--profile-out", profile_dir,
         "--profile-skip", 0, "--profile-iterations", total - 1)
    _run(work, "mahjong_rl", "verify-history", "--run-dir", run_dir)
    from mahjong_rl.recovery import read_commit

    commit = read_commit(run_dir)
    last_diagnostics = commit["last_diagnostics"]
    compile_execution = last_diagnostics.get("compile_execution")
    if cfg.torch_compile:
        from mahjong_rl.history import read_committed_entries
        from mahjong_rl.validation import validate_compile_execution

        for entry in read_committed_entries(run_dir, commit):
            validate_compile_execution(
                entry["diagnostics"], commit["config"]["critic_architecture"],
                require_stack=cfg.cuda_graphs and cfg.packed_attention,
            )
    _run(work, "mahjong_rl", "export", "--run-dir", run_dir, "--out", export_path)

    policy = FrozenPolicy(export_path)
    assert policy.encoding_version == 2, f"expected v2 export, got {policy.encoding_version}"
    assert policy.model_config.dropout == 0.0, f"expected dropout=0.0, got {policy.model_config.dropout}"
    assert policy.max_history_len == cfg.max_history_len

    validation = (seed for seed in count() if mahjong_eval.seed_split(seed) == "validation")
    seeds = islice(validation, int(os.environ.get("MAHJONG_ARENA_SEEDS", "2")))
    _run(work, "mahjong_eval", "arena", "--policy", f"v2=checkpoint:{export_path}",
         "--policy", "teacher=native_teacher", "--matchup", "2v2", "--split", "validation",
         "--seeds", ",".join(map(str, seeds)), "--out", arena_dir, "--batch-size", cfg.batch_size,
         "--concurrent-games", min(cfg.concurrent_games, 6), "--device", device)

    last_profile = profile_dir / f"iteration-{total:06d}.json"
    prof = json.loads(last_profile.read_text(encoding="utf-8"))
    gpu_mem = prof["gpu_memory"]
    if device.startswith("cuda"):
        assert gpu_mem is not None and gpu_mem["max_allocated_bytes"] > 0

    summary = {
        "device": device,
        "gpu_name": gpu_name,
        "iteration": prof["iteration"],
        "phase": prof["phase"],
        "iteration_seconds": prof["iteration_seconds"],
        "rollout_seconds": prof["rollout_seconds"],
        "optimize_seconds": prof["optimize_seconds"],
        "rollout_games_per_second": prof["rollout_games_per_second"],
        "rollout_decisions_per_second": prof["rollout_eligible_learner_decisions_per_second"],
        "optimize_rows_per_second": prof["optimize_rows_per_second"],
        "history_length_distribution": prof["history_length_distribution"],
        "critic_architecture": commit["config"]["critic_architecture"],
        "compile_execution": compile_execution,
        "out_of_sample_explained_variance": last_diagnostics.get(
            "out_of_sample_explained_variance"
        ),
        "gpu_memory": gpu_mem,
        "max_allocated_mib": None
        if gpu_mem is None
        else round(gpu_mem["max_allocated_bytes"] / (1024**2), 2),
        "max_reserved_mib": None
        if gpu_mem is None
        else round(gpu_mem["max_reserved_bytes"] / (1024**2), 2),
        "export": str(export_path),
        "arena_summary": str(arena_dir / "summary.json"),
    }
    (work / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== v2 GPU Smoke Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
