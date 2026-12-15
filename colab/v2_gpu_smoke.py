"""End-to-end Encoding v2 Mahjong Transformer PPO GPU smoke test for Colab T4.

Run on a bootstrapped Colab T4 VM:
    colab exec -s mahjong --timeout 900 -f colab/v2_gpu_smoke.py

Or locally on any CUDA machine:
    MAHJONG_SMOKE_DIR=./runs/v2-gpu-smoke python colab/v2_gpu_smoke.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from itertools import count, islice
from pathlib import Path


def _env_int(name: str, default: int | None = None) -> int | None:
    raw = os.environ.get(name, "").strip()
    return default if not raw else int(raw)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"invalid boolean value for {name}: {raw!r}")


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> str:
    print("\n$ " + " ".join(cmd), flush=True)
    completed = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.stdout:
        print(completed.stdout.rstrip("\n"), flush=True)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    return completed.stdout


def main() -> int:
    import mahjong_eval
    import torch
    from mahjong_bc import TransformerConfig
    from mahjong_eval.inference import FrozenPolicy

    allow_cpu = os.environ.get("MAHJONG_ALLOW_CPU") == "1"
    if not torch.cuda.is_available() and not allow_cpu:
        raise SystemExit(
            "CUDA GPU is required for v2_gpu_smoke.py (set MAHJONG_ALLOW_CPU=1 to run on CPU)"
        )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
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
    model_config_path = work / "model-config.json"

    warmup = _env_int("MAHJONG_RL_WARMUP", 1)
    ppo_iters = _env_int("MAHJONG_RL_PPO_ITERS", 2)
    games_per_iter = _env_int("MAHJONG_RL_GAMES_PER_ITER", 8)
    concurrent_games = _env_int("MAHJONG_RL_CONCURRENT_GAMES", 16)
    batch_size = _env_int("MAHJONG_RL_BATCH_SIZE", 32)
    minibatch_size = _env_int("MAHJONG_RL_MINIBATCH_SIZE", 64)
    epochs = _env_int("MAHJONG_RL_EPOCHS", 2)
    max_history_len = _env_int("MAHJONG_RL_MAX_HISTORY_LEN", None)
    history_cap = _env_int("MAHJONG_RL_HISTORY_BATCH_CAPACITY", None)
    candidate_cap = _env_int("MAHJONG_RL_CANDIDATE_BATCH_CAPACITY", None)
    arena_seeds = _env_int("MAHJONG_ARENA_SEEDS", 2)
    critic_architecture = os.environ.get("MAHJONG_RL_CRITIC_ARCHITECTURE", "").strip()
    amp = _env_bool("MAHJONG_RL_AMP", False)
    length_bucketing = _env_bool("MAHJONG_RL_LENGTH_BUCKETING", False)
    cuda_graphs = _env_bool("MAHJONG_RL_CUDA_GRAPHS", False)
    packed_attention = _env_bool("MAHJONG_RL_PACKED_ATTENTION", True)
    torch_compile = _env_bool("MAHJONG_RL_TORCH_COMPILE", False)
    gradient_probe = _env_int("MAHJONG_RL_GRADIENT_PROBE_INTERVAL", None)
    critic_d_model = _env_int("MAHJONG_RL_CRITIC_D_MODEL", None)
    critic_layers = _env_int("MAHJONG_RL_CRITIC_LAYERS", None)
    critic_heads = _env_int("MAHJONG_RL_CRITIC_HEADS", None)
    critic_ffn_hidden = _env_int("MAHJONG_RL_CRITIC_FFN_HIDDEN", None)

    rl_config: dict = {
        "device": device,
        "games_per_iteration": games_per_iter,
        "mode_weights": [50, 25, 25],
        "concurrent_games": concurrent_games,
        "batch_size": batch_size,
        "warmup_iterations": warmup,
        "ppo_iterations": ppo_iters,
        "epochs": epochs,
        "minibatch_size": minibatch_size,
        "history_capacity": 2,
        "publication_interval": 1,
        "amp": amp,
        "length_bucketing": length_bucketing,
        "cuda_graphs": cuda_graphs,
        "packed_attention": packed_attention,
        "torch_compile": torch_compile,
    }
    if critic_architecture:
        rl_config["critic_architecture"] = critic_architecture
    if gradient_probe is not None:
        rl_config["actor_gradient_probe_interval"] = gradient_probe
    for key, value in (
        ("critic_d_model", critic_d_model),
        ("critic_layers", critic_layers),
        ("critic_heads", critic_heads),
        ("critic_ffn_hidden", critic_ffn_hidden),
    ):
        if value is not None:
            rl_config[key] = value
    if max_history_len is not None:
        rl_config["max_history_len"] = max_history_len
    if history_cap is not None:
        rl_config["history_batch_capacity"] = history_cap
    if candidate_cap is not None:
        rl_config["candidate_batch_capacity"] = candidate_cap
    if frozen_v1 := os.environ.get("MAHJONG_V1_OPPONENT", "").strip():
        rl_config["frozen_opponents"] = [str(Path(frozen_v1).resolve())]
    config_path.write_text(json.dumps(rl_config, indent=2) + "\n", encoding="utf-8")

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rl_cmd = [sys.executable, "-m", "mahjong_rl"]

    init_checkpoint = os.environ.get("MAHJONG_V2_CHECKPOINT", "").strip()
    if init_checkpoint:
        init_args = ["--checkpoint", str(Path(init_checkpoint).resolve())]
    else:
        model_cfg = TransformerConfig(
            d_model=_env_int("MAHJONG_V2_D_MODEL", 96),
            layers=_env_int("MAHJONG_V2_LAYERS", 6),
            heads=_env_int("MAHJONG_V2_HEADS", 4),
            ffn_hidden=_env_int("MAHJONG_V2_FFN_HIDDEN", 256),
            decoder_layers=_env_int("MAHJONG_V2_DECODER_LAYERS", 1),
            dropout=0.0,
        )
        model_config_path.write_text(
            json.dumps(model_cfg.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        init_args = ["--model-config", str(model_config_path)]

    # 1) Warmup commit.
    _run(
        [
            *rl_cmd,
            "train",
            *init_args,
            "--config",
            str(config_path),
            "--run-dir",
            str(run_dir),
            "--iteration-limit",
            "1",
        ],
        cwd=work,
        env=env,
    )

    # 2) Resume through PPO with iteration profiling.
    _run(
        [
            *rl_cmd,
            "resume",
            "--run-dir",
            str(run_dir),
            "--profile-out",
            str(profile_dir),
            "--profile-skip",
            "0",
            "--profile-iterations",
            str(warmup + ppo_iters - 1),
        ],
        cwd=work,
        env=env,
    )

    # 3) Verify committed history and export standalone v3 policy checkpoint.
    _run([*rl_cmd, "verify-history", "--run-dir", str(run_dir)], cwd=work, env=env)
    from mahjong_rl.recovery import read_commit

    commit = read_commit(run_dir)
    last_diagnostics = commit["last_diagnostics"]
    compile_execution = last_diagnostics.get("compile_execution")
    if torch_compile:
        if not isinstance(compile_execution, dict):
            raise SystemExit(
                "torch_compile instrumentation missing compile_execution diagnostics"
            )
        calls = compile_execution["calls"]
        if not compile_execution.get("compiled_initialized"):
            raise SystemExit("torch_compile fell back to eager Optimize initialization")
        if calls["actor_train"]["compiled"] <= 0 or calls["actor_train"]["eager"]:
            raise SystemExit(
                "Actor did not stay on the compiled production path: "
                f"{compile_execution.get('eager_reasons')}"
            )
        if calls["actor_eval"]["eager"]:
            raise SystemExit(
                "Actor evaluation fell back to eager: "
                f"{compile_execution.get('eager_reasons')}"
            )
        if critic_architecture == "full":
            if calls["critic_train"]["compiled"] <= 0 or calls["critic_train"]["eager"]:
                raise SystemExit("full Critic did not stay on compiled path")
        elif critic_architecture == "privileged":
            if calls["critic_train"]["compiled"] != 0:
                raise SystemExit("privileged Critic unexpectedly used compile")
            if not compile_execution.get("privileged_critic_eager"):
                raise SystemExit("privileged Critic eager path not recorded")
    _run(
        [*rl_cmd, "export", "--run-dir", str(run_dir), "--out", str(export_path)],
        cwd=work,
        env=env,
    )

    policy = FrozenPolicy(export_path)
    assert policy.encoding_version == 2, f"expected v2 export, got {policy.encoding_version}"
    assert policy.model_config.dropout == 0.0, f"expected dropout=0.0, got {policy.model_config.dropout}"
    assert policy.max_history_len == max_history_len

    # 4) Run short 2v2 Arena evaluation against native Teacher.
    seeds = ",".join(
        map(
            str,
            islice(
                (seed for seed in count() if mahjong_eval.seed_split(seed) == "validation"),
                arena_seeds,
            ),
        )
    )
    _run(
        [
            sys.executable,
            "-m",
            "mahjong_eval",
            "arena",
            "--policy",
            f"v2=checkpoint:{export_path}",
            "--policy",
            "teacher=native_teacher",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            seeds,
            "--out",
            str(arena_dir),
            "--batch-size",
            str(batch_size),
            "--concurrent-games",
            str(min(concurrent_games, 6)),
            "--device",
            device,
        ],
        cwd=work,
        env=env,
    )

    last_profile = profile_dir / f"iteration-{warmup + ppo_iters:06d}.json"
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
