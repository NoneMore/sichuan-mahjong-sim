"""End-to-end Encoding v1 -> v2 policy distillation GPU smoke & small-scale entry point.

Run on a bootstrapped Colab T4 VM with an uploaded v1 ResNet RL checkpoint:
    colab upload -s mahjong artifacts/rl-baseline-v2/models/seed-7.pt content/teacher.pt
    colab exec -s mahjong --timeout 900 -f colab/distill_gpu_smoke.py \
      --env MAHJONG_DISTILL_TEACHER=/content/teacher.pt

For a zero-upload GPU smoke test using a synthetic v1 suit-rank-resnet teacher:
    colab exec -s mahjong --timeout 900 -f colab/distill_gpu_smoke.py \
      --env MAHJONG_SYNTHETIC_TEACHER=1

For small-scale distillation (larger budget, still exploratory):
    colab exec -s mahjong --timeout 1800 -f colab/distill_gpu_smoke.py \
      --env MAHJONG_DISTILL_TEACHER=/content/teacher.pt \
      --env MAHJONG_DISTILL_MODE=small

Or locally on any CUDA (or CPU with MAHJONG_ALLOW_CPU=1) machine:
    MAHJONG_SMOKE_DIR=./runs/distill-smoke \
      MAHJONG_DISTILL_TEACHER=./artifacts/rl-baseline-v2/models/seed-7.pt \
      python colab/distill_gpu_smoke.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _env_int(name: str, default: int | None = None) -> int | None:
    raw = os.environ.get(name, "").strip()
    return default if not raw else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return default if not raw else float(raw)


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


def _resolve_teacher(work: Path) -> Path:
    from mahjong_bc import ROLE_POLICY, ModelConfig, build_policy, save_checkpoint

    raw = os.environ.get("MAHJONG_DISTILL_TEACHER", "").strip()
    if raw:
        teacher = Path(raw).resolve()
        if not teacher.is_file():
            raise SystemExit(f"MAHJONG_DISTILL_TEACHER does not exist: {teacher}")
        return teacher
    default_teacher = Path("/content/teacher.pt")
    if default_teacher.is_file():
        return default_teacher.resolve()
    if os.environ.get("MAHJONG_SYNTHETIC_TEACHER") == "1":
        synthetic = work / "synthetic-teacher-v1.pt"
        cfg = ModelConfig(
            architecture="suit-rank-resnet",
            state_hidden=(256,),
            scorer_hidden=(128,),
            activation="relu",
        )
        model = build_policy(cfg, seed=101).eval()
        save_checkpoint(synthetic, model, role=ROLE_POLICY, metrics={"synthetic": True})
        print(f"Created synthetic v1 suit-rank-resnet teacher: {synthetic}", flush=True)
        return synthetic
    raise SystemExit(
        "Specify MAHJONG_DISTILL_TEACHER=/path/to/v1-resnet.pt "
        "(or set MAHJONG_SYNTHETIC_TEACHER=1 for a synthetic smoke test)"
    )


def main() -> int:
    import torch
    from mahjong_bc import TransformerConfig
    from mahjong_eval.inference import FrozenPolicy

    allow_cpu = os.environ.get("MAHJONG_ALLOW_CPU") == "1"
    if not torch.cuda.is_available() and not allow_cpu:
        raise SystemExit(
            "CUDA GPU is required for distill_gpu_smoke.py "
            "(set MAHJONG_ALLOW_CPU=1 to run on CPU)"
        )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    print(f"Device: {device} ({gpu_name}) | PyTorch {torch.__version__}", flush=True)

    mode = os.environ.get("MAHJONG_DISTILL_MODE", "smoke").strip().lower()
    if mode not in ("smoke", "small"):
        raise SystemExit(f"MAHJONG_DISTILL_MODE must be 'smoke' or 'small', got {mode!r}")

    work = Path(
        os.environ.get("MAHJONG_SMOKE_DIR", f"/content/distill-{mode}")
    ).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(
            f"output directory is not empty: {work}; remove it or set MAHJONG_SMOKE_DIR"
        )
    work.mkdir(parents=True, exist_ok=True)

    teacher_path = _resolve_teacher(work)
    run_dir = work / "distill-run"
    export_path = work / "student-v2-policy.pt"
    arena_dir = work / "arena-compare"
    ppo_dir = work / "ppo-handoff"
    config_path = work / "distill-config.json"
    student_config_path = work / "student-config.json"

    is_small = mode == "small"
    iterations = _env_int("MAHJONG_DISTILL_ITERATIONS", 8 if is_small else 2)
    games_per_iter = _env_int("MAHJONG_DISTILL_GAMES_PER_ITER", 32 if is_small else 8)
    val_games = _env_int("MAHJONG_DISTILL_VAL_GAMES", 16 if is_small else 4)
    concurrent_games = _env_int("MAHJONG_DISTILL_CONCURRENT_GAMES", 32 if is_small else 16)
    batch_size = _env_int("MAHJONG_DISTILL_BATCH_SIZE", 64 if is_small else 32)
    minibatch_size = _env_int("MAHJONG_DISTILL_MINIBATCH_SIZE", 128 if is_small else 64)
    epochs = _env_int("MAHJONG_DISTILL_EPOCHS", 2)
    lr = _env_float("MAHJONG_DISTILL_LR", 3e-4)
    max_history_len = _env_int("MAHJONG_DISTILL_MAX_HISTORY_LEN", None)
    history_cap = _env_int("MAHJONG_DISTILL_HISTORY_BATCH_CAPACITY", None)
    candidate_cap = _env_int("MAHJONG_DISTILL_CANDIDATE_BATCH_CAPACITY", None)
    verify_alignment = os.environ.get(
        "MAHJONG_DISTILL_VERIFY_ALIGNMENT", "0" if is_small else "1"
    ) == "1"
    arena_seeds = _env_int("MAHJONG_ARENA_SEEDS", 4 if is_small else 2)
    run_ppo_smoke = os.environ.get("MAHJONG_RUN_PPO_SMOKE", "1") == "1"

    distill_config: dict = {
        "device": device,
        "iterations": iterations,
        "games_per_iteration": games_per_iter,
        "val_games": val_games,
        "concurrent_games": concurrent_games,
        "batch_size": batch_size,
        "epochs": epochs,
        "minibatch_size": minibatch_size,
        "optimizer": {"lr": lr},
        "verify_candidate_alignment": verify_alignment,
    }
    if max_history_len is not None:
        distill_config["max_history_len"] = max_history_len
    if history_cap is not None:
        distill_config["history_batch_capacity"] = history_cap
    if candidate_cap is not None:
        distill_config["candidate_batch_capacity"] = candidate_cap
    config_path.write_text(json.dumps(distill_config, indent=2) + "\n", encoding="utf-8")

    # Small TransformerConfig is the default Student architecture.
    student_cfg = TransformerConfig(
        d_model=_env_int("MAHJONG_V2_D_MODEL", 96),
        layers=_env_int("MAHJONG_V2_LAYERS", 6),
        heads=_env_int("MAHJONG_V2_HEADS", 4),
        ffn_hidden=_env_int("MAHJONG_V2_FFN_HIDDEN", 256),
        decoder_layers=_env_int("MAHJONG_V2_DECODER_LAYERS", 1),
        dropout=0.0,
    )
    student_config_path.write_text(
        json.dumps(student_cfg.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rl_cmd = [sys.executable, "-m", "mahjong_rl"]

    # 1) Initial iteration commit.
    _run(
        [
            *rl_cmd,
            "distill-train",
            "--teacher",
            str(teacher_path),
            "--config",
            str(config_path),
            "--student-config",
            str(student_config_path),
            "--run-dir",
            str(run_dir),
            "--iteration-limit",
            "1",
        ],
        cwd=work,
        env=env,
    )

    # 2) Resume remaining iterations (and exercise budget extension in smoke mode).
    resume_cmd = [*rl_cmd, "distill-resume", "--run-dir", str(run_dir)]
    if not is_small:
        resume_cmd.extend(["--iterations", str(iterations + 1)])
    _run(resume_cmd, cwd=work, env=env)

    # 3) Status & export best Student as standard v3 Encoding v2 policy checkpoint.
    status_raw = _run(
        [*rl_cmd, "distill-status", "--run-dir", str(run_dir), "--include-diagnostics"],
        cwd=work,
        env=env,
    )
    status_doc = json.loads(status_raw)
    _run(
        [
            *rl_cmd,
            "distill-export",
            "--run-dir",
            str(run_dir),
            "--out",
            str(export_path),
            "--which",
            "best",
        ],
        cwd=work,
        env=env,
    )

    policy = FrozenPolicy(export_path)
    assert policy.encoding_version == 2, f"expected v2 export, got {policy.encoding_version}"
    assert policy.max_history_len == max_history_len
    assert policy.metrics is not None and "source_teacher" in policy.metrics

    # 4) Arena comparison: Student vs source ResNet vs Native Teacher.
    _run(
        [
            *rl_cmd,
            "distill-arena",
            "--student",
            str(export_path),
            "--teacher",
            str(teacher_path),
            "--out",
            str(arena_dir),
            "--split",
            "validation",
            "--num-seeds",
            str(arena_seeds),
            "--matchup",
            "round_robin",
            "--device",
            device,
            "--batch-size",
            str(batch_size),
            "--concurrent-games",
            str(min(concurrent_games, 6)),
        ],
        cwd=work,
        env=env,
    )

    # 5) Optional v2 PPO startup verification from exported distilled checkpoint.
    ppo_verified = False
    if run_ppo_smoke:
        ppo_cfg: dict = {
            "device": device,
            "games_per_iteration": 4,
            "mode_weights": [50, 25, 25],
            "concurrent_games": min(concurrent_games, 8),
            "batch_size": min(batch_size, 32),
            "warmup_iterations": 1,
            "ppo_iterations": 1,
            "epochs": 1,
            "minibatch_size": min(minibatch_size, 64),
            "history_capacity": 2,
            "publication_interval": 1,
        }
        if max_history_len is not None:
            ppo_cfg["max_history_len"] = max_history_len
        ppo_cfg_path = work / "ppo-smoke-config.json"
        ppo_cfg_path.write_text(json.dumps(ppo_cfg, indent=2) + "\n", encoding="utf-8")
        _run(
            [
                *rl_cmd,
                "train",
                "--checkpoint",
                str(export_path),
                "--config",
                str(ppo_cfg_path),
                "--run-dir",
                str(ppo_dir),
            ],
            cwd=work,
            env=env,
        )
        ppo_verified = True

    last_diag = status_doc["last_diagnostics"]
    gpu_mem = last_diag["gpu_memory"]
    if device.startswith("cuda"):
        assert gpu_mem is not None and gpu_mem["max_allocated_bytes"] > 0

    summary = {
        "mode": mode,
        "device": device,
        "gpu_name": gpu_name,
        "teacher_sha256": status_doc["teacher_checkpoint"]["sha256"],
        "student_config": status_doc["student_config"],
        "progress": status_doc["progress"],
        "last_validation": last_diag["validation"],
        "timings": last_diag["timings"],
        "throughput": last_diag["throughput"],
        "history_length_distribution": last_diag["history_length_distribution"],
        "gpu_memory": gpu_mem,
        "max_allocated_mib": None
        if gpu_mem is None
        else round(gpu_mem["max_allocated_bytes"] / (1024**2), 2),
        "export": str(export_path),
        "arena_summary": str(arena_dir / "summary.json"),
        "ppo_handoff_verified": ppo_verified,
    }
    (work / "distill_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== Distillation Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
