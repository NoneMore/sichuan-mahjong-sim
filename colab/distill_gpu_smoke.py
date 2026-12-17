"""Run policy distillation, Arena and optional PPO handoff (see colab/README.md)."""

import json
import os
import subprocess
import sys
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
    from mahjong_rl.distill_config import DistillConfig

    settings = {
        "device": device, "iterations": 2, "games_per_iteration": 8, "val_games": 4,
        "concurrent_games": 16, "batch_size": 32, "minibatch_size": 64,
        "verify_candidate_alignment": True,
    }
    if path := os.environ.get("MAHJONG_DISTILL_CONFIG_JSON"):
        settings = {**settings, **json.loads(Path(path).read_text(encoding="utf-8"))}
    return DistillConfig.from_dict(settings)


def _resolve_teacher(work: Path) -> Path:
    raw = os.environ.get("MAHJONG_DISTILL_TEACHER", "").strip()
    if raw:
        teacher = Path(raw).resolve()
        if not teacher.is_file():
            raise SystemExit(f"MAHJONG_DISTILL_TEACHER does not exist: {teacher}")
        return teacher
    if os.environ.get("MAHJONG_SYNTHETIC_TEACHER") == "1":
        from mahjong_bc import ROLE_POLICY, ModelConfig, build_policy, save_checkpoint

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
    default_teacher = Path("/content/teacher.pt")
    if default_teacher.is_file():
        return default_teacher.resolve()
    raise SystemExit(
        "Specify MAHJONG_DISTILL_TEACHER=/path/to/v1-resnet.pt "
        "(or set MAHJONG_SYNTHETIC_TEACHER=1 for a synthetic smoke test)"
    )


def main() -> int:
    import torch
    from mahjong_eval.inference import FrozenPolicy

    cfg = smoke_config("cuda:0" if torch.cuda.is_available() else "cpu")
    device = cfg.device
    if device == "cpu" and os.environ.get("MAHJONG_ALLOW_CPU") != "1":
        raise SystemExit("CUDA GPU is required (set MAHJONG_ALLOW_CPU=1 to run on CPU)")
    gpu_name = torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"
    print(f"Device: {device} ({gpu_name}) | PyTorch {torch.__version__}", flush=True)

    work = Path(os.environ.get("MAHJONG_SMOKE_DIR", "/content/distill-smoke")).resolve()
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
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    model = os.environ.get("MAHJONG_MODEL_CONFIG_JSON")
    student = ["--student-config", Path(model).resolve()] if model else []
    _run(work, "mahjong_rl", "distill-train", "--teacher", teacher_path, *student,
         "--config", config_path, "--run-dir", run_dir, "--iteration-limit", 1)
    # Exercise extension by default, but never add iterations to an explicit workload.
    extension = [] if os.environ.get("MAHJONG_DISTILL_CONFIG_JSON") else ["--iterations", cfg.iterations + 1]
    _run(work, "mahjong_rl", "distill-resume", "--run-dir", run_dir, *extension)
    status_doc = json.loads(_run(work, "mahjong_rl", "distill-status", "--run-dir", run_dir))
    _run(work, "mahjong_rl", "distill-export", "--run-dir", run_dir,
         "--out", export_path, "--which", "best")

    policy = FrozenPolicy(export_path)
    assert policy.encoding_version == 2, f"expected v2 export, got {policy.encoding_version}"
    assert policy.max_history_len == cfg.max_history_len
    assert policy.metrics is not None and "source_teacher" in policy.metrics

    _run(work, "mahjong_rl", "distill-arena", "--student", export_path,
         "--teacher", run_dir / "teacher.pt", "--out", arena_dir, "--split", "validation",
         "--num-seeds", os.environ.get("MAHJONG_ARENA_SEEDS", "2"), "--matchup", "round_robin",
         "--device", device, "--batch-size", cfg.batch_size, "--concurrent-games", min(cfg.concurrent_games, 6))

    ppo_verified = os.environ.get("MAHJONG_RUN_PPO_SMOKE", "1") == "1"
    if ppo_verified:
        ppo = {
            "device": device, "games_per_iteration": 4, "concurrent_games": min(cfg.concurrent_games, 8),
            "batch_size": min(cfg.batch_size, 32), "ppo_iterations": 1, "epochs": 1,
            "minibatch_size": min(cfg.minibatch_size, 64), "history_capacity": 2,
            "max_history_len": cfg.max_history_len,
        }
        if path := os.environ.get("MAHJONG_RL_CONFIG_JSON"):
            ppo = {**ppo, **json.loads(Path(path).read_text(encoding="utf-8"))}
        ppo_config = work / "ppo-smoke-config.json"
        ppo_config.write_text(json.dumps(ppo, indent=2) + "\n", encoding="utf-8")
        _run(work, "mahjong_rl", "train", "--checkpoint", export_path, "--config", ppo_config,
             "--run-dir", ppo_dir)

    last_diag = status_doc["last_diagnostics"]
    gpu_mem = last_diag["gpu_memory"]
    if device.startswith("cuda"):
        assert gpu_mem is not None and gpu_mem["max_allocated_bytes"] > 0

    summary = {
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
