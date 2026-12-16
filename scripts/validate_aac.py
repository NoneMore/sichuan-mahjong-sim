#!/usr/bin/env python3
"""Controlled AAC validation: production stack and frozen-Actor Critic studies."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mahjong_eval
import torch
from mahjong_bc import load_policy_checkpoint
from mahjong_bc.config import model_config_from_dict

from mahjong_rl import run
from mahjong_rl._optimize_runtime import can_use_inductor
from mahjong_rl.config import TrainConfig, TrainSettings, training_device
from mahjong_rl.distill_collect import scan_split_seeds
from mahjong_rl.profiling import ProfileOptions
from mahjong_rl.recovery import read_checkpoint, read_commit, validate_encoding_config
from mahjong_rl.validation import (
    collect_fixed_rollout,
    run_frozen_critic_validation,
    validate_compile_execution,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AAC_MANIFEST = Path("rl/reference/aac-validation-protocol/manifest.json")
BUNDLE = REPO_ROOT / "artifacts" / "rl-baseline-v3"
DEFAULT_P0 = BUNDLE / "models" / "p0.pt"


def _full_tuned_settings() -> TrainSettings:
    cwd = Path.cwd()
    roots = [cwd, *cwd.parents, REPO_ROOT]
    if configured := os.environ.get("MAHJONG_REPO_ROOT"):
        roots.insert(0, Path(configured))
    for root in roots:
        path = root / AAC_MANIFEST
        if path.is_file():
            break
    manifest = json.loads(path.read_text(encoding="utf-8"))
    control = manifest["controls"]["full_tuned_primary_control"]
    return TrainSettings.from_dict(control["resolved_config"])


def _report(result: dict, out: Path | None) -> int:
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            print(encoded, file=stream)
    print(encoded)
    return 0


def _load_overrides(path: Path | None) -> dict:
    if path is None:
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config override file must contain a JSON object")
    return value


def command_stack(args: argparse.Namespace) -> int:
    overrides = {
        "warmup_iterations": 1,
        "ppo_iterations": 1,
        "games_per_iteration": 16,
        "concurrent_games": 16,
        "batch_size": 16,
        "actor_gradient_probe_interval": 1,
    }
    overrides.update(_load_overrides(args.config))
    settings = _full_tuned_settings()
    overrides.setdefault(
        "frozen_opponents", [str(BUNDLE / name) for name in settings.frozen_opponents]
    )
    config = TrainConfig.from_dict(settings.with_overrides(overrides).to_dict())
    for name in ("amp", "cuda_graphs", "packed_attention", "torch_compile"):
        if not getattr(config, name):
            raise ValueError(f"production stack validation requires {name}=true")
    if not can_use_inductor(torch.device(config.device)):
        print(
            "production stack blocked: CUDA Inductor/Triton is unavailable on "
            f"{config.device}; refusing to substitute an eager run",
            file=sys.stderr,
        )
        return 2
    work = Path(args.work_dir).resolve()
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"work directory is not empty: {work}")
    work.mkdir(parents=True, exist_ok=True)
    run_dir = work / "rl-run"
    profile_warmup = work / "profile-warmup"
    profile_ppo = work / "profile-ppo"
    export_path = work / "exported-policy.pt"
    arena_dir = work / "arena-validation"

    train_result = run.train(
        args.checkpoint,
        run_dir,
        config=config,
        model_config=(
            None
            if args.model_config is None
            else model_config_from_dict(
                json.loads(Path(args.model_config).read_text(encoding="utf-8"))
            )
        ),
        iteration_limit=1,
        profiling=ProfileOptions(profile_warmup, skip=0, iterations=1),
    )
    warmup_execution = validate_compile_execution(
        train_result["last_diagnostics"], config.critic_architecture, require_stack=True
    )
    resume_result = run.resume(
        run_dir,
        iteration_limit=1,
        profiling=ProfileOptions(profile_ppo, skip=0, iterations=1),
    )
    if resume_result["progress"]["warmup"] != 1 or resume_result["progress"]["ppo"] != 1:
        raise RuntimeError("production stack did not complete warmup + one PPO iteration")
    diagnostics = resume_result["last_diagnostics"]
    validate_compile_execution(diagnostics, config.critic_architecture, require_stack=True)
    history = run.verify_history(run_dir)
    exported = run.export_policy(run_dir, export_path)
    loaded = load_policy_checkpoint(export_path)
    if loaded.encoding_version != 2 or loaded.role != "policy":
        raise RuntimeError("Actor-only export did not preserve v2 policy identity")
    actor_state = read_commit(run_dir)["models"]["actor"]
    exported_state = loaded.model.state_dict()
    if actor_state.keys() != exported_state.keys() or any(
        not torch.equal(value.cpu(), exported_state[name].cpu())
        for name, value in actor_state.items()
    ):
        raise RuntimeError("exported policy does not match the committed Actor")

    if args.arena_seeds:
        seeds = [int(part.strip()) for part in args.arena_seeds.split(",")]
        if any(mahjong_eval.seed_split(seed) != "validation" for seed in seeds):
            raise ValueError("Arena validation seeds must belong to the validation split")
    else:
        seeds, _ = scan_split_seeds("validation", 0, args.arena_deals)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    arena_cmd = [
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
        ",".join(map(str, seeds)),
        "--out",
        str(arena_dir),
        "--batch-size",
        str(config.batch_size),
        "--concurrent-games",
        str(min(config.concurrent_games, 6)),
        "--device",
        config.device,
    ]
    completed = subprocess.run(
        arena_cmd,
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Arena inference failed:\n" + completed.stdout[-2000:]
        )
    arena_summary_path = arena_dir / "summary.json"
    arena_summary = json.loads(arena_summary_path.read_text(encoding="utf-8"))
    report = {
        "schema": "aac-production-stack-validation",
        "schema_version": 1,
        "config": config.to_dict(),
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "model_config": str(Path(args.model_config).resolve()) if args.model_config else None,
        "train_progress": train_result["progress"],
        "warmup_compile_execution": warmup_execution,
        "resume_progress": resume_result["progress"],
        "verified_history": history,
        "last_diagnostics": diagnostics,
        "export": exported,
        "arena": {
            "summary": str(arena_summary_path),
            "games": arena_summary.get("games"),
            "policies": arena_summary.get("policies"),
        },
    }
    return _report(report, args.out)


def command_frozen(args: argparse.Namespace) -> int:
    patch = _load_overrides(args.config)
    if args.device is not None:
        patch["device"] = training_device(args.device)
    if patch.get("device") == "cpu":
        for name in ("amp", "cuda_graphs", "torch_compile"):
            patch.setdefault(name, False)
        for name in ("actor_optimizer", "critic_optimizer"):
            patch.setdefault(name, {}).setdefault("fused", False)
    if args.disable_compile:
        patch["torch_compile"] = False
    settings = _full_tuned_settings().with_overrides(patch)
    base = TrainConfig.from_dict(settings.to_dict())
    specs = {
        "full_tuned": {"critic_architecture": "full"},
        "privileged": {"critic_architecture": "privileged"},
    }
    if args.variants:
        specs = _load_overrides(args.variants)
    if not specs or not all(isinstance(spec, dict) for spec in specs.values()):
        raise ValueError("provide a nonempty object mapping variant labels to overrides")
    variants = {label: base.with_overrides(spec) for label, spec in specs.items()}
    loaded, identity = read_checkpoint(args.checkpoint.resolve())
    validate_encoding_config(
        loaded.encoding_version, base, checkpoint_window=loaded.max_history_len
    )
    if loaded.encoding_version != 2:
        raise ValueError("frozen validation requires an Encoding v2 Actor")
    actor = loaded.model.to(base.device).eval()
    rollouts, metadata = {}, {}
    for name in ("train", "validation", "reference"):
        rollouts[name], metadata[name] = collect_fixed_rollout(
            actor, base,
            split="validation" if name == "validation" else "train",
            seed_start=getattr(args, f"{name}_seed_start"),
            games=getattr(args, f"{name}_games"),
            include_hidden=name != "reference",
            run_id=f"aac-frozen-{name}",
        )
    result = run_frozen_critic_validation(
        actor,
        base,
        variants,
        train_rollout=rollouts["train"],
        validation_rollout=rollouts["validation"],
        reference_rollout=rollouts["reference"],
        iterations=args.iterations,
        gradient_groups=args.gradient_groups,
        gradient_max_rows=args.gradient_max_rows,
        reference_groups=args.reference_groups,
        reference_max_rows=args.reference_max_rows,
        bootstrap_samples=args.bootstrap_samples,
    )
    for name, meta in metadata.items():
        result["data"][name].update(meta)
    result["checkpoint"] = {key: identity[key] for key in ("path", "sha256")}
    return _report(result, args.out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    stack = sub.add_parser(
        "stack", help="run production CUDA AMP/graph/packed/compile stack end to end"
    )
    init = stack.add_mutually_exclusive_group(required=True)
    init.add_argument("--checkpoint", type=Path)
    init.add_argument("--model-config", type=Path)
    stack.add_argument("--work-dir", type=Path, required=True)
    stack.add_argument("--config", type=Path, help="JSON overrides on Full-tuned")
    stack.add_argument("--arena-deals", type=int, default=1)
    stack.add_argument("--arena-seeds", help="comma-separated validation seeds")
    stack.add_argument("--out", type=Path)

    frozen = sub.add_parser(
        "frozen", help="train only Critics on a frozen Actor and run paired diagnostics"
    )
    frozen.add_argument("--checkpoint", type=Path, default=DEFAULT_P0)
    frozen.add_argument("--config", type=Path, help="JSON overrides on Full-tuned")
    frozen.add_argument("--variants", type=Path, help="JSON variant overrides")
    frozen.add_argument("--device", help="override training device")
    frozen.add_argument("--disable-compile", action="store_true")
    frozen.add_argument("--train-games", type=int, default=64)
    frozen.add_argument("--validation-games", type=int, default=64)
    frozen.add_argument("--reference-games", type=int, default=128)
    frozen.add_argument("--train-seed-start", type=int, default=20_000_000)
    frozen.add_argument("--validation-seed-start", type=int, default=0)
    frozen.add_argument("--reference-seed-start", type=int, default=30_000_000)
    frozen.add_argument("--iterations", type=int, default=1)
    frozen.add_argument("--gradient-groups", type=int, default=4)
    frozen.add_argument(
        "--gradient-max-rows", type=int, default=128,
        help="row cap per group; negative means use the full smallest game pool",
    )
    frozen.add_argument("--reference-groups", type=int, default=8)
    frozen.add_argument(
        "--reference-max-rows", type=int, default=256,
        help="row cap per reference group; negative means full smallest pool",
    )
    frozen.add_argument("--bootstrap-samples", type=int, default=64)
    frozen.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    if args.command == "frozen":
        if args.gradient_max_rows is not None and args.gradient_max_rows < 0:
            args.gradient_max_rows = None
        if args.reference_max_rows is not None and args.reference_max_rows < 0:
            args.reference_max_rows = None
    try:
        if args.command == "stack":
            return command_stack(args)
        return command_frozen(args)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"validate_aac: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
