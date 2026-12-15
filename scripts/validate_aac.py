#!/usr/bin/env python3
"""Controlled AAC validation: production stack and frozen-Actor Critic studies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import mahjong_eval
import torch
from mahjong_bc import load_policy_checkpoint
from mahjong_bc.config import model_config_from_dict

from mahjong_rl import run
from mahjong_rl._optimize_runtime import can_use_inductor
from mahjong_rl.config import TrainConfig
from mahjong_rl.profiling import ProfileOptions
from mahjong_rl.protocol import build_aac_protocol_manifest
from mahjong_rl.recovery import build_actor, read_checkpoint, read_commit
from mahjong_rl.validation import (
    collect_fixed_rollout,
    intervals_overlap,
    run_frozen_critic_validation,
    sha256_json,
    training_seed_interval,
    config_with_overrides,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_P0 = REPO_ROOT / "artifacts" / "rl-baseline-v3" / "models" / "p0.pt"


def _protocol_config() -> TrainConfig:
    manifest = build_aac_protocol_manifest()
    resolved = manifest["controls"]["full_tuned_primary_control"]["resolved_config"]
    paths = []
    for raw in resolved.get("frozen_opponents", []):
        path = Path(raw)
        if not path.is_absolute() and not path.exists():
            candidate = REPO_ROOT / "artifacts" / "rl-baseline-v3" / raw
            if candidate.is_file():
                path = candidate
        paths.append(str(path))
    if paths:
        resolved = {**resolved, "frozen_opponents": paths}
    return TrainConfig.from_dict(resolved)


def _load_overrides(path: Path | None) -> dict:
    if path is None:
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config override file must contain a JSON object")
    return value


def _validate_actor_compile_path(diagnostics: dict, architecture: str) -> dict:
    report = diagnostics.get("compile_execution")
    if not isinstance(report, dict):
        raise RuntimeError("torch_compile diagnostics are missing compile_execution")
    if not report.get("compiled_initialized"):
        raise RuntimeError("torch_compile requested but Optimize initialized eagerly")
    calls = report["calls"]
    if calls["actor_train"]["compiled"] <= 0:
        raise RuntimeError("Actor training did not execute through the compiled path")
    if calls["actor_train"]["eager"] != 0:
        raise RuntimeError(
            "Actor training silently fell back to eager: "
            f"{report.get('eager_reasons', {}).get('actor_train')}"
        )
    if calls["actor_eval"]["eager"] != 0:
        raise RuntimeError(
            "Actor evaluation silently fell back to eager: "
            f"{report.get('eager_reasons', {}).get('actor_eval')}"
        )
    if architecture == "full":
        if calls["critic_train"]["compiled"] <= 0 or calls["critic_train"]["eager"] != 0:
            raise RuntimeError("full Critic did not stay on the compiled path")
    elif architecture == "privileged":
        if calls["critic_train"]["compiled"] != 0:
            raise RuntimeError("privileged Critic execution unexpectedly used compile")
        if not report.get("privileged_critic_eager"):
            raise RuntimeError("privileged Critic eager path was not recorded")
    return report


def command_stack(args: argparse.Namespace) -> int:
    base = _protocol_config()
    overrides = {
        "warmup_iterations": 1,
        "ppo_iterations": 1,
        "games_per_iteration": 16,
        "concurrent_games": 16,
        "batch_size": 16,
        "actor_gradient_probe_interval": 1,
    }
    overrides.update(_load_overrides(args.config))
    config = config_with_overrides(base, overrides)
    for name in ("amp", "cuda_graphs", "packed_attention", "torch_compile"):
        if not getattr(config, name):
            raise ValueError(f"production stack validation requires {name}=true")
    if not config.device.startswith("cuda:"):
        raise ValueError("production stack validation requires a CUDA device")
    if not can_use_inductor(torch.device(config.device)):
        print(
            "production stack blocked: CUDA Inductor/Triton is unavailable on "
            f"{config.device}; refusing to substitute an eager run",
            file=sys.stderr,
        )
        return 2
    if (args.checkpoint is None) == (args.model_config is None):
        raise ValueError("specify exactly one of --checkpoint or --model-config")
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
    resume_result = run.resume(
        run_dir,
        iteration_limit=1,
        profiling=ProfileOptions(profile_ppo, skip=0, iterations=1),
    )
    commit = read_commit(run_dir)
    if commit["progress"]["warmup"] != 1 or commit["progress"]["ppo"] != 1:
        raise RuntimeError("production stack did not complete warmup + one PPO iteration")
    diagnostics = commit["last_diagnostics"]
    compile_report = _validate_actor_compile_path(
        diagnostics, config.critic_architecture
    )
    history = run.verify_history(run_dir)
    export_commit = read_commit(run_dir)
    exported = run.export_policy(run_dir, export_path)
    loaded = load_policy_checkpoint(export_path)
    if loaded.encoding_version != 2 or loaded.role != "policy":
        raise RuntimeError("Actor-only export did not preserve v2 policy identity")
    actor_state = build_actor(export_commit).state_dict()
    for name, value in actor_state.items():
        if not torch.equal(value.detach().cpu(), loaded.model.state_dict()[name].detach().cpu()):
            raise RuntimeError(f"Actor-only export changed parameter {name}")
    if any(name.startswith("critic.") or name.startswith("reference.") for name in loaded.model.state_dict()):
        raise RuntimeError("Actor-only export contains Critic/reference parameters")

    if args.arena_seeds:
        seeds = [int(part.strip()) for part in args.arena_seeds.split(",")]
        seed_text = ",".join(map(str, seeds))
        if any(mahjong_eval.seed_split(seed) != "validation" for seed in seeds):
            raise ValueError("Arena validation seeds must belong to the validation split")
    else:
        from mahjong_rl.validation import scan_split_seeds

        seeds = scan_split_seeds("validation", start=0, count=args.arena_deals)
        seed_text = ",".join(map(str, seeds))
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
        seed_text,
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
        "resume_progress": resume_result["progress"],
        "verified_history": history,
        "last_diagnostics": diagnostics,
        "compile_execution": compile_report,
        "export": exported,
        "arena": {
            "summary": str(arena_summary_path),
            "games": arena_summary.get("games"),
            "policies": arena_summary.get("policies"),
        },
    }
    if args.out is not None:
        out = Path(args.out).resolve()
        if out.exists():
            raise ValueError(f"refusing to overwrite {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _variant_specs(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {
            "full_tuned": {},
            "privileged": {"critic_architecture": "privileged"},
        }
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        parsed = {}
        for index, entry in enumerate(raw):
            if not isinstance(entry, dict) or "label" not in entry:
                raise ValueError("variant list entries require a label")
            parsed[str(entry["label"])] = dict(entry.get("overrides", {}))
        items = parsed.items()
    else:
        raise ValueError("variants must be a JSON object or list")
    result = {}
    for label, overrides in items:
        if not isinstance(overrides, dict):
            raise ValueError(f"variant {label!r} overrides must be an object")
        result[str(label)] = overrides
    if not result:
        raise ValueError("at least one variant is required")
    return result


def command_frozen(args: argparse.Namespace) -> int:
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required")
    checkpoint = Path(args.checkpoint).resolve()
    base = _protocol_config()
    patch = _load_overrides(args.config)
    if args.device is not None:
        patch["device"] = args.device
        if not args.device.startswith("cuda"):
            for name in ("actor_optimizer", "critic_optimizer"):
                merged = dict(patch.get(name, {}))
                merged["fused"] = False
                patch[name] = merged
    if args.disable_compile:
        patch["torch_compile"] = False
    base = config_with_overrides(base, patch)
    device = torch.device(base.device)
    loaded, _ = read_checkpoint(checkpoint)
    actor = loaded.model.to(device).eval()
    train_rollout, train_meta = collect_fixed_rollout(
        actor,
        base,
        split="train",
        seed_start=args.train_seed_start,
        games=args.train_games,
        version=1,
        include_hidden=True,
        run_id="aac-frozen-train",
    )
    validation_rollout, validation_meta = collect_fixed_rollout(
        actor,
        base,
        split="validation",
        seed_start=args.validation_seed_start,
        games=args.validation_games,
        version=1,
        include_hidden=True,
        run_id="aac-frozen-validation",
    )
    reference_rollout, reference_meta = collect_fixed_rollout(
        actor,
        base,
        split="train",
        seed_start=args.reference_seed_start,
        games=args.reference_games,
        version=1,
        include_hidden=True,
        run_id="aac-frozen-reference",
    )
    train_interval = training_seed_interval(
        start=args.train_seed_start, games=args.train_games
    )
    reference_interval = training_seed_interval(
        start=args.reference_seed_start, games=args.reference_games
    )
    if intervals_overlap(train_interval, reference_interval):
        raise ValueError("frozen train and reference rollout seed intervals overlap")
    specs = _variant_specs(args.variants)
    variants = {
        label: config_with_overrides(base, patch)
        for label, patch in specs.items()
    }
    result = run_frozen_critic_validation(
        actor,
        base,
        variants,
        train_rollout=train_rollout,
        validation_rollout=validation_rollout,
        reference_rollout=reference_rollout,
        iterations=args.iterations,
        gradient_groups=args.gradient_groups,
        gradient_max_rows=args.gradient_max_rows,
        reference_groups=args.reference_groups,
        reference_max_rows=args.reference_max_rows,
        bootstrap_samples=args.bootstrap_samples,
    )
    result["data"]["train"].update(train_meta)
    result["data"]["validation"].update(validation_meta)
    result["data"]["reference"].update(reference_meta)
    result["checkpoint"] = {
        "path": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    result["variants_requested"] = specs
    result["seed_interval_audit"] = {
        "train": train_interval,
        "reference": reference_interval,
        "disjoint": True,
    }
    if args.out is not None:
        out = Path(args.out).resolve()
        if out.exists():
            raise ValueError(f"refusing to overwrite {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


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
    stack.add_argument("--config", type=Path, help="JSON overrides on the protocol control")
    stack.add_argument("--arena-deals", type=int, default=1)
    stack.add_argument("--arena-seeds", help="comma-separated validation seeds")
    stack.add_argument("--out", type=Path)

    frozen = sub.add_parser(
        "frozen", help="train only Critics on a frozen Actor and run paired diagnostics"
    )
    frozen.add_argument("--checkpoint", type=Path, default=DEFAULT_P0)
    frozen.add_argument("--config", type=Path, help="JSON overrides on the protocol control")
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
