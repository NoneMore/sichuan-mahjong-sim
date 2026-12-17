"""Command line for the RL iteration and export workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mahjong_bc.config import TransformerConfig, model_config_from_dict
from mahjong_bc.errors import MahjongBCError
from mahjong_eval.execution import ExecutionError

from .config import TrainConfig
from .distill import (
    distill_evaluate_arena,
    distill_export,
    distill_resume,
    distill_status,
    distill_train,
)
from .distill_config import DistillConfig
from .profiling import ProfileOptions
from .run import PostCommit, export_policy, resume, status, train, verify_history


def _profile_options(args: argparse.Namespace) -> ProfileOptions | None:
    if args.profile_out is None:
        if (
            args.profile_skip is not None
            or args.profile_iterations is not None
            or args.profile_trace
        ):
            raise ValueError("profile options require --profile-out")
        return None
    return ProfileOptions(
        args.profile_out,
        skip=0 if args.profile_skip is None else args.profile_skip,
        iterations=1 if args.profile_iterations is None else args.profile_iterations,
        trace=args.profile_trace,
    )


def main(argv: list[str] | None = None, *, post_commit: PostCommit | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mahjong-rl")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser(
        "train",
        help="initialize from a checkpoint or model config and train with PPO",
    )
    init_source = start.add_mutually_exclusive_group(required=True)
    init_source.add_argument(
        "--checkpoint",
        type=Path,
        help="pretrained v1 or v2 best/policy checkpoint",
    )
    init_source.add_argument(
        "--model-config",
        type=Path,
        help="JSON model config for random initialization (v1 or v2 Transformer)",
    )
    start.add_argument(
        "--config", type=Path, help="JSON overrides for the training defaults"
    )
    recovery = commands.add_parser("resume", help="continue an existing RL run")
    recovery.add_argument(
        "--ppo-iterations", type=int, help="extend the total PPO budget"
    )
    export = commands.add_parser(
        "export", help="export the committed Actor as a v3 policy"
    )
    export.add_argument("--out", type=Path, required=True)
    inspect = commands.add_parser(
        "status", help="read committed status and optional history records"
    )
    inspect.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="include committed per-iteration diagnostics",
    )
    inspect.add_argument(
        "--include-games",
        action="store_true",
        help="include committed per-game records (implies --include-diagnostics)",
    )
    inspect.add_argument(
        "--iteration",
        type=int,
        help="select a single 1-based committed iteration (implies --include-diagnostics)",
    )
    inspect.add_argument(
        "--from-iteration",
        type=int,
        help="first 1-based committed iteration to include (implies --include-diagnostics)",
    )
    inspect.add_argument(
        "--to-iteration",
        type=int,
        help="last 1-based committed iteration to include (implies --include-diagnostics)",
    )
    verify = commands.add_parser(
        "verify-history", help="verify all committed diagnostics and game shards without writing"
    )
    for command in (start, recovery, export, inspect, verify):
        command.add_argument("--run-dir", type=Path, required=True)
    for command in (start, recovery):
        command.add_argument(
            "--iteration-limit",
            type=int,
            help="iterations to commit in this invocation",
        )
        command.add_argument(
            "--profile-out", type=Path, help="new directory for iteration profiles"
        )
        command.add_argument(
            "--profile-skip",
            type=int,
            help="invocation iterations to skip (default: 0)",
        )
        command.add_argument(
            "--profile-iterations",
            type=int,
            help="maximum iterations to profile (default: 1)",
        )
        command.add_argument(
            "--profile-trace", action="store_true", help="also export PyTorch traces"
        )

    d_train = commands.add_parser(
        "distill-train",
        help="distill a frozen Encoding v1 policy into an Encoding v2 Mahjong Transformer",
    )
    d_train.add_argument(
        "--teacher",
        type=Path,
        required=True,
        help="frozen Encoding v1 best/policy checkpoint",
    )
    d_train.add_argument(
        "--config", type=Path, help="JSON overrides for distillation defaults"
    )
    d_train.add_argument(
        "--student-config",
        type=Path,
        help="JSON TransformerConfig for the Student (defaults to Small)",
    )
    d_resume = commands.add_parser(
        "distill-resume", help="resume an existing policy distillation run"
    )
    d_resume.add_argument(
        "--iterations",
        type=int,
        help="extend total distillation iteration budget",
    )
    d_status = commands.add_parser(
        "distill-status", help="read committed distillation status and diagnostics"
    )
    d_status.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="include committed per-iteration diagnostics",
    )
    d_export = commands.add_parser(
        "distill-export",
        help="export distilled Student as a standalone v3 Encoding v2 policy",
    )
    d_export.add_argument("--out", type=Path, required=True)
    d_export.add_argument(
        "--which",
        choices=("best", "latest"),
        default="best",
        help="which committed Student weights to export (default: best)",
    )
    for command in (d_train, d_resume, d_status, d_export):
        command.add_argument("--run-dir", type=Path, required=True)
    for command in (d_train, d_resume):
        command.add_argument(
            "--iteration-limit",
            type=int,
            help="iterations to commit in this invocation",
        )

    d_arena = commands.add_parser(
        "distill-arena",
        help="run Arena comparing Student, source ResNet Teacher, and Native Teacher",
    )
    d_arena.add_argument("--student", type=Path, required=True)
    d_arena.add_argument("--teacher", type=Path, required=True)
    d_arena.add_argument("--out", type=Path, required=True)
    d_arena.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    d_arena.add_argument(
        "--seeds",
        help="comma-separated u64 seeds (overrides --num-seeds/--seed-start)",
    )
    d_arena.add_argument("--num-seeds", type=int, default=4)
    d_arena.add_argument("--seed-start", type=int, default=0)
    d_arena.add_argument(
        "--matchup", choices=("round_robin", "2v2"), default="round_robin",
        help="three-policy round robin or Student vs source Teacher only (2v2)",
    )
    d_arena.add_argument(
        "--no-native-teacher",
        action="store_true",
        help="omit Native Teacher and run Student vs source ResNet only",
    )
    d_arena.add_argument("--device", default="cpu")
    d_arena.add_argument("--batch-size", type=int, default=64)
    d_arena.add_argument("--concurrent-games", type=int, default=6)
    d_arena.add_argument("--teacher-cache-bytes", type=int, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            overrides = (
                {}
                if args.config is None
                else json.loads(args.config.read_text(encoding="utf-8"))
            )
            model_cfg = (
                None
                if args.model_config is None
                else model_config_from_dict(
                    json.loads(args.model_config.read_text(encoding="utf-8"))
                )
            )
            result = train(
                args.checkpoint,
                args.run_dir,
                config=TrainConfig.from_dict(overrides),
                model_config=model_cfg,
                iteration_limit=args.iteration_limit,
                profiling=_profile_options(args),
                post_commit=post_commit,
            )
        elif args.command == "resume":
            result = resume(
                args.run_dir,
                ppo_iterations=args.ppo_iterations,
                iteration_limit=args.iteration_limit,
                profiling=_profile_options(args),
                post_commit=post_commit,
            )
        elif args.command == "export":
            result = export_policy(args.run_dir, args.out)
        elif args.command == "verify-history":
            result = verify_history(args.run_dir)
        elif args.command == "status":
            result = status(
                args.run_dir,
                include_diagnostics=args.include_diagnostics,
                include_games=args.include_games,
                iteration=args.iteration,
                from_iteration=args.from_iteration,
                to_iteration=args.to_iteration,
            )
        elif args.command == "distill-train":
            overrides = (
                {}
                if args.config is None
                else json.loads(args.config.read_text(encoding="utf-8"))
            )
            student_cfg = (
                None
                if args.student_config is None
                else TransformerConfig.from_dict(
                    json.loads(args.student_config.read_text(encoding="utf-8"))
                )
            )
            result = distill_train(
                args.teacher,
                args.run_dir,
                config=DistillConfig.from_dict(overrides),
                student_config=student_cfg,
                iteration_limit=args.iteration_limit,
            )
        elif args.command == "distill-resume":
            result = distill_resume(
                args.run_dir,
                iterations=args.iterations,
                iteration_limit=args.iteration_limit,
            )
        elif args.command == "distill-status":
            result = distill_status(
                args.run_dir,
                include_diagnostics=args.include_diagnostics,
            )
        elif args.command == "distill-export":
            result = distill_export(args.run_dir, args.out, which=args.which)
        else:
            parsed_seeds = (
                None
                if args.seeds is None
                else [int(part.strip()) for part in args.seeds.split(",")]
            )
            result = distill_evaluate_arena(
                args.student,
                args.teacher,
                args.out,
                seeds=parsed_seeds,
                num_seeds=args.num_seeds,
                seed_start=args.seed_start,
                split=args.split,
                matchup=args.matchup,
                include_native_teacher=not args.no_native_teacher,
                device=args.device,
                batch_size=args.batch_size,
                concurrent_games=args.concurrent_games,
                teacher_cache_bytes=args.teacher_cache_bytes,
            )
        if args.command in ("train", "resume"):
            last_iteration = result["last_diagnostics"]
            performance = result.get("performance", [])
            result = {
                name: result[name]
                for name in ("run_id", "progress", "budget_extensions")
            }
            result["last_iteration"] = last_iteration
            result["performance"] = performance[-1] if performance else None
        elif args.command in ("distill-train", "distill-resume"):
            result = {
                name: result[name]
                for name in (
                    "run_id",
                    "progress",
                    "budget_extensions",
                    "validation_summary",
                    "last_diagnostics",
                )
            }
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        MahjongBCError,
        ExecutionError,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"mahjong-rl: {exc}", file=sys.stderr)
        return 1
    return 0
