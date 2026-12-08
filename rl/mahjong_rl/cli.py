"""Command line for the RL iteration and export workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mahjong_bc.errors import MahjongBCError
from mahjong_eval.execution import ExecutionError

from .config import TrainConfig
from .profiling import ProfileOptions
from .run import export_policy, resume, status, train, verify_history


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mahjong-rl")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser(
        "train", help="initialize from a BC checkpoint and train"
    )
    start.add_argument("--checkpoint", type=Path, required=True)
    start.add_argument(
        "--config", type=Path, help="JSON overrides for the training defaults"
    )
    recovery = commands.add_parser("resume", help="continue an existing RL run")
    recovery.add_argument(
        "--ppo-iterations", type=int, help="extend the total PPO budget"
    )
    recovery.add_argument(
        "--no-cuda-graphs",
        action="store_true",
        help="skip CUDA Graphs for this invocation without changing the run configuration",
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

    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            overrides = (
                {}
                if args.config is None
                else json.loads(args.config.read_text(encoding="utf-8"))
            )
            result = train(
                args.checkpoint,
                args.run_dir,
                config=TrainConfig.from_dict(overrides),
                iteration_limit=args.iteration_limit,
                profiling=_profile_options(args),
            )
        elif args.command == "resume":
            result = resume(
                args.run_dir,
                ppo_iterations=args.ppo_iterations,
                iteration_limit=args.iteration_limit,
                profiling=_profile_options(args),
                cuda_graphs=not args.no_cuda_graphs,
            )
        elif args.command == "export":
            result = export_policy(args.run_dir, args.out)
        elif args.command == "verify-history":
            result = verify_history(args.run_dir)
        else:
            result = status(
                args.run_dir,
                include_diagnostics=args.include_diagnostics,
                include_games=args.include_games,
                iteration=args.iteration,
                from_iteration=args.from_iteration,
                to_iteration=args.to_iteration,
            )
        if args.command in ("train", "resume"):
            last_iteration = result["last_diagnostics"]
            result = {
                name: result[name]
                for name in ("run_id", "progress", "budget_extensions")
            }
            result["last_iteration"] = last_iteration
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
