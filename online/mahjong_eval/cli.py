"""Command line interface for formal online policy comparisons.

``mahjong-eval compare`` loads a caller-supplied ``best`` or ``policy`` checkpoint
and validates the frozen Rust seed split. It publishes a plan before play,
streams terminal records, writes measured costs, and summarizes the persisted
files. Validation runs support diagnostics and test runs support the frozen
comparison.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import analysis, arena, execution, records, scheduler

COSTS_FORMAT = "mahjong-eval-costs"
COSTS_FORMAT_VERSION = 1
COSTS_FILENAME = "costs.json"
SPLIT_ALGORITHM = "seed-sha256-80-10-10-v1"

_U64_MAX = 2**64 - 1


class CompareError(RuntimeError):
    """An invalid comparison configuration or a failed comparison run."""


def _offline_dependency_hint(exc: ImportError) -> str:
    return (
        "comparison requires the optional offline dependencies 'mahjong-bc' "
        "and PyTorch; install the offline package first with "
        "'python -m pip install -e ./python', then install the online "
        "package with its 'evaluation' extra "
        f"({type(exc).__name__}: {exc})"
    )


def _require_offline_evaluation() -> None:
    try:
        import mahjong_bc  # noqa: F401
    except ImportError as exc:
        raise CompareError(_offline_dependency_hint(exc)) from exc


def _handled_errors() -> tuple[type[BaseException], ...]:
    """Expected failures, including the offline package's error only if loaded."""

    errors: tuple[type[BaseException], ...] = (
        CompareError,
        arena.ArenaError,
        analysis.AnalysisError,
        records.RecordError,
        OSError,
    )
    try:
        from mahjong_bc.errors import MahjongBCError
    except ImportError:
        return errors
    return (*errors, MahjongBCError)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mahjong-eval",
        description=(
            "Run frozen neural policies against the native Sichuan mahjong "
            "environment and persist reproducible comparison records"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare = subparsers.add_parser(
        "compare",
        help="compare a frozen checkpoint over six placements per seed",
    )
    compare.add_argument(
        "--checkpoint",
        required=True,
        help="compatible 'best' or 'policy' checkpoint; 'last' is reserved for recovery",
    )
    compare.add_argument(
        "--split",
        required=True,
        choices=("validation", "test"),
        help="frozen Rust seed split; validation is diagnostic, test is final",
    )
    compare.add_argument(
        "--seeds",
        required=True,
        help="comma-separated seed list; every seed must belong to --split",
    )
    compare.add_argument("--out", required=True, help="fresh comparison run directory")
    compare.add_argument(
        "--batch-size",
        type=int,
        default=scheduler.DEFAULT_BATCH_SIZE,
        help="maximum neural decisions per inference batch",
    )
    compare.add_argument(
        "--concurrent-games",
        type=int,
        default=scheduler.DEFAULT_CONCURRENT_GAMES,
        help="simultaneously active environment handles",
    )
    compare.add_argument(
        "--decision-limit",
        type=int,
        default=None,
        help="per-game accepted-decision bound (native default when omitted)",
    )
    compare.add_argument(
        "--teacher-cache-bytes",
        type=int,
        default=None,
        help="shared teacher cache budget in bytes; 0 disables it",
    )
    compare.add_argument(
        "--device",
        default="cpu",
        help="cpu or cuda[:index] for frozen inference",
    )

    arena_parser = subparsers.add_parser(
        "arena",
        help="run a general multi-policy Arena evaluation plan",
    )
    arena_parser.add_argument(
        "--config",
        default=None,
        help="JSON config file defining policies, matchup, seeds, and runtime options",
    )
    arena_parser.add_argument(
        "--policy",
        action="append",
        default=None,
        help="repeatable policy spec: ID=native_teacher or ID=checkpoint:PATH",
    )
    arena_parser.add_argument(
        "--matchup",
        choices=arena.MATCHUP_MODES,
        default=None,
        help="seating matchup template: 1v3, 2v2, 3v1, 4way, 4way_full, round_robin, custom",
    )
    arena_parser.add_argument(
        "--split",
        choices=arena.VALID_SPLITS,
        default=None,
        help="frozen Rust seed split; every seed must belong to --split",
    )
    arena_parser.add_argument(
        "--seeds",
        default=None,
        help="comma-separated seed list; mutually exclusive with --seeds-file",
    )
    arena_parser.add_argument(
        "--seeds-file",
        default=None,
        help="path to file containing one u64 seed per line",
    )
    arena_parser.add_argument(
        "--out",
        required=True,
        help="fresh Arena run directory",
    )
    arena_parser.add_argument(
        "--schedule",
        choices=arena.VALID_SCHEDULES,
        default=None,
        help="execution schedule: fast_forward (default) or lockstep",
    )
    arena_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="maximum neural decisions per inference batch (default 64)",
    )
    arena_parser.add_argument(
        "--concurrent-games",
        type=int,
        default=None,
        help="simultaneously active environment handles (default 6)",
    )
    arena_parser.add_argument(
        "--decision-limit",
        type=int,
        default=None,
        help="per-game accepted-decision bound (native default when omitted)",
    )
    arena_parser.add_argument(
        "--teacher-cache-bytes",
        type=int,
        default=None,
        help="shared teacher cache budget in bytes; 0 disables it",
    )
    arena_parser.add_argument(
        "--device",
        default=None,
        help="cpu or cuda[:index] for checkpoint inference (default cpu)",
    )

    finalize_parser = subparsers.add_parser(
        "finalize",
        help="recompute and publish summary.json for a cleanly closed run directory",
    )
    finalize_parser.add_argument(
        "directory",
        help="completed compare or Arena run directory",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="run deal-paired comparisons and multi-seed Panel aggregations across runs",
    )
    analyze_parser.add_argument(
        "--run",
        action="append",
        default=None,
        help="repeatable run input: LABEL=DIR or LABEL=DIR@POLICY",
    )
    analyze_parser.add_argument(
        "--baseline",
        default=None,
        help="optional baseline run for deal-paired differences: LABEL=DIR[@POLICY]",
    )
    analyze_parser.add_argument(
        "--panel",
        action="append",
        default=None,
        help="repeatable panel group: NAME=LABEL1,LABEL2,...",
    )
    analyze_parser.add_argument(
        "--allow-runtime-mismatch",
        action="store_true",
        help="permit exploratory analysis across runs with differing runtime metadata",
    )
    analyze_parser.add_argument(
        "--export-blocks",
        default=None,
        help="optional path to write aligned per-seed block CSV",
    )
    analyze_parser.add_argument(
        "--out",
        default=None,
        help="optional path to atomically write analysis JSON report",
    )

    subparsers.add_parser("version", help="print package and dependency versions")
    return parser


def _parse_seeds(text: str) -> list[int]:
    if not isinstance(text, str) or not text.strip():
        raise CompareError("--seeds must contain at least one seed")
    seeds: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise CompareError(f"invalid --seeds list {text!r}: empty entry")
        try:
            seed = int(token, 10)
        except ValueError as exc:
            raise CompareError(
                f"invalid --seeds entry {token!r}: expected a decimal integer"
            ) from exc
        if seed < 0 or seed > _U64_MAX:
            raise CompareError(f"seed {seed} must fit in an unsigned 64-bit integer")
        seeds.append(seed)
    if len(set(seeds)) != len(seeds):
        raise CompareError("--seeds entries must be unique")
    return sorted(seeds)


def _require_positive(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise CompareError(f"--{name.replace('_', '-')} must be a positive integer")
    return value


def _require_nonnegative(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CompareError(
            f"--{name.replace('_', '-')} must be a nonnegative integer"
        )
    return value


def _validate_split_seeds(seeds: Sequence[int], split: str) -> dict[str, int]:
    """Reject any seed the frozen Rust split does not assign to ``split``."""

    buckets: dict[str, int] = {}
    for seed in seeds:
        actual = scheduler_seed_split(seed)
        if actual != split:
            raise CompareError(
                f"seed {seed} belongs to the {actual!r} split, not {split!r}"
            )
        buckets[str(seed)] = scheduler_seed_bucket(seed)
    return buckets


def _native_extension(label: str) -> Any:
    import mahjong_eval

    try:
        return getattr(mahjong_eval, label)
    except ImportError as exc:
        raise CompareError(
            "the native environment extension is unavailable; build and install "
            "the online wheel or an editable install first "
            f"({type(exc).__name__}: {exc})"
        ) from exc


def scheduler_seed_split(seed: int) -> str:
    return _native_extension("seed_split")(seed)


def scheduler_seed_bucket(seed: int) -> int:
    return int(_native_extension("split_bucket")(seed))


def _compiled_source() -> dict[str, Any]:
    import mahjong_eval

    try:
        source = mahjong_eval.compiled_source()
    except ImportError as exc:
        raise CompareError(
            "the native environment extension is unavailable; build and install "
            "the online wheel or an editable install first "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(source, dict):
        raise CompareError("compiled source identity is not a JSON object")
    return dict(source)


def _dependency_record() -> dict[str, Any]:
    from mahjong_bc.config import collect_dependency_versions

    value = collect_dependency_versions().to_dict()
    value["evaluator"] = {
        "package": "mahjong-eval",
        "package_version": _online_version(),
    }
    return value


def _online_version() -> str | None:
    try:
        from importlib import metadata

        return metadata.version("mahjong-eval")
    except Exception:
        return None


def _costs_document(
    *,
    result: scheduler.SchedulingResult,
    split: str,
    seeds: Sequence[int],
    checkpoint_sha256: str,
    device: str,
) -> dict[str, Any]:
    return {
        "format": COSTS_FORMAT,
        "format_version": COSTS_FORMAT_VERSION,
        "split": split,
        "seeds": list(seeds),
        "games": result.counts["games"],
        "checkpoint_sha256": checkpoint_sha256,
        "device": device,
        "counts": dict(result.counts),
        "timings": dict(result.timings),
        "per_game": [
            {
                "seed": game.seed,
                "neural_seats": list(game.neural_seats),
                "decisions": game.decisions,
                "neural_decisions": game.neural_decisions,
                "neural_forced_decisions": game.neural_forced_decisions,
                "forced_decisions": game.forced_decisions,
                "inference_rows": game.inference_rows,
                "winners": list(game.winners),
                "end_reason": game.end_reason,
            }
            for game in result.games
        ],
    }


def write_costs(path: Path, document: dict[str, Any]) -> None:
    """Atomically publish measured costs; callers run this before closing."""

    from mahjong_bc.checkpoint import atomic_write_json

    try:
        atomic_write_json(path, document)
    except (OSError, TypeError, ValueError) as exc:
        raise CompareError(f"failed to write costs {path}: {exc}") from exc


def _cmd_compare(args: argparse.Namespace) -> int:
    seeds = _parse_seeds(args.seeds)
    batch_size = _require_positive("batch_size", args.batch_size)
    concurrent_games = _require_positive("concurrent_games", args.concurrent_games)
    if args.decision_limit is not None:
        _require_positive("decision_limit", args.decision_limit)
    if args.teacher_cache_bytes is not None:
        _require_nonnegative("teacher_cache_bytes", args.teacher_cache_bytes)
    _require_offline_evaluation()
    buckets = _validate_split_seeds(seeds, args.split)

    from mahjong_bc.constants import SPLIT_ALGORITHM

    import mahjong_eval

    from .inference import FrozenPolicy

    decision_limit = (
        int(mahjong_eval.DEFAULT_DECISION_LIMIT)
        if args.decision_limit is None
        else args.decision_limit
    )
    teacher_cache_bytes = (
        int(mahjong_eval.DEFAULT_TEACHER_CACHE_BYTES)
        if args.teacher_cache_bytes is None
        else args.teacher_cache_bytes
    )

    loaded, identity = records.load_checkpoint_with_identity(
        args.checkpoint, device=args.device
    )
    policy = FrozenPolicy.from_loaded(loaded, device=args.device)
    device = str(policy.device)
    compiled = _compiled_source()
    runtime_encoding = int(compiled.get("encoding_version", 0))
    if runtime_encoding != int(identity["encoding_version"]):
        raise CompareError(
            f"the native encoder version {runtime_encoding} does not match the "
            f"checkpoint encoding version {identity['encoding_version']}"
        )

    cache = mahjong_eval.TeacherCache(budget_bytes=teacher_cache_bytes)
    metadata = records.build_plan_metadata(
        checkpoint=identity,
        rust_runtime=compiled,
        split_algorithm=SPLIT_ALGORITHM,
        selection={
            "mode": "greedy",
            "device": device,
            "batch_size": batch_size,
            "concurrent_games": concurrent_games,
        },
        teacher_cache={
            "scope": "shared",
            "budget_bytes": teacher_cache_bytes,
            "disabled": teacher_cache_bytes == 0,
        },
        dependencies=_dependency_record(),
        training_provenance=records.training_provenance(loaded),
        extra={
            "command": "compare",
            "split": args.split,
            "split_buckets": buckets,
            "concurrent_games": concurrent_games,
            "decision_limit": decision_limit,
        },
    )
    plan = records.EvaluationPlan(
        seeds=tuple(seeds), metadata=metadata, decision_limit=decision_limit
    )
    specs = [
        scheduler.GameSpec(seed=seed, neural_seats=placement)
        for seed in seeds
        for placement in records.PLACEMENTS
    ]

    writer = records.create_run(args.out, plan)
    costs_path = writer.paths.directory / COSTS_FILENAME
    try:
        with writer:
            result = scheduler.run_games(
                specs,
                neural=policy,
                teacher_cache=cache,
                batch_size=batch_size,
                concurrent_games=concurrent_games,
                decision_limit=decision_limit,
                on_terminal=lambda game: writer.append(game.to_record()),
            )
            persisted = records.read_records(
                writer.paths.records, plan, require_complete=True
            )
            _verify_persisted(persisted, result)
            write_costs(
                costs_path,
                _costs_document(
                    result=result,
                    split=args.split,
                    seeds=seeds,
                    checkpoint_sha256=identity["sha256"],
                    device=device,
                ),
            )
        summary = records.finalize_run(writer.paths.directory)
    except Exception as exc:
        raise CompareError(
            f"comparison stopped; completed records are retained in "
            f"{writer.paths.directory}: {type(exc).__name__}: {exc}"
        ) from exc

    _emit(
        {
            "command": "compare",
            "split": args.split,
            "seeds": seeds,
            "out": str(writer.paths.directory),
            "plan": str(writer.paths.plan),
            "records": str(writer.paths.records),
            "costs": str(costs_path),
            "summary": str(writer.paths.summary),
            "result": summary,
        }
    )
    return 0


def _verify_persisted(
    persisted: Sequence[records.TerminalRecord],
    result: scheduler.SchedulingResult,
) -> None:
    # read_records already established plan coverage and unique record keys.
    played = {game.key: game.to_record() for game in result.games}
    if len(persisted) != len(played):
        raise CompareError("persisted game count does not match the played games")
    for record in persisted:
        if record != played.get((record.seed, record.neural_seats)):
            raise CompareError(
                f"persisted terminal result differs from the played game "
                f"(seed {record.seed}, placement {list(record.neural_seats)})"
            )


def _arena_dependency_record(*, has_checkpoint: bool) -> dict[str, Any]:
    if has_checkpoint:
        return _dependency_record()
    import numpy

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "evaluator": {
            "package": "mahjong-eval",
            "package_version": _online_version(),
        },
    }


def _resolve_config_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (base_dir / path)


def _load_arena_config_file(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise arena.ArenaError(f"cannot read arena config {path}: {exc}") from exc
    data = records._loads_json(text, f"arena config {path}")
    if not isinstance(data, dict):
        raise arena.ArenaError(f"arena config {path} must be a JSON object")
    return data


def _parse_config_policies(
    raw_policies: Any, base_dir: Path
) -> list[arena.PolicySpec]:
    if not isinstance(raw_policies, dict) or not raw_policies:
        raise arena.ArenaError("config 'policies' must be a nonempty JSON object")
    specs: list[arena.PolicySpec] = []
    for policy_id, entry in raw_policies.items():
        if isinstance(entry, str):
            spec = arena.parse_policy_spec(f"{policy_id}={entry}")
            if spec.checkpoint is not None:
                spec = arena.PolicySpec(
                    policy_id=spec.policy_id,
                    kind=spec.kind,
                    checkpoint=_resolve_config_path(str(spec.checkpoint), base_dir),
                )
            specs.append(spec)
            continue
        if not isinstance(entry, dict):
            raise arena.ArenaError(
                f"config policy {policy_id!r} must be a string or JSON object"
            )
        kind = entry.get("kind")
        if kind == arena.POLICY_KIND_TEACHER:
            if set(entry) != {"kind"}:
                raise arena.ArenaError(
                    f"config policy {policy_id!r} has unexpected keys: "
                    f"{sorted(set(entry) - {'kind'})}"
                )
            specs.append(arena.PolicySpec(policy_id=policy_id, kind=kind))
        elif kind == arena.POLICY_KIND_CHECKPOINT:
            extra = sorted(set(entry) - {"kind", "checkpoint"})
            if extra:
                raise arena.ArenaError(
                    f"config policy {policy_id!r} has unexpected keys: {extra}"
                )
            ckpt = entry.get("checkpoint")
            if not isinstance(ckpt, str) or not ckpt.strip():
                raise arena.ArenaError(
                    f"config policy {policy_id!r} requires a nonempty checkpoint path"
                )
            specs.append(
                arena.PolicySpec(
                    policy_id=policy_id,
                    kind=kind,
                    checkpoint=_resolve_config_path(ckpt, base_dir),
                )
            )
        else:
            raise arena.ArenaError(
                f"config policy {policy_id!r} has unsupported kind {kind!r}"
            )
    return specs


def _parse_config_seeds(raw: Any) -> list[int]:
    if isinstance(raw, str):
        return _parse_seeds(raw)
    if not isinstance(raw, list) or not raw:
        raise arena.ArenaError("config 'seeds' must be a nonempty list of u64 integers")
    seeds: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise arena.ArenaError(
                f"invalid seed {item!r} in config: expected an integer"
            )
        if item < 0 or item > _U64_MAX:
            raise arena.ArenaError(f"seed {item} must fit in an unsigned 64-bit integer")
        seeds.append(item)
    if len(set(seeds)) != len(seeds):
        raise arena.ArenaError("config 'seeds' entries must be unique")
    return sorted(seeds)


def _parse_config_games(raw_games: Any) -> list[execution.GameSpec]:
    if not isinstance(raw_games, list) or not raw_games:
        raise arena.ArenaError("config 'games' must be a nonempty list")
    specs: list[execution.GameSpec] = []
    for idx, entry in enumerate(raw_games):
        if not isinstance(entry, dict):
            raise arena.ArenaError(f"config games[{idx}] must be a JSON object")
        missing = sorted({"game_id", "seed", "seat_policies"} - set(entry))
        extra = sorted(set(entry) - {"game_id", "seed", "seat_policies"})
        if missing or extra:
            raise arena.ArenaError(
                f"config games[{idx}] has invalid keys (missing={missing}, extra={extra})"
            )
        try:
            specs.append(
                execution.GameSpec(
                    game_id=entry["game_id"],
                    seed=entry["seed"],
                    seat_policies=tuple(entry["seat_policies"]),
                )
            )
        except (execution.ExecutionError, TypeError) as exc:
            raise arena.ArenaError(f"config games[{idx}] is invalid: {exc}") from exc
    return specs


def _cmd_arena(args: argparse.Namespace) -> int:
    cfg: dict[str, Any] = {}
    config_dir = Path.cwd()
    if args.config is not None:
        config_path = Path(args.config).resolve()
        config_dir = config_path.parent
        cfg = _load_arena_config_file(config_path)

    # Policies
    if args.policy is not None and "policies" in cfg:
        raise arena.ArenaError(
            "specify policies via either --policy or --config, not both"
        )
    if args.policy is not None:
        policy_specs = [arena.parse_policy_spec(item) for item in args.policy]
    elif "policies" in cfg:
        policy_specs = _parse_config_policies(cfg["policies"], config_dir)
    else:
        raise arena.ArenaError(
            "arena requires --policy entries or 'policies' in --config"
        )

    policy_order: list[str]
    if "policy_order" in cfg:
        raw_order = cfg["policy_order"]
        if not isinstance(raw_order, list) or not all(
            isinstance(x, str) for x in raw_order
        ):
            raise arena.ArenaError("config 'policy_order' must be a list of policy IDs")
        if set(raw_order) != {spec.policy_id for spec in policy_specs} or len(
            raw_order
        ) != len(policy_specs):
            raise arena.ArenaError(
                "config 'policy_order' must contain every configured policy exactly once"
            )
        policy_order = list(raw_order)
    else:
        policy_order = [spec.policy_id for spec in policy_specs]

    # Matchup
    matchup_mode = args.matchup if args.matchup is not None else cfg.get("matchup")
    if matchup_mode is None:
        raise arena.ArenaError("arena requires --matchup or 'matchup' in --config")
    custom_placements = cfg.get("placements")
    raw_custom_games = cfg.get("games")
    custom_games = (
        None if raw_custom_games is None else _parse_config_games(raw_custom_games)
    )
    matchup_dict, explicit_games = arena.build_matchup(
        matchup_mode,
        policy_order,
        placements=custom_placements,
        games=custom_games,
    )

    # Split
    split = args.split if args.split is not None else cfg.get("split")
    if split not in arena.VALID_SPLITS:
        raise arena.ArenaError(
            f"arena requires --split ({', '.join(arena.VALID_SPLITS)})"
        )

    # Seeds
    cli_seed_sources = sum(
        opt is not None for opt in (args.seeds, args.seeds_file)
    )
    if cli_seed_sources > 1:
        raise arena.ArenaError("specify at most one of --seeds or --seeds-file")
    if args.seeds is not None:
        seeds = _parse_seeds(args.seeds)
    elif args.seeds_file is not None:
        seeds = arena.parse_seeds_file(args.seeds_file)
    elif "seeds" in cfg and "seeds_file" in cfg:
        raise arena.ArenaError(
            "config cannot specify both 'seeds' and 'seeds_file'"
        )
    elif "seeds" in cfg:
        seeds = _parse_config_seeds(cfg["seeds"])
    elif "seeds_file" in cfg:
        sf = cfg["seeds_file"]
        if not isinstance(sf, str) or not sf.strip():
            raise arena.ArenaError("config 'seeds_file' must be a nonempty path string")
        seeds = arena.parse_seeds_file(_resolve_config_path(sf, config_dir))
    elif explicit_games is not None:
        seeds = sorted({spec.seed for spec in explicit_games})
    else:
        raise arena.ArenaError(
            "arena requires --seeds, --seeds-file, or config 'seeds'/'seeds_file'"
        )

    if explicit_games is not None:
        game_seeds = sorted({spec.seed for spec in explicit_games})
        if game_seeds != seeds:
            raise arena.ArenaError(
                "explicit custom games seeds must match the configured seed list"
            )

    # Runtime options
    schedule = (
        args.schedule
        if args.schedule is not None
        else cfg.get("schedule", arena.DEFAULT_ARENA_SCHEDULE)
    )
    if schedule not in arena.VALID_SCHEDULES:
        raise arena.ArenaError(
            f"invalid schedule {schedule!r}; expected one of {list(arena.VALID_SCHEDULES)}"
        )

    batch_size = _require_positive(
        "batch_size",
        args.batch_size
        if args.batch_size is not None
        else cfg.get("batch_size", execution.DEFAULT_BATCH_SIZE),
    )
    concurrent_games = _require_positive(
        "concurrent_games",
        args.concurrent_games
        if args.concurrent_games is not None
        else cfg.get("concurrent_games", execution.DEFAULT_CONCURRENT_GAMES),
    )
    raw_limit = (
        args.decision_limit
        if args.decision_limit is not None
        else cfg.get("decision_limit")
    )
    if raw_limit is not None:
        _require_positive("decision_limit", raw_limit)
    raw_cache = (
        args.teacher_cache_bytes
        if args.teacher_cache_bytes is not None
        else cfg.get("teacher_cache_bytes")
    )
    if raw_cache is not None:
        _require_nonnegative("teacher_cache_bytes", raw_cache)
    device_arg = (
        args.device if args.device is not None else cfg.get("device", "cpu")
    )
    if not isinstance(device_arg, str) or not device_arg.strip():
        raise arena.ArenaError("--device must be a nonempty string")

    has_checkpoint = any(
        spec.kind == arena.POLICY_KIND_CHECKPOINT for spec in policy_specs
    )
    has_teacher = any(
        spec.kind == arena.POLICY_KIND_TEACHER for spec in policy_specs
    )
    if has_checkpoint:
        _require_offline_evaluation()

    buckets = _validate_split_seeds(seeds, split)
    compiled = _compiled_source()
    runtime_encoding = int(compiled.get("encoding_version", 0))
    if runtime_encoding < 1:
        raise arena.ArenaError(
            f"native extension reported invalid encoding_version {runtime_encoding!r}"
        )

    import mahjong_eval

    decision_limit = (
        int(mahjong_eval.DEFAULT_DECISION_LIMIT)
        if raw_limit is None
        else int(raw_limit)
    )
    teacher_cache_bytes = (
        int(mahjong_eval.DEFAULT_TEACHER_CACHE_BYTES)
        if raw_cache is None
        else int(raw_cache)
    )

    registry, policy_metadata, resolved_device = arena.load_arena_policies(
        policy_specs,
        device=device_arg,
        runtime_encoding=runtime_encoding,
    )
    teacher_cache = (
        mahjong_eval.TeacherCache(budget_bytes=teacher_cache_bytes)
        if has_teacher
        else None
    )

    metadata = arena.build_arena_metadata(
        split=split,
        split_algorithm=SPLIT_ALGORITHM,
        split_buckets=buckets,
        schedule=schedule,
        selection={
            "mode": "greedy",
            "device": resolved_device,
            "batch_size": batch_size,
            "concurrent_games": concurrent_games,
        },
        teacher_cache={
            "scope": "shared" if has_teacher else "unused",
            "budget_bytes": teacher_cache_bytes if has_teacher else 0,
            "disabled": (not has_teacher) or (teacher_cache_bytes == 0),
        },
        encoding_version=runtime_encoding,
        rust_runtime=compiled,
        dependencies=_arena_dependency_record(has_checkpoint=has_checkpoint),
        has_checkpoint=has_checkpoint,
        extra={"command": "arena"},
    )
    plan = arena.ArenaPlan(
        policies=policy_metadata,
        seeds=tuple(seeds),
        matchup=matchup_dict,
        decision_limit=decision_limit,
        metadata=metadata,
        games=explicit_games,
    )

    run_result = arena.run_arena(
        plan,
        policies=registry,
        out=args.out,
        teacher_cache=teacher_cache,
    )
    _emit(
        {
            "command": "arena",
            "matchup": matchup_mode,
            "split": split,
            "seeds": seeds,
            "out": str(run_result.directory),
            "plan": str(run_result.plan_path),
            "records": str(run_result.records_path),
            "costs": str(run_result.costs_path),
            "summary": str(run_result.summary_path),
            "result": run_result.summary,
        }
    )
    return 0


def _cmd_finalize(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    summary = records.finalize_run(directory)
    paths = records.run_paths(directory)
    _emit(
        {
            "command": "finalize",
            "directory": str(paths.directory),
            "summary": str(paths.summary),
            "result": summary,
        }
    )
    return 0


def _parse_run_ref(text: str, flag_name: str) -> tuple[str, Path, str | None]:
    if not isinstance(text, str) or "=" not in text:
        raise analysis.AnalysisError(
            f"invalid {flag_name} {text!r}; expected LABEL=DIR or LABEL=DIR@POLICY"
        )
    label, target = text.split("=", 1)
    label = label.strip()
    target = target.strip()
    if not label or not target:
        raise analysis.AnalysisError(
            f"invalid {flag_name} {text!r}; label and directory must be nonempty"
        )
    # Only treat '@' as a policy selector when it occurs after the last path separator.
    last_sep = max(target.rfind("/"), target.rfind("\\"))
    at_pos = target.rfind("@")
    if at_pos > last_sep:
        dir_part = target[:at_pos].strip()
        policy_part = target[at_pos + 1 :].strip()
        if not dir_part or not policy_part:
            raise analysis.AnalysisError(
                f"invalid {flag_name} {text!r}; expected LABEL=DIR@POLICY"
            )
        return label, Path(dir_part), policy_part
    return label, Path(target), None


def _parse_panel_ref(text: str) -> tuple[str, list[str]]:
    if not isinstance(text, str) or "=" not in text:
        raise analysis.AnalysisError(
            f"invalid --panel {text!r}; expected NAME=LABEL1,LABEL2,..."
        )
    name, members_raw = text.split("=", 1)
    name = name.strip()
    members = [part.strip() for part in members_raw.split(",") if part.strip()]
    if not name or not members:
        raise analysis.AnalysisError(
            f"invalid --panel {text!r}; name and member list must be nonempty"
        )
    return name, members


def _cmd_analyze(args: argparse.Namespace) -> int:
    baseline_series: analysis.DealSeries | None = None
    if args.baseline is not None:
        b_label, b_dir, b_policy = _parse_run_ref(args.baseline, "--baseline")
        baseline_series = analysis.load_run_series(
            b_dir, label=b_label, policy_id=b_policy
        )

    run_series: list[analysis.DealSeries] = []
    for raw_ref in args.run or ():
        label, run_dir, policy_id = _parse_run_ref(raw_ref, "--run")
        run_series.append(
            analysis.load_run_series(run_dir, label=label, policy_id=policy_id)
        )

    if not run_series and baseline_series is None:
        raise analysis.AnalysisError(
            "analyze requires at least one --run or --baseline"
        )

    panels: dict[str, list[str]] | None = None
    if args.panel:
        panels = {}
        for raw_panel in args.panel:
            panel_name, members = _parse_panel_ref(raw_panel)
            if panel_name in panels:
                raise analysis.AnalysisError(f"duplicate panel name {panel_name!r}")
            panels[panel_name] = members

    report = analysis.analyze_series(
        series=run_series,
        baseline=baseline_series,
        panels=panels,
        allow_runtime_mismatch=bool(args.allow_runtime_mismatch),
    )

    if args.export_blocks is not None:
        export_list = (
            [baseline_series, *run_series]
            if baseline_series is not None
            else list(run_series)
        )
        analysis.write_blocks_csv(args.export_blocks, export_list)

    if args.out is not None:
        records._atomic_write_json(args.out, report)

    _emit(report)
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    document: dict[str, Any] = {
        "package": "mahjong-eval",
        "package_version": _online_version(),
    }
    try:
        from mahjong_bc.config import collect_dependency_versions

        document["dependencies"] = collect_dependency_versions().to_dict()
    except ImportError as exc:
        document["dependencies"] = None
        document["dependencies_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import mahjong_eval

        document["native"] = mahjong_eval.compiled_source()
    except ImportError as exc:
        document["native"] = None
        document["native_error"] = f"{type(exc).__name__}: {exc}"
    _emit(document)
    return 0


def _emit(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    expected = _handled_errors()
    try:
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "arena":
            return _cmd_arena(args)
        if args.command == "finalize":
            return _cmd_finalize(args)
        if args.command == "analyze":
            return _cmd_analyze(args)
        if args.command == "version":
            return _cmd_version(args)
    except expected as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
