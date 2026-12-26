"""Command line interface for Arena evaluation, finalization, and cross-run analysis."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import analysis, arena, execution, records

COSTS_FILENAME = records.COSTS_FILENAME
SPLIT_ALGORITHM = "seed-sha256-80-10-10-v1"

_U64_MAX = 2**64 - 1


def _handled_errors() -> tuple[type[BaseException], ...]:
    """Expected failures, including the offline package's error only if loaded."""

    errors: tuple[type[BaseException], ...] = (
        arena.ArenaError,
        analysis.AnalysisError,
        records.RecordError,
        OSError,
    )
    offline = sys.modules.get("mahjong_bc.errors")
    return errors if offline is None else (*errors, offline.MahjongBCError)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mahjong-eval",
        description=(
            "Run Arena evaluations against the native Sichuan mahjong "
            "environment and analyze persisted deal-paired records"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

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
    arena_parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable CUDA FP16 inference (default false; FP32)",
    )
    arena_parser.add_argument(
        "--cuda-graphs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable bucketed CUDA Graph replay for Encoding v2 on CUDA (default true on CUDA)",
    )
    arena_parser.add_argument(
        "--packed-attention",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable packed variable-length attention for Encoding v2 CUDA Graphs (default true)",
    )

    finalize_parser = subparsers.add_parser(
        "finalize",
        help="recompute and publish summary.json for a cleanly closed run directory",
    )
    finalize_parser.add_argument(
        "directory",
        help="completed Arena run directory",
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
        help="permit exploratory analysis across runs with differing runtime or seating design",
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
        raise arena.ArenaError("--seeds must contain at least one seed")
    seeds: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise arena.ArenaError(f"invalid --seeds list {text!r}: empty entry")
        try:
            seed = int(token, 10)
        except ValueError as exc:
            raise arena.ArenaError(
                f"invalid --seeds entry {token!r}: expected a decimal integer"
            ) from exc
        if seed < 0 or seed > _U64_MAX:
            raise arena.ArenaError(f"seed {seed} must fit in an unsigned 64-bit integer")
        seeds.append(seed)
    if len(set(seeds)) != len(seeds):
        raise arena.ArenaError("--seeds entries must be unique")
    return sorted(seeds)


def _require_positive(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise arena.ArenaError(f"--{name.replace('_', '-')} must be a positive integer")
    return value


def _require_nonnegative(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise arena.ArenaError(
            f"--{name.replace('_', '-')} must be a nonnegative integer"
        )
    return value


def _validate_split_seeds(seeds: Sequence[int], split: str) -> dict[str, int]:
    """Reject any seed the frozen Rust split does not assign to ``split``."""

    split_for = _native_extension("seed_split")
    bucket_for = _native_extension("split_bucket")
    buckets: dict[str, int] = {}
    for seed in seeds:
        actual = split_for(seed)
        if actual != split:
            raise arena.ArenaError(
                f"seed {seed} belongs to the {actual!r} split, not {split!r}"
            )
        buckets[str(seed)] = bucket_for(seed)
    return buckets


def _native_extension(label: str) -> Any:
    import mahjong_eval

    try:
        return getattr(mahjong_eval, label)
    except ImportError as exc:
        raise arena.ArenaError(
            "the native environment extension is unavailable; build and install "
            "the online wheel or an editable install first "
            f"({type(exc).__name__}: {exc})"
        ) from exc


def _compiled_source() -> dict[str, Any]:
    import mahjong_eval

    try:
        source = mahjong_eval.compiled_source()
    except ImportError as exc:
        raise arena.ArenaError(
            "the native environment extension is unavailable; build and install "
            "the online wheel or an editable install first "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(source, dict):
        raise arena.ArenaError("compiled source identity is not a JSON object")
    return dict(source)


def _dependency_record() -> dict[str, Any]:
    import mahjong_infer
    from mahjong_bc.config import collect_dependency_versions

    value = collect_dependency_versions().to_dict()
    value["inference"] = {
        "package": "mahjong-infer",
        "package_version": mahjong_infer.__version__,
    }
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
    except (OSError, UnicodeError) as exc:
        raise arena.ArenaError(f"cannot read arena config {path}: {exc}") from exc
    data = records._loads_json(text, f"arena config {path}")
    if not isinstance(data, dict):
        raise arena.ArenaError(f"arena config {path} must be a JSON object")
    unknown = data.keys() - {
        "policies", "policy_order", "matchup", "placements", "games", "split", "seeds", "seeds_file",
        "schedule", "batch_size", "concurrent_games", "decision_limit", "teacher_cache_bytes", "device",
        "amp", "cuda_graphs", "packed_attention",
    }
    if unknown:
        raise arena.ArenaError(f"unknown arena config keys: {sorted(unknown)}")
    return data


def _parse_config_policies(
    raw_policies: Any, base_dir: Path
) -> list[arena.PolicySpec]:
    if not isinstance(raw_policies, dict) or not raw_policies:
        raise arena.ArenaError("config 'policies' must be a nonempty JSON object")
    specs: list[arena.PolicySpec] = []
    for policy_id, entry in raw_policies.items():
        if isinstance(entry, str):
            specs.append(arena.parse_policy_source(policy_id, entry, base_dir=base_dir))
            continue
        label = f"config policy {policy_id!r}"
        entry = records._require_mapping(entry, label)
        kind = entry.get("kind")
        if kind == arena.POLICY_KIND_TEACHER:
            records._require_exact_keys(entry, frozenset({"kind"}), label)
            specs.append(arena.PolicySpec(policy_id, kind))
        elif kind == arena.POLICY_KIND_CHECKPOINT:
            records._require_exact_keys(entry, frozenset({"kind", "checkpoint"}), label)
            checkpoint = records._require_str(entry["checkpoint"], f"{label}.checkpoint")
            specs.append(arena.PolicySpec(policy_id, kind, _resolve_config_path(checkpoint, base_dir)))
        else:
            raise arena.ArenaError(f"{label} has unsupported kind {kind!r}")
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
        None if raw_custom_games is None else arena.parse_game_specs(raw_custom_games)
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
    if args.seeds is not None and args.seeds_file is not None:
        raise arena.ArenaError("specify at most one of --seeds or --seeds-file")
    if "seeds" in cfg and "seeds_file" in cfg:
        raise arena.ArenaError("config cannot specify both 'seeds' and 'seeds_file'")
    if args.seeds is not None:
        seeds = _parse_seeds(args.seeds)
    elif args.seeds_file is not None:
        seeds = arena.parse_seeds_file(args.seeds_file)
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

    def option(name: str, default: Any = None) -> Any:
        value = getattr(args, name, None)
        return cfg.get(name, default) if value is None else value

    schedule = cfg.get("schedule", arena.DEFAULT_ARENA_SCHEDULE)
    if schedule != arena.DEFAULT_ARENA_SCHEDULE:
        raise arena.ArenaError("only fast_forward Arena plans can be executed")
    plan, registry, teacher_cache = prepare_arena(
        policy_specs, matchup_dict, seeds, split,
        explicit_games=explicit_games,
        batch_size=option("batch_size", execution.DEFAULT_BATCH_SIZE),
        concurrent_games=option("concurrent_games", execution.DEFAULT_CONCURRENT_GAMES),
        decision_limit=option("decision_limit"),
        teacher_cache_bytes=option("teacher_cache_bytes"),
        device=option("device", "cpu"),
        amp=option("amp"),
        cuda_graphs=option("cuda_graphs"),
        packed_attention=option("packed_attention"),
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


def prepare_arena(
    policy_specs: Sequence[arena.PolicySpec],
    matchup_dict: dict[str, Any],
    seeds: Sequence[int],
    split: str,
    *,
    batch_size: int,
    concurrent_games: int,
    device: str,
    teacher_cache_bytes: int | None,
    decision_limit: int | None = None,
    explicit_games: tuple[execution.GameSpec, ...] | None = None,
    amp: bool | None = None,
    cuda_graphs: bool | None = None,
    packed_attention: bool | None = None,
) -> tuple[arena.ArenaPlan, dict[str, execution.Selector | execution.NativeTeacher], Any]:
    """Load policies once and expose their provenance before executing the plan."""
    schedule = arena.DEFAULT_ARENA_SCHEDULE
    _require_positive("batch_size", batch_size)
    _require_positive("concurrent_games", concurrent_games)
    if decision_limit is not None and _require_positive(
        "decision_limit", decision_limit
    ) > _U64_MAX:
        raise arena.ArenaError("--decision-limit must fit in an unsigned 64-bit integer")
    if teacher_cache_bytes is not None and _require_nonnegative(
        "teacher_cache_bytes", teacher_cache_bytes
    ) > 2 * sys.maxsize + 1:
        raise arena.ArenaError("--teacher-cache-bytes exceeds the native size range")
    if not isinstance(device, str) or not device.strip():
        raise arena.ArenaError("--device must be a nonempty string")

    has_checkpoint = any(
        spec.kind == arena.POLICY_KIND_CHECKPOINT for spec in policy_specs
    )
    has_teacher = any(
        spec.kind == arena.POLICY_KIND_TEACHER for spec in policy_specs
    )
    buckets = _validate_split_seeds(seeds, split)
    compiled = _compiled_source()
    runtime_encoding = int(compiled.get("encoding_version", 0))
    if runtime_encoding < 1:
        raise arena.ArenaError(
            f"native extension reported invalid encoding_version {runtime_encoding!r}"
        )
    supported_encodings = tuple(
        int(v)
        for v in compiled.get("supported_encoding_versions", (runtime_encoding,))
    )

    import mahjong_eval

    if decision_limit is None:
        decision_limit = mahjong_eval.DEFAULT_DECISION_LIMIT
    if teacher_cache_bytes is None:
        teacher_cache_bytes = mahjong_eval.DEFAULT_TEACHER_CACHE_BYTES

    registry, policy_metadata, resolved_device = arena.load_arena_policies(
        policy_specs,
        device=device,
        supported_encodings=supported_encodings,
        amp=amp,
        cuda_graphs=cuda_graphs,
        packed_attention=packed_attention,
    )
    used_encodings = sorted(
        {
            int(entry["checkpoint"]["encoding_version"])
            for entry in policy_metadata.values()
            if entry["kind"] == arena.POLICY_KIND_CHECKPOINT
        }
    )
    plan_encoding = used_encodings[0] if len(used_encodings) == 1 else runtime_encoding
    teacher_cache = (
        mahjong_eval.TeacherCache(budget_bytes=teacher_cache_bytes)
        if has_teacher
        else None
    )

    selection_meta: dict[str, Any] = {
        "mode": "greedy",
        "device": resolved_device,
        "batch_size": batch_size,
        "concurrent_games": concurrent_games,
    }
    if has_checkpoint:
        checkpoint_policies = [
            registry[pid]
            for pid, entry in policy_metadata.items()
            if entry["kind"] == arena.POLICY_KIND_CHECKPOINT
        ]
        selection_meta.update(
            {
                "amp": any(getattr(p, "amp", False) for p in checkpoint_policies),
                "cuda_graphs": any(
                    getattr(p, "uses_cuda_graphs", False) for p in checkpoint_policies
                ),
                "packed_attention": any(
                    getattr(p, "uses_packed_attention", False)
                    for p in checkpoint_policies
                ),
                "pipelined": bool(
                    resolved_device is not None and resolved_device.startswith("cuda")
                ),
            }
        )

    metadata = {
        "command": "arena",
        "split": split,
        "split_algorithm": SPLIT_ALGORITHM,
        "split_buckets": buckets,
        "schedule": schedule,
        "selection": selection_meta,
        "teacher_cache": {
            "scope": "shared" if has_teacher else "unused",
            "budget_bytes": teacher_cache_bytes if has_teacher else 0,
            "disabled": not has_teacher or teacher_cache_bytes == 0,
        },
        "encoding_version": plan_encoding,
        "rust_runtime": compiled,
        "python_source": records.collect_python_source(include_offline=has_checkpoint),
        "dependencies": _arena_dependency_record(has_checkpoint=has_checkpoint),
    }
    if len(used_encodings) > 1:
        metadata["supported_encoding_versions"] = used_encodings
    plan = arena.ArenaPlan(
        policies=policy_metadata,
        seeds=tuple(seeds),
        matchup=matchup_dict,
        decision_limit=decision_limit,
        metadata=metadata,
        games=explicit_games,
    )

    return plan, registry, teacher_cache


def _cmd_finalize(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    summary = arena.finalize_arena_run(directory)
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

    sources = [baseline_series, *run_series] if baseline_series is not None else run_series
    outputs = [Path(path).resolve() for path in (args.out, args.export_blocks) if path is not None]
    if len(set(outputs)) != len(outputs):
        raise analysis.AnalysisError("analysis JSON and block CSV require different output paths")
    for item in sources:
        paths = records.run_paths(item.provenance["directory"])
        if any(path.resolve() in outputs for path in paths.artifacts):
            raise analysis.AnalysisError("analysis outputs must not replace input run artifacts")
    if args.export_blocks is not None:
        analysis.write_blocks_csv(args.export_blocks, sources)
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
    try:
        if args.command == "arena":
            return _cmd_arena(args)
        if args.command == "finalize":
            return _cmd_finalize(args)
        if args.command == "analyze":
            return _cmd_analyze(args)
        if args.command == "version":
            return _cmd_version(args)
    except Exception as exc:
        if not isinstance(exc, _handled_errors()):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
