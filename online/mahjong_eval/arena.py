"""General multi-policy Arena planning, execution, persistence, and summaries.

Reuses :func:`mahjong_eval.execution.execute_games` as the sole execution kernel
and shares the crash-safe run-state / JSONL streaming lifecycle from
:mod:`mahjong_eval.records`. Existing 2N2T ``mahjong-eval compare`` artifacts
remain untouched.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import execution, records
from ._terminal import END_REASONS, SEAT_COUNT, U64_MAX, is_int, validate_settlement

ARENA_PLAN_FORMAT = "mahjong-arena-plan"
ARENA_PLAN_FORMAT_VERSION = 1
ARENA_SUMMARY_FORMAT = "mahjong-arena-summary"
ARENA_SUMMARY_FORMAT_VERSION = 1
ARENA_COSTS_FORMAT = "mahjong-arena-costs"
ARENA_COSTS_FORMAT_VERSION = 1
COSTS_FILENAME = "costs.json"

POLICY_KIND_TEACHER = "native_teacher"
POLICY_KIND_CHECKPOINT = "checkpoint"
POLICY_KINDS = (POLICY_KIND_TEACHER, POLICY_KIND_CHECKPOINT)

MATCHUP_MODES = (
    "1v3",
    "2v2",
    "3v1",
    "4way",
    "4way_full",
    "round_robin",
    "custom",
)
VALID_SPLITS = ("validation", "test")
VALID_SCHEDULES = ("lockstep", "fast_forward")
DEFAULT_ARENA_SCHEDULE = "fast_forward"

Z_95 = 1.96

_POLICY_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PLAN_KEYS = frozenset(
    {
        "format",
        "format_version",
        "policies",
        "seeds",
        "seeds_sha256",
        "matchup",
        "games",
        "decision_limit",
        "metadata",
    }
)
_RECORD_KEYS = frozenset(
    {
        "game_id",
        "seed",
        "seat_policies",
        "scores",
        "winners",
        "end_reason",
        "decisions",
        "decisions_by_seat",
        "forced_by_seat",
    }
)
_REQUIRED_METADATA_KEYS = frozenset(
    {
        "split",
        "split_algorithm",
        "split_buckets",
        "schedule",
        "selection",
        "teacher_cache",
        "encoding_version",
        "rust_runtime",
        "python_source",
        "dependencies",
    }
)
_SELECTION_KEYS = frozenset({"mode", "device", "batch_size", "concurrent_games"})

__all__ = [
    "ARENA_COSTS_FORMAT",
    "ARENA_COSTS_FORMAT_VERSION",
    "ARENA_PLAN_FORMAT",
    "ARENA_PLAN_FORMAT_VERSION",
    "ARENA_SUMMARY_FORMAT",
    "ARENA_SUMMARY_FORMAT_VERSION",
    "COSTS_FILENAME",
    "DEFAULT_ARENA_SCHEDULE",
    "MATCHUP_MODES",
    "POLICY_KINDS",
    "POLICY_KIND_CHECKPOINT",
    "POLICY_KIND_TEACHER",
    "ArenaError",
    "ArenaPlan",
    "ArenaRecord",
    "ArenaRecordWriter",
    "ArenaRunResult",
    "PolicySpec",
    "build_arena_metadata",
    "build_matchup",
    "compute_arena_summary",
    "create_arena_run",
    "load_arena_policies",
    "parse_policy_spec",
    "parse_seeds_file",
    "read_arena_plan",
    "read_arena_records",
    "run_arena",
    "seeds_sha256",
    "summarize_arena_run",
    "validate_arena_record",
    "write_arena_plan",
]


class ArenaError(RuntimeError):
    """An invalid Arena configuration or a failed Arena run."""


def _validate_policy_id(value: Any, label: str = "policy_id") -> str:
    text = records._require_str(value, label)
    if _POLICY_ID_RE.fullmatch(text) is None:
        raise records.RecordError(
            f"{label} {text!r} must match [A-Za-z0-9._-]+"
        )
    return text


def seeds_sha256(seeds: Sequence[int]) -> str:
    """Stable SHA-256 over canonical newline-delimited sorted decimal seeds."""

    ordered = sorted(int(seed) for seed in seeds)
    payload = ("\n".join(str(seed) for seed in ordered) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_seeds_file(path: Path | str) -> list[int]:
    """Read unique u64 seeds from a text file (one per line, # comments allowed)."""

    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ArenaError(f"cannot read seeds file {source}: {exc}") from exc

    seeds: list[int] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            seed = int(line, 10)
        except ValueError as exc:
            raise ArenaError(
                f"{source}: line {line_number}: invalid seed {line!r}; "
                "expected a decimal integer"
            ) from exc
        if seed < 0 or seed > U64_MAX:
            raise ArenaError(
                f"{source}: line {line_number}: seed {seed} must fit in u64"
            )
        seeds.append(seed)
    if not seeds:
        raise ArenaError(f"seeds file {source} contains no seeds")
    if len(set(seeds)) != len(seeds):
        raise ArenaError(f"seeds file {source} contains duplicate seeds")
    return sorted(seeds)


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Declarative specification for one Arena policy participant."""

    policy_id: str
    kind: str
    checkpoint: Path | None = None

    def __post_init__(self) -> None:
        try:
            _validate_policy_id(self.policy_id, "policy_id")
        except records.RecordError as exc:
            raise ArenaError(str(exc)) from exc
        if self.kind not in POLICY_KINDS:
            raise ArenaError(
                f"policy {self.policy_id!r} has unsupported kind {self.kind!r}; "
                f"expected one of {list(POLICY_KINDS)}"
            )
        if self.kind == POLICY_KIND_TEACHER:
            if self.checkpoint is not None:
                raise ArenaError(
                    f"native_teacher policy {self.policy_id!r} cannot specify a checkpoint"
                )
        else:
            if self.checkpoint is None:
                raise ArenaError(
                    f"checkpoint policy {self.policy_id!r} requires a checkpoint path"
                )
            object.__setattr__(self, "checkpoint", Path(self.checkpoint))


def parse_policy_spec(text: str) -> PolicySpec:
    """Parse ``ID=native_teacher`` or ``ID=checkpoint:PATH``."""

    if not isinstance(text, str) or "=" not in text:
        raise ArenaError(
            f"invalid --policy {text!r}; expected ID=native_teacher or ID=checkpoint:PATH"
        )
    policy_id, raw_spec = text.split("=", 1)
    policy_id = policy_id.strip()
    raw_spec = raw_spec.strip()
    if raw_spec == POLICY_KIND_TEACHER:
        return PolicySpec(policy_id=policy_id, kind=POLICY_KIND_TEACHER)
    if raw_spec.startswith(f"{POLICY_KIND_CHECKPOINT}:"):
        path_text = raw_spec[len(POLICY_KIND_CHECKPOINT) + 1 :].strip()
        if not path_text:
            raise ArenaError(
                f"policy {policy_id!r} has an empty checkpoint path"
            )
        return PolicySpec(
            policy_id=policy_id,
            kind=POLICY_KIND_CHECKPOINT,
            checkpoint=Path(path_text),
        )
    raise ArenaError(
        f"invalid policy spec for {policy_id!r}: {raw_spec!r}; "
        "expected 'native_teacher' or 'checkpoint:PATH'"
    )


def load_arena_policies(
    specs: Sequence[PolicySpec],
    *,
    device: str = "cpu",
    runtime_encoding: int | None = None,
) -> tuple[dict[str, execution.Selector | execution.NativeTeacher], dict[str, dict[str, Any]], str | None]:
    """Instantiate Arena selectors and collect their immutable provenance records.

    Offline neural dependencies (``mahjong_bc`` / ``torch``) are imported only
    when at least one ``checkpoint`` policy is present.
    """

    if not specs:
        raise ArenaError("at least one policy must be specified")
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, PolicySpec):
            raise ArenaError("every policy entry must be a PolicySpec")
        if spec.policy_id in seen:
            raise ArenaError(f"duplicate policy ID {spec.policy_id!r}")
        seen.add(spec.policy_id)

    has_checkpoint = any(spec.kind == POLICY_KIND_CHECKPOINT for spec in specs)
    frozen_policy_cls = None
    if has_checkpoint:
        try:
            from .inference import FrozenPolicy
        except ImportError as exc:
            raise ArenaError(
                "checkpoint policies require the optional offline dependencies "
                "'mahjong-bc' and PyTorch; install the offline package first with "
                "'python -m pip install -e ./python', then install the online "
                "package with its 'evaluation' extra "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        frozen_policy_cls = FrozenPolicy

    registry: dict[str, execution.Selector | execution.NativeTeacher] = {}
    metadata: dict[str, dict[str, Any]] = {}
    resolved_device: str | None = None

    for spec in specs:
        if spec.kind == POLICY_KIND_TEACHER:
            registry[spec.policy_id] = execution.NativeTeacher()
            metadata[spec.policy_id] = {"kind": POLICY_KIND_TEACHER}
            continue

        assert spec.checkpoint is not None
        assert frozen_policy_cls is not None
        loaded, identity = records.load_checkpoint_with_identity(
            spec.checkpoint, device=device
        )
        policy = frozen_policy_cls.from_loaded(loaded, device=device)
        policy_device = str(policy.device)
        if resolved_device is None:
            resolved_device = policy_device
        if (
            runtime_encoding is not None
            and int(identity["encoding_version"]) != int(runtime_encoding)
        ):
            raise ArenaError(
                f"policy {spec.policy_id!r} checkpoint encoding version "
                f"{identity['encoding_version']} does not match native encoder "
                f"version {runtime_encoding}"
            )
        registry[spec.policy_id] = policy
        metadata[spec.policy_id] = {
            "kind": POLICY_KIND_CHECKPOINT,
            "checkpoint": identity,
            "training_provenance": records.training_provenance(loaded),
        }

    return registry, metadata, resolved_device


# ---------------------------------------------------------------------------
# Matchup templates and seat-assignment generation


def _pair_2v2_placements(
    policy_a: str, policy_b: str
) -> list[tuple[str, str, str, str]]:
    placements: list[tuple[str, str, str, str]] = []
    for pair in records.PLACEMENTS:
        placements.append(
            tuple(
                policy_a if seat in pair else policy_b
                for seat in range(SEAT_COUNT)
            )
        )
    return placements


def _single_vs_three_placements(
    solo: str, trio: str
) -> list[tuple[str, str, str, str]]:
    return [
        tuple(solo if seat == solo_seat else trio for seat in range(SEAT_COUNT))
        for solo_seat in range(SEAT_COUNT)
    ]


def build_matchup(
    mode: str,
    policy_ids: Sequence[str],
    *,
    placements: Sequence[Sequence[str]] | None = None,
    games: Sequence[execution.GameSpec] | None = None,
) -> tuple[dict[str, Any], tuple[execution.GameSpec, ...] | None]:
    """Validate and expand a matchup definition into canonical seat placements.

    For template modes (and custom placement templates), returns
    ``(matchup_dict, None)`` where ``matchup_dict["placements"]`` holds the
    per-seed 4-seat templates. For explicit custom per-game plans, returns
    ``(matchup_dict, tuple(games))``.
    """

    if mode not in MATCHUP_MODES:
        raise ArenaError(
            f"unsupported matchup mode {mode!r}; expected one of {list(MATCHUP_MODES)}"
        )
    order = tuple(policy_ids)
    if not order:
        raise ArenaError("matchup requires at least one registered policy")
    if len(set(order)) != len(order):
        raise ArenaError("policy_ids must be unique")
    known = set(order)

    if mode != "custom":
        if placements is not None or games is not None:
            raise ArenaError(
                f"matchup mode {mode!r} does not accept custom placements or games"
            )
        if mode == "2v2":
            if len(order) != 2:
                raise ArenaError(
                    f"matchup '2v2' requires exactly 2 policies, got {len(order)}"
                )
            table = _pair_2v2_placements(order[0], order[1])
        elif mode == "1v3":
            if len(order) != 2:
                raise ArenaError(
                    f"matchup '1v3' requires exactly 2 policies, got {len(order)}"
                )
            table = _single_vs_three_placements(order[0], order[1])
        elif mode == "3v1":
            if len(order) != 2:
                raise ArenaError(
                    f"matchup '3v1' requires exactly 2 policies, got {len(order)}"
                )
            table = _single_vs_three_placements(order[1], order[0])
        elif mode == "4way":
            if len(order) != 4:
                raise ArenaError(
                    f"matchup '4way' requires exactly 4 policies, got {len(order)}"
                )
            table = [
                tuple(order[(seat - shift) % SEAT_COUNT] for seat in range(SEAT_COUNT))
                for shift in range(SEAT_COUNT)
            ]
        elif mode == "4way_full":
            if len(order) != 4:
                raise ArenaError(
                    f"matchup '4way_full' requires exactly 4 policies, got {len(order)}"
                )
            table = list(itertools.permutations(order, SEAT_COUNT))
        elif mode == "round_robin":
            if len(order) < 2:
                raise ArenaError(
                    f"matchup 'round_robin' requires at least 2 policies, got {len(order)}"
                )
            table = []
            for left, right in itertools.combinations(order, 2):
                table.extend(_pair_2v2_placements(left, right))
        else:  # pragma: no cover - guarded by MATCHUP_MODES
            raise ArenaError(f"unsupported matchup mode {mode!r}")

        return (
            {
                "mode": mode,
                "policy_order": list(order),
                "placements": [list(row) for row in table],
            },
            None,
        )

    # Custom mode: accept either placement templates or explicit per-game specs.
    if (placements is None) == (games is None):
        raise ArenaError(
            "custom matchup requires exactly one of 'placements' or 'games'"
        )
    if placements is not None:
        normalized: list[list[str]] = []
        used: set[str] = set()
        for idx, row in enumerate(placements):
            if (
                not isinstance(row, Sequence)
                or isinstance(row, (str, bytes, bytearray))
                or len(row) != SEAT_COUNT
            ):
                raise ArenaError(
                    f"custom placement {idx} must contain {SEAT_COUNT} policy IDs"
                )
            seats = list(row)
            for pid in seats:
                if pid not in known:
                    raise ArenaError(
                        f"custom placement {idx} references unregistered policy {pid!r}"
                    )
                used.add(pid)
            normalized.append(seats)
        if not normalized:
            raise ArenaError("custom placements must not be empty")
        unused = sorted(known - used)
        if unused:
            raise ArenaError(
                f"registered policies are unused by custom placements: {unused}"
            )
        return (
            {
                "mode": "custom",
                "policy_order": list(order),
                "placements": normalized,
            },
            None,
        )

    assert games is not None
    game_list = tuple(games)
    if not game_list:
        raise ArenaError("custom games must not be empty")
    seen_ids: set[str] = set()
    used = set()
    for spec in game_list:
        if not isinstance(spec, execution.GameSpec):
            raise ArenaError("custom games must be execution.GameSpec instances")
        if spec.game_id in seen_ids:
            raise ArenaError(f"duplicate custom game_id {spec.game_id!r}")
        seen_ids.add(spec.game_id)
        for pid in spec.seat_policies:
            if pid not in known:
                raise ArenaError(
                    f"custom game {spec.game_id!r} references unregistered policy {pid!r}"
                )
            used.add(pid)
    unused = sorted(known - used)
    if unused:
        raise ArenaError(
            f"registered policies are unused by custom games: {unused}"
        )
    return (
        {
            "mode": "custom",
            "policy_order": list(order),
            "placements": None,
        },
        game_list,
    )


# ---------------------------------------------------------------------------
# Arena plan, record, and persistence schema


def _validate_policy_entry(
    policy_id: str, value: Any, *, expected_encoding: int | None
) -> Mapping[str, Any]:
    _validate_policy_id(policy_id, "policy_id")
    entry = records._require_mapping(value, f"policies.{policy_id}")
    kind = records._require_str(entry.get("kind"), f"policies.{policy_id}.kind")
    if kind == POLICY_KIND_TEACHER:
        records._require_exact_keys(
            entry, frozenset({"kind"}), f"policies.{policy_id}"
        )
        return entry
    if kind == POLICY_KIND_CHECKPOINT:
        records._require_exact_keys(
            entry,
            frozenset({"kind", "checkpoint", "training_provenance"}),
            f"policies.{policy_id}",
        )
        checkpoint = records._validate_checkpoint_identity(entry["checkpoint"])
        if (
            expected_encoding is not None
            and checkpoint["encoding_version"] != expected_encoding
        ):
            raise records.RecordError(
                f"policies.{policy_id}.checkpoint.encoding_version differs from "
                "metadata.encoding_version"
            )
        provenance = entry["training_provenance"]
        if provenance is not None:
            records._require_mapping(
                provenance, f"policies.{policy_id}.training_provenance"
            )
        return entry
    raise records.RecordError(
        f"policies.{policy_id}.kind has unsupported value {kind!r}"
    )


def _validate_arena_metadata(
    value: Any, *, has_checkpoint: bool, seeds: Sequence[int]
) -> Mapping[str, Any]:
    metadata = records._require_mapping(value, "arena plan metadata")
    missing = sorted(_REQUIRED_METADATA_KEYS - set(metadata))
    if missing:
        raise records.RecordError(
            f"arena plan metadata is missing keys: {missing}"
        )

    split = records._require_str(metadata["split"], "metadata.split")
    if split not in VALID_SPLITS:
        raise records.RecordError(
            f"metadata.split must be one of {list(VALID_SPLITS)}, got {split!r}"
        )
    records._require_str(
        metadata["split_algorithm"], "metadata.split_algorithm"
    )
    buckets = records._require_mapping(
        metadata["split_buckets"], "metadata.split_buckets"
    )
    expected_bucket_keys = {str(seed) for seed in seeds}
    if set(buckets) != expected_bucket_keys:
        raise records.RecordError(
            "metadata.split_buckets keys must match planned seeds"
        )
    for key, bucket in buckets.items():
        records._require_int(
            bucket, f"metadata.split_buckets[{key!r}]", minimum=0, maximum=99
        )

    schedule = records._require_str(metadata["schedule"], "metadata.schedule")
    if schedule not in VALID_SCHEDULES:
        raise records.RecordError(
            f"metadata.schedule must be one of {list(VALID_SCHEDULES)}, "
            f"got {schedule!r}"
        )

    selection = records._require_mapping(
        metadata["selection"], "metadata.selection"
    )
    missing_sel = sorted(_SELECTION_KEYS - set(selection))
    if missing_sel:
        raise records.RecordError(
            f"metadata.selection is missing keys: {missing_sel}"
        )
    records._require_str(selection["mode"], "metadata.selection.mode")
    device = selection["device"]
    if device is not None:
        records._require_str(device, "metadata.selection.device")
    records._require_int(
        selection["batch_size"], "metadata.selection.batch_size", minimum=1
    )
    records._require_int(
        selection["concurrent_games"],
        "metadata.selection.concurrent_games",
        minimum=1,
    )

    teacher_cache = metadata["teacher_cache"]
    if not (
        isinstance(teacher_cache, Mapping)
        or (
            isinstance(teacher_cache, int)
            and not isinstance(teacher_cache, bool)
            and teacher_cache >= 0
        )
    ):
        raise records.RecordError(
            "metadata.teacher_cache must be a nonnegative integer or a JSON object"
        )

    records._require_int(
        metadata["encoding_version"], "metadata.encoding_version", minimum=1
    )
    rust_runtime = records._require_mapping(
        metadata["rust_runtime"], "metadata.rust_runtime"
    )
    if not rust_runtime:
        raise records.RecordError("metadata.rust_runtime must not be empty")

    python_source = records._require_mapping(
        metadata["python_source"], "metadata.python_source"
    )
    if "online_evaluator" not in python_source:
        raise records.RecordError(
            "metadata.python_source is missing 'online_evaluator'"
        )
    records._validate_source_record(
        python_source["online_evaluator"],
        "metadata.python_source.online_evaluator",
    )
    offline_source = python_source.get("offline_policy")
    if has_checkpoint:
        if offline_source is None:
            raise records.RecordError(
                "metadata.python_source.offline_policy is required when "
                "checkpoint policies are present"
            )
        records._validate_source_record(
            offline_source, "metadata.python_source.offline_policy"
        )
    elif offline_source is not None:
        records._validate_source_record(
            offline_source, "metadata.python_source.offline_policy"
        )

    records._require_mapping(metadata["dependencies"], "metadata.dependencies")
    return metadata


def build_arena_metadata(
    *,
    split: str,
    split_algorithm: str,
    split_buckets: Mapping[str, int],
    schedule: str,
    selection: Mapping[str, Any],
    teacher_cache: Any,
    encoding_version: int,
    rust_runtime: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    has_checkpoint: bool,
    python_source: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble pre-run reproducibility metadata for :class:`ArenaPlan`."""

    sources = (
        records.collect_python_source(include_offline=has_checkpoint)
        if python_source is None
        else copy.deepcopy(dict(records._require_mapping(python_source, "python_source")))
    )
    metadata: dict[str, Any] = {
        "split": split,
        "split_algorithm": split_algorithm,
        "split_buckets": dict(split_buckets),
        "schedule": schedule,
        "selection": copy.deepcopy(dict(records._require_mapping(selection, "selection"))),
        "teacher_cache": copy.deepcopy(teacher_cache),
        "encoding_version": encoding_version,
        "rust_runtime": copy.deepcopy(dict(records._require_mapping(rust_runtime, "rust_runtime"))),
        "python_source": sources,
        "dependencies": copy.deepcopy(dict(records._require_mapping(dependencies, "dependencies"))),
    }
    if extra is not None:
        extra_value = dict(records._require_mapping(extra, "extra metadata"))
        collisions = sorted(set(extra_value) & set(metadata))
        if collisions:
            raise records.RecordError(
                f"extra metadata cannot replace required keys: {collisions}"
            )
        metadata.update(extra_value)
    return metadata


@dataclass(frozen=True)
class ArenaPlan:
    """Fixed multi-policy Arena plan and pre-run reproducibility metadata."""

    policies: Mapping[str, Mapping[str, Any]]
    seeds: tuple[int, ...]
    matchup: Mapping[str, Any]
    decision_limit: int
    metadata: Mapping[str, Any]
    games: tuple[execution.GameSpec, ...] | None = None

    def __post_init__(self) -> None:
        policies_map = records._require_mapping(self.policies, "policies")
        if not policies_map:
            raise records.RecordError("arena plan requires at least one policy")
        policies_copy = copy.deepcopy(dict(policies_map))
        object.__setattr__(self, "policies", policies_copy)

        try:
            seeds = tuple(self.seeds)
        except TypeError as exc:
            raise records.RecordError("seeds must be a sequence") from exc
        if not seeds:
            raise records.RecordError("arena plan requires at least one seed")
        for seed in seeds:
            records._require_int(seed, "seed", minimum=0, maximum=U64_MAX)
        if len(set(seeds)) != len(seeds):
            raise records.RecordError("seeds must be unique")
        object.__setattr__(self, "seeds", seeds)

        records._require_int(
            self.decision_limit,
            "decision_limit",
            minimum=1,
            maximum=U64_MAX,
        )

        metadata_copy = copy.deepcopy(
            dict(records._require_mapping(self.metadata, "arena plan metadata"))
        )
        object.__setattr__(self, "metadata", metadata_copy)

        has_checkpoint = any(
            isinstance(entry, Mapping) and entry.get("kind") == POLICY_KIND_CHECKPOINT
            for entry in policies_copy.values()
        )
        validated_meta = _validate_arena_metadata(
            metadata_copy, has_checkpoint=has_checkpoint, seeds=seeds
        )
        encoding_version = int(validated_meta["encoding_version"])
        for pid, entry in policies_copy.items():
            _validate_policy_entry(pid, entry, expected_encoding=encoding_version)

        matchup_copy = copy.deepcopy(
            dict(records._require_mapping(self.matchup, "matchup"))
        )
        records._require_exact_keys(
            matchup_copy,
            frozenset({"mode", "policy_order", "placements"}),
            "matchup",
        )
        mode = records._require_str(matchup_copy["mode"], "matchup.mode")
        if mode not in MATCHUP_MODES:
            raise records.RecordError(
                f"matchup.mode must be one of {list(MATCHUP_MODES)}, got {mode!r}"
            )
        policy_order = matchup_copy["policy_order"]
        if (
            not isinstance(policy_order, Sequence)
            or isinstance(policy_order, (str, bytes, bytearray))
            or set(policy_order) != set(policies_copy)
            or len(policy_order) != len(policies_copy)
        ):
            raise records.RecordError(
                "matchup.policy_order must list every registered policy once"
            )
        object.__setattr__(self, "matchup", matchup_copy)

        placements = matchup_copy["placements"]
        if placements is not None and self.games is not None:
            raise records.RecordError(
                "arena plan cannot specify both matchup.placements and explicit games"
            )
        if placements is None and self.games is None:
            raise records.RecordError(
                "arena plan requires either matchup.placements or explicit games"
            )

        known = set(policies_copy)
        if placements is not None:
            if (
                not isinstance(placements, Sequence)
                or isinstance(placements, (str, bytes, bytearray))
                or not placements
            ):
                raise records.RecordError(
                    "matchup.placements must be a nonempty sequence"
                )
            used: set[str] = set()
            for idx, row in enumerate(placements):
                if (
                    not isinstance(row, Sequence)
                    or isinstance(row, (str, bytes, bytearray))
                    or len(row) != SEAT_COUNT
                ):
                    raise records.RecordError(
                        f"matchup.placements[{idx}] must contain {SEAT_COUNT} policy IDs"
                    )
                for pid in row:
                    if pid not in known:
                        raise records.RecordError(
                            f"matchup.placements[{idx}] references unknown policy {pid!r}"
                        )
                    used.add(pid)
            if used != known:
                raise records.RecordError(
                    f"matchup.placements leaves policies unused: {sorted(known - used)}"
                )
            object.__setattr__(self, "games", None)
        else:
            assert self.games is not None
            try:
                game_specs = tuple(self.games)
            except TypeError as exc:
                raise records.RecordError("games must be a sequence") from exc
            if not game_specs:
                raise records.RecordError("games must not be empty")
            seen_ids: set[str] = set()
            game_seeds: set[int] = set()
            used = set()
            for spec in game_specs:
                if not isinstance(spec, execution.GameSpec):
                    raise records.RecordError(
                        "every explicit game must be an execution.GameSpec"
                    )
                if spec.game_id in seen_ids:
                    raise records.RecordError(
                        f"duplicate game_id {spec.game_id!r}"
                    )
                seen_ids.add(spec.game_id)
                game_seeds.add(spec.seed)
                for pid in spec.seat_policies:
                    if pid not in known:
                        raise records.RecordError(
                            f"game {spec.game_id!r} references unknown policy {pid!r}"
                        )
                    used.add(pid)
            if game_seeds != set(seeds):
                raise records.RecordError(
                    "explicit games seeds must match plan.seeds exactly"
                )
            if used != known:
                raise records.RecordError(
                    f"explicit games leave policies unused: {sorted(known - used)}"
                )
            object.__setattr__(self, "games", game_specs)

    @property
    def seeds_sha256(self) -> str:
        return seeds_sha256(self.seeds)

    def planned_games(self) -> tuple[execution.GameSpec, ...]:
        """Return the deterministic sequence of planned games."""

        if self.games is not None:
            return self.games
        placements = self.matchup["placements"]
        assert placements is not None
        return tuple(
            execution.GameSpec(
                game_id=f"s{seed}:p{index}",
                seed=seed,
                seat_policies=tuple(placement),
            )
            for seed in self.seeds
            for index, placement in enumerate(placements)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": ARENA_PLAN_FORMAT,
            "format_version": ARENA_PLAN_FORMAT_VERSION,
            "policies": copy.deepcopy(dict(self.policies)),
            "seeds": list(self.seeds),
            "seeds_sha256": self.seeds_sha256,
            "matchup": copy.deepcopy(dict(self.matchup)),
            "games": (
                None
                if self.games is None
                else [
                    {
                        "game_id": spec.game_id,
                        "seed": spec.seed,
                        "seat_policies": list(spec.seat_policies),
                    }
                    for spec in self.games
                ]
            ),
            "decision_limit": self.decision_limit,
            "metadata": copy.deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, value: Any) -> ArenaPlan:
        raw = records._require_mapping(value, "arena plan")
        records._require_exact_keys(raw, _PLAN_KEYS, "arena plan")
        if raw["format"] != ARENA_PLAN_FORMAT:
            raise records.RecordError(
                f"unsupported arena plan format {raw['format']!r}; "
                f"expected {ARENA_PLAN_FORMAT!r}"
            )
        version = records._require_int(
            raw["format_version"], "arena plan format_version", minimum=1
        )
        if version != ARENA_PLAN_FORMAT_VERSION:
            raise records.RecordError(
                f"unsupported arena plan format version {version!r}; "
                f"expected {ARENA_PLAN_FORMAT_VERSION}"
            )
        raw_games = raw["games"]
        games: tuple[execution.GameSpec, ...] | None = None
        if raw_games is not None:
            if not isinstance(raw_games, Sequence) or isinstance(
                raw_games, (str, bytes, bytearray)
            ):
                raise records.RecordError("arena plan games must be a list or null")
            parsed: list[execution.GameSpec] = []
            for idx, item in enumerate(raw_games):
                entry = records._require_mapping(item, f"games[{idx}]")
                records._require_exact_keys(
                    entry,
                    frozenset({"game_id", "seed", "seat_policies"}),
                    f"games[{idx}]",
                )
                try:
                    parsed.append(
                        execution.GameSpec(
                            game_id=entry["game_id"],
                            seed=entry["seed"],
                            seat_policies=tuple(entry["seat_policies"]),
                        )
                    )
                except (execution.ExecutionError, TypeError) as exc:
                    raise records.RecordError(
                        f"games[{idx}] is invalid: {exc}"
                    ) from exc
            games = tuple(parsed)

        plan = cls(
            policies=raw["policies"],
            seeds=raw["seeds"],
            matchup=raw["matchup"],
            decision_limit=raw["decision_limit"],
            metadata=raw["metadata"],
            games=games,
        )
        recorded_sha = records._require_sha256(
            raw["seeds_sha256"], "arena plan seeds_sha256"
        )
        if recorded_sha != plan.seeds_sha256:
            raise records.RecordError(
                "arena plan seeds_sha256 does not match seeds"
            )
        return plan


def _revalidate_arena_plan(plan: ArenaPlan) -> None:
    if not isinstance(plan, ArenaPlan):
        raise records.RecordError("plan must be an ArenaPlan")
    ArenaPlan.from_dict(plan.to_dict())


def write_arena_plan(plan: ArenaPlan, path: Path | str) -> None:
    """Atomically publish a validated Arena plan before play starts."""

    _revalidate_arena_plan(plan)
    try:
        records._atomic_write_json(path, plan.to_dict())
    except (OSError, TypeError, ValueError) as exc:
        raise records.RecordError(f"failed to write arena plan {path}: {exc}") from exc


def read_arena_plan(path: Path | str) -> ArenaPlan:
    return ArenaPlan.from_dict(records._read_plan_json(path))


@dataclass(frozen=True)
class ArenaRecord:
    """One completed Arena game's persisted terminal record."""

    game_id: str
    seed: int
    seat_policies: tuple[str, str, str, str]
    scores: tuple[int, int, int, int]
    winners: tuple[int, ...]
    end_reason: str
    decisions: int
    decisions_by_seat: tuple[int, int, int, int]
    forced_by_seat: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        records._require_str(self.game_id, "game_id")
        records._require_int(self.seed, "seed", minimum=0, maximum=U64_MAX)
        try:
            seat_policies = tuple(self.seat_policies)
            scores = tuple(self.scores)
            winners = tuple(self.winners)
            decisions_by_seat = tuple(self.decisions_by_seat)
            forced_by_seat = tuple(self.forced_by_seat)
        except TypeError as exc:
            raise records.RecordError(
                "record sequences must be iterable"
            ) from exc
        if len(seat_policies) != SEAT_COUNT or any(
            not isinstance(pid, str) or not pid for pid in seat_policies
        ):
            raise records.RecordError(
                f"seat_policies must contain {SEAT_COUNT} nonempty policy IDs"
            )
        try:
            winners = validate_settlement(scores, winners, self.end_reason)
        except ValueError as exc:
            raise records.RecordError(str(exc)) from exc
        records._require_int(
            self.decisions, "decisions", minimum=1, maximum=U64_MAX
        )
        if len(decisions_by_seat) != SEAT_COUNT:
            raise records.RecordError(
                f"decisions_by_seat must contain {SEAT_COUNT} counts"
            )
        if len(forced_by_seat) != SEAT_COUNT:
            raise records.RecordError(
                f"forced_by_seat must contain {SEAT_COUNT} counts"
            )
        for seat in range(SEAT_COUNT):
            d_count = records._require_int(
                decisions_by_seat[seat],
                f"decisions_by_seat[{seat}]",
                minimum=0,
                maximum=U64_MAX,
            )
            f_count = records._require_int(
                forced_by_seat[seat],
                f"forced_by_seat[{seat}]",
                minimum=0,
                maximum=d_count,
            )
            _ = f_count
        if sum(decisions_by_seat) != self.decisions:
            raise records.RecordError(
                f"sum(decisions_by_seat)={sum(decisions_by_seat)} does not match "
                f"decisions={self.decisions}"
            )
        object.__setattr__(self, "seat_policies", seat_policies)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "winners", winners)
        object.__setattr__(self, "decisions_by_seat", decisions_by_seat)
        object.__setattr__(self, "forced_by_seat", forced_by_seat)

    @classmethod
    def from_game_result(cls, result: execution.GameResult) -> ArenaRecord:
        return cls(
            game_id=result.game_id,
            seed=result.seed,
            seat_policies=result.seat_policies,
            scores=result.scores,
            winners=result.winners,
            end_reason=result.end_reason,
            decisions=result.decisions,
            decisions_by_seat=result.decisions_by_seat,
            forced_by_seat=result.forced_by_seat,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "seed": self.seed,
            "seat_policies": list(self.seat_policies),
            "scores": list(self.scores),
            "winners": list(self.winners),
            "end_reason": self.end_reason,
            "decisions": self.decisions,
            "decisions_by_seat": list(self.decisions_by_seat),
            "forced_by_seat": list(self.forced_by_seat),
        }

    @classmethod
    def from_dict(cls, value: Any) -> ArenaRecord:
        raw = records._require_mapping(value, "arena record")
        records._require_exact_keys(raw, _RECORD_KEYS, "arena record")
        return cls(
            game_id=raw["game_id"],
            seed=raw["seed"],
            seat_policies=raw["seat_policies"],
            scores=raw["scores"],
            winners=raw["winners"],
            end_reason=raw["end_reason"],
            decisions=raw["decisions"],
            decisions_by_seat=raw["decisions_by_seat"],
            forced_by_seat=raw["forced_by_seat"],
        )


def validate_arena_record(
    plan: ArenaPlan,
    record: ArenaRecord,
    *,
    planned_by_id: Mapping[str, execution.GameSpec] | None = None,
) -> None:
    """Reject an Arena record that does not belong to the fixed plan."""

    if not isinstance(record, ArenaRecord):
        raise records.RecordError("record must be an ArenaRecord")
    lookup = (
        planned_by_id
        if planned_by_id is not None
        else {spec.game_id: spec for spec in plan.planned_games()}
    )
    spec = lookup.get(record.game_id)
    if spec is None:
        raise records.RecordError(
            f"game_id {record.game_id!r} is not part of the planned Arena run"
        )
    if record.seed != spec.seed:
        raise records.RecordError(
            f"game {record.game_id!r} seed {record.seed} does not match "
            f"planned seed {spec.seed}"
        )
    if record.seat_policies != spec.seat_policies:
        raise records.RecordError(
            f"game {record.game_id!r} seat_policies {list(record.seat_policies)} "
            f"do not match planned {list(spec.seat_policies)}"
        )
    if record.decisions > plan.decision_limit:
        raise records.RecordError(
            f"game {record.game_id!r} decision count {record.decisions} exceeds "
            f"limit {plan.decision_limit}"
        )


class ArenaRecordWriter(records._BaseRecordWriter):
    """Crash-safe JSONL writer for general Arena runs."""

    def __init__(self, directory: Path, plan: ArenaPlan, handle: Any) -> None:
        super().__init__(directory, plan, handle)
        self._planned_by_id = {spec.game_id: spec for spec in plan.planned_games()}

    @property
    def plan(self) -> ArenaPlan:
        return self._plan

    def append(self, record: ArenaRecord | Mapping[str, Any]) -> None:
        self._ensure_open()
        try:
            if isinstance(record, Mapping):
                record = ArenaRecord.from_dict(record)
            validate_arena_record(
                self._plan, record, planned_by_id=self._planned_by_id
            )
        except records.RecordError as exc:
            self._failed = f"{type(exc).__name__}: {exc}"
            raise
        label = f"game {record.game_id!r} (seed {record.seed})"
        self._append_validated(
            key=record.game_id,
            duplicate_message=f"duplicate record for {label}",
            payload=record.to_dict(),
            write_error_label=label,
        )


def create_arena_run(directory: Path | str, plan: ArenaPlan) -> ArenaRecordWriter:
    """Create a fresh Arena run directory, write plan, and open games.jsonl."""

    _revalidate_arena_plan(plan)
    paths, handle = records._prepare_run_directory(
        directory, lambda plan_path: write_arena_plan(plan, plan_path)
    )
    return ArenaRecordWriter(paths.directory, plan, handle)


def _index_arena_records(
    plan: ArenaPlan,
    game_records: Iterable[ArenaRecord],
    *,
    require_complete: bool,
) -> dict[int, list[ArenaRecord]]:
    planned = plan.planned_games()
    planned_by_id = {spec.game_id: spec for spec in planned}
    seen: dict[str, int] = {}
    by_seed: dict[int, list[ArenaRecord]] = {seed: [] for seed in plan.seeds}
    for position, record in enumerate(game_records, 1):
        validate_arena_record(plan, record, planned_by_id=planned_by_id)
        if record.game_id in seen:
            raise records.RecordError(
                f"duplicate record for game_id {record.game_id!r} "
                f"(positions {seen[record.game_id]} and {position})"
            )
        seen[record.game_id] = position
        by_seed[record.seed].append(record)

    if require_complete:
        missing = [spec.game_id for spec in planned if spec.game_id not in seen]
        if missing:
            raise records.RecordError(
                f"record set is incomplete: {len(missing)} of {len(planned)} "
                f"planned games are missing (first missing: {missing[0]!r})"
            )
    return by_seed


def read_arena_records(
    path: Path | str,
    plan: ArenaPlan,
    *,
    require_complete: bool = False,
) -> list[ArenaRecord]:
    """Read, shape-check, and plan-check every persisted Arena record."""

    parsed = records._read_jsonl_records(path, ArenaRecord.from_dict)
    _index_arena_records(plan, parsed, require_complete=require_complete)
    return parsed


# ---------------------------------------------------------------------------
# Summary statistics (seed-block estimator + pairwise comparisons)


def _deal_ci_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    count = len(values)
    if count == 0:
        return {
            "blocks": 0,
            "mean": None,
            "deal_sd": None,
            "deal_se": None,
            "deal_ci95_low": None,
            "deal_ci95_high": None,
        }
    mean = statistics.fmean(values)
    sd = records._sample_sd(values)
    se = None if sd is None else sd / math.sqrt(count)
    return {
        "blocks": count,
        "mean": mean,
        "deal_sd": sd,
        "deal_se": se,
        "deal_ci95_low": None if se is None else mean - Z_95 * se,
        "deal_ci95_high": None if se is None else mean + Z_95 * se,
    }


def compute_arena_summary(
    plan: ArenaPlan, game_records: Sequence[ArenaRecord]
) -> dict[str, Any]:
    """Recompute the complete Arena summary solely from persisted records."""

    if not isinstance(plan, ArenaPlan):
        raise records.RecordError("plan must be an ArenaPlan")
    records_list = list(game_records)
    by_seed = _index_arena_records(plan, records_list, require_complete=True)
    policy_order: list[str] = list(plan.matchup["policy_order"])

    # Per-policy accumulators
    all_scores: dict[str, list[int]] = {pid: [] for pid in policy_order}
    by_seat_scores: dict[str, list[list[int]]] = {
        pid: [[] for _ in range(SEAT_COUNT)] for pid in policy_order
    }
    wins_count: dict[str, int] = {pid: 0 for pid in policy_order}
    decisions_count: dict[str, int] = {pid: 0 for pid in policy_order}
    forced_count: dict[str, int] = {pid: 0 for pid in policy_order}
    seed_block_means: dict[str, dict[int, float]] = {pid: {} for pid in policy_order}

    # Head-to-head per-seed diffs for pairs that sit at the same table.
    pairs = list(itertools.combinations(policy_order, 2))
    h2h_seed_diffs: dict[tuple[str, str], dict[int, list[float]]] = {
        pair: {} for pair in pairs
    }

    seed_blocks: list[dict[str, Any]] = []
    ordered_records: list[ArenaRecord] = []

    for seed in plan.seeds:
        block = by_seed[seed]
        ordered_records.extend(block)
        seat_sums: dict[str, int] = {pid: 0 for pid in policy_order}
        seat_counts: dict[str, int] = {pid: 0 for pid in policy_order}

        for record in block:
            winners_set = set(record.winners)
            present_scores: dict[str, list[int]] = {}
            for seat, pid in enumerate(record.seat_policies):
                score = record.scores[seat]
                all_scores[pid].append(score)
                by_seat_scores[pid][seat].append(score)
                seat_sums[pid] += score
                seat_counts[pid] += 1
                if seat in winners_set:
                    wins_count[pid] += 1
                decisions_count[pid] += record.decisions_by_seat[seat]
                forced_count[pid] += record.forced_by_seat[seat]
                present_scores.setdefault(pid, []).append(score)

            for left, right in pairs:
                if left in present_scores and right in present_scores:
                    diff = statistics.fmean(present_scores[left]) - statistics.fmean(
                        present_scores[right]
                    )
                    h2h_seed_diffs[(left, right)].setdefault(seed, []).append(diff)

        policy_means: dict[str, float | None] = {}
        for pid in policy_order:
            if seat_counts[pid] > 0:
                mean_val = seat_sums[pid] / seat_counts[pid]
                seed_block_means[pid][seed] = mean_val
                policy_means[pid] = mean_val
            else:
                policy_means[pid] = None

        seed_blocks.append(
            {
                "seed": seed,
                "games": len(block),
                "policy_seat_sums": {
                    pid: seat_sums[pid] for pid in policy_order if seat_counts[pid] > 0
                },
                "policy_seat_counts": {
                    pid: seat_counts[pid] for pid in policy_order if seat_counts[pid] > 0
                },
                "policy_means": policy_means,
                "finish_reasons": records._finish_counts(block),
                "decision_counts": records._decision_counts(block),
            }
        )

    policies_summary: dict[str, Any] = {}
    for pid in policy_order:
        scores = all_scores[pid]
        appearances = len(scores)
        block_vals = [
            seed_block_means[pid][seed]
            for seed in plan.seeds
            if seed in seed_block_means[pid]
        ]
        deal_stats = _deal_ci_summary(block_vals)
        policies_summary[pid] = {
            "kind": plan.policies[pid]["kind"],
            "seat_appearances": appearances,
            "seat_mean": statistics.fmean(scores),
            "deal_blocks": deal_stats["blocks"],
            "deal_mean": deal_stats["mean"],
            "deal_se": deal_stats["deal_se"],
            "deal_ci95_low": deal_stats["deal_ci95_low"],
            "deal_ci95_high": deal_stats["deal_ci95_high"],
            "seat_score_sd": records._sample_sd(scores),
            "win_rate": wins_count[pid] / appearances,
            "seat_means_by_seat": [
                statistics.fmean(bucket) if bucket else None
                for bucket in by_seat_scores[pid]
            ],
            "decisions": decisions_count[pid],
            "forced_decisions": forced_count[pid],
        }

    pairwise: list[dict[str, Any]] = []
    for left, right in pairs:
        shared_seeds = [
            seed
            for seed in plan.seeds
            if seed in seed_block_means[left] and seed in seed_block_means[right]
        ]
        block_diffs = [
            seed_block_means[left][seed] - seed_block_means[right][seed]
            for seed in shared_seeds
        ]
        block_stats = _deal_ci_summary(block_diffs)

        h2h_map = h2h_seed_diffs[(left, right)]
        h2h_seeds = [seed for seed in plan.seeds if seed in h2h_map]
        h2h_games = sum(len(h2h_map[seed]) for seed in h2h_seeds)
        h2h_block_diffs = [statistics.fmean(h2h_map[seed]) for seed in h2h_seeds]
        h2h_stats = _deal_ci_summary(h2h_block_diffs)

        pairwise.append(
            {
                "policy_a": left,
                "policy_b": right,
                "shared_seeds": len(shared_seeds),
                "mean_diff": block_stats["mean"],
                "deal_se": block_stats["deal_se"],
                "deal_ci95_low": block_stats["deal_ci95_low"],
                "deal_ci95_high": block_stats["deal_ci95_high"],
                "head_to_head": {
                    "games": h2h_games,
                    "shared_seeds": len(h2h_seeds),
                    "mean_diff": h2h_stats["mean"],
                    "deal_se": h2h_stats["deal_se"],
                    "deal_ci95_low": h2h_stats["deal_ci95_low"],
                    "deal_ci95_high": h2h_stats["deal_ci95_high"],
                },
            }
        )

    return {
        "format": ARENA_SUMMARY_FORMAT,
        "format_version": ARENA_SUMMARY_FORMAT_VERSION,
        "matchup_mode": plan.matchup["mode"],
        "seeds": len(plan.seeds),
        "games": len(ordered_records),
        "se_method": (
            "sample standard deviation of per-seed block means divided by "
            "sqrt(seed blocks); 95% CI uses normal critical value 1.96; "
            "null with fewer than two seed blocks"
        ),
        "policies": policies_summary,
        "pairwise": pairwise,
        "finish_reasons": records._finish_counts(ordered_records),
        "decision_counts": records._decision_counts(ordered_records),
        "seed_blocks": seed_blocks,
    }


def summarize_arena_run(directory: Path | str) -> dict[str, Any]:
    """Read persisted Arena plan and records and recompute the summary."""

    paths = records.run_paths(directory)
    plan = read_arena_plan(paths.plan)
    game_records = read_arena_records(paths.records, plan, require_complete=True)
    return compute_arena_summary(plan, game_records)


# ---------------------------------------------------------------------------
# Arena execution driver


@dataclass(frozen=True)
class ArenaRunResult:
    """Outputs produced by one completed Arena run."""

    directory: Path
    plan_path: Path
    records_path: Path
    costs_path: Path
    summary_path: Path
    summary: dict[str, Any]
    costs: dict[str, Any]


def _synchronize_device(device: Any) -> None:
    if getattr(device, "type", None) != "cuda":
        return
    import torch

    torch.cuda.synchronize(device)


def _wrap_synchronized_policies(
    policies: Mapping[str, execution.Selector | execution.NativeTeacher],
) -> tuple[dict[str, Any], bool]:
    wrapped: dict[str, Any] = {}
    cuda_synced = False
    for policy_id, selector in policies.items():
        if isinstance(selector, execution.NativeTeacher):
            wrapped[policy_id] = selector
            continue
        device = getattr(selector, "device", None)
        if getattr(device, "type", None) == "cuda":
            cuda_synced = True
            wrapped[policy_id] = execution._SynchronizedSelector(
                selector.select,
                lambda dev=device: _synchronize_device(dev),
            )
        else:
            wrapped[policy_id] = selector
    return wrapped, cuda_synced


def _cache_status(cache: Any) -> Any:
    status = getattr(cache, "status", None)
    if status is None:
        return None
    try:
        return status()
    except Exception as exc:
        raise ArenaError(
            f"teacher cache status failed: {type(exc).__name__}: {exc}"
        ) from exc


def _arena_costs_document(
    *,
    plan: ArenaPlan,
    result: execution.ExecutionResult,
    teacher_cache: Any,
    cuda_synchronized: bool,
) -> dict[str, Any]:
    assert result.diagnostics is not None
    diag = result.diagnostics
    policy_costs: dict[str, Any] = {}
    selection_total = 0.0
    for pid, stats in diag.policies.items():
        selection_total += stats.selection_seconds
        policy_costs[pid] = {
            "kind": plan.policies[pid]["kind"],
            "accepted_by_seat": list(stats.accepted_by_seat),
            "forced_by_seat": list(stats.forced_by_seat),
            "selector_rows": stats.selector_rows,
            "selector_batches": stats.selector_batches,
            "teacher_queries": stats.teacher_queries,
            "selection_seconds": stats.selection_seconds,
        }
    accounted = diag.env_reset_seconds + diag.env_step_seconds + selection_total
    unaccounted = max(0.0, diag.total_seconds - accounted)
    return {
        "format": ARENA_COSTS_FORMAT,
        "format_version": ARENA_COSTS_FORMAT_VERSION,
        "split": plan.metadata["split"],
        "matchup_mode": plan.matchup["mode"],
        "seeds": len(plan.seeds),
        "games": len(result.games),
        "schedule": plan.metadata["schedule"],
        "device": plan.metadata["selection"]["device"],
        "counts": {
            "games": len(result.games),
            "env_resets": diag.env_resets,
            "env_steps": diag.env_steps,
            "teacher_cache": _cache_status(teacher_cache),
        },
        "timings": {
            "instrument": "time.perf_counter",
            "cuda_synchronized_inference": cuda_synchronized,
            "env_reset_seconds": diag.env_reset_seconds,
            "env_step_seconds": diag.env_step_seconds,
            "selection_seconds": selection_total,
            "unaccounted_seconds": unaccounted,
            "total_seconds": diag.total_seconds,
        },
        "policies": policy_costs,
    }


def _verify_persisted_arena(
    persisted: Sequence[ArenaRecord],
    played_games: Sequence[execution.GameResult],
) -> None:
    played = {
        game.game_id: ArenaRecord.from_game_result(game) for game in played_games
    }
    if len(persisted) != len(played):
        raise ArenaError("persisted game count does not match the played games")
    for record in persisted:
        if record != played.get(record.game_id):
            raise ArenaError(
                f"persisted terminal result differs from the played game "
                f"(game_id {record.game_id!r}, seed {record.seed})"
            )


def run_arena(
    plan: ArenaPlan,
    *,
    policies: Mapping[str, execution.Selector | execution.NativeTeacher],
    out: Path | str,
    teacher_cache: Any = None,
    env_factory: Callable[..., Any] | None = None,
) -> ArenaRunResult:
    """Execute a validated Arena plan via ``execute_games`` and publish artifacts.

    On any execution, validation, persistence, or costs error, already completed
    records remain on disk, ``state.json`` stays ``incomplete``, and
    ``summary.json`` is not published.
    """

    _revalidate_arena_plan(plan)
    selection = plan.metadata["selection"]
    batch_size = int(selection["batch_size"])
    concurrent_games = int(selection["concurrent_games"])
    schedule = str(plan.metadata["schedule"])
    planned_games = plan.planned_games()
    wrapped_policies, cuda_synced = _wrap_synchronized_policies(policies)

    writer = create_arena_run(out, plan)
    costs_path = writer.paths.directory / COSTS_FILENAME
    try:
        with writer:
            result = execution.execute_games(
                planned_games,
                policies=wrapped_policies,
                teacher_cache=teacher_cache,
                batch_size=batch_size,
                concurrent_games=concurrent_games,
                decision_limit=plan.decision_limit,
                schedule=schedule,  # type: ignore[arg-type]
                on_terminal=lambda game: writer.append(
                    ArenaRecord.from_game_result(game)
                ),
                diagnostics=True,
                env_factory=env_factory,
            )
            persisted = read_arena_records(
                writer.paths.records, plan, require_complete=True
            )
            _verify_persisted_arena(persisted, result.games)
            costs_doc = _arena_costs_document(
                plan=plan,
                result=result,
                teacher_cache=teacher_cache,
                cuda_synchronized=cuda_synced,
            )
            records._atomic_write_json(costs_path, costs_doc)
        summary = records.finalize_run(writer.paths.directory)
    except Exception as exc:
        raise ArenaError(
            f"arena run stopped; completed records are retained in "
            f"{writer.paths.directory}: {type(exc).__name__}: {exc}"
        ) from exc

    return ArenaRunResult(
        directory=writer.paths.directory,
        plan_path=writer.paths.plan,
        records_path=writer.paths.records,
        costs_path=costs_path,
        summary_path=writer.paths.summary,
        summary=summary,
        costs=costs_doc,
    )
