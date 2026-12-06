"""Cross-run deal-paired comparison and multi-seed Panel aggregation.

Loads completed legacy ``compare`` runs, general Arena runs, or block-level CSV
tables into a uniform :class:`DealSeries` representation, enforces comparability
contracts, and computes deal-paired estimates, Panel aggregations, and
training-seed dispersion statistics matching RL Baseline v1.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import arena, records
from ._terminal import SEAT_COUNT, U64_MAX, is_int

ANALYSIS_FORMAT = "mahjong-arena-analysis"
ANALYSIS_FORMAT_VERSION = 1
Z_95 = arena.Z_95

_COMPARABILITY_FIELDS = (
    "split",
    "split_algorithm",
    "encoding_version",
    "rust_source_sha256",
    "decision_limit",
)

__all__ = [
    "ANALYSIS_FORMAT",
    "ANALYSIS_FORMAT_VERSION",
    "Z_95",
    "AnalysisError",
    "DealSeries",
    "analyze_series",
    "check_comparability",
    "load_blocks_csv",
    "load_run_series",
    "paired_difference",
    "student_t_critical_95",
    "summarize_deal_values",
    "summarize_training_seed_dispersion",
    "write_blocks_csv",
]


class AnalysisError(ValueError):
    """Invalid analysis input, incomplete run, or comparability violation."""


@dataclass(frozen=True)
class DealSeries:
    """Per-seed block score series for one evaluated policy."""

    label: str
    seeds: tuple[int, ...]
    block_means: Mapping[int, float]
    block_sums: Mapping[int, int] | None = None
    scores_per_block: Mapping[int, int] | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    seat_design: Mapping[int, tuple[tuple[str, ...], ...]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise AnalysisError("series label must be a nonempty string")
        seeds = tuple(sorted(self.seeds))
        if not seeds:
            raise AnalysisError(f"series {self.label!r} has no seeds")
        if len(set(seeds)) != len(seeds):
            raise AnalysisError(f"series {self.label!r} has duplicate seeds")
        means = dict(self.block_means)
        if set(means) != set(seeds):
            raise AnalysisError(
                f"series {self.label!r} block_means keys do not match seeds"
            )
        for seed, val in means.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise AnalysisError(
                    f"series {self.label!r} seed {seed} has non-finite block mean {val!r}"
                )
            means[seed] = float(val)
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "block_means", means)
        if (self.block_sums is None) != (self.scores_per_block is None):
            raise AnalysisError("block sums and seat counts must be supplied together")
        if self.block_sums is not None and self.scores_per_block is not None:
            sums = dict(self.block_sums)
            counts = dict(self.scores_per_block)
            if sums.keys() != means.keys() or counts.keys() != means.keys():
                raise AnalysisError(f"series {self.label!r} block totals must match seeds")
            if any(
                counts[seed] <= 0 or sums[seed] / counts[seed] != means[seed]
                for seed in seeds
            ):
                raise AnalysisError(f"series {self.label!r} block sums/counts disagree with means")
            object.__setattr__(self, "block_sums", sums)
            object.__setattr__(self, "scores_per_block", counts)

    @property
    def seeds_sha256(self) -> str:
        return arena.seeds_sha256(self.seeds)


# ---------------------------------------------------------------------------
# Exact Student's t critical value (two-sided 95%, stdlib-only)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta."""

    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_critical_95(df: int) -> float:
    """Two-sided 95% Student's t critical value ``t_{0.975, df}``."""

    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise AnalysisError(f"degrees of freedom must be a positive integer, got {df!r}")
    if df == 1:
        return 1.0 / math.tan(0.025 * math.pi)
    if df == 2:
        # Exact closed form for df=2: t / sqrt(2 + t^2) = 0.95
        return math.sqrt(2.0 * (0.95**2) / (1.0 - 0.95**2))

    # Solve I_x(df / 2, 1 / 2) = 0.05 for x in (0, 1), where x = df / (df + t^2).
    a = 0.5 * df
    b = 0.5
    target = 0.05
    lo = 0.0
    hi = 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _regularized_beta(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return math.sqrt(df * (1.0 - x) / x)


# ---------------------------------------------------------------------------
# Loading persisted runs and block CSVs


def _run_series(
    directory: Path,
    plan: records.EvaluationPlan | arena.ArenaPlan,
    *,
    label: str,
    policy_id: str,
    policy_identities: Mapping[str, str],
    games: Iterable[tuple[int, Sequence[str], Sequence[int]]],
    matchup_mode: str,
) -> DealSeries:
    sums: dict[int, int] = defaultdict(int)
    counts: dict[int, int] = defaultdict(int)
    design: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    for seed, seats, scores in games:
        if policy_id not in seats:
            continue
        # Normalize the policy being evaluated, not its opponents or seat roles.
        design[seed].append(tuple(
            "evaluated" if pid == policy_id else policy_identities[pid] for pid in seats
        ))
        for pid, score in zip(seats, scores):
            if pid == policy_id:
                sums[seed] += score
                counts[seed] += 1

    extension = plan.metadata["rust_runtime"].get("extension")
    source_sha = None
    if isinstance(extension, Mapping) and extension.get("source_complete") is not False:
        digest = extension.get("source_sha256")
        if isinstance(digest, str) and records._SHA256_RE.fullmatch(digest):
            source_sha = digest
    identity = policy_identities[policy_id]
    is_arena = isinstance(plan, arena.ArenaPlan)
    split = plan.metadata.get("split")
    return DealSeries(
        label=label,
        seeds=tuple(counts),
        block_means={seed: sums[seed] / count for seed, count in counts.items()},
        block_sums=sums,
        scores_per_block=counts,
        seat_design={seed: tuple(sorted(tables)) for seed, tables in design.items()},
        provenance={
            "source_type": "arena_run" if is_arena else "compare_run",
            "format": arena.ARENA_PLAN_FORMAT if is_arena else records.PLAN_FORMAT,
            "directory": str(directory.resolve()),
            "matchup_mode": matchup_mode,
            "policy_id": policy_id,
            "checkpoint_sha256": None if identity == arena.POLICY_KIND_TEACHER else identity,
            "split": split if split in arena.VALID_SPLITS else None,
            "split_algorithm": plan.metadata["split_algorithm"],
            "encoding_version": plan.metadata["encoding_version"],
            "rust_source_sha256": source_sha,
            "decision_limit": plan.decision_limit,
        },
    )


def _load_legacy_compare_series(
    directory: Path,
    raw_plan: Mapping[str, Any],
    *,
    label: str,
    policy_id: str | None,
) -> DealSeries:
    plan = records.EvaluationPlan.from_dict(raw_plan)
    if plan.neural_policy == plan.heuristic_policy:
        raise AnalysisError(f"compare run {directory} uses the same ID for both policies")
    identities = {
        plan.neural_policy: plan.metadata["checkpoint"]["sha256"],
        plan.heuristic_policy: arena.POLICY_KIND_TEACHER,
    }
    if policy_id is None:
        policy_id = plan.neural_policy
    elif policy_id not in identities:
        aliases = {"neural": plan.neural_policy, "heuristic": plan.heuristic_policy}
        policy_id = aliases.get(policy_id, policy_id)
    if policy_id not in identities:
        raise AnalysisError(
            f"compare run {directory} does not contain policy {policy_id!r}; "
            f"available: {sorted(identities)}"
        )
    game_records = records.read_records(
        records.run_paths(directory).records, plan, require_complete=True
    )
    return _run_series(
        directory, plan, label=label, policy_id=policy_id,
        policy_identities=identities, matchup_mode="2v2",
        games=(
            (rec.seed, tuple(
                plan.neural_policy if seat in rec.neural_seats else plan.heuristic_policy
                for seat in range(SEAT_COUNT)
            ), rec.scores)
            for rec in game_records
        ),
    )


def _resolve_arena_policy_id(
    plan: arena.ArenaPlan, directory: Path, policy_id: str | None
) -> str:
    if policy_id is not None:
        if policy_id not in plan.policies:
            raise AnalysisError(
                f"arena run {directory} does not contain policy {policy_id!r}; "
                f"available: {sorted(plan.policies)}"
            )
        return policy_id
    if len(plan.policies) == 1:
        return next(iter(plan.policies))
    checkpoints = [
        pid
        for pid, entry in plan.policies.items()
        if entry.get("kind") == arena.POLICY_KIND_CHECKPOINT
    ]
    if len(checkpoints) == 1:
        return checkpoints[0]
    raise AnalysisError(
        f"arena run {directory} has multiple policies {sorted(plan.policies)}; "
        "specify a policy explicitly with DIR@POLICY"
    )


def _load_arena_series(
    directory: Path,
    raw_plan: Mapping[str, Any],
    *,
    label: str,
    policy_id: str | None,
) -> DealSeries:
    plan = arena.ArenaPlan.from_dict(raw_plan)
    resolved_policy = _resolve_arena_policy_id(plan, directory, policy_id)
    game_records = arena.read_arena_records(
        records.run_paths(directory).records, plan, require_complete=True
    )
    return _run_series(
        directory, plan, label=label, policy_id=resolved_policy,
        policy_identities={
            pid: entry["checkpoint"]["sha256"]
            if entry["kind"] == arena.POLICY_KIND_CHECKPOINT else arena.POLICY_KIND_TEACHER
            for pid, entry in plan.policies.items()
        },
        matchup_mode=plan.matchup["mode"],
        games=((rec.seed, rec.seat_policies, rec.scores) for rec in game_records),
    )

def load_run_series(
    directory: Path | str,
    *,
    label: str | None = None,
    policy_id: str | None = None,
) -> DealSeries:
    """Load one completed legacy ``compare`` or general Arena run as a DealSeries."""

    root = Path(directory)
    paths = records.run_paths(root)
    try:
        records._require_complete_run_state(paths.state)
        raw_plan = records._read_plan_json(paths.plan)
    except records.RecordError as exc:
        raise AnalysisError(f"invalid run {root}: {exc}") from exc
    if not isinstance(raw_plan, Mapping):
        raise AnalysisError(f"plan {paths.plan} is not a JSON object")

    series_label = root.name if label is None else label
    fmt = raw_plan.get("format")
    try:
        if fmt == arena.ARENA_PLAN_FORMAT:
            return _load_arena_series(
                root, raw_plan, label=series_label, policy_id=policy_id
            )
        if fmt == records.PLAN_FORMAT:
            return _load_legacy_compare_series(
                root, raw_plan, label=series_label, policy_id=policy_id
            )
    except records.RecordError as exc:
        raise AnalysisError(f"invalid run {root}: {exc}") from exc
    raise AnalysisError(
        f"unsupported plan format {fmt!r} in {paths.plan}"
    )


def load_blocks_csv(
    path: Path | str,
    *,
    columns: Mapping[str, str] | None = None,
    scores_per_block: int = 12,
    seed_column: str = "seed",
) -> dict[str, DealSeries]:
    """Load exported blocks or legacy net-sum tables with a fixed seat count.

    'columns' maps output labels to CSV value columns. Count columns in an
    export take precedence over the legacy 'scores_per_block' argument.
    """

    if not is_int(scores_per_block) or scores_per_block < 1:
        raise AnalysisError("scores_per_block must be a positive integer")
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames or []
            if len(set(headers)) != len(headers):
                raise AnalysisError(f"blocks CSV {source} has duplicate column names")
            if seed_column not in headers:
                raise AnalysisError(f"blocks CSV {source} is missing seed column {seed_column!r}")
            col_map = dict(columns) if columns is not None else {
                name: name for name in headers
                if name != seed_column and not name.endswith("_seat_count")
            }
            if not col_map or not set(col_map.values()) <= set(headers) - {seed_column}:
                raise AnalysisError(f"blocks CSV {source} has missing or invalid score columns")

            means: dict[str, dict[int, float]] = {label: {} for label in col_map}
            sums: dict[str, dict[int, int]] = {
                label: {} for label, column in col_map.items() if not column.endswith("_mean")
            }
            counts: dict[str, dict[int, int]] = {label: {} for label in sums}
            count_columns = {
                label: col_map[label].removesuffix("_net_sum") + "_seat_count"
                for label in sums
            }
            seeds: set[int] = set()
            for row in reader:
                try:
                    seed = int(row[seed_column], 10)
                    if not 0 <= seed <= U64_MAX or seed in seeds:
                        raise ValueError(f"invalid or duplicate seed {seed}")
                    seeds.add(seed)
                    if None in row:
                        raise ValueError("too many fields")
                    for label, column in col_map.items():
                        if label not in sums:
                            means[label][seed] = float(row[column])
                            continue
                        value = int(row[column], 10)
                        count_col = count_columns[label]
                        count = int(row[count_col], 10) if count_col in headers else scores_per_block
                        if count < 1:
                            raise ValueError(f"{count_col!r} must be positive")
                        sums[label][seed] = value
                        counts[label][seed] = count
                        means[label][seed] = value / count
                except (TypeError, ValueError, OverflowError) as exc:
                    raise AnalysisError(f"{source}: line {reader.line_num}: {exc}") from exc
    except (OSError, UnicodeError, csv.Error) as exc:
        raise AnalysisError(f"cannot read blocks CSV {source}: {exc}") from exc

    return {
        label: DealSeries(
            label=label,
            seeds=tuple(seeds),
            block_means=means[label],
            block_sums=sums.get(label),
            scores_per_block=counts.get(label),
            provenance={"source_type": "blocks_csv", "path": str(source.resolve()), "column": column},
        )
        for label, column in col_map.items()
    }


# ---------------------------------------------------------------------------
# Comparability and statistical estimators


def _aligned_seeds(series: Sequence[DealSeries]) -> tuple[int, ...]:
    if not series:
        raise AnalysisError("at least one series is required")
    if len({item.label for item in series}) != len(series):
        raise AnalysisError("series labels must be unique")
    reference = series[0]
    for item in series[1:]:
        if item.seeds != reference.seeds:
            only_ref = len(set(reference.seeds) - set(item.seeds))
            only_item = len(set(item.seeds) - set(reference.seeds))
            raise AnalysisError(
                f"seed sets differ between {reference.label!r} ({len(reference.seeds)} seeds) "
                f"and {item.label!r} ({len(item.seeds)} seeds): "
                f"{only_ref} only in {reference.label!r}, {only_item} only in {item.label!r}"
            )
    return reference.seeds


def check_comparability(
    series: Sequence[DealSeries],
    *,
    allow_runtime_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify seed alignment, shared runtime provenance and seating design."""
    seeds = _aligned_seeds(series)
    mismatches: list[dict[str, Any]] = []
    unverified: dict[str, list[str]] = {}
    for field in _COMPARABILITY_FIELDS:
        observed = {item.label: item.provenance.get(field) for item in series}
        missing = [label for label, value in observed.items() if value is None]
        if missing:
            unverified[field] = missing
        if len({val for val in observed.values() if val is not None}) > 1 or (
            len(series) > 1 and any(
                observed[item.label] is None
                for item in series if item.seat_design is not None
            )
        ):
            mismatches.append({"field": field, "values": observed})

    known = [(item.label, item.seat_design) for item in series if item.seat_design is not None]
    if len(known) != len(series):
        unverified["seating_design"] = [item.label for item in series if item.seat_design is None]
    if known:
        first_label, first_design = known[0]
        for label, design in known[1:]:
            seed = next((s for s in seeds if first_design[s] != design[s]), None)
            if seed is not None:
                mismatches.append({
                    "field": "seating_design",
                    "values": {"runs": [first_label, label], "first_different_seed": seed},
                })

    if mismatches and not allow_runtime_mismatch:
        details = "; ".join(
            f"{entry['field']}={entry['values']}" for entry in mismatches
        )
        raise AnalysisError(
            f"runs are not comparable ({details}); pass allow_runtime_mismatch=True "
            "only for explicit exploratory comparisons"
        )

    return {
        "compatible": not mismatches,
        "allow_runtime_mismatch": allow_runtime_mismatch,
        "seed_count": len(seeds),
        "seeds_sha256": series[0].seeds_sha256,
        "mismatches": mismatches,
        "unverified": unverified,
    }


def summarize_deal_values(values: Sequence[float]) -> dict[str, Any]:
    """Compute deal-level mean, SE, and 95% normal CI over per-seed block values."""

    if not values:
        raise AnalysisError("cannot summarize an empty sequence of deal values")
    return arena._deal_ci_summary(values)

def paired_difference(
    candidate: DealSeries,
    baseline: DealSeries,
    *,
    allow_runtime_mismatch: bool = False,
) -> dict[str, Any]:
    """Compute deal-paired ``candidate - baseline`` estimate over aligned seeds."""

    check_comparability(
        [baseline, candidate], allow_runtime_mismatch=allow_runtime_mismatch
    )
    diffs = [
        candidate.block_means[seed] - baseline.block_means[seed]
        for seed in candidate.seeds
    ]
    return summarize_deal_values(diffs)


def summarize_training_seed_dispersion(
    member_means: Sequence[float],
) -> dict[str, Any]:
    """Compute across-training-seed dispersion and Student's t 95% CI on fixed deals."""

    means = [float(value) for value in member_means]
    count = len(means)
    if count == 0:
        raise AnalysisError("panel requires at least one member")
    mean = statistics.fmean(means)
    if count < 2:
        return {
            "member_count": count,
            "member_means": means,
            "mean": mean,
            "training_seed_sd": None,
            "training_seed_min": min(means),
            "training_seed_max": max(means),
            "training_seed_se_fixed_deals": None,
            "training_seed_t_ci95_low_fixed_deals": None,
            "training_seed_t_ci95_high_fixed_deals": None,
        }
    sd = statistics.stdev(means)
    se = sd / math.sqrt(count)
    t_crit = student_t_critical_95(count - 1)
    return {
        "member_count": count,
        "member_means": means,
        "mean": mean,
        "training_seed_sd": sd,
        "training_seed_min": min(means),
        "training_seed_max": max(means),
        "training_seed_se_fixed_deals": se,
        "training_seed_t_ci95_low_fixed_deals": mean - t_crit * se,
        "training_seed_t_ci95_high_fixed_deals": mean + t_crit * se,
    }


def _ci_positive(estimate: Mapping[str, Any]) -> bool | None:
    low = estimate.get("deal_ci95_low")
    if low is None:
        return None
    return bool(low > 0.0)


def analyze_series(
    *,
    series: Sequence[DealSeries],
    baseline: DealSeries | None = None,
    panels: Mapping[str, Sequence[str]] | None = None,
    allow_runtime_mismatch: bool = False,
) -> dict[str, Any]:
    """Run paired comparisons and optional multi-seed Panel aggregations."""

    items = list(series)
    if not items and baseline is None:
        raise AnalysisError("analyze_series requires at least one run or baseline")

    all_items = [baseline, *items] if baseline is not None else items
    comparability = check_comparability(
        all_items, allow_runtime_mismatch=allow_runtime_mismatch
    )
    seeds = all_items[0].seeds
    by_label = {item.label: item for item in items}

    baseline_report: dict[str, Any] | None = None
    if baseline is not None:
        base_vals = [baseline.block_means[seed] for seed in seeds]
        baseline_report = {
            "label": baseline.label,
            "provenance": dict(baseline.provenance),
            "absolute": summarize_deal_values(base_vals),
        }

    series_report: dict[str, Any] = {}
    for item in items:
        vals = [item.block_means[seed] for seed in seeds]
        entry: dict[str, Any] = {
            "provenance": dict(item.provenance),
            "absolute": summarize_deal_values(vals),
        }
        if baseline is not None:
            diffs = [
                item.block_means[seed] - baseline.block_means[seed]
                for seed in seeds
            ]
            entry["gain_vs_baseline"] = summarize_deal_values(diffs)
        series_report[item.label] = entry

    panels_report: dict[str, Any] = {}
    if panels is not None:
        for panel_name, member_labels in panels.items():
            if not isinstance(panel_name, str) or not panel_name.strip():
                raise AnalysisError("panel name must be a nonempty string")
            members_list = list(member_labels)
            if not members_list:
                raise AnalysisError(
                    f"panel {panel_name!r} must contain at least one member label"
                )
            if len(set(members_list)) != len(members_list):
                raise AnalysisError(
                    f"panel {panel_name!r} contains duplicate member labels"
                )
            missing = [lbl for lbl in members_list if lbl not in by_label]
            if missing:
                raise AnalysisError(
                    f"panel {panel_name!r} references unknown series: {missing}"
                )

            panel_abs_blocks = [
                statistics.fmean(
                    by_label[lbl].block_means[seed] for lbl in members_list
                )
                for seed in seeds
            ]
            panel_abs = summarize_deal_values(panel_abs_blocks)
            member_abs_means = [
                series_report[lbl]["absolute"]["mean"] for lbl in members_list
            ]
            dispersion: dict[str, Any] = {
                "absolute": summarize_training_seed_dispersion(member_abs_means)
            }

            panel_entry: dict[str, Any] = {
                "members": members_list,
                "absolute": panel_abs,
                "training_seed_dispersion_on_fixed_deals": dispersion,
            }

            checks: dict[str, Any] = {
                "panel_absolute_ci_positive": _ci_positive(panel_abs),
            }
            if baseline is not None:
                panel_gain_blocks = [
                    panel_val - baseline.block_means[seed]
                    for panel_val, seed in zip(panel_abs_blocks, seeds)
                ]
                panel_gain = summarize_deal_values(panel_gain_blocks)
                panel_entry["gain_vs_baseline"] = panel_gain
                member_gain_means = [
                    series_report[lbl]["gain_vs_baseline"]["mean"]
                    for lbl in members_list
                ]
                dispersion["gain_vs_baseline"] = summarize_training_seed_dispersion(
                    member_gain_means
                )
                by_member_positive = {
                    lbl: _ci_positive(series_report[lbl]["gain_vs_baseline"])
                    for lbl in members_list
                }
                checks["member_gain_ci_positive"] = by_member_positive
                checks["all_members_gain_ci_positive"] = (
                    all(val is True for val in by_member_positive.values())
                    if all(val is not None for val in by_member_positive.values())
                    else None
                )
                checks["panel_gain_ci_positive"] = _ci_positive(panel_gain)
                confirmed = (
                    (checks["all_members_gain_ci_positive"] is True)
                    and (checks["panel_absolute_ci_positive"] is True)
                    if checks["all_members_gain_ci_positive"] is not None
                    and checks["panel_absolute_ci_positive"] is not None
                    else None
                )
                rule = (
                    "all individual member-minus-baseline deal-paired CI lower "
                    "limits > 0 and panel absolute deal-CI lower limit > 0"
                )
            else:
                confirmed = checks["panel_absolute_ci_positive"]
                rule = "panel absolute deal-CI lower limit > 0"

            panel_entry["confirmation"] = {
                "rule": rule,
                "confirmed": confirmed if comparability["compatible"] else None,
                "checks": checks,
            }
            panels_report[panel_name] = panel_entry

    return {
        "format": ANALYSIS_FORMAT,
        "format_version": ANALYSIS_FORMAT_VERSION,
        "seeds": len(seeds),
        "seeds_sha256": comparability["seeds_sha256"],
        "comparability": comparability,
        "baseline": baseline_report,
        "series": series_report,
        "panels": panels_report,
    }


def write_blocks_csv(
    path: Path | str,
    series: Sequence[DealSeries],
    *,
    use_sums_when_available: bool = True,
) -> None:
    """Export aligned per-seed block sums (or means) to a deterministic LF CSV."""

    seeds = _aligned_seeds(series)
    headers = ["seed"]
    raw_totals = [
        (item.block_sums, item.scores_per_block) if use_sums_when_available else (None, None)
        for item in series
    ]
    for item, (sums, _) in zip(series, raw_totals):
        if sums is not None:
            headers.extend((f"{item.label}_net_sum", f"{item.label}_seat_count"))
        else:
            headers.append(f"{item.label}_mean")

    destination = Path(path)
    try:
        with records._atomic_text_writer(destination) as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(headers)
            for seed in seeds:
                row: list[int | float] = [seed]
                for item, (sums, counts) in zip(series, raw_totals):
                    if sums is not None and counts is not None:
                        row.extend((sums[seed], counts[seed]))
                    else:
                        row.append(item.block_means[seed])
                writer.writerow(row)
    except OSError as exc:
        raise AnalysisError(f"cannot write blocks CSV {destination}: {exc}") from exc
