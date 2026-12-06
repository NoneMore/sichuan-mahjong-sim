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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import arena, records
from ._terminal import SEAT_COUNT, U64_MAX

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
    provenance: Mapping[str, Any] = None  # type: ignore[assignment]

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
        if self.block_sums is not None:
            sums = dict(self.block_sums)
            if set(sums) != set(seeds):
                raise AnalysisError(
                    f"series {self.label!r} block_sums keys do not match seeds"
                )
            object.__setattr__(self, "block_sums", sums)
        if self.scores_per_block is not None:
            counts = dict(self.scores_per_block)
            if set(counts) != set(seeds):
                raise AnalysisError(
                    f"series {self.label!r} scores_per_block keys do not match seeds"
                )
            object.__setattr__(self, "scores_per_block", counts)
        object.__setattr__(
            self,
            "provenance",
            {} if self.provenance is None else dict(self.provenance),
        )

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


def _extract_rust_source_sha(rust_runtime: Any) -> str | None:
    if not isinstance(rust_runtime, Mapping):
        return None
    ext = rust_runtime.get("extension")
    if isinstance(ext, Mapping):
        sha = ext.get("source_sha256")
        if isinstance(sha, str) and sha:
            return sha
    return None


def _load_legacy_compare_series(
    directory: Path,
    raw_plan: Mapping[str, Any],
    *,
    label: str,
    policy_id: str | None,
) -> DealSeries:
    paths = records.run_paths(directory)
    plan = records.EvaluationPlan.from_dict(raw_plan)
    game_records = records.read_records(paths.records, plan, require_complete=True)

    use_heuristic = False
    if policy_id is None or policy_id in ("neural", plan.neural_policy):
        resolved_policy = plan.neural_policy
    elif policy_id in ("heuristic", plan.heuristic_policy):
        resolved_policy = plan.heuristic_policy
        use_heuristic = True
    else:
        raise AnalysisError(
            f"compare run {directory} does not contain policy {policy_id!r}; "
            f"expected {plan.neural_policy!r} or {plan.heuristic_policy!r}"
        )

    sums: dict[int, int] = {seed: 0 for seed in plan.seeds}
    counts: dict[int, int] = {seed: 0 for seed in plan.seeds}
    for rec in game_records:
        for seat in range(SEAT_COUNT):
            is_neural = seat in rec.neural_seats
            if (not use_heuristic and is_neural) or (use_heuristic and not is_neural):
                sums[rec.seed] += rec.scores[seat]
                counts[rec.seed] += 1

    means = {seed: sums[seed] / counts[seed] for seed in plan.seeds}
    checkpoint_sha = (
        None
        if use_heuristic
        else plan.metadata.get("checkpoint", {}).get("sha256")
    )
    provenance = {
        "source_type": "compare_run",
        "directory": str(directory.resolve()),
        "format": records.PLAN_FORMAT,
        "matchup_mode": "2v2",
        "policy_id": resolved_policy,
        "checkpoint_sha256": checkpoint_sha,
        "split": plan.metadata.get("split"),
        "split_algorithm": plan.metadata.get("split_algorithm"),
        "encoding_version": plan.metadata.get("encoding_version"),
        "rust_source_sha256": _extract_rust_source_sha(
            plan.metadata.get("rust_runtime")
        ),
        "decision_limit": plan.decision_limit,
    }
    return DealSeries(
        label=label,
        seeds=plan.seeds,
        block_means=means,
        block_sums=sums,
        scores_per_block=counts,
        provenance=provenance,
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
    paths = records.run_paths(directory)
    plan = arena.ArenaPlan.from_dict(raw_plan)
    game_records = arena.read_arena_records(
        paths.records, plan, require_complete=True
    )
    resolved_policy = _resolve_arena_policy_id(plan, directory, policy_id)

    sums: dict[int, int] = {}
    counts: dict[int, int] = {}
    for rec in game_records:
        for seat, pid in enumerate(rec.seat_policies):
            if pid == resolved_policy:
                sums[rec.seed] = sums.get(rec.seed, 0) + rec.scores[seat]
                counts[rec.seed] = counts.get(rec.seed, 0) + 1

    if not counts:
        raise AnalysisError(
            f"policy {resolved_policy!r} has no seat appearances in {directory}"
        )
    seeds = tuple(sorted(counts))
    means = {seed: sums[seed] / counts[seed] for seed in seeds}
    policy_entry = plan.policies[resolved_policy]
    checkpoint_sha = (
        policy_entry["checkpoint"]["sha256"]
        if policy_entry.get("kind") == arena.POLICY_KIND_CHECKPOINT
        else None
    )
    provenance = {
        "source_type": "arena_run",
        "directory": str(directory.resolve()),
        "format": arena.ARENA_PLAN_FORMAT,
        "matchup_mode": plan.matchup["mode"],
        "policy_id": resolved_policy,
        "checkpoint_sha256": checkpoint_sha,
        "split": plan.metadata.get("split"),
        "split_algorithm": plan.metadata.get("split_algorithm"),
        "encoding_version": plan.metadata.get("encoding_version"),
        "rust_source_sha256": _extract_rust_source_sha(
            plan.metadata.get("rust_runtime")
        ),
        "decision_limit": plan.decision_limit,
    }
    return DealSeries(
        label=label,
        seeds=seeds,
        block_means=means,
        block_sums=sums,
        scores_per_block=counts,
        provenance=provenance,
    )


def load_run_series(
    directory: Path | str,
    *,
    label: str | None = None,
    policy_id: str | None = None,
    require_complete_state: bool = True,
) -> DealSeries:
    """Load one completed legacy ``compare`` or general Arena run as a DealSeries."""

    root = Path(directory)
    paths = records.run_paths(root)
    if require_complete_state:
        try:
            records._require_complete_run_state(paths.state)
        except records.RecordError as exc:
            raise AnalysisError(str(exc)) from exc
    try:
        raw_plan = records._read_plan_json(paths.plan)
    except records.RecordError as exc:
        raise AnalysisError(str(exc)) from exc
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
    """Load integer net-sum block tables (such as RL Baseline v1 ``test-blocks.csv``).

    ``columns`` maps output series labels to CSV column names. When omitted,
    every non-seed column is loaded under its column name.
    """

    if isinstance(scores_per_block, bool) or not isinstance(scores_per_block, int) or scores_per_block < 1:
        raise AnalysisError("scores_per_block must be a positive integer")
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise AnalysisError(f"blocks CSV {source} has no header row")
            if seed_column not in reader.fieldnames:
                raise AnalysisError(
                    f"blocks CSV {source} is missing seed column {seed_column!r}"
                )
            if columns is None:
                col_map = {
                    name: name
                    for name in reader.fieldnames
                    if name != seed_column
                }
            else:
                col_map = dict(columns)
                missing = [
                    col for col in col_map.values() if col not in reader.fieldnames
                ]
                if missing:
                    raise AnalysisError(
                        f"blocks CSV {source} is missing columns: {missing}"
                    )
            if not col_map:
                raise AnalysisError(f"blocks CSV {source} has no score columns")

            sums_by_label: dict[str, dict[int, int]] = {
                label: {} for label in col_map
            }
            seen_seeds: set[int] = set()
            for line_num, row in enumerate(reader, 2):
                try:
                    seed = int(row[seed_column], 10)
                except (TypeError, ValueError) as exc:
                    raise AnalysisError(
                        f"{source}: line {line_num}: invalid seed {row.get(seed_column)!r}"
                    ) from exc
                if seed < 0 or seed > U64_MAX:
                    raise AnalysisError(
                        f"{source}: line {line_num}: seed {seed} out of u64 range"
                    )
                if seed in seen_seeds:
                    raise AnalysisError(
                        f"{source}: line {line_num}: duplicate seed {seed}"
                    )
                seen_seeds.add(seed)
                for label, col_name in col_map.items():
                    try:
                        value = int(row[col_name], 10)
                    except (TypeError, ValueError) as exc:
                        raise AnalysisError(
                            f"{source}: line {line_num}: column {col_name!r} has "
                            f"non-integer value {row.get(col_name)!r}"
                        ) from exc
                    sums_by_label[label][seed] = value
    except OSError as exc:
        raise AnalysisError(f"cannot read blocks CSV {source}: {exc}") from exc

    if not seen_seeds:
        raise AnalysisError(f"blocks CSV {source} contains no data rows")

    ordered_seeds = tuple(sorted(seen_seeds))
    counts = {seed: scores_per_block for seed in ordered_seeds}
    result: dict[str, DealSeries] = {}
    for label, col_name in col_map.items():
        sums = sums_by_label[label]
        means = {seed: sums[seed] / scores_per_block for seed in ordered_seeds}
        result[label] = DealSeries(
            label=label,
            seeds=ordered_seeds,
            block_means=means,
            block_sums=sums,
            scores_per_block=counts,
            provenance={
                "source_type": "blocks_csv",
                "path": str(source.resolve()),
                "column": col_name,
                "scores_per_block": scores_per_block,
            },
        )
    return result


# ---------------------------------------------------------------------------
# Comparability and statistical estimators


def check_comparability(
    series: Sequence[DealSeries],
    *,
    allow_runtime_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify seed alignment and shared evaluation provenance across series."""

    items = list(series)
    if not items:
        raise AnalysisError("comparability check requires at least one series")

    reference = items[0]
    for item in items[1:]:
        if item.seeds != reference.seeds:
            only_ref = len(set(reference.seeds) - set(item.seeds))
            only_item = len(set(item.seeds) - set(reference.seeds))
            raise AnalysisError(
                f"seed sets differ between {reference.label!r} ({len(reference.seeds)} seeds) "
                f"and {item.label!r} ({len(item.seeds)} seeds): "
                f"{only_ref} only in {reference.label!r}, {only_item} only in {item.label!r}"
            )

    mismatches: list[dict[str, Any]] = []
    for field in _COMPARABILITY_FIELDS:
        observed = {
            item.label: item.provenance[field]
            for item in items
            if item.provenance.get(field) is not None
        }
        distinct = {val for val in observed.values()}
        if len(distinct) > 1:
            mismatches.append({"field": field, "values": observed})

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
        "seed_count": len(reference.seeds),
        "seeds_sha256": reference.seeds_sha256,
        "mismatches": mismatches,
    }


def summarize_deal_values(values: Sequence[float]) -> dict[str, Any]:
    """Compute deal-level mean, SE, and 95% normal CI over per-seed block values."""

    items = list(values)
    count = len(items)
    if count == 0:
        raise AnalysisError("cannot summarize an empty sequence of deal values")
    mean = statistics.fmean(items)
    sd = None if count < 2 else statistics.stdev(items)
    se = None if sd is None else sd / math.sqrt(count)
    return {
        "blocks": count,
        "mean": mean,
        "deal_sd": sd,
        "deal_se": se,
        "deal_ci95_low": None if se is None else mean - Z_95 * se,
        "deal_ci95_high": None if se is None else mean + Z_95 * se,
    }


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

    all_items: list[DealSeries] = []
    seen_labels: set[str] = set()
    if baseline is not None:
        all_items.append(baseline)
        seen_labels.add(baseline.label)
    for item in items:
        if item.label in seen_labels:
            raise AnalysisError(f"duplicate series label {item.label!r}")
        seen_labels.add(item.label)
        all_items.append(item)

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
                "confirmed": confirmed,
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

    items = list(series)
    if not items:
        raise AnalysisError("write_blocks_csv requires at least one series")
    check_comparability(items, allow_runtime_mismatch=True)
    seeds = items[0].seeds
    emit_sums = use_sums_when_available and all(
        item.block_sums is not None for item in items
    )
    suffix = "_net_sum" if emit_sums else "_mean"
    headers = ["seed", *(f"{item.label}{suffix}" for item in items)]

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(headers)
            for seed in seeds:
                if emit_sums:
                    row = [seed, *(item.block_sums[seed] for item in items)]  # type: ignore[index]
                else:
                    row = [seed, *(repr(item.block_means[seed]) for item in items)]
                writer.writerow(row)
    except OSError as exc:
        raise AnalysisError(f"cannot write blocks CSV {destination}: {exc}") from exc
