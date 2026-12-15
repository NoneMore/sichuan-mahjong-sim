"""Controlled AAC validation: frozen-Actor Critic studies and gradient diagnostics.

The helpers in this module never change formal PPO semantics. Frozen studies
train only the Critic on a rollout collected from a fixed Actor and evaluate
all Critic variants on the same ordered rollout rows. Gradient diagnostics use
``torch.autograd.grad`` and local RNGs so they leave model parameters,
optimizer state, ``.grad`` fields and training RNG streams untouched.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any

import mahjong_eval
import torch
from mahjong_eval.execution import GameSpec
from mahjong_bc.policy import PolicyModel
from torch import Tensor

from . import training
from ._cuda_graphs import CUDAGraphV2Runner
from ._optimize_batches import OptimizeBatches
from ._optimize_runtime import OptimizeRuntime
from .config import U64_MAX, TrainConfig
from .planning import LEARNER, PlannedGame
from .recovery import Models
from .rollout import LearnerSelector, Rollout, collect


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def scan_split_seeds(split: str, *, start: int, count: int) -> list[int]:
    """Return the first ``count`` native split seeds at or after ``start``."""
    if split not in ("train", "validation", "test"):
        raise ValueError("split must be 'train', 'validation', or 'test'")
    if type(start) is not int or not 0 <= start <= U64_MAX:
        raise ValueError("seed start must be an unsigned u64")
    if type(count) is not int or count < 1:
        raise ValueError("seed count must be a positive integer")
    seeds: list[int] = []
    cursor = start
    while len(seeds) < count:
        if cursor > U64_MAX:
            raise ValueError(f"not enough {split} seeds from {start}")
        if mahjong_eval.seed_split(cursor) == split:
            seeds.append(cursor)
        cursor += 1
    return seeds


def seeds_digest(seeds: Sequence[int]) -> str:
    """Stable SHA-256 over canonical newline-delimited decimal seeds."""
    ordered = sorted(int(seed) for seed in seeds)
    payload = ("\n".join(str(seed) for seed in ordered) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def training_seed_interval(
    *, start: int, games: int, split: str = "train"
) -> dict[str, Any]:
    """Audit the native seeds consumed by ``games`` games from ``start``."""
    if type(games) is not int or games < 1:
        raise ValueError("games must be positive")
    seeds = scan_split_seeds(split, start=start, count=games)
    return {
        "split": split,
        "start": start,
        "games": games,
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "end_exclusive": seeds[-1] + 1,
        "seeds_sha256": seeds_digest(seeds),
    }


def intervals_overlap(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    return not (
        first["last_seed"] < second["first_seed"]
        or second["last_seed"] < first["first_seed"]
    )


def fixed_game_plan(
    *, run_id: str, version: int, split: str, seed_start: int, games: int
) -> tuple[list[PlannedGame], list[int]]:
    seeds = scan_split_seeds(split, start=seed_start, count=games)
    plan = [
        PlannedGame(
            GameSpec(f"{run_id}:{version}:{index}", seed, (LEARNER,) * 4),
            "4N",
            None,
        )
        for index, seed in enumerate(seeds)
    ]
    return plan, seeds


def rollout_row_fingerprint(rollout: Rollout) -> tuple[str, int]:
    rows = training.rollout_rows(rollout, rollout.version)
    payload = []
    for step in rows:
        behavior = step.behavior
        history_len = int(
            getattr(step, "history_len", len(getattr(step, "history", ())))
        )
        payload.append(
            (
                behavior.key[0],
                behavior.key[1],
                behavior.key[2],
                behavior.version,
                behavior.index,
                behavior.log_prob.hex()
                if isinstance(behavior.log_prob, float)
                else repr(behavior.log_prob),
                step.stage,
                step.candidate_count,
                history_len,
            )
        )
    return sha256_json(payload), len(rows)


def collect_fixed_rollout(
    actor: PolicyModel,
    config: TrainConfig,
    *,
    split: str,
    seed_start: int,
    games: int,
    version: int = 1,
    include_hidden: bool = True,
    sampling_seed: int | None = None,
    run_id: str = "aac-fixed",
) -> tuple[Rollout, dict[str, Any]]:
    """Collect whole 4N learner games on fixed split seeds for paired studies."""
    device = torch.device(config.device)
    plan, seeds = fixed_game_plan(
        run_id=run_id,
        version=version,
        split=split,
        seed_start=seed_start,
        games=games,
    )
    collection_config = {
        "games_per_iteration": games,
        "mode_weights": (100.0, 0.0, 0.0),
        "concurrent_games": min(games, config.concurrent_games),
        "critic_architecture": "privileged"
        if include_hidden
        else config.critic_architecture,
    }
    collection_config = replace(config, **collection_config)
    generator = torch.Generator(device=device).manual_seed(
        config.run_seed + version if sampling_seed is None else sampling_seed
    )
    graph_runner = None
    if config.cuda_graphs and device.type == "cuda" and actor.encoding_version == 2:
        graph_runner = CUDAGraphV2Runner(
            actor,
            amp=config.amp,
            device=device,
            packed_attention=config.packed_attention,
        )
    learner = LearnerSelector(
        actor,
        device,
        generator,
        version,
        max_history_len=config.max_history_len,
        history_batch_capacity=config.history_batch_capacity,
        candidate_batch_capacity=config.candidate_batch_capacity,
        amp=config.amp,
        graph_runner=graph_runner,
    )
    collected, _ = collect(plan, learner, {}, collection_config, "ppo", None)
    fingerprint, row_count = rollout_row_fingerprint(collected)
    metadata = {
        "split": split,
        "seed_start": seed_start,
        "seed_count": len(seeds),
        "seeds_sha256": seeds_digest(seeds),
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "games": len(plan),
        "collection_version": version,
        "include_hidden": include_hidden,
        "sampling_seed": sampling_seed
        if sampling_seed is not None
        else config.run_seed + version,
        "rows": row_count,
        "rows_sha256": fingerprint,
    }
    return collected, metadata


def _critic_metrics(
    runtime: OptimizeRuntime, rollout: Rollout
) -> tuple[dict[str, Any], dict[tuple[str, int], float]]:
    """Evaluate the current Critic on fixed rollout rows without updates."""
    batches, targets, values = runtime._prepare_batches(
        rollout, rollout.version, ppo=False
    )
    del batches
    rows = targets.rows
    mc = targets.mc
    values = values.double()
    mc_double = mc.double()
    squared = (values - mc_double).square()
    absolute = (values - mc_double).abs()
    sums: dict[tuple[str, int], float] = defaultdict(float)
    counts: dict[tuple[str, int], int] = defaultdict(int)
    for index, step in enumerate(rows):
        key = (step.behavior.key[0], step.behavior.key[1])
        sums[key] += float(squared[index].item())
        counts[key] += 1
    trajectory_mse = {key: sums[key] / counts[key] for key in sorted(sums)}
    public = {
        "rows": len(rows),
        "trajectories": len(trajectory_mse),
        "games": len({key[0] for key in trajectory_mse}),
        "rows_sha256": rollout_row_fingerprint(rollout)[0],
        "explained_variance": training.explained_variance(values, mc),
        "mse": float(squared.mean().item()),
        "mae": float(absolute.mean().item()),
    }
    return public, trajectory_mse


def _paired_summary(
    candidate: Mapping[tuple[str, int], float],
    baseline: Mapping[tuple[str, int], float],
) -> dict[str, Any]:
    if candidate.keys() != baseline.keys():
        raise ValueError("paired validation trajectories must be identical")
    keys = sorted(candidate)
    # Positive values mean the candidate has lower squared error than baseline.
    differences = [baseline[key] - candidate[key] for key in keys]
    count = len(differences)
    mean = statistics.fmean(differences)
    if count < 2:
        return {
            "trajectories": count,
            "mean_mse_reduction_vs_baseline": mean,
            "standard_error": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    sd = statistics.stdev(differences)
    se = sd / math.sqrt(count)
    margin = 1.959963984540054 * se
    baseline_mean = statistics.fmean(baseline[key] for key in keys)
    return {
        "trajectories": count,
        "mean_mse_reduction_vs_baseline": mean,
        "relative_mse_reduction_vs_baseline": (
            mean / baseline_mean if baseline_mean > 0 else None
        ),
        "standard_error": se,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def _variant_list(
    variants: Mapping[str, TrainConfig]
    | Sequence[TrainConfig]
    | Sequence[tuple[str, TrainConfig]],
) -> list[tuple[str, TrainConfig]]:
    if isinstance(variants, Mapping):
        items = list(variants.items())
    else:
        items = []
        for index, variant in enumerate(variants):
            if (
                isinstance(variant, tuple)
                and len(variant) == 2
                and isinstance(variant[0], str)
            ):
                items.append((variant[0], variant[1]))
            else:
                items.append((f"variant-{index}", variant))
    if len(items) < 1:
        raise ValueError("at least one Critic variant is required")
    labels = [label for label, _ in items]
    if len(set(labels)) != len(labels) or any(not label for label in labels):
        raise ValueError("variant labels must be unique nonempty strings")
    for label, config in items:
        if not isinstance(config, TrainConfig):
            raise TypeError(f"variant {label!r} must be a resolved TrainConfig")
    return items


def _state_cpu(model: torch.nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _state_equal(
    first: Mapping[str, Tensor], second: Mapping[str, Tensor]
) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def _group_fingerprint(groups: Sequence[Tensor]) -> str | None:
    if not groups:
        return None
    digest = hashlib.sha256()
    for group in groups:
        array = group.detach().cpu().contiguous().numpy()
        digest.update(len(array).to_bytes(8, "little"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _bootstrap_cosines(
    candidate: Tensor,
    reference_groups: Sequence[Tensor],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any] | None:
    if samples < 1 or len(reference_groups) < 2:
        return None
    if not bool(torch.isfinite(candidate).all()):
        raise ValueError("candidate gradient must be finite")
    if float(candidate.norm()) == 0.0:
        return None
    stacked = torch.stack(tuple(reference_groups))
    count = len(reference_groups)
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(samples):
        indices = [rng.randrange(count) for _ in range(count)]
        reference = stacked.index_select(
            0, torch.tensor(indices, device=stacked.device, dtype=torch.long)
        ).mean(dim=0)
        if float(reference.norm()) == 0.0:
            continue
        cosine = torch.cosine_similarity(candidate, reference, dim=0)
        if bool(torch.isfinite(cosine)):
            values.append(float(cosine.item()))
    if not values:
        return None
    values.sort()
    if len(values) == 1:
        low = high = values[0]
    else:

        def percentile(q: float) -> float:
            position = q * (len(values) - 1)
            low_index = int(math.floor(position))
            high_index = int(math.ceil(position))
            if low_index == high_index:
                return values[low_index]
            weight = position - low_index
            return values[low_index] * (1 - weight) + values[high_index] * weight

        low, high = percentile(0.025), percentile(0.975)
    return {
        "resamples": len(values),
        "mean": statistics.fmean(values),
        "standard_deviation": statistics.stdev(values) if len(values) > 1 else 0.0,
        "ci95_low": low,
        "ci95_high": high,
    }


def gradient_quality_diagnostics(
    runtime: OptimizeRuntime,
    rollout: Rollout,
    *,
    reference_rollout: Rollout | None = None,
    validation_rollout: Rollout | None = None,
    validation_metrics: dict[str, Any] | None = None,
    train_explained_variance: float | None = None,
    seed: int = 0,
    groups: int = 4,
    max_rows: int | None = 128,
    reference_groups: int = 8,
    reference_max_rows: int | None = None,
    bootstrap_samples: int = 64,
) -> dict[str, Any]:
    """Compare fixed-Actor GAE gradients with an independent MC reference."""
    batches, targets, values = runtime._prepare_batches(
        rollout, rollout.version, ppo=True
    )
    out_of_sample_ev = training.explained_variance(values, targets.mc)
    normalization_values = {
        "raw_gae": {
            "mean": float(targets.raw_advantages.double().mean().item()),
            "std": float(targets.raw_advantages.double().std(correction=0).item()),
        },
        "normalized_gae": {
            "mean": float(targets.advantages.double().mean().item()),
            "std": float(
                targets.advantages.double().std(correction=0).item()
            ),
        },
    }
    positions = training.gradient_probe_positions(
        targets.rows,
        seed=seed,
        max_rows=max_rows,
        groups=groups,
    )
    group_fingerprint = _group_fingerprint(positions)
    candidate_reports: dict[str, Any] = {}
    candidate_means: dict[str, Tensor] = {}
    advantages_by_mode = {
        "normalized_gae": targets.advantages,
        "raw_gae": targets.raw_advantages,
    }
    if positions:
        for mode, advantages in advantages_by_mode.items():
            gradient_list = list(
                runtime.actor_gradient_groups(
                    batches, targets, positions, advantages=advantages
                )
            )
            stats = training.gradient_statistics(iter(gradient_list))
            mean_gradient = torch.stack(gradient_list).mean(dim=0)
            stats["gradient_mean_norm"] = math.sqrt(
                max(0.0, stats["actor_gradient_mean_norm_sq"])
            )
            stats["actor_gradient_rows_per_group"] = len(positions[0])
            candidate_means[mode] = mean_gradient
            candidate_reports[mode] = stats
    else:
        candidate_reports = {
            mode: {"actor_gradient_groups": 0} for mode in advantages_by_mode
        }

    reference_report: dict[str, Any] | None = None
    if reference_rollout is not None:
        ref_rows = training.rollout_rows(reference_rollout, reference_rollout.version)
        ref_batches = OptimizeBatches(
            ref_rows,
            runtime.config,
            ppo=True,
            adapter=runtime.adapter,
            packed=runtime.packed,
        )
        zero_values = torch.zeros((len(ref_rows),), dtype=torch.float32)
        ref_targets = training.prepare_targets(
            reference_rollout, ref_rows, runtime.config, zero_values
        )
        ref_batches.bind_targets(ref_targets)
        ref_positions = training.gradient_probe_positions(
            ref_rows,
            seed=seed + 1_000_003,
            max_rows=reference_max_rows,
            groups=reference_groups,
        )
        reference_report = {
            "rows": len(ref_rows),
            "groups": len(ref_positions),
            "rows_per_group": len(ref_positions[0]) if ref_positions else 0,
            "group_fingerprint": _group_fingerprint(ref_positions),
            "bootstrap_samples_requested": bootstrap_samples,
            "advantage_modes": {},
        }
        if ref_positions:
            normalized_mc = training.normalize(ref_targets.mc)
            ref_advantages = {
                "normalized_mc": normalized_mc,
                "raw_mc": ref_targets.mc,
            }
            ref_means: dict[str, Tensor] = {}
            ref_group_gradients: dict[str, list[Tensor]] = {}
            for mode, advantages in ref_advantages.items():
                gradient_list = list(
                    runtime.actor_gradient_groups(
                        ref_batches, ref_targets, ref_positions, advantages=advantages
                    )
                )
                ref_group_gradients[mode] = gradient_list
                stats = training.gradient_statistics(iter(gradient_list))
                mean_gradient = torch.stack(gradient_list).mean(dim=0)
                stats["gradient_mean_norm"] = math.sqrt(
                    max(0.0, stats["actor_gradient_mean_norm_sq"])
                )
                stats["actor_gradient_rows_per_group"] = len(ref_positions[0])
                ref_means[mode] = mean_gradient
                reference_report["advantage_modes"][mode] = {
                    "group_statistics": stats,
                    "candidate_directions": {},
                }

            for candidate_mode, candidate_mean in candidate_means.items():
                for ref_mode, ref_mean in ref_means.items():
                    candidate_norm = float(candidate_mean.norm())
                    reference_norm = float(ref_mean.norm())
                    cosine = (
                        float(
                            torch.cosine_similarity(
                                candidate_mean, ref_mean, dim=0
                            ).item()
                        )
                        if candidate_norm > 0 and reference_norm > 0
                        else None
                    )
                    group_cosines = [
                        float(
                            torch.cosine_similarity(
                                candidate_mean, grad, dim=0
                            ).item()
                        )
                        for grad in ref_group_gradients[ref_mode]
                        if float(grad.norm()) > 0 and candidate_norm > 0
                    ]
                    reference_report["advantage_modes"][ref_mode][
                        "candidate_directions"
                    ][candidate_mode] = {
                        "mean_gradient_cosine": cosine,
                        "group_cosine_mean": statistics.fmean(group_cosines)
                        if group_cosines
                        else None,
                        "group_cosine_min": min(group_cosines)
                        if group_cosines
                        else None,
                        "group_cosine_max": max(group_cosines)
                        if group_cosines
                        else None,
                        "reference_bootstrap_cosine": _bootstrap_cosines(
                            candidate_mean,
                            ref_group_gradients[ref_mode],
                            samples=bootstrap_samples,
                            seed=seed + 2_000_003,
                        ),
                    }

    validation_public: dict[str, Any] | None = None
    if validation_metrics is not None:
        validation_public = validation_metrics
    elif validation_rollout is not None:
        validation_public, _ = _critic_metrics(runtime, validation_rollout)

    validation_ev = (
        validation_public.get("explained_variance")
        if validation_public is not None
        else None
    )
    report: dict[str, Any] = {
        "rows": len(targets.rows),
        "groups_requested": groups,
        "groups": len(positions),
        "rows_per_group": len(positions[0]) if positions else 0,
        "group_fingerprint": group_fingerprint,
        "advantage_normalization": normalization_values,
        "explained_variance": {
            "out_of_sample": out_of_sample_ev,
            "train_post_update": train_explained_variance,
            "validation": validation_ev,
            "train_post_minus_out_of_sample": (
                train_explained_variance - out_of_sample_ev
                if train_explained_variance is not None
                and out_of_sample_ev is not None
                else None
            ),
            "train_post_minus_validation": (
                train_explained_variance - validation_ev
                if train_explained_variance is not None
                and validation_ev is not None
                else None
            ),
        },
        "validation": validation_public,
        "gradient": candidate_reports,
        "reference": reference_report,
    }
    finite = {
        "out_of_sample_ev": out_of_sample_ev,
        "train_ev": train_explained_variance,
        "validation_ev": validation_ev,
    }
    training.finite_state(
        {key: value for key, value in finite.items() if value is not None},
        "gradient diagnostics",
    )
    return report


def run_frozen_critic_validation(
    actor: PolicyModel,
    base_config: TrainConfig,
    variants: Mapping[str, TrainConfig]
    | Sequence[TrainConfig]
    | Sequence[tuple[str, TrainConfig]],
    *,
    train_rollout: Rollout,
    validation_rollout: Rollout,
    reference_rollout: Rollout | None = None,
    iterations: int = 1,
    shuffle_seed: int | None = None,
    gradient_seed: int | None = None,
    gradient_groups: int = 4,
    gradient_max_rows: int | None = 128,
    reference_groups: int = 8,
    reference_max_rows: int | None = None,
    bootstrap_samples: int = 64,
) -> dict[str, Any]:
    """Train only the Critic on fixed Actor rollouts and compare paired variants."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    items = _variant_list(variants)
    if not isinstance(actor, torch.nn.Module) or not hasattr(
        actor, "encoding_version"
    ):
        raise TypeError("actor must be a PolicyModel")
    if actor.encoding_version != 2:
        raise ValueError("AAC frozen validation requires an Encoding v2 Actor")
    original_state = _state_cpu(actor)
    train_fingerprint, train_rows = rollout_row_fingerprint(train_rollout)
    validation_fingerprint, validation_rows = rollout_row_fingerprint(
        validation_rollout
    )
    reference_fingerprint = (
        rollout_row_fingerprint(reference_rollout)[0]
        if reference_rollout is not None
        else None
    )
    for label, config in items:
        if config.device != base_config.device:
            raise ValueError(
                f"variant {label!r} uses device {config.device}, expected {base_config.device}"
            )
        if config.max_history_len != base_config.max_history_len:
            raise ValueError(
                f"variant {label!r} must keep max_history_len for paired rollouts"
            )
    results: dict[str, Any] = {}
    trajectory_errors: dict[str, dict[tuple[str, int], float]] = {}
    group_fingerprints: dict[str, str | None] = {}
    for label, config in items:
        variant_actor = copy.deepcopy(actor)
        models = Models.create(variant_actor, config)
        actor_before = _state_cpu(models.actor)
        runtime = OptimizeRuntime(models, config)
        validation_initial, _ = _critic_metrics(runtime, validation_rollout)
        diagnostics_list: list[dict[str, Any]] = []
        base_shuffle = base_config.run_seed if shuffle_seed is None else shuffle_seed
        for iteration in range(iterations):
            shuffle = torch.Generator().manual_seed(base_shuffle + iteration)
            diagnostics_list.append(
                runtime.optimize(
                    train_rollout,
                    train_rollout.version,
                    shuffle,
                    ppo_step=None,
                )
            )
        validation_metrics, trajectory_mse = _critic_metrics(
            runtime, validation_rollout
        )
        trajectory_errors[label] = trajectory_mse
        train_pre_ev = diagnostics_list[0].get(
            "out_of_sample_explained_variance"
        )
        train_post_ev = diagnostics_list[-1].get("explained_variance")
        gradient = gradient_quality_diagnostics(
            runtime,
            train_rollout,
            reference_rollout=reference_rollout,
            validation_metrics=validation_metrics,
            train_explained_variance=train_post_ev,
            seed=base_config.run_seed if gradient_seed is None else gradient_seed,
            groups=gradient_groups,
            max_rows=gradient_max_rows,
            reference_groups=reference_groups,
            reference_max_rows=reference_max_rows,
            bootstrap_samples=bootstrap_samples,
        )
        group_fingerprints[label] = gradient["group_fingerprint"]
        actor_after = _state_cpu(models.actor)
        actor_unchanged = _state_equal(actor_before, actor_after)
        actor_grads_absent = all(
            parameter.grad is None for parameter in models.actor.parameters()
        )
        actor_optimizer_steps = training.optimizer_steps(models.actor_optimizer)
        actor_optimizer_empty = not models.actor_optimizer.state
        if not (
            actor_unchanged
            and actor_grads_absent
            and actor_optimizer_steps == 0
            and actor_optimizer_empty
        ):
            raise RuntimeError(
                f"frozen Actor validation updated Actor or its optimizer for {label!r}"
            )
        results[label] = {
            "critic_architecture": config.critic_architecture,
            "critic_parameters": sum(
                parameter.numel() for parameter in models.critic.parameters()
            ),
            "critic_optimizer": asdict(
                config.resolved_optimizer("critic_optimizer")
            ),
            "config": config.to_dict(),
            "training_iterations": diagnostics_list,
            "explained_variance": {
                "out_of_sample": train_pre_ev,
                "train_post_update": train_post_ev,
                "train_post_minus_out_of_sample": (
                    train_post_ev - train_pre_ev
                    if train_post_ev is not None and train_pre_ev is not None
                    else None
                ),
                "validation_initial": validation_initial[
                    "explained_variance"
                ],
                "validation_final": validation_metrics["explained_variance"],
                "train_post_minus_validation": (
                    train_post_ev - validation_metrics["explained_variance"]
                    if train_post_ev is not None
                    and validation_metrics["explained_variance"] is not None
                    else None
                ),
            },
            "validation_initial": validation_initial,
            "validation": validation_metrics,
            "gradient_quality": gradient,
            "actor_unchanged": actor_unchanged,
            "actor_grads_absent": actor_grads_absent,
            "actor_optimizer_steps": actor_optimizer_steps,
            "actor_optimizer_empty": actor_optimizer_empty,
            "compile_execution": runtime.execution_stats()
            if config.torch_compile
            else None,
        }
        del runtime, models

    control_label = items[0][0]
    paired_validation: dict[str, Any] = {}
    control_errors = trajectory_errors[control_label]
    for label, _ in items[1:]:
        if trajectory_errors[label].keys() != control_errors.keys():
            raise RuntimeError("validation samples are not strictly paired")
        paired_validation[label] = {
            "control": control_label,
            "candidate": label,
            **_paired_summary(trajectory_errors[label], control_errors),
            "explained_variance_delta_vs_control": (
                results[label]["validation"]["explained_variance"]
                - results[control_label]["validation"]["explained_variance"]
                if results[label]["validation"]["explained_variance"] is not None
                and results[control_label]["validation"]["explained_variance"]
                is not None
                else None
            ),
        }
    if len(set(group_fingerprints.values())) > 1:
        raise RuntimeError("gradient sampling groups differ across Critics")
    if not _state_equal(original_state, _state_cpu(actor)):
        raise RuntimeError("frozen validation mutated the input Actor")
    return {
        "schema": "aac-frozen-critic-validation",
        "schema_version": 1,
        "actor": {
            "encoding_version": actor.encoding_version,
            "model_config": actor.config.to_dict()
            if hasattr(actor.config, "to_dict")
            else str(actor.config),
            "initial_state_sha256": sha256_json(
                {name: value.tolist() for name, value in original_state.items()}
            ),
            "unchanged": True,
        },
        "data": {
            "train": {
                "rows": train_rows,
                "rows_sha256": train_fingerprint,
                "version": train_rollout.version,
                "games": len(train_rollout.games),
            },
            "validation": {
                "rows": validation_rows,
                "rows_sha256": validation_fingerprint,
                "version": validation_rollout.version,
                "games": len(validation_rollout.games),
            },
            "reference": (
                {
                    "rows": len(
                        training.rollout_rows(
                            reference_rollout, reference_rollout.version
                        )
                    ),
                    "rows_sha256": reference_fingerprint,
                    "version": reference_rollout.version,
                    "games": len(reference_rollout.games),
                }
                if reference_rollout is not None
                else None
            ),
        },
        "conditions": {
            "iterations": iterations,
            "shuffle_seed": base_config.run_seed
            if shuffle_seed is None
            else shuffle_seed,
            "gradient_seed": base_config.run_seed
            if gradient_seed is None
            else gradient_seed,
            "gradient_groups": gradient_groups,
            "gradient_max_rows": gradient_max_rows,
            "reference_groups": reference_groups,
            "reference_max_rows": reference_max_rows,
            "bootstrap_samples": bootstrap_samples,
            "base_config": base_config.to_dict(),
        },
        "pairing": {
            "validation_rows_identical": len(
                {
                    results[label]["validation"]["rows_sha256"]
                    for label, _ in items
                }
            )
            == 1,
            "train_rows_identical": True,
            "train_rows_sha256": train_fingerprint,
            "gradient_groups_identical": len(set(group_fingerprints.values())) == 1,
            "group_fingerprints": group_fingerprints,
        },
        "variants": results,
        "paired_validation": paired_validation,
        "actor_unchanged_across_variants": all(
            result["actor_unchanged"] for result in results.values()
        ),
    }


def merge_overrides(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge JSON-style config overrides without mutating inputs."""
    merged = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = merge_overrides(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def config_with_overrides(base: TrainConfig, patch: Mapping[str, Any]) -> TrainConfig:
    if not isinstance(patch, Mapping):
        raise TypeError("config overrides must be a JSON object")
    return TrainConfig.from_dict(merge_overrides(base.to_dict(), patch))
