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
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import mahjong_eval
import torch
from mahjong_eval.arena import seeds_sha256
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


def training_seed_interval(
    *, start: int, games: int, split: str = "train"
) -> dict[str, Any]:
    """Audit the native seeds consumed by ``games`` games from ``start``."""
    seeds = scan_split_seeds(split, start=start, count=games)
    return {
        "split": split,
        "start": start,
        "games": games,
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "end_exclusive": seeds[-1] + 1,
        "seeds_sha256": seeds_sha256(seeds),
    }


def intervals_overlap(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    return not (
        first["last_seed"] < second["first_seed"]
        or second["last_seed"] < first["first_seed"]
    )


def validate_compile_execution(
    diagnostics: dict, architecture: str, *, require_stack: bool = False
) -> dict:
    """Require observed Optimize paths, including evaluations and Critic warmup."""
    report = diagnostics.get("compile_execution")
    if not report or not report["compiled_initialized"]:
        raise RuntimeError("missing or inactive torch_compile execution")
    if require_stack:
        eligible = sum(mode["eligible"] for mode in diagnostics["mode_counts"].values())
        if not report["packed_attention"] or report.get("learner_graph_rows") != eligible:
            raise RuntimeError("packed attention or learner CUDA Graph replay bypassed")
    kinds = ["critic_train", "critic_eval"]
    if diagnostics.get("phase", "ppo") == "ppo":
        kinds.extend(("actor_train", "actor_eval"))
    for kind in kinds:
        eager = architecture == "privileged" and kind.startswith("critic")
        expected, unexpected = ("eager", "compiled") if eager else ("compiled", "eager")
        counts = report["calls"][kind]
        if not counts[expected] or counts[unexpected]:
            raise RuntimeError(
                f"{kind} did not stay on the {expected} path: "
                f"{counts}, {report['eager_reasons'].get(kind)}"
            )
    return report


def _row_summary(rollout: Rollout) -> dict:
    rows = training.rollout_rows(rollout, rollout.version)
    return {
        "rows": len(rows),
        "rows_sha256": sha256_json([
            (step.behavior.key, step.behavior.version, step.behavior.index,
             step.behavior.log_prob, step.stage, step.candidate_count, step.history_len)
            for step in rows
        ]),
        "games": len(rollout.games),
        "version": rollout.version,
    }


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
    """Collect 4N games; disjoint deal cohorts also need distinct action streams."""
    if split not in ("train", "validation"):
        raise ValueError("frozen studies must not use Test deals")
    seeds = scan_split_seeds(split, start=seed_start, count=games)
    if sampling_seed is None:
        sampling_seed = (config.run_seed + seeds[0] + version) & U64_MAX
    plan = [
        PlannedGame(GameSpec(f"{run_id}:{version}:{i}", seed, (LEARNER,) * 4), "4N", None)
        for i, seed in enumerate(seeds)
    ]
    device = torch.device(config.device)
    collection_config = replace(
        config,
        games_per_iteration=games,
        mode_weights=(100, 0, 0),
        concurrent_games=min(games, config.concurrent_games),
        critic_architecture="privileged" if include_hidden else "full",
    )
    graph_runner = None
    if config.cuda_graphs:
        graph_runner = CUDAGraphV2Runner(
            actor, amp=config.amp, device=device, packed_attention=config.packed_attention
        )
    learner = LearnerSelector(
        actor,
        device,
        torch.Generator(device=device).manual_seed(sampling_seed),
        version,
        max_history_len=config.max_history_len,
        history_batch_capacity=config.history_batch_capacity,
        candidate_batch_capacity=config.candidate_batch_capacity,
        amp=config.amp,
        graph_runner=graph_runner,
    )
    collected, _ = collect(plan, learner, {}, collection_config, "ppo", None)
    return collected, {
        "split": split,
        "seed_start": seed_start,
        "seeds_sha256": seeds_sha256(seeds),
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "include_hidden": include_hidden,
        "sampling_seed": sampling_seed,
    }


def _critic_metrics(targets: training.Targets, values: Tensor) -> tuple[dict, dict]:
    error = values.double() - targets.mc.double()
    squared = error.square()
    trajectories = defaultdict(list)
    for step, loss in zip(targets.rows, squared.tolist(), strict=True):
        trajectories[step.behavior.key[:2]].append(loss)
    return {
        "rows": len(targets.rows),
        "trajectories": len(trajectories),
        "explained_variance": training.explained_variance(values, targets.mc),
        "mse": squared.mean().item(),
        "mae": error.abs().mean().item(),
    }, {key: statistics.fmean(losses) for key, losses in trajectories.items()}


def _paired_summary(candidate: dict, baseline: dict) -> dict:
    if candidate.keys() != baseline.keys():
        raise ValueError("paired validation trajectories must be identical")
    # Keep equal trajectory weights, but cluster uncertainty by game: all four
    # seats share a deal, play against each other and settle zero-sum.
    reductions = {key: baseline[key] - candidate[key] for key in baseline}
    mean = statistics.fmean(reductions.values())
    residuals = defaultdict(float)
    for (game, _seat), reduction in reductions.items():
        residuals[game] += reduction - mean
    games = len(residuals)
    se = statistics.stdev(residuals.values()) * math.sqrt(games) / len(reductions)
    margin = statistics.NormalDist().inv_cdf(0.975) * se
    baseline_mean = statistics.fmean(baseline.values())
    return {
        "games": games,
        "trajectories": len(reductions),
        "mean_mse_reduction_vs_baseline": mean,
        "relative_mse_reduction_vs_baseline": mean / baseline_mean if baseline_mean else None,
        "standard_error": se,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def _sample_groups(rows, *, seed, groups, max_rows):
    positions = training.gradient_probe_positions(
        rows, seed=seed, groups=groups, max_rows=max_rows
    )
    if not positions:
        raise ValueError("gradient diagnostics require at least two games per cohort")
    return positions, {
        "rows": len(rows),
        "groups": len(positions),
        "rows_per_group": len(positions[0]),
        "group_fingerprint": sha256_json([group.tolist() for group in positions]),
    }


def _gradient_summary(runtime, batches, targets, positions, advantages):
    vectors = list(runtime.actor_gradient_groups(batches, targets, positions, advantages))
    stats = training.gradient_statistics(iter(vectors))
    stats["gradient_mean_norm"] = math.sqrt(stats["actor_gradient_mean_norm_sq"])
    stats["actor_gradient_rows_per_group"] = len(positions[0])
    return stats, torch.stack(vectors)


def _reference_gradients(runtime, rollout, *, seed, groups, max_rows):
    """MC depends only on the frozen Actor and terminal rewards, not the Critic."""
    rows = training.rollout_rows(rollout, rollout.version)
    positions, report = _sample_groups(rows, seed=seed, groups=groups, max_rows=max_rows)
    batches = OptimizeBatches(
        rows, replace(runtime.config, critic_architecture="full"),
        ppo=True, adapter=runtime.adapter, packed=False,
    )
    targets = training.prepare_targets(rollout, rows, runtime.config, torch.zeros(len(rows)))
    gradients = {}
    report["advantage_modes"] = {}
    for mode, advantages in (
        ("normalized_mc", training.normalize(targets.mc)),
        ("raw_mc", targets.mc),
    ):
        stats, gradients[mode] = _gradient_summary(
            runtime, batches, targets, positions, advantages
        )
        report["advantage_modes"][mode] = {"group_statistics": stats}
    return report, gradients


def _directions(candidate: Tensor, reference: Tensor, samples: int, seed: int) -> dict:
    candidate_norm = candidate.norm().item()

    def cosine(vector):
        if not candidate_norm or not vector.norm():
            return None
        return torch.cosine_similarity(candidate, vector, dim=0).item()

    group_cosines = [c for grad in reference if (c := cosine(grad)) is not None]
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        indices = [rng.randrange(len(reference)) for _ in range(len(reference))]
        value = cosine(reference[indices].mean(dim=0))
        if value is not None:
            values.append(value)
    bootstrap = None
    if len(values) >= 2:
        low, high = torch.tensor(values, dtype=torch.float64).quantile(
            torch.tensor([0.025, 0.975], dtype=torch.float64)
        ).tolist()
        bootstrap = {
            "resamples": len(values),
            "mean": statistics.fmean(values),
            "standard_deviation": statistics.stdev(values),
            "ci95_low": low,
            "ci95_high": high,
        }
    return {
        "mean_gradient_cosine": cosine(reference.mean(dim=0)),
        "group_cosine_mean": statistics.fmean(group_cosines) if group_cosines else None,
        "group_cosine_min": min(group_cosines, default=None),
        "group_cosine_max": max(group_cosines, default=None),
        "reference_bootstrap_cosine": bootstrap,
    }


def gradient_quality_diagnostics(
    runtime, batches, targets, positions, *, reference, seed, bootstrap_samples
) -> dict:
    """Use held-out GAE rows and the same MC groups and resamples for each Critic."""
    report = {"gradient": {}, "advantage_normalization": {}, "reference": None}
    if reference is not None:
        summary, gradients = reference
        report["reference"] = copy.deepcopy(summary)
        for mode in gradients:
            report["reference"]["advantage_modes"][mode]["candidate_directions"] = {}
    for mode, advantages in (
        ("normalized_gae", targets.advantages),
        ("raw_gae", targets.raw_advantages.float()),
    ):
        report["advantage_normalization"][mode] = {
            "mean": advantages.double().mean().item(),
            "std": advantages.double().std(correction=0).item(),
        }
        stats, vectors = _gradient_summary(runtime, batches, targets, positions, advantages)
        report["gradient"][mode] = stats
        if reference is not None:
            mean = vectors.mean(dim=0)
            for ref_mode, ref_vectors in gradients.items():
                comparison = report["reference"]["advantage_modes"][ref_mode]
                comparison["candidate_directions"][mode] = _directions(
                    mean, ref_vectors, bootstrap_samples, seed
                )
    training.finite_state(report, "gradient diagnostics")
    return report


def _difference(a, b):
    return a - b if a is not None and b is not None else None


def run_frozen_critic_validation(
    actor: PolicyModel,
    base_config: TrainConfig,
    variants: Mapping[str, TrainConfig],
    *,
    train_rollout: Rollout,
    validation_rollout: Rollout,
    reference_rollout: Rollout | None = None,
    iterations: int = 1,
    gradient_groups: int = 4,
    gradient_max_rows: int | None = 128,
    reference_groups: int = 8,
    reference_max_rows: int | None = None,
    bootstrap_samples: int = 64,
) -> dict[str, Any]:
    """Fit on train only. Reuse held-out rows, group positions and MC across variants."""
    if iterations < 1 or (reference_rollout is not None and bootstrap_samples < 2):
        raise ValueError("require positive iterations and at least two bootstrap samples")
    if actor.encoding_version != 2:
        raise ValueError("AAC frozen validation requires an Encoding v2 Actor")
    if not variants or not all(variants):
        raise ValueError("provide at least one named Critic variant")
    cohorts = {"train": train_rollout, "validation": validation_rollout}
    if reference_rollout is not None:
        cohorts["reference"] = reference_rollout
    seen = set()
    for name, rollout in cohorts.items():
        split = "validation" if name == "validation" else "train"
        for game in rollout.games:
            deal = int(game["seed"], 16)
            if deal in seen or mahjong_eval.seed_split(deal) != split:
                raise ValueError(f"{name} deals overlap or are outside the {split} split")
            seen.add(deal)

    seed = base_config.run_seed
    rows = training.rollout_rows(validation_rollout, validation_rollout.version)
    positions, sampling = _sample_groups(
        rows, seed=seed, groups=gradient_groups, max_rows=gradient_max_rows
    )
    control = next(iter(variants))
    results, paired = {}, {}
    reference = None
    original = actor.state_dict()
    for label, config in variants.items():
        if (config.device, config.max_history_len) != (
            base_config.device, base_config.max_history_len
        ):
            raise ValueError(f"{label}: paired variants must keep device and history window")
        models = Models.create(copy.deepcopy(actor), config)
        runtime = OptimizeRuntime(models, config)
        if reference_rollout is not None and reference is None:
            reference = _reference_gradients(
                runtime, reference_rollout, seed=seed + 1,
                groups=reference_groups, max_rows=reference_max_rows,
            )
        initial_batches, initial_targets, initial_values = runtime._prepare_batches(
            validation_rollout, validation_rollout.version, ppo=False
        )
        initial, _ = _critic_metrics(initial_targets, initial_values)
        del initial_batches, initial_targets, initial_values
        diagnostics = [
            runtime.optimize(
                train_rollout, train_rollout.version,
                torch.Generator().manual_seed((seed + iteration) & U64_MAX),
                ppo_step=None,
            )
            for iteration in range(iterations)
        ]
        batches, targets, values = runtime._prepare_batches(
            validation_rollout, validation_rollout.version, ppo=True
        )
        if not all(a is b for a, b in zip(rows, targets.rows, strict=True)):
            raise RuntimeError("validation rows are not strictly paired")
        validation, errors = _critic_metrics(targets, values)
        if label == control:
            control_errors = errors
        else:
            paired[label] = {
                "control": control,
                "candidate": label,
                **_paired_summary(errors, control_errors),
                "explained_variance_delta_vs_control": _difference(
                    validation["explained_variance"],
                    results[control]["validation"]["explained_variance"],
                ),
            }
        gradient = gradient_quality_diagnostics(
            runtime, batches, targets, positions, reference=reference,
            seed=seed + 2, bootstrap_samples=bootstrap_samples,
        )
        if (
            models.actor_optimizer.state
            or any(p.grad is not None for p in models.actor.parameters())
            or any(
                not torch.equal(original[k], v.to(original[k].device))
                for k, v in models.actor.state_dict().items()
            )
        ):
            raise RuntimeError(f"{label}: frozen Actor, gradients or optimizer changed")
        pre = diagnostics[0]["out_of_sample_explained_variance"]
        post = diagnostics[-1]["explained_variance"]
        held_out = validation["explained_variance"]
        results[label] = {
            "critic_architecture": config.critic_architecture,
            "critic_parameters": sum(p.numel() for p in models.critic.parameters()),
            "config": config.to_dict(),
            "training_iterations": diagnostics,
            "explained_variance": {
                "train_pre_update": pre,
                "train_post_update": post,
                "train_post_minus_pre": _difference(post, pre),
                "validation_initial": initial["explained_variance"],
                "validation_final": held_out,
                "train_post_minus_validation": _difference(post, held_out),
            },
            "validation_initial": initial,
            "validation": validation,
            "gradient_quality": {
                "cohort": "validation",
                "out_of_sample_explained_variance": held_out,
                **sampling,
                **gradient,
            },
            "actor_unchanged": True,
            "actor_grads_absent": True,
            "actor_optimizer_steps": 0,
            "actor_optimizer_empty": True,
        }
        del runtime, models, batches

    return {
        "schema": "aac-frozen-critic-validation",
        "schema_version": 1,
        "actor": {
            "encoding_version": actor.encoding_version,
            "model_config": actor.config.to_dict(),
        },
        "data": {name: _row_summary(rollout) for name, rollout in cohorts.items()},
        "conditions": {
            "iterations": iterations,
            "shuffle_seed": seed,
            "gradient_seed": seed,
            "gradient_groups": gradient_groups,
            "gradient_max_rows": gradient_max_rows,
            "reference_groups": reference_groups,
            "reference_max_rows": reference_max_rows,
            "bootstrap_samples": bootstrap_samples,
            "base_config": base_config.to_dict(),
        },
        "variants": results,
        "paired_validation": paired,
    }
