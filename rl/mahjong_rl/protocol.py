"""Pre-registered AAC experiment protocol, controls, budgets and seed audits."""

from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import TrainConfig
from .validation import (
    config_with_overrides,
    intervals_overlap,
    scan_split_seeds,
    seeds_digest,
    sha256_json,
    training_seed_interval,
)

def _repo_root() -> Path:
    candidates = []
    if configured := os.environ.get("MAHJONG_REPO_ROOT"):
        candidates.append(Path(configured))
    candidates.append(Path.cwd())
    candidates.extend(Path.cwd().parents)
    candidates.extend(Path(__file__).resolve().parents)
    for candidate in candidates:
        if (
            candidate / "rl" / "reference" / "baseline-v3" / "manifest.json"
        ).is_file():
            return candidate
    # Keep the historical source-checkout path for the error message.
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _repo_root()
BASELINE_V3_MANIFEST = REPO_ROOT / "rl" / "reference" / "baseline-v3" / "manifest.json"
PROTOCOL_MANIFEST = (
    REPO_ROOT / "rl" / "reference" / "aac-validation-protocol" / "manifest.json"
)

FULL_TUNED_OVERRIDES: dict[str, Any] = {
    "games_per_iteration": 512,
    "ppo_iterations": 256,
    "minibatch_size": 1024,
    "critic_optimizer": {"lr": 1e-4, "weight_decay": 0.05},
    "actor_lr_schedule": {"kind": "cosine", "end_factor": 0.2, "horizon": 256},
    "entropy_schedule": {"kind": "linear", "end_factor": 0.0, "horizon": 96},
    "actor_gradient_probe_interval": 16,
}

REPLICATES = (
    {"label": "seed-7", "run_seed": 7, "train_seed_start": 20_000_000},
    {"label": "seed-17", "run_seed": 17, "train_seed_start": 20_400_000},
    {"label": "seed-29", "run_seed": 29, "train_seed_start": 20_800_000},
)

NON_INFERIORITY_MARGIN = 0.02
TEST_COHORT_START = 200_000_000
TEST_COHORT_COUNT = 4096
VALIDATION_COHORT_START = 0
VALIDATION_COHORT_COUNT = 4096


def _baseline_v3_manifest() -> dict[str, Any]:
    return json.loads(BASELINE_V3_MANIFEST.read_text(encoding="utf-8"))


def _audit_effective_baseline_config(
    raw: dict[str, Any], resolved: dict[str, Any]
) -> dict[str, Any]:
    return {
        "critic_architecture": {
            "raw": raw.get("critic_architecture"),
            "resolved": resolved["critic_architecture"],
            "note": "omitted in Baseline v3 raw config; resolves to the 'full' control Critic",
        },
        "critic_lr": {
            "raw": raw["critic_optimizer"]["lr"],
            "resolved": resolved["critic_optimizer"]["lr"],
        },
        "critic_optimizer_weight_decay": {
            "raw": raw["critic_optimizer"].get("weight_decay"),
            "resolved": resolved["critic_optimizer"]["weight_decay"],
            "note": "omitted in Baseline v3 raw config; resolves to AdamW default 0.01",
        },
        "critic_optimizer_fused": {
            "raw": raw["critic_optimizer"].get("fused"),
            "resolved": resolved["critic_optimizer"]["fused"],
        },
        "critic_lr_schedule": {
            "raw": raw.get("critic_lr_schedule"),
            "resolved": resolved["critic_lr_schedule"],
        },
        "actor_gradient_probe_interval": {
            "raw": raw.get("actor_gradient_probe_interval"),
            "resolved": resolved["actor_gradient_probe_interval"],
        },
        "packed_attention": {
            "raw": raw.get("packed_attention"),
            "resolved": resolved["packed_attention"],
        },
        "amp": {"raw": raw.get("amp"), "resolved": resolved["amp"]},
        "length_bucketing": {
            "raw": raw.get("length_bucketing"),
            "resolved": resolved["length_bucketing"],
        },
        "cuda_graphs": {
            "raw": raw.get("cuda_graphs"),
            "resolved": resolved["cuda_graphs"],
        },
        "torch_compile": {
            "raw": raw.get("torch_compile"),
            "resolved": resolved["torch_compile"],
        },
        "kl_coef": {"raw": raw.get("kl_coef"), "resolved": resolved["kl_coef"]},
        "gae_lambda": {
            "raw": raw.get("gae_lambda"),
            "resolved": resolved["gae_lambda"],
        },
    }


def _budget(config: dict[str, Any]) -> dict[str, Any]:
    warmup = config["warmup_iterations"]
    ppo = config["ppo_iterations"]
    per_iter = config["games_per_iteration"]
    return {
        "games_per_iteration": per_iter,
        "warmup_iterations": warmup,
        "ppo_iterations": ppo,
        "warmup_games": warmup * per_iter,
        "ppo_games": ppo * per_iter,
        "total_learner_games": (warmup + ppo) * per_iter,
    }


def _test_cohort(start: int, count: int) -> dict[str, Any]:
    seeds = scan_split_seeds("test", start=start, count=count)
    return {
        "split": "test",
        "selection": (
            f"first {count} native test seeds in audited fresh range "
            f"[{start},{start + 100000})"
        ),
        "range_start": start,
        "range_end": start + 100000,
        "seed_count": count,
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "seeds_sha256": seeds_digest(seeds),
    }


def _validation_cohort() -> dict[str, Any]:
    seeds = scan_split_seeds(
        "validation", start=VALIDATION_COHORT_START, count=VALIDATION_COHORT_COUNT
    )
    return {
        "split": "validation",
        "selection": (
            f"first {VALIDATION_COHORT_COUNT} native validation seeds from "
            f"{VALIDATION_COHORT_START}"
        ),
        "range_start": VALIDATION_COHORT_START,
        "seed_count": VALIDATION_COHORT_COUNT,
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "seeds_sha256": seeds_digest(seeds),
    }


def _seed_audit(
    baseline_manifest: dict[str, Any],
    baseline_resolved: dict[str, Any],
    full_tuned_resolved: dict[str, Any],
) -> dict[str, Any]:
    baseline_budget = _budget(baseline_resolved)
    tuned_budget = _budget(full_tuned_resolved)
    baseline_intervals = {}
    for label, run in baseline_manifest["training"]["runs"].items():
        baseline_intervals[label] = training_seed_interval(
            start=run["train_seed_start"],
            games=baseline_budget["total_learner_games"],
        )
    replicates = []
    for replicate in REPLICATES:
        interval = training_seed_interval(
            start=replicate["train_seed_start"],
            games=tuned_budget["total_learner_games"],
        )
        replicates.append({**replicate, "training_seed_interval": interval})
    all_labelled = [
        (f"baseline-v3/{label}", interval)
        for label, interval in baseline_intervals.items()
    ] + [
        (f"protocol/{entry['label']}", entry["training_seed_interval"])
        for entry in replicates
    ]
    overlaps = []
    for index, (first_label, first) in enumerate(all_labelled):
        for second_label, second in all_labelled[index + 1 :]:
            if intervals_overlap(first, second):
                overlaps.append([first_label, second_label])
    if overlaps:
        raise ValueError(f"protocol training seed intervals overlap: {overlaps}")
    return {
        "baseline_v3_intervals": baseline_intervals,
        "new_replicate_intervals": [
            {
                "label": entry["label"],
                "run_seed": entry["run_seed"],
                "train_seed_start": entry["train_seed_start"],
                "interval": entry["training_seed_interval"],
            }
            for entry in replicates
        ],
        "arms_within_replicate_share_interval": True,
        "shared_interval_rationale": (
            "Control and treatment arms at the same replicate use the same "
            "run_seed and train_seed_start so the training-deal stream is a "
            "paired replicate; replicate intervals and all baseline intervals "
            "are disjoint."
        ),
        "independent_intervals_disjoint": True,
        "overlaps": overlaps,
    }


@lru_cache(maxsize=1)
def _build_manifest_cached() -> dict[str, Any]:
    baseline_manifest = _baseline_v3_manifest()
    baseline_raw = baseline_manifest["training"]["config"]
    baseline_config = TrainConfig.from_dict(baseline_raw)
    baseline_resolved = baseline_config.to_dict()
    full_tuned_config = config_with_overrides(baseline_config, FULL_TUNED_OVERRIDES)
    full_tuned_resolved = full_tuned_config.to_dict()
    arm_overrides = {
        "full_tuned_lambda095": {"critic_architecture": "full", "gae_lambda": 0.95},
        "full_tuned_lambda100": {"critic_architecture": "full", "gae_lambda": 1.0},
        "privileged_lambda095": {
            "critic_architecture": "privileged",
            "gae_lambda": 0.95,
        },
        "privileged_lambda100": {
            "critic_architecture": "privileged",
            "gae_lambda": 1.0,
        },
    }
    arms = {}
    for label, overrides in arm_overrides.items():
        config = config_with_overrides(full_tuned_config, overrides)
        arms[label] = {
            "overrides_from_full_tuned": overrides,
            "resolved_config": config.to_dict(),
            "budget": _budget(config.to_dict()),
        }
    test_cohort = _test_cohort(TEST_COHORT_START, TEST_COHORT_COUNT)
    validation_cohort = _validation_cohort()
    baseline_test = baseline_manifest["test"]
    baseline_test_range = (100_000_000, 100_100_000)
    if not (
        test_cohort["range_end"] <= baseline_test_range[0]
        or test_cohort["range_start"] >= baseline_test_range[1]
    ):
        raise ValueError("fresh test cohort must not overlap the Baseline v3 test range")
    seed_audit = _seed_audit(
        baseline_manifest, baseline_resolved, full_tuned_resolved
    )
    return {
        "schema": "aac-validation-protocol",
        "schema_version": 1,
        "sources": {
            "baseline_v3_manifest": "rl/reference/baseline-v3/manifest.json",
            "baseline_v3_evaluated_revision": baseline_manifest.get(
                "evaluated_project_revision"
            ),
            "baseline_v3_confirmation": baseline_manifest.get("confirmed_by"),
        },
        "controls": {
            "baseline_v3_legacy": {
                "source": "rl/reference/baseline-v3/manifest.json#training.config",
                "raw_config": baseline_raw,
                "resolved_config": baseline_resolved,
                "raw_config_sha256": sha256_json(baseline_raw),
                "resolved_config_sha256": sha256_json(baseline_resolved),
                "effective_values_audit": _audit_effective_baseline_config(
                    baseline_raw, baseline_resolved
                ),
                "budget": _budget(baseline_resolved),
            },
            "full_tuned_primary_control": {
                "source": "baseline_v3_legacy + documented Critic/budget overrides",
                "overrides_from_baseline_v3": FULL_TUNED_OVERRIDES,
                "resolved_config": full_tuned_resolved,
                "resolved_config_sha256": sha256_json(full_tuned_resolved),
                "budget": _budget(full_tuned_resolved),
                "notes": (
                    "The four documented validation-only Critic/throughput "
                    "overrides are games_per_iteration=512, minibatch_size=1024, "
                    "critic_lr=1e-4 and weight_decay=0.05. ppo_iterations and "
                    "schedule horizons are scaled from Baseline v3 to keep the "
                    "same 131,072 PPO learner games and preserve schedule "
                    "progress; actor_gradient_probe_interval=16 is fixed for all "
                    "arms as a non-semantic diagnostic."
                ),
            },
        },
        "ablation": {
            "design": "Full-tuned vs Privileged Critic x GAE lambda 0.95 vs 1.0",
            "primary_control_arm": "full_tuned_lambda095",
            "arms": arms,
            "contrasts": {
                "lambda_within_full": "full_tuned_lambda100 - full_tuned_lambda095",
                "lambda_within_privileged": (
                    "privileged_lambda100 - privileged_lambda095"
                ),
                "privileged_vs_full_lambda095": (
                    "privileged_lambda095 - full_tuned_lambda095"
                ),
                "privileged_vs_full_lambda100": (
                    "privileged_lambda100 - full_tuned_lambda100"
                ),
                "aac_lambda_interaction": (
                    "(privileged_lambda100 - full_tuned_lambda100) - "
                    "(privileged_lambda095 - full_tuned_lambda095)"
                ),
            },
            "contrast_interpretation": (
                "The interaction contrast isolates the AAC-specific lambda "
                "interaction from the general lambda main effect; all arms use "
                "the same Actor, data budget, optimizer, rollout seeds and "
                "evaluation cohorts."
            ),
            "fixed_common_conditions": {
                "critic_d_model": 64,
                "critic_layers": 1,
                "critic_heads": 4,
                "critic_ffn_hidden": 128,
                "actor_gradient_probe_interval": 16,
                "device_and_runtime": "same verified GPU runtime for all arms",
            },
        },
        "frozen_critic_validation": {
            "actor": "artifacts/rl-baseline-v3/models/p0.pt",
            "actor_requirements": "fixed weights, no Actor optimizer step, no Actor .grad",
            "rollout_protocol": (
                "4N fixed learner Actor games on disjoint train/validation seeds; "
                "one shared rollout reused by every Critic variant; independent "
                "larger reference rollout for Monte Carlo gradient diagnostics"
            ),
            "recommended": {
                "train_games": 64,
                "validation_games": 64,
                "reference_games": 128,
                "iterations": 1,
                "gradient_groups": 4,
                "gradient_max_rows": 128,
                "reference_groups": 8,
                "reference_max_rows": 256,
                "bootstrap_samples": 64,
            },
            "probes": [
                "Full-tuned Critic vs Privileged Critic with identical Actor rollouts",
                "critic capacity variants (critic_d_model/layers/heads/ffn_hidden)",
                "critic optimizer variants (lr/weight_decay/betas/minibatch)",
            ],
            "paired_outputs": [
                "validation explained variance",
                "paired per-trajectory squared-error difference with 95% CI",
                "train pre/post-update vs validation EV gaps",
                "actor gradient variance/noise ratio and normalization sensitivity",
                "cosine to independent large-sample Monte Carlo reference with "
                "reference-sampling bootstrap uncertainty",
            ],
            "non_side_effect_requirements": [
                "identical validation row fingerprints across Critic variants",
                "identical gradient group fingerprints across Critic variants",
                "unchanged Actor parameters and empty Actor optimizer/grad state",
            ],
        },
        "gradient_diagnostics": {
            "primary_metrics": [
                "out_of_sample_explained_variance",
                "train_post_minus_out_of_sample_explained_variance",
                "train_post_minus_validation_explained_variance",
                "actor_gradient_variance",
                "actor_gradient_noise_ratio",
                "mean_gradient_cosine_vs_monte_carlo_reference",
                "reference_bootstrap_cosine_ci95",
            ],
            "normalization_control": (
                "Report both rollout-normalized GAE and raw GAE gradients on "
                "the same Actor, trajectories and game-group sampling; report MC "
                "reference with normalized and raw MC returns."
            ),
            "reference_gradient_uncertainty": (
                "Independent distinct-seed rollout; group gradients across "
                "disjoint games; bootstrap over reference groups reports cosine "
                "standard deviation and 95% interval."
            ),
            "interpretation_guard": (
                "Higher EV, lower gradient noise or lambda effects are mechanism "
                "diagnostics, not sufficient evidence of playing-strength gain "
                "or bootstrap-bias absence."
            ),
        },
        "evaluation": {
            "primary_endpoint": {
                "name": "direct_2v2_panel_vs_full_tuned_lambda095_control",
                "unit": "signed per-seat score per Test deal (12 seat-scores/block in test-blocks.csv)",
                "cohort": test_cohort,
                "protocol": (
                    "For each training replicate, evaluate candidate checkpoint "
                    "directly 2v2 against the same-replicate full_tuned_lambda095 "
                    "checkpoint on all 4096 fresh Test deals with balanced seating; "
                    "average matched-replicate block differences for the panel "
                    "estimate. Also report training-seed dispersion with "
                    "Student-t 95% CI (df=2)."
                ),
            },
            "validation_cohort": validation_cohort,
            "secondary_endpoints": [
                "2v2 vs native heuristic Teacher on the same fresh Test cohort",
                "2v2 vs Baseline v3 P0 on the same fresh Test cohort",
                "indirect vs-Teacher comparison to the legacy Baseline v3 panel "
                "(descriptive only because legacy resolved config differs)",
            ],
            "measurements": {
                "primary": "deal-paired 95% CI over the 4096 fixed Test deals",
                "training_seed": "across the 3 replicate seed means on fixed Test deals (Student-t df=2)",
                "equal_games": (
                    "All arms commit the same declared budget (135,168 total "
                    "learner games: 4,096 warmup + 131,072 PPO) and are evaluated "
                    "once at the end."
                ),
                "equal_gpu_time": (
                    "Measure Full-tuned lambda=0.95 wall time for the equal-games "
                    "run on the same runtime; run each arm until its accumulated "
                    "committed-training wall time reaches that target, record "
                    "actual games/iterations, and evaluate the last committed "
                    "checkpoint. Report equal-games and equal-time decisions "
                    "separately and never mix their estimates."
                ),
            },
            "acceptance_criteria": {
                "margin_definition": {
                    "non_inferiority_margin_delta": NON_INFERIORITY_MARGIN,
                    "units": "same signed per-seat score per deal scale as the primary endpoint",
                    "reason": "pre-registered practical margin; fixed before Test access",
                },
                "superiority": {
                    "criterion": (
                        "deal-paired 95% CI lower > 0 AND all three replicate "
                        "point estimates > 0 AND training-seed Student-t 95% CI "
                        "lower > 0"
                    ),
                    "otherwise": "if deal CI excludes 0 but seed t CI crosses 0, label deal-supported but training-seed-limited, not confirmed superiority",
                },
                "non_inferiority": {
                    "criterion": (
                        "deal-paired 95% CI lower > -delta AND training-seed "
                        "Student-t 95% CI lower > -delta"
                    ),
                    "meaning": "candidate is not demonstrably worse than the Full-tuned control by more than delta",
                },
                "regression_or_fallback": {
                    "criterion": (
                        "deal-paired 95% CI upper < 0 OR deal-paired 95% CI "
                        "lower <= -delta OR training-seed Student-t 95% CI "
                        "upper < 0"
                    ),
                    "action": "reject the variant and fall back to the Full-tuned lambda=0.95 control",
                },
                "safety_invalid_runs": [
                    "any nonfinite loss/gradient/diagnostic or checkpoint/history verification failure",
                    "validation split contamination in tuning or Test cohort reuse",
                    "training seed interval overlap between independent replicates or prior baselines",
                    "missing paired-row/paired-group fingerprints in frozen or gradient studies",
                ],
                "guard": (
                    "Mechanism metrics (EV, gradient variance/noise, lambda "
                    "interaction) never override strength acceptance criteria and "
                    "are never reported as standalone proof of playing strength or "
                    "of bootstrap-bias absence."
                ),
            },
            "training_seed_design": {
                "replicates": seed_audit["new_replicate_intervals"],
                "arms_within_replicate_share_interval": seed_audit[
                    "arms_within_replicate_share_interval"
                ],
                "shared_interval_rationale": seed_audit[
                    "shared_interval_rationale"
                ],
                "tuning_split": "validation only",
                "confirmation_split": "fresh test cohort",
                "seed_audit": seed_audit,
                "baseline_v3_test_cohort": {
                    "seeds_sha256": baseline_test["seeds_sha256"],
                    "seed_count": baseline_test["seed_count"],
                    "selection": baseline_test["selection"],
                    "audited_range": [100_000_000, 100_100_000],
                    "fresh_cohort_disjoint": True,
                },
            },
            "analysis": {
                "deal_paired_vs_training_seed": (
                    "Deal-paired CI quantifies Test-deal sampling uncertainty "
                    "for fixed trained checkpoints; training-seed t CI quantifies "
                    "replicate-training dispersion. Report both; do not treat "
                    "deal-paired CI as training-seed uncertainty."
                ),
                "blocks_export": (
                    "Export per-deal blocks for every arm and use mahjong-eval "
                    "analyze comparability checks; contrast estimates are linear "
                    "combinations of paired per-deal arm differences."
                ),
            },
        },
        "research_scope_exclusions": [
            "no new Critic architecture; current Full/Privileged comparison cannot isolate privileged information from capacity or architecture",
            "small-public matched control and History-privileged Critic are deferred",
            "no full PPO ablation, three-seed confirmation or scaled training is executed by this protocol artifact alone",
        ],
    }


def build_aac_protocol_manifest() -> dict[str, Any]:
    return copy.deepcopy(_build_manifest_cached())


def protocol_manifest_text() -> str:
    return json.dumps(build_aac_protocol_manifest(), indent=2, sort_keys=True) + "\n"
