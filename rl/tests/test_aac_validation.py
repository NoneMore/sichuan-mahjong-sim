"""Controlled AAC validation, frozen-Actor pairing, gradient diagnostics and protocol."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mahjong_bc import TransformerConfig, build_policy, load_policy_checkpoint
from mahjong_rl import _optimize_runtime, profiling, rollout, run, training
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import TrainConfig
from mahjong_rl.model import critic_values
from mahjong_rl.protocol import (
    PROTOCOL_MANIFEST,
    build_aac_protocol_manifest,
    protocol_manifest_text,
)
from mahjong_rl.recovery import Models, read_commit
from mahjong_rl.validation import (
    collect_fixed_rollout,
    config_with_overrides,
    gradient_quality_diagnostics,
    intervals_overlap,
    run_frozen_critic_validation,
    scan_split_seeds,
    training_seed_interval,
)

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
CRITIC = dict(critic_d_model=32, critic_layers=1, critic_heads=4, critic_ffn_hidden=64)


def test_protocol_manifest_is_checked_in_and_audits_baseline():
    assert PROTOCOL_MANIFEST.is_file()
    generated = protocol_manifest_text()
    assert PROTOCOL_MANIFEST.read_text(encoding="utf-8") == generated
    manifest = json.loads(generated)
    assert manifest["schema"] == "aac-validation-protocol"
    legacy = manifest["controls"]["baseline_v3_legacy"]
    assert legacy["raw_config"]["critic_optimizer"]["lr"] == 0.0005
    assert "weight_decay" not in legacy["raw_config"]["critic_optimizer"]
    assert legacy["resolved_config"]["critic_optimizer"]["weight_decay"] == 0.01
    assert legacy["resolved_config"]["critic_architecture"] == "full"
    assert legacy["resolved_config"]["amp"] is True
    assert legacy["resolved_config"]["packed_attention"] is True
    assert legacy["budget"]["ppo_games"] == 131072
    tuned = manifest["controls"]["full_tuned_primary_control"]
    resolved = tuned["resolved_config"]
    assert resolved["games_per_iteration"] == 512
    assert resolved["minibatch_size"] == 1024
    assert resolved["critic_optimizer"]["lr"] == 1e-4
    assert resolved["critic_optimizer"]["weight_decay"] == 0.05
    assert resolved["critic_architecture"] == "full"
    assert resolved["actor_gradient_probe_interval"] == 16
    arms = manifest["ablation"]["arms"]
    assert set(arms) == {
        "full_tuned_lambda095",
        "full_tuned_lambda100",
        "privileged_lambda095",
        "privileged_lambda100",
    }
    assert arms["full_tuned_lambda095"]["resolved_config"]["gae_lambda"] == 0.95
    assert arms["full_tuned_lambda095"]["resolved_config"]["critic_architecture"] == "full"
    assert arms["privileged_lambda100"]["resolved_config"]["gae_lambda"] == 1.0
    assert arms["privileged_lambda100"]["resolved_config"]["critic_architecture"] == "privileged"
    assert "aac_lambda_interaction" in manifest["ablation"]["contrasts"]
    evaluation = manifest["evaluation"]
    assert evaluation["validation_cohort"]["split"] == "validation"
    test_cohort = evaluation["primary_endpoint"]["cohort"]
    assert test_cohort["split"] == "test"
    assert test_cohort["seed_count"] == 4096
    baseline_test = evaluation["training_seed_design"]["baseline_v3_test_cohort"]
    assert test_cohort["seeds_sha256"] != baseline_test["seeds_sha256"]
    assert evaluation["training_seed_design"]["seed_audit"]["overlaps"] == []
    assert evaluation["acceptance_criteria"]["non_inferiority"]["criterion"]
    assert evaluation["acceptance_criteria"]["regression_or_fallback"]["criterion"]
    assert evaluation["acceptance_criteria"]["superiority"]["criterion"]


def test_training_seed_interval_audit_detects_overlap_and_split():
    first = training_seed_interval(start=0, games=4)
    second = training_seed_interval(start=0, games=4)
    third = training_seed_interval(start=1_000_000, games=4)
    assert intervals_overlap(first, second)
    assert not intervals_overlap(first, third)
    assert all(
        __import__("mahjong_eval").seed_split(seed) == "train"
        for seed in scan_split_seeds("train", start=0, count=4)
    )


def _small_config(**overrides):
    values = dict(
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=160,
        history_capacity=1,
        length_bucketing=True,
        **CRITIC,
    )
    values.update(overrides)
    return TrainConfig(**values)


def test_frozen_actor_critic_pairing_gradient_diagnostics_and_no_side_effects():
    actor = build_policy(SMALL_V2, seed=29).eval()
    original = {name: value.clone() for name, value in actor.state_dict().items()}
    config = _small_config()
    train_rollout, _ = collect_fixed_rollout(
        actor, config, split="train", seed_start=0, games=12, version=1
    )
    validation_rollout, _ = collect_fixed_rollout(
        actor, config, split="validation", seed_start=0, games=12, version=1
    )
    reference_rollout, _ = collect_fixed_rollout(
        actor, config, split="train", seed_start=100_000, games=12, version=1
    )
    variants = {
        "full": config,
        "privileged": config_with_overrides(
            config, {"critic_architecture": "privileged"}
        ),
    }
    result = run_frozen_critic_validation(
        actor,
        config,
        variants,
        train_rollout=train_rollout,
        validation_rollout=validation_rollout,
        reference_rollout=reference_rollout,
        iterations=1,
        gradient_groups=4,
        gradient_max_rows=32,
        reference_groups=4,
        reference_max_rows=32,
        bootstrap_samples=8,
    )
    assert result["actor_unchanged_across_variants"] is True
    assert result["pairing"]["validation_rows_identical"]
    assert result["pairing"]["train_rows_identical"]
    assert result["pairing"]["gradient_groups_identical"]
    assert result["variants"]["full"]["actor_grads_absent"]
    assert result["variants"]["full"]["actor_optimizer_steps"] == 0
    assert result["variants"]["full"]["actor_optimizer_empty"]
    assert result["variants"]["privileged"]["actor_grads_absent"]
    assert result["variants"]["full"]["critic_parameters"] != result["variants"][
        "privileged"
    ]["critic_parameters"]
    assert "privileged" in result["paired_validation"]
    pair = result["paired_validation"]["privileged"]
    assert pair["trajectories"] > 0
    assert pair["standard_error"] is not None
    for label in variants:
        gradient = result["variants"][label]["gradient_quality"]
        assert gradient["group_fingerprint"] is not None
        assert "normalized_gae" in gradient["gradient"]
        assert "raw_gae" in gradient["gradient"]
        assert gradient["gradient"]["normalized_gae"]["actor_gradient_groups"] == 4
        reference = gradient["reference"]
        assert reference["groups"] == 4
        direction = reference["advantage_modes"]["normalized_mc"][
            "candidate_directions"
        ]["normalized_gae"]
        if reference["advantage_modes"]["normalized_mc"]["group_statistics"][
            "actor_gradient_mean_norm_sq"
        ] > 0:
            assert direction["reference_bootstrap_cosine"] is not None
            assert direction["mean_gradient_cosine"] is not None
        assert "explained_variance" in gradient
    for name, value in original.items():
        assert torch.equal(value, actor.state_dict()[name])

    # Direct diagnostic call must leave model, optimizer, grad and RNG state intact.
    models = Models.create(copy.deepcopy(actor), config)
    runtime = OptimizeRuntime(models, config)
    actor_before = {k: v.clone() for k, v in models.actor.state_dict().items()}
    critic_before = {k: v.clone() for k, v in models.critic.state_dict().items()}
    rng_before = torch.get_rng_state()
    diagnostics = gradient_quality_diagnostics(
        runtime,
        train_rollout,
        reference_rollout=reference_rollout,
        validation_rollout=validation_rollout,
        seed=3,
        groups=4,
        max_rows=32,
        reference_groups=4,
        reference_max_rows=32,
        bootstrap_samples=4,
    )
    assert diagnostics["group_fingerprint"] is not None
    assert diagnostics["reference"]["advantage_modes"]["normalized_mc"][
        "group_statistics"
    ]["actor_gradient_groups"] == 4
    assert torch.equal(rng_before, torch.get_rng_state())
    for key, value in actor_before.items():
        assert torch.equal(value, models.actor.state_dict()[key])
    for key, value in critic_before.items():
        assert torch.equal(value, models.critic.state_dict()[key])
    assert all(parameter.grad is None for parameter in models.actor.parameters())
    assert all(parameter.grad is None for parameter in models.critic.parameters())
    assert not models.actor_optimizer.state
    assert not models.critic_optimizer.state


def test_frozen_validation_supports_capacity_and_optimizer_probes():
    actor = build_policy(SMALL_V2, seed=31).eval()
    config = _small_config()
    train_rollout, _ = collect_fixed_rollout(
        actor, config, split="train", seed_start=0, games=2, version=1
    )
    validation_rollout, _ = collect_fixed_rollout(
        actor, config, split="validation", seed_start=0, games=2, version=1
    )
    variants = {
        "full": config,
        "privileged": config_with_overrides(
            config, {"critic_architecture": "privileged"}
        ),
        "privileged-large": config_with_overrides(
            config,
            {
                "critic_architecture": "privileged",
                "critic_d_model": 64,
                "critic_layers": 2,
                "critic_ffn_hidden": 128,
            },
        ),
        "full-optimizer": config_with_overrides(
            config,
            {
                "critic_optimizer": {"lr": 1e-4, "weight_decay": 0.05},
                "minibatch_size": 64,
            },
        ),
    }
    result = run_frozen_critic_validation(
        actor,
        config,
        variants,
        train_rollout=train_rollout,
        validation_rollout=validation_rollout,
        iterations=1,
        gradient_groups=2,
        gradient_max_rows=16,
        bootstrap_samples=2,
    )
    assert result["actor_unchanged_across_variants"]
    assert result["variants"]["privileged-large"]["critic_parameters"] > result[
        "variants"
    ]["privileged"]["critic_parameters"]
    optimizer = result["variants"]["full-optimizer"]["critic_optimizer"]
    assert optimizer["lr"] == 1e-4
    assert optimizer["weight_decay"] == 0.05
    assert result["variants"]["full-optimizer"]["validation"]["rows"] == result[
        "variants"
    ]["full"]["validation"]["rows"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_privileged_combined_stack_records_compiled_actor_path(tmp_path, monkeypatch):
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        monkeypatch.setattr(
            _optimize_runtime, "can_use_inductor", lambda _device: True
        )
        monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
        config = TrainConfig(
            device="cuda:0",
            games_per_iteration=2,
            mode_weights=(100, 0, 0),
            concurrent_games=2,
            batch_size=8,
            epochs=1,
            minibatch_size=16,
            warmup_iterations=1,
            ppo_iterations=1,
            history_capacity=1,
            amp=True,
            length_bucketing=True,
            cuda_graphs=True,
            packed_attention=True,
            torch_compile=True,
            actor_gradient_probe_interval=1,
            critic_architecture="privileged",
            **CRITIC,
        )
        run_dir = tmp_path / "stack"
        run.train(None, run_dir, config=config, model_config=SMALL_V2, iteration_limit=1)
        result = run.resume(run_dir, iteration_limit=1)
        diagnostics = result["last_diagnostics"]
        compiled = diagnostics["compile_execution"]
        assert compiled["compiled_initialized"] is True
        assert compiled["privileged_critic_eager"] is True
        calls = compiled["calls"]
        assert calls["actor_train"]["compiled"] > 0
        assert calls["actor_train"]["eager"] == 0
        assert calls["actor_eval"]["eager"] == 0
        assert calls["critic_train"]["compiled"] == 0
        assert calls["critic_train"]["eager"] > 0
        assert compiled["eager_reasons"]["critic_train"] == {
            "compiled_function_unavailable": calls["critic_train"]["eager"]
        }
        assert run.verify_history(run_dir)["verified_iterations"] == 2
        export_path = tmp_path / "actor.pt"
        run.export_policy(run_dir, export_path)
        loaded = load_policy_checkpoint(export_path)
        assert loaded.role == "policy"
        assert loaded.encoding_version == 2
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def test_production_stack_validator_rejects_silent_actor_fallback(tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "validate_aac.py"
    spec = importlib.util.spec_from_file_location("validate_aac_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    good = {
        "compiled_initialized": True,
        "privileged_critic_eager": True,
        "calls": {
            "actor_train": {"compiled": 2, "eager": 0},
            "actor_eval": {"compiled": 2, "eager": 0},
            "critic_train": {"compiled": 0, "eager": 3},
            "critic_eval": {"compiled": 0, "eager": 3},
        },
        "eager_reasons": {
            "critic_train": {"compiled_function_unavailable": 3}
        },
    }
    assert (
        module._validate_actor_compile_path(
            {"compile_execution": good}, "privileged"
        )
        is good
    )
    fallback = copy.deepcopy(good)
    fallback["calls"]["actor_train"]["eager"] = 1
    fallback["eager_reasons"]["actor_train"] = {"uncompiled_input": 1}
    with pytest.raises(RuntimeError, match="silently fell back"):
        module._validate_actor_compile_path(
            {"compile_execution": fallback}, "privileged"
        )
    missing = copy.deepcopy(good)
    missing["compiled_initialized"] = False
    with pytest.raises(RuntimeError, match="initialized eagerly"):
        module._validate_actor_compile_path(
            {"compile_execution": missing}, "privileged"
        )
