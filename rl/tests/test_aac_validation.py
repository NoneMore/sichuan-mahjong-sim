"""Controlled AAC validation and frozen manifest checks."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mahjong_bc import TransformerConfig, build_policy, load_policy_checkpoint
from mahjong_rl import _optimize_runtime, run, training
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import TrainConfig
from mahjong_rl.recovery import Models
from mahjong_rl.validation import (
    _paired_summary,
    collect_fixed_rollout,
    gradient_quality_diagnostics,
    run_frozen_critic_validation,
    sha256_json,
    training_seed_interval,
    validate_compile_execution,
)

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
CRITIC = dict(critic_d_model=32, critic_layers=1, critic_heads=4, critic_ffn_hidden=64)


def test_frozen_aac_control_and_seed_audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import validate_aac

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("MAHJONG_REPO_ROOT", raising=False)
    path = validate_aac.REPO_ROOT / validate_aac.AAC_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    control = manifest["controls"]["full_tuned_primary_control"]
    settings = validate_aac._full_tuned_settings()
    assert sha256_json(settings.to_dict()) == control["resolved_config_sha256"]
    legacy = manifest["controls"]["baseline_v3_legacy"]
    assert control["budget"]["ppo_games"] == legacy["budget"]["ppo_games"]
    for arm in manifest["ablation"]["arms"].values():
        assert arm["resolved_config"] == (
            control["resolved_config"] | arm["overrides_from_full_tuned"]
        )

    audit = manifest["evaluation"]["training_seed_design"]["seed_audit"]
    iterations = settings.warmup_iterations + settings.ppo_iterations
    for replicate in audit["new_replicate_intervals"]:
        assert training_seed_interval(
            start=replicate["train_seed_start"],
            games=settings.games_per_iteration * iterations,
        ) == replicate["interval"]


def test_paired_uncertainty_clusters_seats_by_game():
    baseline = {(game, seat): 2.0 for game in ("a", "b") for seat in range(4)}
    candidate = {key: 1.0 if key[0] == "a" else 3.0 for key in baseline}
    # Duplicating the same observation across seats adds no independent deals.
    assert _paired_summary(candidate, baseline)["standard_error"] == pytest.approx(1)
    candidate.pop(("a", 1))
    with pytest.raises(ValueError, match="identical"):
        _paired_summary(candidate, baseline)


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
    train_rollout, train = collect_fixed_rollout(
        actor, config, split="train", seed_start=0, games=2
    )
    validation_rollout, validation = collect_fixed_rollout(
        actor, config, split="validation", seed_start=0, games=4
    )
    reference_rollout, reference = collect_fixed_rollout(
        actor, config, split="train", seed_start=100_000, games=5, include_hidden=False
    )
    assert len({m["sampling_seed"] for m in (train, validation, reference)}) == 3
    # Untrained policies often score zero for an entire small cohort. Give
    # every MC group a nonzero signal so the direction is defined.
    reference_rollout = replace(
        reference_rollout,
        trajectories=tuple(
            replace(t, terminal_reward=(-1.0, 1.0, -1.0, 1.0)[t.steps[0].behavior.key[1]])
            for t in reference_rollout.trajectories
        ),
    )
    variants = {
        "full": config,
        "privileged": replace(config, critic_architecture="privileged"),
    }
    with pytest.raises(ValueError, match="overlap"):
        run_frozen_critic_validation(
            actor, config, variants, train_rollout=train_rollout,
            validation_rollout=validation_rollout, reference_rollout=train_rollout,
        )
    rng_before = torch.get_rng_state()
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
    assert torch.equal(rng_before, torch.get_rng_state())
    assert result["paired_validation"]["privileged"]["games"] == 4
    fingerprints = set()
    for variant in result["variants"].values():
        gradient = variant["gradient_quality"]
        assert gradient["rows"] == result["data"]["validation"]["rows"]
        assert gradient["out_of_sample_explained_variance"] == (
            variant["validation"]["explained_variance"]
        )
        fingerprints.add(gradient["group_fingerprint"])
        for mode in ("normalized_mc", "raw_mc"):
            reference = gradient["reference"]["advantage_modes"][mode]
            for gae in ("normalized_gae", "raw_gae"):
                direction = reference["candidate_directions"][gae]
                assert direction["reference_bootstrap_cosine"]["resamples"] == 8
                assert -1 <= direction["mean_gradient_cosine"] <= 1
    assert len(fingerprints) == 1
    for name, value in original.items():
        assert torch.equal(value, actor.state_dict()[name])


def test_gradient_diagnostics_leave_training_state_untouched():
    config = _small_config()
    actor = build_policy(SMALL_V2, seed=31).eval()
    rollout, _ = collect_fixed_rollout(
        actor, config, split="validation", seed_start=0, games=2
    )
    models = Models.create(copy.deepcopy(actor), config)
    runtime = OptimizeRuntime(models, config)
    actor_before = {k: v.clone() for k, v in models.actor.state_dict().items()}
    critic_before = {k: v.clone() for k, v in models.critic.state_dict().items()}
    rng_before = torch.get_rng_state()
    batches, targets, _ = runtime._prepare_batches(rollout, 1, ppo=True)
    positions = training.gradient_probe_positions(targets.rows, seed=3, max_rows=16)
    gradient_quality_diagnostics(
        runtime, batches, targets, positions, reference=None, seed=3, bootstrap_samples=4
    )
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
        "privileged": replace(config, critic_architecture="privileged"),
        "privileged-large": replace(
            config, critic_architecture="privileged", critic_d_model=64, critic_layers=2
        ),
        "full-optimizer": config.with_overrides({
            "critic_optimizer": {"lr": 1e-4, "weight_decay": 0.05},
            "minibatch_size": 64,
        }),
    }
    result = run_frozen_critic_validation(
        actor, config, variants,
        train_rollout=train_rollout, validation_rollout=validation_rollout,
        gradient_max_rows=16,
    )
    results = result["variants"]
    assert results["privileged-large"]["critic_parameters"] > (
        results["privileged"]["critic_parameters"]
    )
    tuned = results["full-optimizer"]
    assert tuned["training_iterations"][0]["critic_lr"] == 1e-4
    assert tuned["validation"]["mse"] != results["full"]["validation"]["mse"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_privileged_stack_detects_compiler_bypass(tmp_path, monkeypatch):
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
        assert calls["actor_train"]["eager"] > 0
        assert "compiler_bypassed" in compiled["eager_reasons"]["actor_train"]
        with pytest.raises(RuntimeError, match="actor_train"):
            validate_compile_execution(diagnostics, "privileged", require_stack=True)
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


def test_stack_requires_observed_evaluation_and_warmup_paths():
    calls = {
        kind: {"compiled": 1, "eager": 0}
        for kind in ("actor_train", "actor_eval", "critic_train", "critic_eval")
    }
    diagnostics = {
        "phase": "warmup",
        "compile_execution": {
            "compiled_initialized": True, "calls": calls, "eager_reasons": {}
        },
    }
    calls["actor_eval"]["compiled"] = 0
    validate_compile_execution(diagnostics, "full")
    diagnostics["phase"] = "ppo"
    with pytest.raises(RuntimeError, match="actor_eval"):
        validate_compile_execution(diagnostics, "full")
    diagnostics["reference_kl"] = None
    validate_compile_execution(diagnostics, "full")
    calls["actor_eval"]["eager"] = 1
    with pytest.raises(RuntimeError, match="actor_eval"):
        validate_compile_execution(diagnostics, "full")
    diagnostics["phase"] = "warmup"
    calls["critic_eval"]["eager"] = 1
    with pytest.raises(RuntimeError, match="critic_eval"):
        validate_compile_execution(diagnostics, "full")
