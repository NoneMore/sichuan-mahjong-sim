"""Tests for Phase 2A: independent Actor/Critic suit augmentation (Critic-only)."""

from __future__ import annotations

from pathlib import Path

import mahjong_eval
import pytest
import torch
from mahjong_bc import (
    ROLE_POLICY,
    SUIT_PERMUTATIONS,
    ModelConfig,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    permute_suits_v2,
    save_checkpoint,
)
from mahjong_rl import recovery, run, training
from mahjong_rl._optimize_batches import OptimizeBatches, permute_optimize_batch
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.asymmetric import PrivilegedInputs, permute_privileged_suits
from mahjong_rl.config import TrainConfig, TrainSettings
from mahjong_rl.encoding import V2Adapter
from mahjong_rl.planning import build_plan
from mahjong_rl.rollout import LearnerSelector, collect

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
CRITIC = dict(critic_d_model=32, critic_layers=1, critic_heads=4, critic_ffn_hidden=64)


def _v2_checkpoint(path: Path, seed: int = 11) -> Path:
    model = build_policy(SMALL_V2, seed=seed).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


def _v1_checkpoint(path: Path, seed: int = 5) -> Path:
    model = build_policy(
        ModelConfig(state_hidden=(16,), scorer_hidden=(8,)), seed=seed
    ).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


def _inverse_perm(perm: tuple[int, int, int]) -> tuple[int, int, int]:
    inv = [0, 0, 0]
    for old_s, new_s in enumerate(perm):
        inv[new_s] = old_s
    return (inv[0], inv[1], inv[2])


def _collect_real_rollout(config: TrainConfig, actor: torch.nn.Module):
    streams = recovery.Streams.create(config)
    plan, _, _ = build_plan(
        config,
        "a" * 32,
        1,
        config.train_seed_start,
        {"4N": 0, "2N2P": 0, "2N2T": 0},
        (),
        streams.plan,
    )
    learner = LearnerSelector(
        actor,
        torch.device(config.device),
        streams.sample,
        1,
    )
    rollout, _ = collect(plan, learner, {}, config, "ppo", None)
    return rollout


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("actor_suit_augmentation", "yes"),
        ("actor_suit_augmentation", 1),
        ("critic_suit_augmentation", "no"),
        ("critic_suit_augmentation", 0),
    ],
)
def test_suit_augmentation_flag_validation(key, value):
    with pytest.raises((ValueError, TypeError)):
        TrainSettings.from_dict({key: value})


def test_suit_augmentation_config_compatibility_and_round_trip():
    # Default omits all suit augmentation keys (preserves legacy hashes).
    default_cfg = TrainSettings()
    assert default_cfg.suit_augmentation is False
    assert default_cfg.actor_suit_augmentation is False
    assert default_cfg.critic_suit_augmentation is False
    default_dict = default_cfg.to_dict()
    for key in (
        "suit_augmentation",
        "actor_suit_augmentation",
        "critic_suit_augmentation",
    ):
        assert key not in default_dict

    # Legacy suit_augmentation=True enables both and preserves legacy serialization.
    legacy = TrainSettings.from_dict({"suit_augmentation": True})
    assert legacy.suit_augmentation is True
    assert legacy.actor_suit_augmentation is True
    assert legacy.critic_suit_augmentation is True
    legacy_dict = legacy.to_dict()
    assert legacy_dict["suit_augmentation"] is True
    assert "actor_suit_augmentation" not in legacy_dict
    assert "critic_suit_augmentation" not in legacy_dict
    legacy_rt = TrainSettings.from_dict(legacy_dict)
    assert legacy_rt.suit_augmentation is True
    assert legacy_rt.actor_suit_augmentation is True
    assert legacy_rt.critic_suit_augmentation is True
    assert legacy_rt.to_dict() == legacy_dict

    # Explicit both equals legacy suit_augmentation=True.
    both_explicit = TrainSettings.from_dict(
        {"actor_suit_augmentation": True, "critic_suit_augmentation": True}
    )
    assert both_explicit == legacy
    assert both_explicit.to_dict() == legacy_dict

    # Critic-only mode.
    critic_only = TrainSettings.from_dict({"critic_suit_augmentation": True})
    assert critic_only.suit_augmentation is False
    assert critic_only.actor_suit_augmentation is False
    assert critic_only.critic_suit_augmentation is True
    critic_dict = critic_only.to_dict()
    assert critic_dict["critic_suit_augmentation"] is True
    assert "suit_augmentation" not in critic_dict
    assert "actor_suit_augmentation" not in critic_dict
    critic_rt = TrainSettings.from_dict(critic_dict)
    assert critic_rt.suit_augmentation is False
    assert critic_rt.actor_suit_augmentation is False
    assert critic_rt.critic_suit_augmentation is True
    assert critic_rt.to_dict() == critic_dict

    # Actor-only mode.
    actor_only = TrainSettings.from_dict({"actor_suit_augmentation": True})
    assert actor_only.suit_augmentation is False
    assert actor_only.actor_suit_augmentation is True
    assert actor_only.critic_suit_augmentation is False
    actor_dict = actor_only.to_dict()
    assert actor_dict["actor_suit_augmentation"] is True
    assert "suit_augmentation" not in actor_dict
    assert "critic_suit_augmentation" not in actor_dict
    actor_rt = TrainSettings.from_dict(actor_dict)
    assert actor_rt.suit_augmentation is False
    assert actor_rt.actor_suit_augmentation is True
    assert actor_rt.critic_suit_augmentation is False
    assert actor_rt.to_dict() == actor_dict

    # Explicit override beats legacy suit_augmentation flag.
    overridden = TrainSettings.from_dict(
        {"suit_augmentation": True, "actor_suit_augmentation": False}
    )
    assert overridden == critic_only

    # with_overrides transitions cleanly across modes.
    assert legacy.with_overrides({"actor_suit_augmentation": False}).to_dict() == critic_dict
    assert legacy.with_overrides({"critic_suit_augmentation": False}).to_dict() == actor_dict
    assert legacy.with_overrides({"suit_augmentation": False}).to_dict() == default_dict
    assert critic_only.with_overrides({"critic_suit_augmentation": False}).to_dict() == default_dict
    assert critic_only.with_overrides({"actor_suit_augmentation": True}).to_dict() == legacy_dict


def test_v1_rejects_independent_suit_augmentation_options(tmp_path):
    ckpt = _v1_checkpoint(tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="critic_suit_augmentation"):
        run.train(
            ckpt,
            tmp_path / "r-critic",
            config=TrainConfig(critic_suit_augmentation=True),
        )
    with pytest.raises(ValueError, match="actor_suit_augmentation"):
        run.train(
            ckpt,
            tmp_path / "r-actor",
            config=TrainConfig(actor_suit_augmentation=True),
        )


@pytest.mark.parametrize(
    ("critic_arch", "packed", "ppo"),
    [
        ("full", False, True),
        ("full", True, True),
        ("privileged", False, True),
        ("privileged", True, True),
        ("full", False, False),
        ("privileged", False, False),
    ],
)
def test_permute_optimize_batch_critic_only_consistency_and_isolation(
    critic_arch, packed, ppo
):
    config = TrainConfig(
        run_seed=13,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        critic_architecture=critic_arch,
        **CRITIC,
    )
    actor = build_policy(SMALL_V2, seed=17).eval()
    rollout = _collect_real_rollout(config, actor)
    rows = training.rollout_rows(rollout, 1)
    adapter = V2Adapter()
    batches = OptimizeBatches(
        rows, config, ppo=ppo, adapter=adapter, packed=packed
    )
    values = torch.zeros(len(rows), dtype=torch.float32)
    targets = training.prepare_targets(rollout, rows, config, values)
    batches.bind_targets(targets)

    positions = torch.arange(min(32, len(rows)))
    batch = batches.batch(positions, training=True)

    # Snapshot original Actor and Critic tensors to verify zero in-place mutation.
    orig_policy_snapshot = (
        {
            "tiles": batch.policy.inputs.tiles.clone(),
            "players": batch.policy.inputs.players.clone(),
            "player_scores": batch.policy.inputs.player_scores.clone(),
            "global_features": batch.policy.inputs.global_features.clone(),
            "history": batch.policy.inputs.history.clone(),
            "candidates": batch.policy.inputs.candidates.clone(),
            "selected": batch.policy.selected.clone(),
            "old_logs": batch.policy.old_logs.clone(),
            "advantages": batch.policy.advantages.clone(),
        }
        if batch.policy is not None
        else None
    )
    orig_targets = batch.critic_targets.clone()
    assert orig_targets is not None

    for perm in SUIT_PERMUTATIONS:
        inv = _inverse_perm(perm)
        critic_only = permute_optimize_batch(
            batch, perm, permute_actor=False, permute_critic=True
        )
        assert critic_only.critic_targets is batch.critic_targets
        assert torch.equal(critic_only.critic_targets, orig_targets)

        # Actor inputs, selected, old_logs, advantages remain completely untouched.
        if batch.policy is not None:
            assert critic_only.policy is batch.policy
            assert orig_policy_snapshot is not None
            for field in (
                "tiles",
                "players",
                "player_scores",
                "global_features",
                "history",
                "candidates",
            ):
                assert torch.equal(
                    getattr(critic_only.policy.inputs, field),
                    orig_policy_snapshot[field],
                )
            assert torch.equal(critic_only.policy.selected, orig_policy_snapshot["selected"])
            assert torch.equal(critic_only.policy.old_logs, orig_policy_snapshot["old_logs"])
            assert torch.equal(
                critic_only.policy.advantages, orig_policy_snapshot["advantages"]
            )
            assert not isinstance(critic_only.policy.inputs, PrivilegedInputs)

        # Critic inputs match S3 permutation primitives and invert cleanly.
        if critic_arch == "privileged":
            assert isinstance(critic_only.critic_inputs, PrivilegedInputs)
            assert isinstance(batch.critic_inputs, PrivilegedInputs)
            critic_only.critic_inputs.validate()
            expected_priv = permute_privileged_suits(batch.critic_inputs, perm)
            for field in (
                "tiles",
                "players",
                "player_scores",
                "global_features",
                "hand_counts",
                "pass_locks",
                "exchanges",
                "exchange_complete",
            ):
                assert torch.equal(
                    getattr(critic_only.critic_inputs, field),
                    getattr(expected_priv, field),
                )
            if batch.policy is not None:
                expected_pub = permute_suits_v2(batch.policy.inputs, perm)
                for field in ("tiles", "players", "player_scores", "global_features"):
                    assert torch.equal(
                        getattr(critic_only.critic_inputs, field),
                        getattr(expected_pub, field),
                    )
            restored = permute_privileged_suits(critic_only.critic_inputs, inv)
            for field in (
                "tiles",
                "players",
                "global_features",
                "hand_counts",
                "exchanges",
            ):
                assert torch.equal(
                    getattr(restored, field), getattr(batch.critic_inputs, field)
                )
        else:
            expected_v2 = permute_suits_v2(batch.critic_inputs, perm)
            for field in (
                "tiles",
                "players",
                "player_scores",
                "global_features",
                "history",
                "candidates",
            ):
                assert torch.equal(
                    getattr(critic_only.critic_inputs, field),
                    getattr(expected_v2, field),
                )
            restored = permute_suits_v2(critic_only.critic_inputs, inv)
            for field in ("tiles", "players", "global_features", "history", "candidates"):
                assert torch.equal(
                    getattr(restored, field), getattr(batch.critic_inputs, field)
                )

        # Actor-only keeps Critic untouched.
        if batch.policy is not None:
            actor_only = permute_optimize_batch(
                batch, perm, permute_actor=True, permute_critic=False
            )
            assert actor_only.critic_inputs is batch.critic_inputs
            expected_actor = permute_suits_v2(batch.policy.inputs, perm)
            assert torch.equal(actor_only.policy.inputs.tiles, expected_actor.tiles)

            both = permute_optimize_batch(
                batch, perm, permute_actor=True, permute_critic=True
            )
            assert torch.equal(both.policy.inputs.tiles, expected_actor.tiles)
            if critic_arch == "full":
                assert both.critic_inputs is both.policy.inputs


@pytest.mark.parametrize("critic_arch", ("full", "privileged"))
def test_critic_only_keeps_actor_inputs_ref_logs_and_gae_unchanged(
    critic_arch, monkeypatch
):
    base_kwargs = dict(
        run_seed=29,
        games_per_iteration=4,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=2,
        minibatch_size=32,
        kl_coef=0.02,
        critic_architecture=critic_arch,
        **CRITIC,
    )
    ctrl_cfg = TrainConfig(**base_kwargs)
    caug_cfg = TrainConfig(**base_kwargs, critic_suit_augmentation=True)

    actor_ctrl = build_policy(SMALL_V2, seed=31).eval()
    actor_caug = build_policy(SMALL_V2, seed=31).eval()
    rollout = _collect_real_rollout(ctrl_cfg, actor_ctrl)

    models_ctrl = recovery.Models.create(actor_ctrl, ctrl_cfg)
    models_caug = recovery.Models.create(actor_caug, caug_cfg)
    opt_ctrl = OptimizeRuntime(models_ctrl, ctrl_cfg)
    opt_caug = OptimizeRuntime(models_caug, caug_cfg)

    # Verify pre-update Critic values, GAE advantages/returns, and OOS EV match
    # identically before the Critic weights diverge.
    b_ctrl, t_ctrl, v_ctrl = opt_ctrl._prepare_batches(rollout, 1, ppo=True)
    b_caug, t_caug, v_caug = opt_caug._prepare_batches(rollout, 1, ppo=True)
    assert torch.equal(v_ctrl, v_caug)
    assert torch.equal(t_ctrl.old_logs, t_caug.old_logs)
    assert torch.equal(t_ctrl.advantages, t_caug.advantages)
    assert torch.equal(t_ctrl.returns, t_caug.returns)
    assert torch.equal(t_ctrl.mc, t_caug.mc)

    # Spy on reference precomputation, Actor inputs, and Critic inputs during optimize.
    precompute_calls = []
    orig_precompute = opt_caug._precompute_reference_logs

    def spy_precompute(batches):
        precompute_calls.append(True)
        return orig_precompute(batches)

    actor_seen = []
    critic_changed = []
    orig_batch = OptimizeBatches.batch
    last_unpermuted = {}

    def spy_batch(self, positions, *, training):
        out = orig_batch(self, positions, training=training)
        if training:
            last_unpermuted["policy"] = out.policy
            last_unpermuted["critic_tiles"] = out.critic_inputs.tiles.clone()
        return out

    orig_actor_loss = opt_caug._actor_loss

    def spy_actor_loss(policy, checks, entropy_coef, section):
        unperm = last_unpermuted["policy"]
        assert policy is unperm
        assert policy.reference_logs is not None
        actor_seen.append(True)
        return orig_actor_loss(policy, checks, entropy_coef, section)

    orig_critic_loss = opt_caug._critic_loss

    def spy_critic_loss(critic_inputs, targets, checks):
        critic_changed.append(
            not torch.equal(critic_inputs.tiles, last_unpermuted["critic_tiles"])
        )
        return orig_critic_loss(critic_inputs, targets, checks)

    monkeypatch.setattr(opt_caug, "_precompute_reference_logs", spy_precompute)
    monkeypatch.setattr(OptimizeBatches, "batch", spy_batch)
    monkeypatch.setattr(opt_caug, "_actor_loss", spy_actor_loss)
    monkeypatch.setattr(opt_caug, "_critic_loss", spy_critic_loss)

    shuffle = torch.Generator(device="cpu").manual_seed(1234)
    metrics = opt_caug.optimize(rollout, 1, shuffle, ppo_step=0)
    assert precompute_calls == [True]
    assert len(actor_seen) > 0
    assert any(critic_changed), "expected at least one non-identity Critic permutation"
    assert metrics["out_of_sample_explained_variance"] == pytest.approx(
        training.explained_variance(v_ctrl, t_ctrl.mc)
    )


@pytest.mark.parametrize("critic_arch", ("full", "privileged"))
def test_critic_only_suit_aug_train_resume_and_export(tmp_path, critic_arch):
    ckpt = _v2_checkpoint(tmp_path / "init.pt")
    config = TrainConfig(
        run_seed=21,
        train_seed_start=0,
        games_per_iteration=4,
        mode_weights=(50, 50, 0),
        concurrent_games=2,
        batch_size=8,
        warmup_iterations=1,
        ppo_iterations=3,
        epochs=2,
        minibatch_size=64,
        history_capacity=2,
        publication_interval=1,
        critic_architecture=critic_arch,
        kl_coef=0.02 if critic_arch == "full" else 0.0,
        actor_gradient_probe_interval=1,
        critic_suit_augmentation=True,
        **CRITIC,
    )

    full_dir = tmp_path / f"full-{critic_arch}"
    full_result = run.train(ckpt, full_dir, config=config)

    split_dir = tmp_path / f"split-{critic_arch}"
    run.train(ckpt, split_dir, config=config, iteration_limit=2)
    split_result = run.resume(split_dir)

    assert split_result["last_diagnostics"] == full_result["last_diagnostics"]
    assert "actor_gradient_variance" in split_result["last_diagnostics"]
    assert "out_of_sample_explained_variance" in split_result["last_diagnostics"]

    full_commit = recovery.read_commit(full_dir)
    split_commit = recovery.read_commit(split_dir)
    assert split_commit["config"]["critic_suit_augmentation"] is True
    assert "suit_augmentation" not in split_commit["config"]
    assert "actor_suit_augmentation" not in split_commit["config"]

    for role in ("actor", "critic"):
        for name, tensor in full_commit["models"][role].items():
            assert torch.equal(tensor, split_commit["models"][role][name])

    verified = run.verify_history(split_dir)
    assert verified["verified_iterations"] == 4

    # Exported policy runs through standard inference path with no hidden inputs.
    exported = tmp_path / f"exported-{critic_arch}.pt"
    run.export_policy(split_dir, exported)
    loaded = load_policy_checkpoint(exported)
    env = mahjong_eval.Env(encoding_version=2)
    decision = env.reset(2)
    assert not isinstance(decision, mahjong_eval.Terminal)
    inputs = V2Adapter().pad_decisions([decision])
    with torch.no_grad():
        logits = loaded.model(inputs)
    assert logits.shape == (1, decision.candidate_count)
    assert torch.isfinite(logits).all()


def test_legacy_suit_augmentation_commit_resume_compatibility(tmp_path):
    ckpt = _v2_checkpoint(tmp_path / "init.pt")
    config = TrainConfig(
        run_seed=37,
        games_per_iteration=4,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=1,
        minibatch_size=64,
        suit_augmentation=True,
        **CRITIC,
    )
    run_dir = tmp_path / "legacy-suit-aug"
    run.train(ckpt, run_dir, config=config, iteration_limit=1)
    commit = recovery.read_commit(run_dir)
    assert commit["config"]["suit_augmentation"] is True
    assert "actor_suit_augmentation" not in commit["config"]
    assert "critic_suit_augmentation" not in commit["config"]

    resumed = run.resume(run_dir)
    assert resumed["progress"]["ppo"] == 2
