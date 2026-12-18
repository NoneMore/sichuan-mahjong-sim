"""Tests for Phase 2B-1: Actor auxiliary belief supervision targets & pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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
from mahjong_bc.encoding_v2 import GLOBAL_FIELDS, PLAYER_FIELDS, TILE_FIELDS
from mahjong_rl import recovery, run, training
from mahjong_rl._optimize_batches import OptimizeBatches, permute_optimize_batch
from mahjong_rl.asymmetric import PrivilegedInputs, permute_privileged_suits
from mahjong_rl.belief import (
    BELIEF_TARGET_ARRAY_FIELDS,
    BeliefTargets,
    collate_belief_targets,
    permute_belief_targets,
)
from mahjong_rl.config import TrainConfig, TrainSettings
from mahjong_rl.encoding import V1Adapter, V2Adapter
from mahjong_rl.planning import build_plan
from mahjong_rl.rollout import LearnerSelector, collect

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
CRITIC = dict(critic_d_model=32, critic_layers=1, critic_heads=4, critic_ffn_hidden=64)

_OWN_HAND_COL = TILE_FIELDS["own_hand_count"]
_PUBLIC_VISIBLE_COL = TILE_FIELDS["public_visible_count"]
_CONCEALED_COL = PLAYER_FIELDS["concealed_count"]
_HAS_WON_COL = PLAYER_FIELDS["has_won"]
_STAGE_COL = GLOBAL_FIELDS["stage"]


def _inverse_perm(perm: tuple[int, int, int]) -> tuple[int, int, int]:
    inv = [0, 0, 0]
    for old_s, new_s in enumerate(perm):
        inv[new_s] = old_s
    return (inv[0], inv[1], inv[2])


def _compose_perm(
    first: tuple[int, int, int], second: tuple[int, int, int]
) -> tuple[int, int, int]:
    return (second[first[0]], second[first[1]], second[first[2]])


def _v1_checkpoint(path: Path, seed: int = 5) -> Path:
    model = build_policy(
        ModelConfig(state_hidden=(16,), scorer_hidden=(8,)), seed=seed
    ).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


def _collect_real_rollout(config: TrainConfig, actor: torch.nn.Module):
    streams = recovery.Streams.create(config)
    plan, _, _ = build_plan(
        config,
        "b" * 32,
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


@pytest.mark.parametrize("bad_value", ["yes", 1, 0, None, []])
def test_collect_belief_targets_config_validation(bad_value):
    with pytest.raises((ValueError, TypeError)):
        TrainSettings.from_dict({"collect_belief_targets": bad_value})


def test_collect_belief_targets_default_off_and_serialization():
    default = TrainSettings()
    assert default.collect_belief_targets is False
    default_dict = default.to_dict()
    assert "collect_belief_targets" not in default_dict

    enabled = TrainSettings.from_dict({"collect_belief_targets": True})
    assert enabled.collect_belief_targets is True
    enabled_dict = enabled.to_dict()
    assert enabled_dict["collect_belief_targets"] is True
    enabled_rt = TrainSettings.from_dict(enabled_dict)
    assert enabled_rt.collect_belief_targets is True
    assert enabled_rt.to_dict() == enabled_dict
    assert enabled.with_overrides({"collect_belief_targets": False}).to_dict() == default_dict
    assert default.with_overrides({"collect_belief_targets": True}).to_dict() == enabled_dict


def test_v1_rejects_collect_belief_targets(tmp_path: Path):
    ckpt = _v1_checkpoint(tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="collect_belief_targets"):
        run.train(
            ckpt,
            tmp_path / "v1-belief",
            config=TrainConfig(collect_belief_targets=True),
        )
    env = mahjong_eval.Env(encoding_version=1)
    decision = env.reset(0)
    belief = env.training_belief_targets()
    behavior = training.RolloutStep if hasattr(training, "RolloutStep") else None
    del behavior
    from mahjong_rl.encoding import Behavior

    with pytest.raises(ValueError, match="Encoding v1"):
        V1Adapter().extract_step(
            decision,
            Behavior(("g", 0, decision.decision_id), 1, 0, -0.1),
            trusted_native=True,
            belief_targets=belief,
        )


def test_belief_targets_validate_rejects_contract_violations():
    env = mahjong_eval.Env(encoding_version=2)
    env.reset(7)
    base = collate_belief_targets([env.training_belief_targets()])
    base.validate()

    # Construct a valid 1-row Turn batch with one legal waiter to perturb cleanly.
    waits = torch.zeros((1, 3, 27), dtype=torch.bool)
    waits[0, 0, 4] = True
    valid = BeliefTargets(
        opponent_hand_counts=torch.zeros((1, 3, 27), dtype=torch.uint8),
        opponent_active_mask=torch.tensor([[True, True, False]]),
        opponent_wait_mask=torch.tensor([[True, True, False]]),
        opponent_shape_tenpai=torch.tensor([[True, False, False]]),
        opponent_shape_waits=waits.clone(),
        opponent_legal_hu_ready=torch.tensor([[True, False, False]]),
        opponent_legal_hu_waits=waits.clone(),
        deal_in_danger_mask=torch.tensor([True]),
        tile_deal_in_danger=waits[0, 0].unsqueeze(0).clone(),
        tile_deal_in_count=waits[0, 0].to(torch.uint8).unsqueeze(0).clone(),
    )
    valid.validate()

    # Out-of-range hand count (> 4).
    bad_hand = valid.opponent_hand_counts.clone()
    bad_hand[0, 0, 0] = 5
    with pytest.raises(ValueError, match="0..=4"):
        replace(valid, opponent_hand_counts=bad_hand).validate()

    # Inactive opponent marked wait-valid.
    with pytest.raises(ValueError, match="inactive"):
        replace(
            valid, opponent_wait_mask=torch.tensor([[True, True, True]])
        ).validate()

    # Wait-masked opponent carrying tenpai=True.
    with pytest.raises(ValueError, match="wait-masked"):
        replace(
            valid, opponent_shape_tenpai=torch.tensor([[True, False, True]])
        ).validate()

    # Legal Hu wait not a subset of shape waits.
    extra_legal = waits.clone()
    extra_legal[0, 0, 10] = True
    with pytest.raises(ValueError, match="subset"):
        replace(valid, opponent_legal_hu_waits=extra_legal).validate()

    # Tenpai flag inconsistent with wait vector.
    with pytest.raises(ValueError, match="opponent_shape_tenpai"):
        replace(
            valid, opponent_shape_tenpai=torch.tensor([[False, False, False]])
        ).validate()

    # Deal-in count disagrees with legal waits.
    with pytest.raises(ValueError, match="tile_deal_in_count"):
        replace(
            valid, tile_deal_in_count=torch.zeros((1, 27), dtype=torch.uint8)
        ).validate()

    # Deal-in danger non-zero when deal_in_danger_mask is False.
    with pytest.raises(ValueError, match="tile_deal_in_count"):
        replace(valid, deal_in_danger_mask=torch.tensor([False])).validate()


@pytest.mark.parametrize("critic_arch", ["full", "privileged"])
def test_rollout_collection_temporal_alignment_seat_coverage_and_isolation(critic_arch):
    base_cfg = TrainConfig(
        run_seed=19,
        games_per_iteration=4,
        mode_weights=(100, 0, 0),
        concurrent_games=4,
        batch_size=16,
        critic_architecture=critic_arch,
        **CRITIC,
    )
    belief_cfg = replace(base_cfg, collect_belief_targets=True)
    actor = build_policy(SMALL_V2, seed=23).eval()

    control_rollout = _collect_real_rollout(base_cfg, actor)
    belief_rollout = _collect_real_rollout(belief_cfg, actor)

    control_rows = training.rollout_rows(control_rollout, 1)
    belief_rows = training.rollout_rows(belief_rollout, 1)
    assert len(control_rows) == len(belief_rows) > 0

    seen_seats = set()
    seen_stages = set()
    seen_shape_only = False
    seen_legal_hu = False
    for ctrl, step in zip(control_rows, belief_rows, strict=True):
        # Sampling behavior and visible inputs are bit-for-bit unaffected.
        assert ctrl.behavior == step.behavior
        assert ctrl.belief_targets is None
        assert isinstance(step.belief_targets, mahjong_eval.TrainingBeliefTargets)
        for field_name in BELIEF_TARGET_ARRAY_FIELDS:
            assert not getattr(step.belief_targets, field_name).flags.writeable

        seen_seats.add(step.behavior.key[1])
        seen_stages.add(step.stage)
        if critic_arch == "privileged":
            assert step.privileged is not None
            assert (
                step.belief_targets.opponent_hand_counts == step.privileged.hand_counts[1:]
            ).all()
        else:
            assert step.privileged is None

    assert seen_seats == {0, 1, 2, 3}
    assert {0, 1, 2}.issubset(seen_stages)

    # Batch-level contract, temporal alignment, and tile conservation checks.
    adapter = V2Adapter()
    batches = OptimizeBatches(belief_rows, belief_cfg, ppo=True, adapter=adapter)
    values = torch.zeros(len(belief_rows), dtype=torch.float32)
    targets = training.prepare_targets(belief_rollout, belief_rows, belief_cfg, values)
    batches.bind_targets(targets)

    all_pos = torch.arange(len(belief_rows))
    batch = batches.batch(all_pos, training=True)
    assert batch.policy is not None
    assert batch.policy.belief_targets is not None
    bt = batch.policy.belief_targets
    bt.validate()

    pub = batch.policy.inputs
    # Pre-action concealed hand counts match visible player token counts identically.
    assert torch.equal(
        bt.opponent_hand_counts.sum(dim=-1).to(torch.uint8),
        pub.players[:, 1:, _CONCEALED_COL],
    )
    # Active opponent mask matches visible has_won == 0 identically.
    assert torch.equal(
        bt.opponent_active_mask,
        pub.players[:, 1:, _HAS_WON_COL] == 0,
    )
    # Deal-in danger mask is True iff Turn stage (stage code 2).
    assert torch.equal(bt.deal_in_danger_mask, pub.global_features[:, _STAGE_COL] == 2)
    # Tile conservation: own hand + 3 opponents + public visible <= 4 per tile.
    total_accounted = (
        pub.tiles[:, :, _OWN_HAND_COL].to(torch.int16)
        + bt.opponent_hand_counts.sum(dim=1, dtype=torch.int16)
        + pub.tiles[:, :, _PUBLIC_VISIBLE_COL].to(torch.int16)
    )
    assert (total_accounted <= 4).all()
    if (bt.opponent_shape_tenpai & ~bt.opponent_legal_hu_ready).any():
        seen_shape_only = True
    if bt.opponent_legal_hu_ready.any():
        seen_legal_hu = True
    assert seen_legal_hu or seen_shape_only or bt.opponent_wait_mask.any()


@pytest.mark.parametrize(
    ("critic_arch", "packed", "permute_actor", "permute_critic"),
    [
        ("full", False, False, False),
        ("full", False, False, True),
        ("full", False, True, False),
        ("full", False, True, True),
        ("full", True, False, True),
        ("full", True, True, True),
        ("privileged", False, False, True),
        ("privileged", False, True, False),
        ("privileged", False, True, True),
        ("privileged", True, False, True),
        ("privileged", True, True, True),
    ],
)
def test_s3_suit_permutation_sync_with_actor_and_critic_modes(
    critic_arch, packed, permute_actor, permute_critic
):
    config = TrainConfig(
        run_seed=31,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        critic_architecture=critic_arch,
        collect_belief_targets=True,
        **CRITIC,
    )
    actor = build_policy(SMALL_V2, seed=37).eval()
    rollout = _collect_real_rollout(config, actor)
    rows = training.rollout_rows(rollout, 1)
    batches = OptimizeBatches(
        rows, config, ppo=True, adapter=V2Adapter(), packed=packed
    )
    targets = training.prepare_targets(
        rollout, rows, config, torch.zeros(len(rows), dtype=torch.float32)
    )
    batches.bind_targets(targets)

    positions = torch.arange(min(48, len(rows)))
    batch = batches.batch(positions, training=True)
    assert batch.policy is not None and batch.policy.belief_targets is not None
    orig_belief = batch.policy.belief_targets
    orig_belief.validate()

    for perm in SUIT_PERMUTATIONS:
        inv = _inverse_perm(perm)
        transformed = permute_optimize_batch(
            batch, perm, permute_actor=permute_actor, permute_critic=permute_critic
        )
        assert transformed.policy is not None
        assert transformed.policy.belief_targets is not None
        t_belief = transformed.policy.belief_targets
        t_belief.validate()

        if permute_actor:
            expected_belief = permute_belief_targets(orig_belief, perm)
            for name in (
                "opponent_hand_counts",
                "opponent_active_mask",
                "opponent_wait_mask",
                "opponent_shape_tenpai",
                "opponent_shape_waits",
                "opponent_legal_hu_ready",
                "opponent_legal_hu_waits",
                "deal_in_danger_mask",
                "tile_deal_in_danger",
                "tile_deal_in_count",
            ):
                assert torch.equal(getattr(t_belief, name), getattr(expected_belief, name))

            # Round-trip inverse permutation recovers original belief targets exactly.
            restored = permute_belief_targets(t_belief, inv)
            for name in (
                "opponent_hand_counts",
                "opponent_shape_waits",
                "opponent_legal_hu_waits",
                "tile_deal_in_danger",
                "tile_deal_in_count",
            ):
                assert torch.equal(getattr(restored, name), getattr(orig_belief, name))

            # Tile conservation still holds between permuted Actor inputs and permuted belief.
            t_pub = transformed.policy.inputs
            total_accounted = (
                t_pub.tiles[:, :, _OWN_HAND_COL].to(torch.int16)
                + t_belief.opponent_hand_counts.sum(dim=1, dtype=torch.int16)
                + t_pub.tiles[:, :, _PUBLIC_VISIBLE_COL].to(torch.int16)
            )
            assert (total_accounted <= 4).all()
            if critic_arch == "privileged" and permute_critic:
                assert isinstance(transformed.critic_inputs, PrivilegedInputs)
                assert torch.equal(
                    t_belief.opponent_hand_counts,
                    transformed.critic_inputs.hand_counts[:, 1:],
                )
        else:
            # Phase 2A Critic-only augmentation must leave Actor inputs AND belief targets untouched!
            assert transformed.policy is batch.policy
            assert t_belief is orig_belief
            if permute_critic and critic_arch == "privileged":
                assert isinstance(transformed.critic_inputs, PrivilegedInputs)
                assert isinstance(batch.critic_inputs, PrivilegedInputs)
                expected_priv = permute_privileged_suits(batch.critic_inputs, perm)
                assert torch.equal(
                    transformed.critic_inputs.hand_counts, expected_priv.hand_counts
                )
            elif permute_critic and critic_arch == "full":
                expected_pub = permute_suits_v2(batch.policy.inputs, perm)
                assert torch.equal(transformed.critic_inputs.tiles, expected_pub.tiles)


def test_s3_group_composition_law_on_belief_targets():
    config = TrainConfig(
        run_seed=41,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        collect_belief_targets=True,
        **CRITIC,
    )
    actor = build_policy(SMALL_V2, seed=43).eval()
    rollout = _collect_real_rollout(config, actor)
    rows = training.rollout_rows(rollout, 1)
    bt = collate_belief_targets([row.belief_targets for row in rows[:32]])
    bt.validate()

    assert permute_belief_targets(bt, (0, 1, 2)) is bt
    for p1 in SUIT_PERMUTATIONS:
        step1 = permute_belief_targets(bt, p1)
        for p2 in SUIT_PERMUTATIONS:
            composed = permute_belief_targets(bt, _compose_perm(p1, p2))
            sequential = permute_belief_targets(step1, p2)
            for name in (
                "opponent_hand_counts",
                "opponent_shape_waits",
                "opponent_legal_hu_waits",
                "tile_deal_in_danger",
                "tile_deal_in_count",
            ):
                assert torch.equal(getattr(composed, name), getattr(sequential, name))


@pytest.mark.parametrize(
    ("critic_arch", "aug_kwargs"),
    [
        ("full", {"critic_suit_augmentation": True}),
        ("privileged", {"critic_suit_augmentation": True}),
        ("privileged", {"actor_suit_augmentation": True}),
    ],
)
def test_end_to_end_train_resume_export_parity_with_belief_targets_enabled(
    tmp_path: Path, monkeypatch, critic_arch: str, aug_kwargs: dict
):
    base_cfg = TrainConfig(
        run_seed=7,
        games_per_iteration=2,
        mode_weights=(1, 0, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
        critic_architecture=critic_arch,
        **CRITIC,
        **aug_kwargs,
    )
    belief_cfg = replace(base_cfg, collect_belief_targets=True)

    ctrl_dir = tmp_path / f"ctrl-{critic_arch}"
    belief_dir = tmp_path / f"belief-{critic_arch}"

    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="d" * 32))
    run.train(None, ctrl_dir, config=base_cfg, model_config=SMALL_V2)

    # Run belief_dir across a split train(1) + resume(1) boundary.
    run.train(
        None,
        belief_dir,
        config=belief_cfg,
        model_config=SMALL_V2,
        iteration_limit=1,
    )
    resumed = run.resume(belief_dir)
    assert resumed["progress"]["version"] == 2
    assert run.verify_history(belief_dir)["verified_iterations"] == 2

    ctrl_commit = recovery.read_commit(ctrl_dir)
    belief_commit = recovery.read_commit(belief_dir)
    assert belief_commit["config"]["collect_belief_targets"] is True
    assert "collect_belief_targets" not in ctrl_commit["config"]

    # Phase 2B-1 does not modify PPO loss or Actor/Critic weights: exact parity.
    for group in ("actor", "critic", "reference"):
        for key, value in ctrl_commit["models"][group].items():
            torch.testing.assert_close(
                value, belief_commit["models"][group][key], rtol=0, atol=0
            )
    assert ctrl_commit["last_diagnostics"] == belief_commit["last_diagnostics"]

    # Exported policy checkpoint is a clean Actor-only policy unaffected by belief targets.
    ctrl_pt = tmp_path / f"ctrl-{critic_arch}.pt"
    belief_pt = tmp_path / f"belief-{critic_arch}.pt"
    run.export_policy(ctrl_dir, ctrl_pt)
    run.export_policy(belief_dir, belief_pt)
    loaded_ctrl = load_policy_checkpoint(ctrl_pt)
    loaded_belief = load_policy_checkpoint(belief_pt)
    assert set(loaded_ctrl.model.state_dict()) == set(loaded_belief.model.state_dict())
    for key, value in loaded_ctrl.model.state_dict().items():
        torch.testing.assert_close(
            value, loaded_belief.model.state_dict()[key], rtol=0, atol=0
        )
