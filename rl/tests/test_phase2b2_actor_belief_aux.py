"""Tests for Phase 2B-2: Actor Belief Auxiliary Heads."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mahjong_bc import (
    ROLE_POLICY,
    SUIT_PERMUTATIONS,
    ModelConfig,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    save_checkpoint,
)
from mahjong_bc.encoding_v2 import (
    TILE_TOKEN_COUNT,
    permute_suits_v2,
    suit_permutation_tables,
)
from mahjong_bc.transformer import STATIC_TOKEN_COUNT, MahjongTransformerPolicy
from mahjong_rl import recovery, run, training
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.belief import BeliefTargets, permute_belief_targets
from mahjong_rl.belief_aux import (
    ActorBeliefAuxHeads,
    BeliefAuxEvalAccumulator,
    belief_aux_loss,
    belief_aux_outputs,
    belief_aux_task_losses,
)
from mahjong_rl.config import AdamWConfig, TrainConfig, TrainSettings
from mahjong_rl.encoding import V2Adapter
from mahjong_rl.model import FiniteChecks
from mahjong_rl.planning import build_plan
from mahjong_rl.rollout import LearnerSelector, collect
from mahjong_rl.validation import sha256_json

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
CRITIC = dict(critic_d_model=32, critic_layers=1, critic_heads=4, critic_ffn_hidden=64)


def _v1_checkpoint(path: Path, seed: int = 5) -> Path:
    model = build_policy(
        ModelConfig(state_hidden=(16,), scorer_hidden=(8,)), seed=seed
    ).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


def _collect_real_rollout(config: TrainConfig, actor: MahjongTransformerPolicy):
    streams = recovery.Streams.create(config)
    plan, _, _ = build_plan(
        config,
        "c" * 32,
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


def _synthetic_belief_targets(batch: int = 4, device: str = "cpu") -> BeliefTargets:
    gen = torch.Generator().manual_seed(123)
    hand = torch.randint(0, 5, (batch, 3, TILE_TOKEN_COUNT), generator=gen, dtype=torch.uint8)
    active = torch.tensor(
        [[True, True, False], [True, False, True], [True, True, True], [False, True, True]],
        dtype=torch.bool,
    )[:batch]
    wait = active.clone()
    if batch >= 1:
        wait[0, 1] = False
    shape_waits = torch.zeros((batch, 3, TILE_TOKEN_COUNT), dtype=torch.bool)
    legal_waits = torch.zeros((batch, 3, TILE_TOKEN_COUNT), dtype=torch.bool)
    if batch >= 1:
        shape_waits[0, 0, 3] = True
        legal_waits[0, 0, 3] = True
    if batch >= 2:
        shape_waits[1, 0, 10] = True
        # Missing-suit / pass-locked: shape tenpai without legal Hu.
    if batch >= 3:
        shape_waits[2, 2, 20] = True
        legal_waits[2, 2, 20] = True
    shape_tenpai = shape_waits.any(dim=-1)
    legal_ready = legal_waits.any(dim=-1)
    danger_mask = torch.tensor([True, False, True, False], dtype=torch.bool)[:batch]
    deal_count = torch.where(
        danger_mask[:, None],
        legal_waits.sum(dim=1, dtype=torch.uint8),
        torch.zeros((batch, TILE_TOKEN_COUNT), dtype=torch.uint8),
    )
    bt = BeliefTargets(
        opponent_hand_counts=hand,
        opponent_active_mask=active,
        opponent_wait_mask=wait,
        opponent_shape_tenpai=shape_tenpai,
        opponent_shape_waits=shape_waits,
        opponent_legal_hu_ready=legal_ready,
        opponent_legal_hu_waits=legal_waits,
        deal_in_danger_mask=danger_mask,
        tile_deal_in_danger=deal_count > 0,
        tile_deal_in_count=deal_count,
    ).to(device)
    bt.validate()
    return bt


def test_config_defaults_validation_and_legacy_digest():
    default = TrainSettings()
    assert default.belief_aux_hand_coef == 0.0
    assert default.belief_aux_tenpai_coef == 0.0
    assert default.belief_aux_danger_coef == 0.0
    assert default.belief_aux_optimizer is None
    assert default.belief_aux_enabled is False
    assert default.collect_belief_targets is False

    default_dict = default.to_dict()
    for key in (
        "collect_belief_targets",
        "belief_aux_hand_coef",
        "belief_aux_tenpai_coef",
        "belief_aux_danger_coef",
        "belief_aux_optimizer",
    ):
        assert key not in default_dict

    # Preserve exact full_tuned_lambda095 resolved config SHA-256 from AAC manifest.
    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "reference"
        / "aac-validation-protocol"
        / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ctrl = manifest["controls"]["full_tuned_primary_control"]
    resolved = TrainSettings.from_dict(ctrl["resolved_config"]).to_dict()
    assert json.loads(json.dumps(resolved)) == ctrl["resolved_config"]
    assert sha256_json(resolved) == ctrl["resolved_config_sha256"]

    # Enabling any single weight auto-enables collect_belief_targets and optimizer.
    for field in (
        "belief_aux_hand_coef",
        "belief_aux_tenpai_coef",
        "belief_aux_danger_coef",
    ):
        cfg = TrainSettings.from_dict({field: 0.05})
        assert cfg.belief_aux_enabled is True
        assert cfg.collect_belief_targets is True
        assert cfg.belief_aux_optimizer == AdamWConfig(lr=1e-3)
        d = cfg.to_dict()
        assert d["collect_belief_targets"] is True
        assert d[field] == 0.05
        assert d["belief_aux_optimizer"]["lr"] == 1e-3
        rt = TrainSettings.from_dict(d)
        assert rt.to_dict() == d

    # Custom belief_aux_optimizer round-trips and with_overrides toggles cleanly.
    custom = TrainSettings.from_dict(
        {
            "belief_aux_hand_coef": 0.02,
            "belief_aux_danger_coef": 0.05,
            "belief_aux_optimizer": {"lr": 5e-4, "weight_decay": 0.02},
        }
    )
    assert custom.belief_aux_optimizer == AdamWConfig(lr=5e-4, weight_decay=0.02)
    disabled = custom.with_overrides(
        {
            "belief_aux_hand_coef": 0.0,
            "belief_aux_danger_coef": 0.0,
            "collect_belief_targets": False,
        }
    )
    assert disabled.to_dict() == default_dict

    for bad in (-0.1, float("nan"), float("inf"), "0.1", True):
        with pytest.raises((ValueError, TypeError)):
            TrainSettings.from_dict({"belief_aux_hand_coef": bad})
    with pytest.raises((ValueError, TypeError)):
        TrainSettings.from_dict({"belief_aux_optimizer": "bad"})


def test_v1_rejects_belief_aux_config(tmp_path: Path):
    ckpt = _v1_checkpoint(tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="belief auxiliary"):
        run.train(
            ckpt,
            tmp_path / "v1-aux",
            config=TrainConfig(belief_aux_hand_coef=0.05),
        )


def test_head_token_alignment_and_s3_equivariance():
    torch.manual_seed(11)
    heads = ActorBeliefAuxHeads(SMALL_V2, hand=True, tenpai=True, danger=True).eval()
    static = torch.randn(3, STATIC_TOKEN_COUNT, SMALL_V2.d_model)
    base = heads(static)
    assert base.hand_logits is not None and base.hand_logits.shape == (3, 3, 27, 5)
    assert base.tenpai_logits is not None and base.tenpai_logits.shape == (3, 3, 2)
    assert base.danger_logits is not None and base.danger_logits.shape == (3, 27)

    # Perturbing opponent slot k (static index 2 + k) only affects opponent k.
    for k in range(3):
        perturbed = static.clone()
        perturbed[:, 2 + k, :] += 5.0
        out = heads(perturbed)
        assert out.hand_logits is not None and out.tenpai_logits is not None
        assert out.danger_logits is not None
        for other in range(3):
            if other == k:
                assert not torch.allclose(out.hand_logits[:, other], base.hand_logits[:, other])
                assert not torch.allclose(out.tenpai_logits[:, other], base.tenpai_logits[:, other])
            else:
                assert torch.equal(out.hand_logits[:, other], base.hand_logits[:, other])
                assert torch.equal(out.tenpai_logits[:, other], base.tenpai_logits[:, other])
        assert torch.equal(out.danger_logits, base.danger_logits)

    # Perturbing tile token t (static index 5 + t) only affects tile t.
    for t in (0, 13, 26):
        perturbed = static.clone()
        perturbed[:, 5 + t, :] += 5.0
        out = heads(perturbed)
        assert out.hand_logits is not None and out.tenpai_logits is not None
        assert out.danger_logits is not None
        assert torch.equal(out.tenpai_logits, base.tenpai_logits)
        assert not torch.allclose(out.hand_logits[:, :, t], base.hand_logits[:, :, t])
        assert not torch.allclose(out.danger_logits[:, t], base.danger_logits[:, t])
        other_tiles = [i for i in range(TILE_TOKEN_COUNT) if i != t]
        assert torch.equal(out.hand_logits[:, :, other_tiles], base.hand_logits[:, :, other_tiles])
        assert torch.equal(out.danger_logits[:, other_tiles], base.danger_logits[:, other_tiles])

    # S3 suit permutation equivariance over tile tokens and BeliefTargets.
    bt = _synthetic_belief_targets(batch=3)
    base_losses = belief_aux_task_losses(
        heads,
        static,
        opponent_hand_counts=bt.opponent_hand_counts,
        opponent_active_mask=bt.opponent_active_mask,
        opponent_wait_mask=bt.opponent_wait_mask,
        opponent_shape_tenpai=bt.opponent_shape_tenpai,
        opponent_legal_hu_ready=bt.opponent_legal_hu_ready,
        deal_in_danger_mask=bt.deal_in_danger_mask,
        tile_deal_in_danger=bt.tile_deal_in_danger,
    )
    for perm in SUIT_PERMUTATIONS:
        _, _, inv_tile_idx = suit_permutation_tables(perm, static.device)
        perm_static = static.clone()
        perm_static[:, 5:32, :] = static[:, 5:32, :].index_select(1, inv_tile_idx)
        perm_bt = permute_belief_targets(bt, perm)
        perm_out = heads(perm_static)
        assert perm_out.hand_logits is not None and perm_out.danger_logits is not None
        assert perm_out.tenpai_logits is not None
        assert torch.allclose(
            perm_out.hand_logits,
            base.hand_logits.index_select(2, inv_tile_idx),
            atol=1e-6,
        )
        assert torch.allclose(
            perm_out.danger_logits,
            base.danger_logits.index_select(1, inv_tile_idx),
            atol=1e-6,
        )
        assert torch.allclose(perm_out.tenpai_logits, base.tenpai_logits, atol=1e-6)
        perm_losses = belief_aux_task_losses(
            heads,
            perm_static,
            opponent_hand_counts=perm_bt.opponent_hand_counts,
            opponent_active_mask=perm_bt.opponent_active_mask,
            opponent_wait_mask=perm_bt.opponent_wait_mask,
            opponent_shape_tenpai=perm_bt.opponent_shape_tenpai,
            opponent_legal_hu_ready=perm_bt.opponent_legal_hu_ready,
            deal_in_danger_mask=perm_bt.deal_in_danger_mask,
            tile_deal_in_danger=perm_bt.tile_deal_in_danger,
        )
        for name in ("hand", "tenpai", "danger"):
            assert torch.allclose(perm_losses[name], base_losses[name], atol=1e-6)


def test_masking_valid_normalization_and_zero_valid_batches():
    torch.manual_seed(17)
    heads = ActorBeliefAuxHeads(SMALL_V2, hand=True, tenpai=True, danger=True)
    static = torch.randn(4, STATIC_TOKEN_COUNT, SMALL_V2.d_model, requires_grad=True)
    bt = _synthetic_belief_targets(batch=4)

    base = belief_aux_task_losses(
        heads,
        static,
        opponent_hand_counts=bt.opponent_hand_counts,
        opponent_active_mask=bt.opponent_active_mask,
        opponent_wait_mask=bt.opponent_wait_mask,
        opponent_shape_tenpai=bt.opponent_shape_tenpai,
        opponent_legal_hu_ready=bt.opponent_legal_hu_ready,
        deal_in_danger_mask=bt.deal_in_danger_mask,
        tile_deal_in_danger=bt.tile_deal_in_danger,
    )

    # Perturb targets ONLY at masked-out entries: losses must stay bit-exact identical.
    mod_hand = bt.opponent_hand_counts.clone()
    mod_hand[~bt.opponent_active_mask] = (mod_hand[~bt.opponent_active_mask] + 2) % 5
    mod_shape = bt.opponent_shape_tenpai.clone()
    mod_shape[~bt.opponent_wait_mask] = True
    mod_legal = bt.opponent_legal_hu_ready.clone()
    mod_legal[~bt.opponent_wait_mask] = True
    mod_danger = bt.tile_deal_in_danger.clone()
    mod_danger[~bt.deal_in_danger_mask] = True

    masked = belief_aux_task_losses(
        heads,
        static,
        opponent_hand_counts=mod_hand,
        opponent_active_mask=bt.opponent_active_mask,
        opponent_wait_mask=bt.opponent_wait_mask,
        opponent_shape_tenpai=mod_shape,
        opponent_legal_hu_ready=mod_legal,
        deal_in_danger_mask=bt.deal_in_danger_mask,
        tile_deal_in_danger=mod_danger,
    )
    for name in ("hand", "tenpai", "danger"):
        assert torch.equal(masked[name], base[name])

    # Verify exact valid-element normalization against manual elementwise formulas.
    outputs = belief_aux_outputs(heads, static)
    assert outputs.hand_logits is not None
    assert outputs.tenpai_logits is not None
    assert outputs.danger_logits is not None
    active_3d = bt.opponent_active_mask[:, :, None].expand_as(bt.opponent_hand_counts)
    expected_hand = torch.nn.functional.cross_entropy(
        outputs.hand_logits[active_3d], bt.opponent_hand_counts[active_3d].long()
    )
    assert torch.allclose(base["hand"], expected_hand, atol=1e-6)

    expected_shape = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs.tenpai_logits[..., 0][bt.opponent_wait_mask],
        bt.opponent_shape_tenpai[bt.opponent_wait_mask].float(),
    )
    expected_legal = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs.tenpai_logits[..., 1][bt.opponent_wait_mask],
        bt.opponent_legal_hu_ready[bt.opponent_wait_mask].float(),
    )
    assert torch.allclose(base["tenpai"], 0.5 * (expected_shape + expected_legal), atol=1e-6)

    danger_2d = bt.deal_in_danger_mask[:, None].expand_as(bt.tile_deal_in_danger)
    expected_danger = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs.danger_logits[danger_2d], bt.tile_deal_in_danger[danger_2d].float()
    )
    assert torch.allclose(base["danger"], expected_danger, atol=1e-6)

    # All-zero valid masks: exact finite 0.0 loss, and zero (not None) gradients!
    heads.zero_grad(set_to_none=True)
    static_zero = torch.randn(4, STATIC_TOKEN_COUNT, SMALL_V2.d_model, requires_grad=True)
    zero_loss = belief_aux_loss(
        heads,
        static_zero,
        opponent_hand_counts=bt.opponent_hand_counts,
        opponent_active_mask=torch.zeros_like(bt.opponent_active_mask),
        opponent_wait_mask=torch.zeros_like(bt.opponent_wait_mask),
        opponent_shape_tenpai=torch.zeros_like(bt.opponent_shape_tenpai),
        opponent_legal_hu_ready=torch.zeros_like(bt.opponent_legal_hu_ready),
        deal_in_danger_mask=torch.zeros_like(bt.deal_in_danger_mask),
        tile_deal_in_danger=torch.zeros_like(bt.tile_deal_in_danger),
        hand_coef=0.1,
        tenpai_coef=0.1,
        danger_coef=0.1,
    )
    assert torch.isfinite(zero_loss) and float(zero_loss.item()) == 0.0
    zero_loss.backward()
    for name, param in heads.named_parameters():
        assert param.grad is not None, f"missing zero grad on {name}"
        assert torch.isfinite(param.grad).all()
        assert torch.equal(param.grad, torch.zeros_like(param.grad))


def test_numerical_stability_and_nonfinite_rejection():
    heads = ActorBeliefAuxHeads(SMALL_V2, hand=True, tenpai=True, danger=True)
    bt = _synthetic_belief_targets(batch=4)
    # Extreme static activations still produce finite FP32 CE/BCE and gradients.
    static_extreme = torch.full(
        (4, STATIC_TOKEN_COUNT, SMALL_V2.d_model), 50.0, requires_grad=True
    )
    checks = FiniteChecks()
    loss = belief_aux_loss(
        heads,
        static_extreme,
        opponent_hand_counts=bt.opponent_hand_counts,
        opponent_active_mask=bt.opponent_active_mask,
        opponent_wait_mask=bt.opponent_wait_mask,
        opponent_shape_tenpai=bt.opponent_shape_tenpai,
        opponent_legal_hu_ready=bt.opponent_legal_hu_ready,
        deal_in_danger_mask=bt.deal_in_danger_mask,
        tile_deal_in_danger=bt.tile_deal_in_danger,
        hand_coef=0.1,
        tenpai_coef=0.1,
        danger_coef=0.1,
        checks=checks,
    )
    checks.validate()
    assert torch.isfinite(loss)
    loss.backward()
    for param in heads.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

    # Nonfinite activations are caught by FiniteChecks before backward.
    bad_static = torch.zeros((4, STATIC_TOKEN_COUNT, SMALL_V2.d_model))
    bad_static[0, 5, 0] = float("nan")
    bad_checks = FiniteChecks()
    belief_aux_outputs(heads, bad_static, checks=bad_checks)
    with pytest.raises(ValueError, match="finite"):
        bad_checks.validate()


def test_gradient_propagation_to_shared_encoder_only():
    cfg = TrainConfig(
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        collect_belief_targets=True,
        **CRITIC,
    )
    actor = MahjongTransformerPolicy(SMALL_V2).eval()
    rollout = _collect_real_rollout(cfg, actor)
    rows = training.rollout_rows(rollout, 1)
    batches = OptimizeBatches(rows, cfg, ppo=True, adapter=V2Adapter(), packed=False)
    targets = training.prepare_targets(rollout, rows, cfg, torch.zeros(len(rows)))
    batches.bind_targets(targets)
    batch = batches.batch(torch.arange(min(32, len(rows))), training=True)
    assert batch.policy is not None and batch.policy.belief_targets is not None
    bt = batch.policy.belief_targets

    # Verify each individual auxiliary head propagates gradient into actor.state_encoder
    # and NEVER into actor.candidate_decoder.
    for task, flags in (
        ("hand", dict(hand=True, tenpai=False, danger=False)),
        ("tenpai", dict(hand=False, tenpai=True, danger=False)),
        ("danger", dict(hand=False, tenpai=False, danger=True)),
    ):
        actor.zero_grad(set_to_none=True)
        heads = ActorBeliefAuxHeads(SMALL_V2, **flags)
        logits, static_tokens = actor.score_with_static_tokens(batch.policy.inputs, validate=False)
        # Ensure score_with_static_tokens matches score() identically.
        assert torch.equal(logits, actor.score(batch.policy.inputs, validate=False))
        task_losses = belief_aux_task_losses(
            heads,
            static_tokens,
            opponent_hand_counts=bt.opponent_hand_counts,
            opponent_active_mask=bt.opponent_active_mask,
            opponent_wait_mask=bt.opponent_wait_mask,
            opponent_shape_tenpai=bt.opponent_shape_tenpai,
            opponent_legal_hu_ready=bt.opponent_legal_hu_ready,
            deal_in_danger_mask=bt.deal_in_danger_mask,
            tile_deal_in_danger=bt.tile_deal_in_danger,
        )
        task_losses[task].backward()

        enc_grad_sq = sum(
            float(p.grad.pow(2).sum().item())
            for p in actor.state_encoder.parameters()
            if p.grad is not None
        )
        assert enc_grad_sq > 0.0, f"{task} aux loss failed to reach actor.state_encoder"
        for name, p in actor.candidate_decoder.named_parameters():
            assert p.grad is None, f"{task} aux loss leaked gradient to candidate_decoder.{name}"
        for name, p in heads.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"


def test_eval_accumulator_and_marginal_baselines():
    heads = ActorBeliefAuxHeads(SMALL_V2, hand=True, tenpai=True, danger=True).eval()
    bt = _synthetic_belief_targets(batch=4)
    static = torch.zeros((4, STATIC_TOKEN_COUNT, SMALL_V2.d_model))
    outputs = belief_aux_outputs(heads, static)
    acc = BeliefAuxEvalAccumulator(hand_coef=0.1, tenpai_coef=0.2, danger_coef=0.3)
    acc.update(outputs, bt, record_baselines=True)
    losses = acc.losses_summary()
    baselines = acc.baselines_summary()

    assert baselines["hand_valid_elements"] == int(bt.opponent_active_mask.sum().item()) * 27
    assert baselines["wait_valid_elements"] == int(bt.opponent_wait_mask.sum().item())
    assert baselines["danger_valid_elements"] == int(bt.deal_in_danger_mask.sum().item()) * 27
    assert math.isclose(sum(baselines["hand_class_rates"]), 1.0, rel_tol=1e-9)
    assert 0.0 <= baselines["shape_tenpai_pos_rate"] <= 1.0
    assert 0.0 <= baselines["legal_hu_ready_pos_rate"] <= 1.0
    assert 0.0 <= baselines["danger_pos_rate"] <= 1.0
    assert math.isclose(
        losses["total_weighted_loss"],
        0.1 * losses["hand_ce"] + 0.2 * losses["tenpai_bce"] + 0.3 * losses["danger_bce"],
        rel_tol=1e-9,
    )


def test_disabled_aux_preserves_legacy_path_bit_for_bit(tmp_path: Path):
    base_cfg = TrainConfig(
        run_seed=7,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        warmup_iterations=1,
        ppo_iterations=1,
        epochs=1,
        minibatch_size=16,
        **CRITIC,
    )
    zero_cfg = TrainConfig.from_dict(
        {
            **base_cfg.to_dict(),
            "belief_aux_hand_coef": 0.0,
            "belief_aux_tenpai_coef": 0.0,
            "belief_aux_danger_coef": 0.0,
        }
    )
    assert zero_cfg.to_dict() == base_cfg.to_dict()
    dir_a = tmp_path / "legacy"
    dir_b = tmp_path / "zero_aux"
    res_a = run.train(None, dir_a, model_config=SMALL_V2, config=base_cfg)
    res_b = run.train(None, dir_b, model_config=SMALL_V2, config=zero_cfg)

    commit_a = recovery.read_commit(dir_a)
    commit_b = recovery.read_commit(dir_b)
    assert set(commit_a["models"]) == {"actor", "critic", "reference"}
    assert set(commit_b["models"]) == {"actor", "critic", "reference"}
    assert set(commit_a["optimizers"]) == {"actor", "critic"}
    assert set(commit_b["optimizers"]) == {"actor", "critic"}
    assert "belief_aux" not in res_a["last_diagnostics"]
    assert "belief_aux" not in res_b["last_diagnostics"]
    for key in commit_a["models"]["actor"]:
        assert torch.equal(commit_a["models"]["actor"][key], commit_b["models"]["actor"][key])
    assert res_a["last_diagnostics"] == res_b["last_diagnostics"]


def test_train_resume_export_isolation_and_integrity(tmp_path: Path):
    cfg = TrainConfig(
        run_seed=19,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=1,
        minibatch_size=16,
        belief_aux_hand_coef=0.05,
        belief_aux_tenpai_coef=0.05,
        belief_aux_danger_coef=0.05,
        **CRITIC,
    )
    # 1. Uninterrupted 3-iteration run vs split train(2) + resume(1).
    full_dir = tmp_path / "full"
    split_dir = tmp_path / "split"
    res_full = run.train(None, full_dir, model_config=SMALL_V2, config=cfg)
    # Scheduling diagnostics must leave the joint optimization unchanged.
    periodic = cfg.__class__.from_dict({**cfg.to_dict(), "actor_gradient_probe_interval": 2})
    res_part = run.train(None, split_dir, model_config=SMALL_V2, config=periodic, iteration_limit=2)
    assert res_part["last_diagnostics"]["belief_aux"]["shared_encoder_grad"] is None
    assert res_part["progress"]["warmup"] == 1 and res_part["progress"]["ppo"] == 1
    res_resumed = run.resume(split_dir)
    assert res_resumed["last_diagnostics"]["belief_aux"]["shared_encoder_grad"] is not None

    assert res_full["progress"]["ppo"] == 2
    assert res_resumed["progress"]["ppo"] == 2
    assert run.verify_history(full_dir)["verified_iterations"] == 3
    assert run.verify_history(split_dir)["verified_iterations"] == 3

    commit_full = recovery.read_commit(full_dir)
    commit_split = recovery.read_commit(split_dir)
    assert set(commit_full["models"]) == {"actor", "critic", "reference", "belief_aux"}
    assert set(commit_full["optimizers"]) == {"actor", "critic", "belief_aux"}
    for model_name in ("actor", "critic", "belief_aux"):
        for k, v in commit_full["models"][model_name].items():
            assert torch.equal(v, commit_split["models"][model_name][k]), (
                f"resume mismatch on {model_name}.{k}"
            )

    # Diagnostics include OOS, post, baselines, grad norms, and shared encoder grad scale.
    diag = res_full["last_diagnostics"]["belief_aux"]
    for section in ("oos", "post"):
        for key in ("hand_ce", "shape_tenpai_bce", "legal_hu_ready_bce", "tenpai_bce", "danger_bce", "total_weighted_loss"):
            assert diag[section][key] is not None and math.isfinite(diag[section][key])
    assert diag["baselines"]["hand_valid_elements"] > 0
    assert diag["baselines"]["wait_valid_elements"] > 0
    assert diag["baselines"]["danger_valid_elements"] > 0
    assert diag["grad_norm_mean"] is not None and diag["grad_norm_mean"] >= 0.0
    enc_grad = diag["shared_encoder_grad"]
    assert enc_grad["ppo_norm"] >= 0.0 and enc_grad["aux_norm"] > 0.0
    assert enc_grad["hand_norm"] > 0.0 and enc_grad["tenpai_norm"] > 0.0 and enc_grad["danger_norm"] > 0.0

    # 2. Export consistency & strict checkpoint isolation (no belief_aux weights in exported policy).
    exported_path = tmp_path / "exported.pt"
    run.export_policy(full_dir, exported_path)
    loaded = load_policy_checkpoint(exported_path)
    assert loaded.role == ROLE_POLICY
    assert isinstance(loaded.model, MahjongTransformerPolicy)
    assert loaded.model.state_dict().keys() == MahjongTransformerPolicy(SMALL_V2).state_dict().keys()
    raw_actor = recovery.build_actor(commit_full)
    for k, v in raw_actor.state_dict().items():
        assert torch.equal(v, loaded.model.state_dict()[k])
    # Published snapshots must also be pure v3 policies.
    snap_files = list((full_dir / "snapshots").glob("*.pt"))
    assert snap_files
    for snap in snap_files:
        snap_loaded = load_policy_checkpoint(snap)
        assert snap_loaded.model.state_dict().keys() == raw_actor.state_dict().keys()

    # Exported policy forward logits are invariant to belief targets and match actor bit-for-bit.
    eval_cfg = replace(cfg, games_per_iteration=1, concurrent_games=1)
    sample_rollout = _collect_real_rollout(eval_cfg, raw_actor)
    sample_rows = training.rollout_rows(sample_rollout, 1)
    sample_batches = OptimizeBatches(
        sample_rows, eval_cfg, ppo=True, adapter=V2Adapter(), packed=False
    )
    sample_inputs, _, _ = sample_batches.gather_inputs(torch.arange(min(8, len(sample_rows))))
    with torch.no_grad():
        actor_logits, static_tok = raw_actor.score_with_static_tokens(sample_inputs)
        exported_logits = loaded.model(sample_inputs)
        static_only = raw_actor.encode_static_tokens(sample_inputs)
    assert torch.equal(actor_logits, exported_logits)
    assert torch.equal(static_tok, static_only)

    # 3. Recovery rejects missing belief_aux state or tampered optimizer state.
    tampered = copy.deepcopy(commit_split)
    del tampered["models"]["belief_aux"]
    with pytest.raises(ValueError, match="models"):
        recovery.Models.restore(tampered, cfg)

    tampered_opt = copy.deepcopy(commit_split)
    del tampered_opt["optimizers"]["belief_aux"]
    with pytest.raises(ValueError, match="optimizers"):
        recovery.Models.restore(tampered_opt, cfg)


def test_composable_with_phase2a_critic_aug_and_privileged_critic(tmp_path: Path):
    for label, extra in (
        ("critic_aug_full", dict(critic_architecture="full", critic_suit_augmentation=True)),
        ("actor_aug_full", dict(critic_architecture="full", actor_suit_augmentation=True)),
        ("privileged_critic_aug", dict(critic_architecture="privileged", critic_suit_augmentation=True)),
        ("single_head_danger", dict(belief_aux_hand_coef=0.0, belief_aux_tenpai_coef=0.0, belief_aux_danger_coef=0.1)),
    ):
        base = dict(
            run_seed=23,
            games_per_iteration=2,
            mode_weights=(100, 0, 0),
            concurrent_games=2,
            batch_size=8,
            warmup_iterations=1,
            ppo_iterations=1,
            epochs=1,
            minibatch_size=16,
            belief_aux_hand_coef=0.05,
            belief_aux_tenpai_coef=0.05,
            belief_aux_danger_coef=0.05,
            **CRITIC,
        )
        base.update(extra)
        cfg = TrainConfig(**base)
        out_dir = tmp_path / label
        result = run.train(None, out_dir, model_config=SMALL_V2, config=cfg)
        assert result["progress"]["ppo"] == 1
        assert "belief_aux" in result["last_diagnostics"]
        if label == "single_head_danger":
            commit = recovery.read_commit(out_dir)
            aux_keys = set(commit["models"]["belief_aux"])
            assert any("danger" in k for k in aux_keys)
            assert not any("hand" in k or "tenpai" in k for k in aux_keys)
        assert run.verify_history(out_dir)["verified_iterations"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_padded_vs_packed_parity_and_amp_resume(tmp_path: Path):
    device = torch.device("cuda:0")
    cfg = TrainConfig(
        device="cuda:0",
        run_seed=31,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        amp=True,
        packed_attention=True,
        collect_belief_targets=True,
        **CRITIC,
    )
    torch.manual_seed(31)
    actor = MahjongTransformerPolicy(SMALL_V2).to(device).eval()
    heads = ActorBeliefAuxHeads(SMALL_V2, hand=True, tenpai=True, danger=True).to(device).eval()
    rollout = _collect_real_rollout(cfg, actor)
    rows = training.rollout_rows(rollout, 1)
    adapter = V2Adapter()
    padded_batches = OptimizeBatches(rows, cfg, ppo=True, adapter=adapter, packed=False)
    packed_batches = OptimizeBatches(rows, cfg, ppo=True, adapter=adapter, packed=True)
    targets = training.prepare_targets(rollout, rows, cfg, torch.zeros(len(rows)))
    padded_batches.bind_targets(targets)
    packed_batches.bind_targets(targets)
    pos = torch.arange(min(24, len(rows)))

    pad_batch = padded_batches.batch(pos, training=True)
    pack_batch = packed_batches.batch(pos, training=True)
    assert pad_batch.policy is not None and pack_batch.policy is not None
    assert pad_batch.policy.belief_targets is not None and pack_batch.policy.belief_targets is not None

    for amp in (False, True):
        actor_a = copy.deepcopy(actor)
        actor_b = copy.deepcopy(actor)
        heads_a = copy.deepcopy(heads)
        heads_b = copy.deepcopy(heads)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp, cache_enabled=False):
            logits_a, static_a = actor_a.score_with_static_tokens(pad_batch.policy.inputs, validate=False)
            logits_b, static_b = actor_b.score_with_static_tokens(pack_batch.policy.inputs, validate=False)
        atol = 2e-2 if amp else 1e-4
        assert torch.allclose(static_a.float(), static_b.float(), atol=atol)
        assert torch.allclose(
            logits_a.float()[pad_batch.policy.inputs.mask],
            logits_b.float()[pack_batch.policy.inputs.mask],
            atol=atol,
        )
        bt_a = pad_batch.policy.belief_targets
        bt_b = pack_batch.policy.belief_targets
        loss_a = belief_aux_loss(
            heads_a,
            static_a,
            opponent_hand_counts=bt_a.opponent_hand_counts,
            opponent_active_mask=bt_a.opponent_active_mask,
            opponent_wait_mask=bt_a.opponent_wait_mask,
            opponent_shape_tenpai=bt_a.opponent_shape_tenpai,
            opponent_legal_hu_ready=bt_a.opponent_legal_hu_ready,
            deal_in_danger_mask=bt_a.deal_in_danger_mask,
            tile_deal_in_danger=bt_a.tile_deal_in_danger,
            hand_coef=0.05,
            tenpai_coef=0.05,
            danger_coef=0.05,
            amp=amp,
        )
        loss_b = belief_aux_loss(
            heads_b,
            static_b,
            opponent_hand_counts=bt_b.opponent_hand_counts,
            opponent_active_mask=bt_b.opponent_active_mask,
            opponent_wait_mask=bt_b.opponent_wait_mask,
            opponent_shape_tenpai=bt_b.opponent_shape_tenpai,
            opponent_legal_hu_ready=bt_b.opponent_legal_hu_ready,
            deal_in_danger_mask=bt_b.deal_in_danger_mask,
            tile_deal_in_danger=bt_b.tile_deal_in_danger,
            hand_coef=0.05,
            tenpai_coef=0.05,
            danger_coef=0.05,
            amp=amp,
        )
        assert torch.allclose(loss_a, loss_b, atol=1e-2 if amp else 1e-4)
        loss_a.backward()
        loss_b.backward()
        for (_, pa), (_, pb) in zip(
            heads_a.named_parameters(), heads_b.named_parameters(), strict=True
        ):
            assert pa.grad is not None and pb.grad is not None
            assert torch.allclose(pa.grad, pb.grad, atol=2e-2 if amp else 1e-4)

    # Full CUDA AMP + CUDA Graphs + packed attention + Phase 2A Critic-only aug train + resume.
    cuda_cfg = TrainConfig(
        device="cuda:0",
        run_seed=37,
        games_per_iteration=4,
        mode_weights=(100, 0, 0),
        concurrent_games=4,
        batch_size=16,
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=1,
        minibatch_size=32,
        amp=True,
        cuda_graphs=True,
        packed_attention=True,
        length_bucketing=True,
        critic_suit_augmentation=True,
        belief_aux_hand_coef=0.05,
        belief_aux_tenpai_coef=0.05,
        belief_aux_danger_coef=0.05,
        **CRITIC,
    )
    run_dir = tmp_path / "cuda-aux"
    r1 = run.train(None, run_dir, model_config=SMALL_V2, config=cuda_cfg, iteration_limit=2)
    assert r1["progress"]["ppo"] == 1
    assert r1["last_diagnostics"]["belief_aux_optimizer_steps"] > 0
    r2 = run.resume(run_dir)
    assert r2["progress"]["ppo"] == 2
    assert r2["last_diagnostics"]["belief_aux_optimizer_steps"] > r1["last_diagnostics"]["belief_aux_optimizer_steps"]
    assert run.verify_history(run_dir)["verified_iterations"] == 3
