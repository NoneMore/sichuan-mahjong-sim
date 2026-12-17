"""Tests for Phase 1 RL compute-efficiency features: suit aug, immediate rewards, PFSP, anchor_fifo."""

from __future__ import annotations

from pathlib import Path

import mahjong_eval
import numpy as np
import pytest
import torch
from mahjong_bc import (
    ROLE_POLICY,
    SUIT_PERMUTATIONS,
    ModelConfig,
    TransformerConfig,
    build_policy,
    pad_decision_inputs_v2,
    permute_suits_v2,
    save_checkpoint,
)
from mahjong_rl import planning, recovery, run, training
from mahjong_rl._rollout_runtime import RolloutRuntime
from mahjong_rl.asymmetric import PrivilegedInputs, permute_privileged_suits
from mahjong_rl.config import TrainConfig, TrainSettings
from mahjong_rl.encoding import Behavior, StepV2

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
CRITIC = dict(critic_d_model=32, critic_layers=1, critic_heads=4, critic_ffn_hidden=64)


def _v2_checkpoint(path: Path, seed: int = 11) -> Path:
    model = build_policy(SMALL_V2, seed=seed).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


def _v1_checkpoint(path: Path, seed: int = 5) -> Path:
    model = build_policy(ModelConfig(state_hidden=(16,), scorer_hidden=(8,)), seed=seed).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("suit_augmentation", "yes"),
        ("reward_mode", "dense"),
        ("opponent_sampling", "elo"),
        ("pfsp_power", -0.5),
        ("pfsp_score_scale", 0.0),
        ("pfsp_ema_decay", 1.0),
        ("pfsp_ema_decay", 0.0),
        ("history_retention", "lru"),
    ],
)
def test_phase1_config_validation(key, value):
    with pytest.raises((ValueError, TypeError)):
        TrainSettings.from_dict({key: value})


def test_phase1_config_defaults_and_round_trip():
    default_dict = TrainSettings().to_dict()
    for key in (
        "suit_augmentation",
        "reward_mode",
        "opponent_sampling",
        "pfsp_power",
        "pfsp_score_scale",
        "pfsp_ema_decay",
        "history_retention",
    ):
        assert key not in default_dict

    custom = TrainSettings.from_dict(
        {
            "suit_augmentation": True,
            "reward_mode": "immediate",
            "opponent_sampling": "pfsp",
            "pfsp_power": 1.5,
            "pfsp_score_scale": 0.5,
            "pfsp_ema_decay": 0.85,
            "history_retention": "anchor_fifo",
        }
    )
    exported = custom.to_dict()
    assert exported["suit_augmentation"] is True
    assert exported["reward_mode"] == "immediate"
    assert exported["opponent_sampling"] == "pfsp"
    assert exported["history_retention"] == "anchor_fifo"
    assert TrainSettings.from_dict(exported).to_dict() == exported


def test_v1_rejects_v2_only_phase1_options(tmp_path):
    ckpt = _v1_checkpoint(tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="suit_augmentation"):
        run.train(ckpt, tmp_path / "r1", config=TrainConfig(suit_augmentation=True))
    with pytest.raises(ValueError, match="reward_mode"):
        run.train(ckpt, tmp_path / "r2", config=TrainConfig(reward_mode="immediate"))


def test_immediate_settlement_rewards_are_unbiased_and_localize_credit():
    def fake_step(score: int, idx: int) -> StepV2:
        return StepV2(
            tiles=np.zeros((27, 27), dtype=np.uint8),
            players=np.zeros((4, 21), dtype=np.uint8),
            player_scores=np.array([score, 0, 0, 0], dtype=np.int32),
            global_features=np.zeros((20,), dtype=np.uint8),
            history=np.zeros((0, 20), dtype=np.uint8),
            candidates=np.zeros((2, 6), dtype=np.uint8),
            history_len=0,
            stage=2,
            behavior=Behavior(("g", 0, idx), 1, 0, -0.5),
        )

    # Kong (+6) occurs right after step 1; terminal settlement (+14 total) occurs after step 3.
    steps = [fake_step(0, 0), fake_step(0, 1), fake_step(6, 2), fake_step(6, 3)]
    terminal_reward = 14.0 / 16.0
    immediate = training.trajectory_immediate_rewards(steps, terminal_reward)
    assert immediate == pytest.approx([0.0, 6.0 / 16.0, 0.0, 8.0 / 16.0])
    assert sum(immediate) == pytest.approx(terminal_reward)

    values = [0.1, 0.2, 0.3, 0.4]
    # With lambda=1.0, MC returns equal remaining future score (S_T - S_t).
    adv1, ret1, mc1 = training.trajectory_targets(
        values, terminal_reward, 1.0, immediate_rewards=immediate
    )
    assert mc1 == pytest.approx([14.0 / 16.0, 14.0 / 16.0, 8.0 / 16.0, 8.0 / 16.0])
    assert ret1 == pytest.approx(mc1)
    assert adv1 == pytest.approx([m - v for m, v in zip(mc1, values, strict=True)])

    # With lambda=0.95, step 1 receives immediate kong delta without end-of-game decay.
    adv_imm, _, _ = training.trajectory_targets(
        values, terminal_reward, 0.95, immediate_rewards=immediate
    )
    adv_term, _, _ = training.trajectory_targets(values, terminal_reward, 0.95)
    assert adv_imm[1] > adv_term[1]


def test_permute_privileged_suits_invertible_on_native_hidden():
    env = mahjong_eval.Env(encoding_version=2)
    pending = env.reset(7)
    # Advance past exchange and missing suit so hand_counts and exchanges are populated.
    steps = 0
    while not isinstance(pending, mahjong_eval.Terminal) and steps < 12:
        hidden = env.training_hidden_view()
        if pending.stage == 2 and hidden.exchange_complete:
            break
        pending = env.step(pending.decision_id, 0)
        steps += 1
    assert not isinstance(pending, mahjong_eval.Terminal)
    hidden = env.training_hidden_view()
    public = pad_decision_inputs_v2([pending])
    priv = PrivilegedInputs(
        tiles=public.tiles,
        players=public.players,
        player_scores=public.player_scores,
        global_features=public.global_features,
        hand_counts=torch.from_numpy(hidden.hand_counts.copy()).unsqueeze(0),
        pass_locks=torch.from_numpy(hidden.pass_locks.copy()).unsqueeze(0),
        exchanges=torch.from_numpy(hidden.exchanges.copy()).unsqueeze(0),
        exchange_complete=torch.tensor([int(hidden.exchange_complete)], dtype=torch.uint8),
    )
    priv.validate()

    for perm in SUIT_PERMUTATIONS:
        inv = [0, 0, 0]
        for old_s, new_s in enumerate(perm):
            inv[new_s] = old_s
        pub_p = permute_suits_v2(public, perm)
        priv_p = permute_privileged_suits(priv, perm, public=pub_p)
        priv_p.validate()
        # Standalone permutation (public=None) matches public-reused permutation.
        priv_p_standalone = permute_privileged_suits(priv, perm)
        assert torch.equal(priv_p.tiles, priv_p_standalone.tiles)
        assert torch.equal(priv_p.hand_counts, priv_p_standalone.hand_counts)
        assert torch.equal(priv_p.exchanges, priv_p_standalone.exchanges)
        # Inverse restores exact tensors.
        restored = permute_privileged_suits(priv_p, inv)
        assert torch.equal(restored.hand_counts, priv.hand_counts)
        assert torch.equal(restored.exchanges, priv.exchanges)
        assert torch.equal(restored.tiles, priv.tiles)


def test_anchor_fifo_matches_rollout_runtime_and_preserves_anchors():
    capacity = 6
    actor = build_policy(SMALL_V2, seed=3).eval()
    runtime = RolloutRuntime(
        actor,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(0),
        capacity,
        history_retention="anchor_fifo",
    )
    for pub_idx in range(30):
        snap = planning.Snapshot("a" * 32, pub_idx, f"{pub_idx:064x}")
        runtime.adopt(snap, actor)
        actual = [entry.publication_index for entry in runtime.history]
        expected = planning.expected_pool_indices(pub_idx, capacity, "anchor_fifo")
        assert actual == expected
        assert actual == sorted(actual)
        assert actual[0] == 0  # P0 anchor preserved
        assert actual[-1] == pub_idx

    # After 30 publications with capacity 6 (anchor_slots=2, recent=4),
    # anchors span [0, mid] and recent window keeps the latest 4 snapshots.
    final = [entry.publication_index for entry in runtime.history]
    assert final[-4:] == [26, 27, 28, 29]
    assert 0 < final[1] < 26


def test_pfsp_weights_prioritize_harder_opponents():
    opps = (
        planning.Snapshot("a" * 32, 0, "0" * 64),
        planning.Snapshot("a" * 32, 1, "1" * 64),
        planning.Snapshot("a" * 32, 2, "2" * 64),
    )
    stats = {
        opps[0].policy_id: {"games": 10, "ema_score": 0.50},   # weak (learner wins)
        opps[1].policy_id: {"games": 0, "ema_score": 0.0},     # unseen (neutral)
        opps[2].policy_id: {"games": 10, "ema_score": -0.50},  # hard (opponent wins)
    }
    weights = planning.pfsp_weights(opps, stats, power=2.0, score_scale=0.25)
    assert weights[2] > weights[1] > weights[0] > 0.0


@pytest.mark.parametrize("critic_arch", ("full", "privileged"))
def test_end_to_end_phase1_train_and_resume_deterministic(tmp_path, critic_arch):
    ckpt = _v2_checkpoint(tmp_path / "init.pt")
    frozen_opp = _v2_checkpoint(tmp_path / "frozen.pt", seed=23)
    config = TrainConfig(
        run_seed=19,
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
        frozen_opponents=(str(frozen_opp),),
        critic_architecture=critic_arch,
        kl_coef=0.02 if critic_arch == "full" else 0.0,
        suit_augmentation=True,
        reward_mode="immediate",
        opponent_sampling="pfsp",
        history_retention="anchor_fifo",
        **CRITIC,
    )

    full_dir = tmp_path / f"full-{critic_arch}"
    full_result = run.train(ckpt, full_dir, config=config)

    split_dir = tmp_path / f"split-{critic_arch}"
    run.train(ckpt, split_dir, config=config, iteration_limit=2)
    split_result = run.resume(split_dir)

    # Diagnostics and final weights match across uninterrupted vs resumed runs.
    assert split_result["last_diagnostics"] == full_result["last_diagnostics"]
    assert "pfsp_weights" in split_result["last_diagnostics"]
    assert sum(split_result["last_diagnostics"]["pfsp_weights"].values()) == pytest.approx(1.0)

    commit = recovery.read_commit(split_dir)
    assert "opponent_stats" in commit
    assert [entry["publication_index"] for entry in commit["pool"]] == [0, 3]
    total_tracked = sum(v["games"] for v in commit["opponent_stats"].values())
    assert total_tracked > 0

    # Tampering with opponent_stats fails recovery validation cleanly.
    commit["opponent_stats"]["bogus"] = {"games": 1, "ema_score": 0.0}
    with pytest.raises(ValueError, match="opponent_stats"):
        recovery.validate_commit(commit, config)
