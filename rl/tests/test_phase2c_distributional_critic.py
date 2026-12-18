"""Tests for Phase 2C: HL-Gauss Distributional Critic."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mahjong_bc import (
    ROLE_POLICY,
    ModelConfig,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    save_checkpoint,
)
from mahjong_bc.transformer import (
    MahjongTransformerPolicy,
    MahjongValueHead,
    MahjongValueNetwork,
    PackedDecisionInputsV2,
    can_use_packed_attention,
)
from mahjong_eval.inference import FrozenPolicy
from mahjong_rl import recovery, run
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.asymmetric import PrivilegedCritic
from mahjong_rl.config import TrainConfig, TrainSettings
from mahjong_rl.distributional import (
    DEFAULT_HL_GAUSS_BINS,
    DEFAULT_HL_GAUSS_V_MAX,
    DEFAULT_HL_GAUSS_V_MIN,
    HLGaussValueHead,
    default_hl_gauss_sigma,
    hl_gauss_cross_entropy,
    hl_gauss_expected_value,
    hl_gauss_support,
    hl_gauss_target_probs,
    support_coverage_stats,
)
from mahjong_rl.encoding import V2Adapter
from mahjong_rl.model import (
    FiniteChecks,
    build_critic,
    critic_logits,
    critic_values,
    hl_gauss_head,
    is_distributional_critic,
)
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
    plan_cfg = replace(config, mode_weights=(100, 0, 0))
    plan, _, _ = build_plan(
        plan_cfg,
        "d" * 32,
        1,
        plan_cfg.train_seed_start,
        {"4N": 0, "2N2P": 0, "2N2T": 0},
        (),
        streams.plan,
    )
    learner = LearnerSelector(
        actor,
        torch.device(plan_cfg.device),
        streams.sample,
        1,
    )
    rollout, _ = collect(plan, learner, {}, plan_cfg, "ppo", None)
    return rollout


def test_config_defaults_validation_and_legacy_digest(tmp_path: Path):
    default = TrainSettings()
    assert default.critic_value_head == "scalar"
    assert default.distributional_critic is False
    assert default.critic_hl_gauss_bins == DEFAULT_HL_GAUSS_BINS
    assert default.critic_hl_gauss_v_min == DEFAULT_HL_GAUSS_V_MIN
    assert default.critic_hl_gauss_v_max == DEFAULT_HL_GAUSS_V_MAX
    assert default.critic_hl_gauss_sigma is None

    default_dict = default.to_dict()
    for key in (
        "critic_value_head",
        "critic_hl_gauss_bins",
        "critic_hl_gauss_v_min",
        "critic_hl_gauss_v_max",
        "critic_hl_gauss_sigma",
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

    # Enabling HL-Gauss resolves default sigma and round-trips cleanly.
    hl = TrainSettings.from_dict({"critic_value_head": "hl_gauss"})
    assert hl.distributional_critic is True
    expected_sigma = default_hl_gauss_sigma(
        DEFAULT_HL_GAUSS_V_MIN, DEFAULT_HL_GAUSS_V_MAX, DEFAULT_HL_GAUSS_BINS
    )
    assert hl.critic_hl_gauss_sigma == pytest.approx(expected_sigma)
    hl_dict = hl.to_dict()
    assert hl_dict["critic_value_head"] == "hl_gauss"
    assert hl_dict["critic_hl_gauss_bins"] == DEFAULT_HL_GAUSS_BINS
    assert hl_dict["critic_hl_gauss_v_min"] == DEFAULT_HL_GAUSS_V_MIN
    assert hl_dict["critic_hl_gauss_v_max"] == DEFAULT_HL_GAUSS_V_MAX
    assert hl_dict["critic_hl_gauss_sigma"] == pytest.approx(expected_sigma)
    assert TrainSettings.from_dict(hl_dict).to_dict() == hl_dict

    # Custom parameters round-trip and toggling back to scalar restores legacy dict.
    custom = TrainSettings.from_dict(
        {
            "critic_value_head": "hl_gauss",
            "critic_hl_gauss_bins": 31,
            "critic_hl_gauss_v_min": -3.0,
            "critic_hl_gauss_v_max": 3.0,
            "critic_hl_gauss_sigma": 0.12,
        }
    )
    assert custom.to_dict()["critic_hl_gauss_sigma"] == pytest.approx(0.12)
    reverted = custom.with_overrides({"critic_value_head": "scalar"})
    assert reverted.distributional_critic is False
    assert "critic_value_head" not in reverted.to_dict()

    # Invalid configurations are rejected.
    for bad in (
        {"critic_value_head": "categorical"},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_bins": 1},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_bins": True},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_v_min": 2.0, "critic_hl_gauss_v_max": 2.0},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_v_min": 3.0, "critic_hl_gauss_v_max": -1.0},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_v_min": float("nan")},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_sigma": 0.0},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_sigma": -0.1},
        {"critic_value_head": "hl_gauss", "critic_hl_gauss_sigma": float("inf")},
    ):
        with pytest.raises(ValueError):
            TrainSettings.from_dict(bad)

    # Encoding v1 rejects HL-Gauss cleanly.
    v1_ckpt = _v1_checkpoint(tmp_path / "v1.pt")
    with pytest.raises(ValueError, match="Encoding v2"):
        run.train(
            v1_ckpt,
            tmp_path / "v1-run",
            config=TrainConfig(critic_value_head="hl_gauss"),
            iteration_limit=1,
        )
    v1_actor = build_policy(ModelConfig(state_hidden=(16,), scorer_hidden=(8,)), seed=3)
    with pytest.raises(ValueError, match="Encoding v2"):
        build_critic(v1_actor, TrainConfig(critic_value_head="hl_gauss"))


def test_hl_gauss_target_normalization_boundaries_and_expectation():
    v_min, v_max, num_bins = -2.0, 2.0, 51
    sigma = default_hl_gauss_sigma(v_min, v_max, num_bins)
    edges, centers = hl_gauss_support(v_min, v_max, num_bins)
    assert edges.shape == (num_bins + 1,)
    assert centers.shape == (num_bins,)
    assert edges[0].item() == pytest.approx(v_min)
    assert edges[-1].item() == pytest.approx(v_max)
    assert centers[num_bins // 2].item() == pytest.approx(0.0, abs=1e-7)

    ys = torch.tensor([-100.0, -3.0, -2.0, -1.5, -1.0, -0.25, 0.0, 0.25, 1.0, 1.5, 2.0, 3.0, 100.0])
    probs = hl_gauss_target_probs(ys, edges, v_min=v_min, v_max=v_max, sigma=sigma)
    assert probs.shape == (len(ys), num_bins)
    assert torch.isfinite(probs).all()
    assert (probs >= 0.0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(ys)), atol=1e-6)

    # Explicit out-of-support clamping invariance at both boundaries.
    assert torch.equal(probs[0], probs[2])  # -100 == -2.0
    assert torch.equal(probs[1], probs[2])  # -3.0 == -2.0
    assert torch.equal(probs[-1], probs[-3])  # +100 == +2.0
    assert torch.equal(probs[-2], probs[-3])  # +3.0 == +2.0

    # Symmetry around 0.
    assert torch.allclose(probs[3], probs[9].flip(0), atol=1e-6)  # -1.5 vs +1.5
    assert torch.allclose(probs[5], probs[7].flip(0), atol=1e-6)  # -0.25 vs +0.25

    # Expectation of interior HL-Gauss targets recovers scalar targets accurately.
    interior_ys = torch.linspace(-1.5, 1.5, 61)
    interior_probs = hl_gauss_target_probs(
        interior_ys, edges, v_min=v_min, v_max=v_max, sigma=sigma
    )
    reconstructed = (interior_probs * centers).sum(dim=-1)
    assert torch.allclose(reconstructed, interior_ys, atol=1e-5)

    # Support coverage statistics track exact truncation counts and rates.
    stats = support_coverage_stats(ys, v_min=v_min, v_max=v_max)
    assert stats["count"] == len(ys)
    assert stats["below_support_rate"] == pytest.approx(2 / len(ys))
    assert stats["above_support_rate"] == pytest.approx(2 / len(ys))
    assert stats["clipped_rate"] == pytest.approx(4 / len(ys))
    assert stats["in_support_rate"] == pytest.approx(9 / len(ys))
    assert stats["in_support_rate"] + stats["clipped_rate"] == pytest.approx(1.0)
    assert stats["min"] == pytest.approx(-100.0)
    assert stats["max"] == pytest.approx(100.0)


def test_hl_gauss_expected_value_restoration_and_numerical_stability():
    v_min, v_max, num_bins = -2.0, 2.0, 51
    edges, centers = hl_gauss_support(v_min, v_max, num_bins)
    sigma = default_hl_gauss_sigma(v_min, v_max, num_bins)

    # Uniform logits restore exact support midpoint (0.0).
    uniform_logits = torch.zeros((4, num_bins))
    ev_uniform = hl_gauss_expected_value(uniform_logits, centers)
    assert torch.allclose(ev_uniform, torch.zeros(4), atol=1e-6)

    # Extreme peaked logits restore exact bin centers without FP32 overflow.
    peaked = torch.full((3, num_bins), -1e4)
    chosen_bins = [0, num_bins // 2, num_bins - 1]
    for row, idx in enumerate(chosen_bins):
        peaked[row, idx] = 1e4
    ev_peaked = hl_gauss_expected_value(peaked, centers)
    assert torch.isfinite(ev_peaked).all()
    assert torch.allclose(ev_peaked, centers[chosen_bins], atol=1e-6)

    # Logit translation invariance under huge shifts.
    rng = torch.Generator().manual_seed(42)
    base_logits = torch.randn((8, num_bins), generator=rng)
    targets = torch.linspace(-2.5, 2.5, 8)
    ev_base = hl_gauss_expected_value(base_logits, centers)
    loss_base = hl_gauss_cross_entropy(
        base_logits, targets, edges, v_min=v_min, v_max=v_max, sigma=sigma
    )
    for shift in (-1e4, 1e4):
        shifted = base_logits + shift
        assert torch.allclose(
            hl_gauss_expected_value(shifted, centers), ev_base, atol=1e-4
        )
        loss_shifted = hl_gauss_cross_entropy(
            shifted, targets, edges, v_min=v_min, v_max=v_max, sigma=sigma
        )
        assert torch.isfinite(loss_shifted)
        assert loss_shifted.item() == pytest.approx(loss_base.item(), rel=1e-3, abs=1e-3)

    # Extreme sigma values (tiny and huge) stay finite with valid probabilities and grads.
    for extreme_sigma in (1e-6, 1e-2, 1.0, 1e3, 1e10, 1e38):
        logits = base_logits.clone().requires_grad_(True)
        probs = hl_gauss_target_probs(
            targets, edges, v_min=v_min, v_max=v_max, sigma=extreme_sigma
        )
        assert torch.isfinite(probs).all()
        assert (probs >= 0.0).all()
        assert torch.allclose(probs.sum(dim=-1), torch.ones(len(targets)), atol=1e-5)
        loss = hl_gauss_cross_entropy(
            logits, targets, edges, v_min=v_min, v_max=v_max, sigma=extreme_sigma
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Non-finite logits are rejected cleanly by FiniteChecks before backward.
    head = HLGaussValueHead(SMALL_V2, num_bins=num_bins, v_min=v_min, v_max=v_max, sigma=sigma)
    actor = MahjongTransformerPolicy(SMALL_V2).eval()
    critic = MahjongValueNetwork.from_policy(actor, share_encoder=False, value_head=head)
    with torch.no_grad():
        critic.value_head.out.bias.fill_(float("nan"))
    cfg = TrainConfig(games_per_iteration=2, concurrent_games=2, batch_size=8, critic_value_head="hl_gauss")
    rollout = _collect_real_rollout(cfg, actor)
    rows = tuple(step for traj in rollout.trajectories for step in traj.steps)[:4]
    batch_inputs = OptimizeBatches(
        rows, cfg, ppo=False, adapter=V2Adapter(), packed=False
    ).valuation_inputs(torch.arange(len(rows)))
    checks = FiniteChecks()
    critic_values(critic, batch_inputs, checks=checks, validate=False)
    with pytest.raises(ValueError, match="finite"):
        checks.validate()


@pytest.mark.parametrize("critic_arch", ["full", "privileged"])
def test_hl_gauss_head_full_and_privileged_padded_packed_parity(critic_arch: str):
    actor = MahjongTransformerPolicy(SMALL_V2).eval()
    cfg = TrainConfig(
        games_per_iteration=2,
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        critic_architecture=critic_arch,
        critic_value_head="hl_gauss",
        critic_hl_gauss_bins=31,
        critic_hl_gauss_v_min=-2.0,
        critic_hl_gauss_v_max=2.0,
        **CRITIC,
    )
    critic = build_critic(actor, cfg).eval()
    assert is_distributional_critic(critic)
    head = hl_gauss_head(critic)
    assert isinstance(head, HLGaussValueHead)
    if critic_arch == "full":
        assert isinstance(critic, MahjongValueNetwork)
    else:
        assert isinstance(critic, PrivilegedCritic)

    rollout = _collect_real_rollout(cfg, actor)
    rows = tuple(step for traj in rollout.trajectories for step in traj.steps)[:8]
    batches_padded = OptimizeBatches(
        rows, cfg, ppo=True, adapter=V2Adapter(), packed=False
    )
    pos = torch.arange(len(rows))
    c_inputs = batches_padded.valuation_inputs(pos)

    logits = critic_logits(critic, c_inputs, validate=False)
    values = critic_values(critic, c_inputs, validate=False)
    assert logits.shape == (len(rows), 31)
    assert values.shape == (len(rows),)
    assert torch.allclose(values, head.expected_value(logits), atol=1e-6)

    # Check backward populates Critic gradients only (never Actor).
    critic.zero_grad(set_to_none=True)
    actor.zero_grad(set_to_none=True)
    targets = torch.linspace(-1.2, 1.2, len(rows))
    loss = head.loss(critic_logits(critic, c_inputs, validate=False), targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in critic.parameters())
    assert all(p.grad is None for p in actor.parameters())

    # On full Critic with CUDA packed attention, verify padded vs packed equivalence.
    if (
        critic_arch == "full"
        and torch.cuda.is_available()
        and can_use_packed_attention(torch.device("cuda:0"), SMALL_V2, torch.float32)
    ):
        cuda_device = torch.device("cuda:0")
        cuda_cfg = replace(cfg, device="cuda:0")
        critic_cuda = build_critic(actor.to(cuda_device), cuda_cfg).to(cuda_device).eval()
        critic_cuda.load_state_dict(critic.state_dict())
        head_cuda = hl_gauss_head(critic_cuda)
        assert head_cuda is not None
        padded_cuda = OptimizeBatches(
            rows, cuda_cfg, ppo=True, adapter=V2Adapter(), packed=False
        ).valuation_inputs(pos)
        packed_cuda = OptimizeBatches(
            rows, cuda_cfg, ppo=True, adapter=V2Adapter(), packed=True
        ).valuation_inputs(pos)
        assert isinstance(packed_cuda, PackedDecisionInputsV2)
        targets_cuda = targets.to(cuda_device)
        with torch.no_grad():
            logits_pad = critic_logits(critic_cuda, padded_cuda, validate=False)
            values_pad = critic_values(critic_cuda, padded_cuda, validate=False)
            loss_pad = head_cuda.loss(logits_pad, targets_cuda)
            logits_packed = critic_logits(critic_cuda, packed_cuda, validate=False)
            values_packed = critic_values(critic_cuda, packed_cuda, validate=False)
            loss_packed = head_cuda.loss(logits_packed, targets_cuda)
        assert torch.allclose(logits_packed, logits_pad, atol=1e-4)
        assert torch.allclose(values_packed, values_pad, atol=1e-4)
        assert loss_packed.item() == pytest.approx(loss_pad.item(), abs=1e-4)


def test_default_scalar_path_unchanged_and_no_distributional_diagnostics(tmp_path: Path):
    cfg = TrainConfig(
        games_per_iteration=2,
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=1,
        epochs=1,
        **CRITIC,
    )
    res_a = run.train(None, tmp_path / "a", model_config=SMALL_V2, config=cfg)
    res_b = run.train(None, tmp_path / "b", model_config=SMALL_V2, config=cfg)
    assert "distributional_critic" not in res_a["last_diagnostics"]
    assert "out_of_sample_value_mae" in res_a["last_diagnostics"]
    assert "value_mae" in res_a["last_diagnostics"]
    assert res_a["last_diagnostics"] == res_b["last_diagnostics"]

    commit = recovery.read_commit(tmp_path / "a")
    assert set(commit["models"]) == {"actor", "critic", "reference"}
    assert set(commit["optimizers"]) == {"actor", "critic"}
    assert "value_head.hl_gauss_spec" not in commit["models"]["critic"]
    assert commit["models"]["critic"]["value_head.out.weight"].shape == (1, SMALL_V2.d_model)
    models = recovery.Models.restore(commit, cfg)
    assert isinstance(models.critic.value_head, MahjongValueHead)
    assert not is_distributional_critic(models.critic)


@pytest.mark.parametrize("critic_arch", ["full", "privileged"])
def test_hl_gauss_train_resume_parity_and_tamper_rejection(
    tmp_path: Path, critic_arch: str
):
    cfg = TrainConfig(
        games_per_iteration=2,
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=1,
        critic_architecture=critic_arch,
        critic_value_head="hl_gauss",
        critic_hl_gauss_bins=21,
        critic_hl_gauss_v_min=-2.0,
        critic_hl_gauss_v_max=2.0,
        **CRITIC,
    )
    full_dir = tmp_path / f"full-{critic_arch}"
    split_dir = tmp_path / f"split-{critic_arch}"

    res_full = run.train(None, full_dir, model_config=SMALL_V2, config=cfg)
    run.train(None, split_dir, model_config=SMALL_V2, config=cfg, iteration_limit=2)
    res_split = run.resume(split_dir)

    assert res_split["last_diagnostics"] == res_full["last_diagnostics"]
    run.verify_history(full_dir)
    run.verify_history(split_dir)

    diag = res_full["last_diagnostics"]["distributional_critic"]
    assert diag["kind"] == "hl_gauss"
    assert diag["num_bins"] == 21
    assert diag["v_min"] == -2.0
    assert diag["v_max"] == 2.0
    assert diag["sigma"] == pytest.approx(default_hl_gauss_sigma(-2.0, 2.0, 21))
    for key in ("oos_target_ce", "oos_mc_ce", "post_target_ce", "post_mc_ce"):
        assert math.isfinite(diag[key]) and diag[key] >= 0.0
    for block in ("target_support", "mc_support"):
        assert diag[block]["count"] > 0
        assert diag[block]["in_support_rate"] + diag[block]["clipped_rate"] == pytest.approx(1.0)

    c_full = recovery.read_commit(full_dir)
    c_split = recovery.read_commit(split_dir)
    for model_key in ("actor", "critic"):
        for k, v in c_full["models"][model_key].items():
            assert torch.equal(v, c_split["models"][model_key][k])

    # Tampering hl_gauss_spec (same num_bins/shapes, different sigma) is rejected.
    bad_state = {
        k: v.clone() for k, v in c_full["models"]["critic"].items()
    }
    bad_state["value_head.hl_gauss_spec"][-1] += 0.1
    models = recovery.Models.restore(c_full, cfg)
    with pytest.raises(ValueError, match="HL-Gauss"):
        recovery.load_model_state(models.critic, bad_state, "Critic")

    # Tampering commit config to scalar while keeping HL-Gauss weights is rejected.
    tampered_dir = tmp_path / f"tampered-{critic_arch}"
    run.train(None, tampered_dir, model_config=SMALL_V2, config=cfg, iteration_limit=1)
    tampered = recovery.read_commit(tampered_dir)
    for key in (
        "critic_value_head",
        "critic_hl_gauss_bins",
        "critic_hl_gauss_v_min",
        "critic_hl_gauss_v_max",
        "critic_hl_gauss_sigma",
    ):
        tampered["config"].pop(key, None)
    recovery.write_commit(tampered_dir, tampered)
    with pytest.raises(ValueError):
        run.resume(tampered_dir)


@pytest.mark.parametrize("critic_arch", ["full", "privileged"])
def test_hl_gauss_export_and_snapshot_isolation(tmp_path: Path, critic_arch: str):
    cfg = TrainConfig(
        games_per_iteration=2,
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=2,
        publication_interval=1,
        epochs=1,
        critic_architecture=critic_arch,
        critic_value_head="hl_gauss",
        critic_hl_gauss_bins=21,
        **CRITIC,
    )
    run_dir = tmp_path / f"run-{critic_arch}"
    export_path = tmp_path / f"export-{critic_arch}.pt"
    run.train(None, run_dir, model_config=SMALL_V2, config=cfg)
    run.export_policy(run_dir, export_path)

    loaded = load_policy_checkpoint(export_path)
    assert loaded.role == ROLE_POLICY
    assert isinstance(loaded.model, MahjongTransformerPolicy)
    state_keys = set(loaded.model.state_dict())
    assert not any("value_head" in k or "hl_gauss" in k for k in state_keys)
    raw = torch.load(export_path, map_location="cpu", weights_only=True)
    assert not any("value_head" in k or "hl_gauss" in k for k in raw["model_state"])

    # Published snapshots are also pure Actor policies.
    snap_files = sorted((run_dir / "snapshots").glob("*.pt"))
    assert len(snap_files) >= 2
    for snap in snap_files:
        snap_raw = torch.load(snap, map_location="cpu", weights_only=True)
        assert not any(
            "value_head" in k or "hl_gauss" in k for k in snap_raw["model_state"]
        )

    # Exported checkpoint runs FrozenPolicy inference cleanly.
    frozen = FrozenPolicy(export_path)
    assert frozen.encoding_version == 2


@pytest.mark.parametrize(
    "label,overrides",
    [
        (
            "full_hl_caug",
            dict(critic_architecture="full", critic_suit_augmentation=True),
        ),
        (
            "full_hl_baux",
            dict(
                critic_architecture="full",
                belief_aux_hand_coef=0.05,
                belief_aux_tenpai_coef=0.10,
                belief_aux_danger_coef=0.10,
            ),
        ),
        (
            "full_hl_caug_baux",
            dict(
                critic_architecture="full",
                critic_suit_augmentation=True,
                belief_aux_hand_coef=0.05,
                belief_aux_tenpai_coef=0.10,
                belief_aux_danger_coef=0.10,
            ),
        ),
        (
            "priv_hl_caug_baux",
            dict(
                critic_architecture="privileged",
                critic_suit_augmentation=True,
                belief_aux_hand_coef=0.05,
                belief_aux_tenpai_coef=0.10,
                belief_aux_danger_coef=0.10,
            ),
        ),
        (
            "full_hl_immediate_pfsp",
            dict(
                critic_architecture="full",
                reward_mode="immediate",
                opponent_sampling="pfsp",
            ),
        ),
        (
            "narrow_support_truncation",
            dict(
                critic_architecture="full",
                mode_weights=(0, 0, 100),
                critic_hl_gauss_v_min=-0.05,
                critic_hl_gauss_v_max=0.05,
                critic_hl_gauss_bins=11,
            ),
        ),
    ],
)
def test_hl_gauss_composable_combinations(
    tmp_path: Path, label: str, overrides: dict
):
    opts = dict(overrides)
    bins = opts.pop("critic_hl_gauss_bins", 21)
    cfg = TrainConfig(
        games_per_iteration=2,
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=1,
        actor_gradient_probe_interval=1,
        critic_value_head="hl_gauss",
        critic_hl_gauss_bins=bins,
        **CRITIC,
        **opts,
    )
    run_dir = tmp_path / label
    run.train(None, run_dir, model_config=SMALL_V2, config=cfg, iteration_limit=2)
    res = run.resume(run_dir)
    run.verify_history(run_dir)

    diag = res["last_diagnostics"]
    assert "distributional_critic" in diag
    dc = diag["distributional_critic"]
    for key in ("oos_target_ce", "oos_mc_ce", "post_target_ce", "post_mc_ce"):
        assert math.isfinite(dc[key]) and dc[key] >= 0.0
    assert math.isfinite(diag["out_of_sample_value_mae"])
    assert math.isfinite(diag["value_mae"])
    assert "actor_gradient_variance" in diag
    if cfg.belief_aux_enabled:
        assert "belief_aux" in diag
    if label == "narrow_support_truncation":
        # Non-zero outcomes in real games must trigger recorded out-of-support clipping.
        assert dc["mc_support"]["clipped_rate"] > 0.0
        assert dc["mc_support"]["below_support_rate"] + dc["mc_support"]["above_support_rate"] == pytest.approx(
            dc["mc_support"]["clipped_rate"]
        )

    export_path = tmp_path / f"{label}-export.pt"
    run.export_policy(run_dir, export_path)
    raw = torch.load(export_path, map_location="cpu", weights_only=True)
    assert not any("value_head" in k or "hl_gauss" in k for k in raw["model_state"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "label,critic_arch,caug,baux",
    [
        ("full_hl_combo", "full", True, True),
        ("priv_hl_combo", "privileged", True, True),
    ],
)
def test_hl_gauss_cuda_amp_packed_and_resume(
    tmp_path: Path, label: str, critic_arch: str, caug: bool, baux: bool
):
    cfg = TrainConfig(
        device="cuda:0",
        games_per_iteration=4,
        concurrent_games=4,
        batch_size=16,
        minibatch_size=32,
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=1,
        amp=True,
        cuda_graphs=True,
        packed_attention=True,
        length_bucketing=True,
        torch_compile=False,
        actor_gradient_probe_interval=1,
        critic_architecture=critic_arch,
        critic_value_head="hl_gauss",
        critic_hl_gauss_bins=51,
        critic_hl_gauss_v_min=-2.0,
        critic_hl_gauss_v_max=2.0,
        critic_suit_augmentation=caug,
        belief_aux_hand_coef=0.05 if baux else 0.0,
        belief_aux_tenpai_coef=0.10 if baux else 0.0,
        belief_aux_danger_coef=0.10 if baux else 0.0,
        **CRITIC,
    )
    run_dir = tmp_path / label
    r1 = run.train(None, run_dir, model_config=SMALL_V2, config=cfg, iteration_limit=2)
    assert r1["last_diagnostics"]["critic_optimizer_steps"] > 0
    r2 = run.resume(run_dir)
    assert r2["last_diagnostics"]["critic_optimizer_steps"] > r1["last_diagnostics"]["critic_optimizer_steps"]
    run.verify_history(run_dir)

    dc = r2["last_diagnostics"]["distributional_critic"]
    for key in ("oos_target_ce", "oos_mc_ce", "post_target_ce", "post_mc_ce"):
        assert math.isfinite(dc[key]) and dc[key] >= 0.0
    assert math.isfinite(r2["last_diagnostics"]["out_of_sample_value_mae"])
    assert math.isfinite(r2["last_diagnostics"]["value_mae"])

    export_path = tmp_path / f"{label}.pt"
    run.export_policy(run_dir, export_path)
    raw = torch.load(export_path, map_location="cpu", weights_only=True)
    assert not any("value_head" in k or "hl_gauss" in k for k in raw["model_state"])
