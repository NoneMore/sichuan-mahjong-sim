"""End-to-end verification of Encoding v2 Transformer PPO and mixed v1/v2 self-play."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import replace
from types import SimpleNamespace

import mahjong_bc.checkpoint as bc_io
import mahjong_eval
import numpy as np
import pytest
import torch
from mahjong_bc import (
    CANDIDATE_FIELDS,
    GLOBAL_FIELDS,
    HISTORY_FIELDS,
    VOCABS,
    ConfigurationError,
    DecisionInputsV2,
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    pad_decision_inputs_v2,
)
from mahjong_bc.transformer import MultiHeadAttention
from mahjong_eval import arena
from mahjong_eval import cli as eval_cli
from mahjong_eval.execution import (
    AcceptedDecision,
    DecisionRequest,
    NativeTeacher,
    execute_games,
)
from mahjong_eval.inference import FrozenPolicy
from mahjong_rl import cli, profiling, rollout, run, training
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl._rollout_runtime import RolloutRuntime
from mahjong_rl.config import TrainConfig
from mahjong_rl.encoding import StepV2, adapter_for_encoding
from mahjong_rl.model import FiniteChecks, critic_values, legal_log_probs
from mahjong_rl.planning import LEARNER, TEACHER, Snapshot, build_plan
from mahjong_rl.recovery import COMMIT_NAME, SNAPSHOT_DIR, Models, read_commit
from mahjong_rl.rollout import Behavior, Collector, LearnerSelector, decision_key
from torch import nn

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA GPU",
)


@pytest.fixture
def small_v2_model():
    return build_policy(SMALL_V2, seed=29)


@pytest.fixture
def v2_checkpoint(tmp_path, small_v2_model):
    path = tmp_path / "v2_init.pt"
    bc_io.save_checkpoint(path, small_v2_model, role="policy")
    return path


def _assert_zero_dropout(model: nn.Module) -> None:
    if hasattr(model, "config") and hasattr(model.config, "dropout"):
        assert model.config.dropout == 0.0
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            assert module.p == 0.0
        elif isinstance(module, MultiHeadAttention):
            assert module.dropout == 0.0


def test_v2_full_game_rollout_log_prob_parity_and_no_hidden_info_leakage(
    small_v2_model,
):
    config = TrainConfig(
        games_per_iteration=3,
        mode_weights=(1, 1, 1),
        concurrent_games=2,
        batch_size=8,
        minibatch_size=32,
        length_bucketing=True,
        teacher_cache_bytes=0,
    )
    models = Models.create(small_v2_model, config)
    assert isinstance(models.actor, MahjongTransformerPolicy)
    assert isinstance(models.critic, MahjongValueNetwork)
    _assert_zero_dropout(models.actor)
    _assert_zero_dropout(models.critic)
    _assert_zero_dropout(models.reference)

    snapshot = Snapshot("v2-eq", 0, "0" * 64)
    plan, _, _ = build_plan(
        config,
        "v2-eq",
        1,
        0,
        {"2N2P": 0, "2N2T": 0},
        (snapshot,),
        random.Random(7),
    )

    def run_collect(use_slow_on_decision: bool):
        gen = torch.Generator().manual_seed(99)
        runtime = RolloutRuntime(
            models.actor,
            torch.device("cpu"),
            gen,
            config.history_capacity,
        )
        runtime.adopt(snapshot, models.actor)
        history = runtime.history_selectors(plan)
        learner = LearnerSelector(
            models.actor,
            torch.device("cpu"),
            gen,
            1,
        )
        assert learner.encoding_version == 2
        if not use_slow_on_decision:
            out, _ = rollout.collect(plan, learner, history, config, "ppo", None)
            return out, gen.get_state()

        collector = Collector(
            1, "ppo", adapter=learner.adapter, forced_from_terminal=False
        )
        result = execute_games(
            [item.spec for item in plan],
            policies={LEARNER: learner, **history, TEACHER: NativeTeacher()},
            batch_size=config.batch_size,
            concurrent_games=config.concurrent_games,
            decision_limit=config.decision_limit,
            on_decision=collector.accept,
        )
        return collector.complete(plan, result.games), gen.get_state()

    fast_out, fast_rng = run_collect(use_slow_on_decision=False)
    slow_out, slow_rng = run_collect(use_slow_on_decision=True)

    # Native fast-forward and slow on_decision must agree identically on v2.
    assert torch.equal(fast_rng, slow_rng)
    assert fast_out.diagnostics == slow_out.diagnostics
    assert fast_out.games == slow_out.games
    dist = fast_out.diagnostics["history_length_distribution"]
    assert dist is not None
    assert dist["count"] > 0
    assert dist["min"] >= 0
    assert dist["max"] >= dist["p99"] >= dist["p90"] >= dist["p50"] >= dist["min"]
    assert dist["truncated_decisions"] == 0

    all_steps = [s for traj in fast_out.trajectories for s in traj.steps]
    assert len(all_steps) > 0

    draw_kind = VOCABS["history_event_kind"].values["draw"]
    unknown_tile = VOCABS["tile"].unknown
    kind_col = HISTORY_FIELDS["kind"]
    actor_col = HISTORY_FIELDS["actor_seat"]
    tile_col = HISTORY_FIELDS["tile"]

    # Check read-only owned snapshots, legal actions, and zero hidden info leakage.
    for step in all_steps:
        assert isinstance(step, StepV2)
        assert 0 <= step.behavior.index < step.candidate_count
        assert step.behavior.log_prob <= 0.0
        for arr in (
            step.tiles,
            step.players,
            step.player_scores,
            step.global_features,
            step.history,
            step.candidates,
        ):
            assert not arr.flags.writeable
            assert arr.flags["OWNDATA"]
        if len(step.history):
            opp_draws = (step.history[:, kind_col] == draw_kind) & (
                step.history[:, actor_col] != 0
            )
            if opp_draws.any():
                assert (step.history[opp_draws, tile_col] == unknown_tile).all()

    # Rollout log_prob and batched pre-optimize Critic values match recomputation.
    with torch.no_grad():
        sample_steps = all_steps[: min(24, len(all_steps))]
        for step in sample_steps:
            solo = pad_decision_inputs_v2([step])
            logs = legal_log_probs(models.actor, solo)
            assert logs[0, step.behavior.index].item() == pytest.approx(
                step.behavior.log_prob, abs=2e-5
            )

        opt = OptimizeRuntime(models, config)
        original, targets, rollout_values = opt._prepare_batches(fast_out, 1, ppo=True)
        assert len(rollout_values) == len(all_steps)
        assert not torch.equal(original.eval_order, torch.arange(len(all_steps)))
        for step, value in zip(
            sample_steps, rollout_values[: len(sample_steps)], strict=True
        ):
            solo = pad_decision_inputs_v2([step])
            assert critic_values(models.critic, solo)[0].item() == pytest.approx(
                value.item(), abs=2e-5
            )

        for adapter in (
            adapter_for_encoding(models.actor.encoding_version),
            adapter_for_encoding(
                models.actor.encoding_version,
                history_batch_capacity=max(dist["max"] + 4, 64),
                candidate_batch_capacity=32,
            ),
        ):
            batches = OptimizeBatches(targets.rows, config, ppo=True, adapter=adapter)
            batches.bind_targets(targets)
            batch = batches.batch(torch.arange(len(sample_steps)), training=True)
            assert batch.policy is not None
            if adapter.history_batch_capacity is not None:
                assert (
                    batch.policy.inputs.history_capacity
                    >= adapter.history_batch_capacity
                )
            if adapter.candidate_batch_capacity is not None:
                assert (
                    batch.policy.inputs.candidate_count
                    >= adapter.candidate_batch_capacity
                )
            logs = legal_log_probs(models.actor, batch.policy.inputs, validate=False)
            recomputed = logs.gather(1, batch.policy.selected[:, None]).squeeze(1)
            torch.testing.assert_close(
                recomputed, batch.policy.old_logs, rtol=0, atol=2e-5
            )
            recomputed_v = critic_values(
                models.critic, batch.critic_inputs, validate=False
            )
            torch.testing.assert_close(
                recomputed_v, rollout_values[: len(sample_steps)], rtol=0, atol=2e-5
            )

        # Before any update, OptimizeRuntime._evaluate must see zero clipping and ~0 old/new KL.
        eval_metrics = opt._evaluate(original)
        assert eval_metrics["clipping_fraction"] == 0.0
        assert eval_metrics["approx_old_new_kl"] == pytest.approx(0.0, abs=1e-6)


def test_v2_padding_invariance_disjoint_params_finite_grads_and_validation(
    small_v2_model,
):
    config = TrainConfig(
        games_per_iteration=1,
        mode_weights=(1, 0, 0),
        concurrent_games=1,
        batch_size=8,
        epochs=1,
        minibatch_size=16,
    )
    models = Models.create(small_v2_model, config)

    # Actor, Critic, and Reference must have disjoint parameter storage.
    all_params = (
        list(models.actor.parameters())
        + list(models.critic.parameters())
        + list(models.reference.parameters())
    )
    assert len({p.untyped_storage().data_ptr() for p in all_params}) == len(all_params)
    assert all(not p.requires_grad for p in models.reference.parameters())

    env = mahjong_eval.Env(encoding_version=2)
    decision = env.reset(7)
    decisions = []
    while not isinstance(decision, mahjong_eval.Terminal) and len(decisions) < 20:
        if decision.candidate_count > 1:
            decisions.append(decision)
        decision = env.step(decision.decision_id, 0)
    assert len(decisions) >= 4

    # Padded history and padded candidates must be inert.
    dynamic = pad_decision_inputs_v2(decisions)
    static = pad_decision_inputs_v2(
        decisions,
        history_capacity=dynamic.history_capacity + 7,
        candidate_capacity=dynamic.candidate_count + 5,
    )
    assert static.history_capacity == dynamic.history_capacity + 7
    assert static.candidate_count == dynamic.candidate_count + 5

    with torch.no_grad():
        dyn_logits = models.actor(dynamic, validate=False)
        sta_logits = models.actor(static, validate=False)
        torch.testing.assert_close(
            dyn_logits[dynamic.mask],
            sta_logits[:, : dynamic.candidate_count][dynamic.mask],
            rtol=0,
            atol=1e-5,
        )
        dyn_v = models.critic(dynamic, validate=False)
        sta_v = models.critic(static, validate=False)
        torch.testing.assert_close(dyn_v, sta_v, rtol=0, atol=1e-5)

    # Corrupt masked history/candidates with valid in-vocab zeros: still invariant.
    corrupted = replace(
        static,
        history=static.history.clone(),
        candidates=static.candidates.clone(),
    )
    corrupted.history[~corrupted.history_mask] = 0
    corrupted.candidates[~corrupted.candidate_mask] = 0
    with torch.no_grad():
        torch.testing.assert_close(
            models.actor(corrupted, validate=False)[corrupted.mask],
            sta_logits[static.mask],
            rtol=0,
            atol=1e-5,
        )

    # PPO actor loss + critic loss yield finite gradients on every Actor & Critic param.
    checks = FiniteChecks()
    logs = legal_log_probs(models.actor, static, checks=checks, validate=False)
    with torch.no_grad():
        ref_logs = legal_log_probs(
            models.reference, static, checks=checks, validate=False
        )
    selected = torch.zeros(static.batch_size, dtype=torch.int64)
    old_logs = logs.detach().gather(1, selected[:, None]).squeeze(1)
    ratio, _, kl, entropy = training.policy_terms(
        logs, ref_logs, static.mask, selected, old_logs, checks=checks
    )
    advantages = torch.linspace(-1.0, 1.0, static.batch_size)
    a_loss = training.actor_loss(
        ratio, advantages, kl, entropy, config, config.entropy_coef
    )
    checks.validate()
    a_loss.backward()
    for name, param in models.actor.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert all(p.grad is None for p in models.reference.parameters())

    c_checks = FiniteChecks()
    c_loss = torch.nn.functional.huber_loss(
        critic_values(models.critic, static, checks=c_checks, validate=False),
        torch.zeros(static.batch_size),
    )
    c_checks.validate()
    c_loss.backward()
    for name, param in models.critic.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name

    # Collector rejects malformed v2 decisions before storing.
    sample = decisions[-1]
    spec = mahjong_eval.execution.GameSpec("bad", 7, ("N",) * 4)

    def _mock_decision(**overrides):
        base = {
            "encoding_version": 2,
            "decision_id": 1,
            "actor_seat": 0,
            "stage": sample.stage,
            "candidate_count": sample.candidate_count,
            "history_len": sample.history_len,
            "tiles": sample.tiles.copy(),
            "players": sample.players.copy(),
            "player_scores": sample.player_scores.copy(),
            "global_features": sample.global_features.copy(),
            "history": sample.history.copy(),
            "candidates": sample.candidates.copy(),
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    bad_candidates = sample.candidates.copy()
    bad_candidates[0, CANDIDATE_FIELDS["kind"]] = VOCABS["action_kind"].padding
    bad_global = sample.global_features.copy()
    bad_global[GLOBAL_FIELDS["history_availability"]] = VOCABS[
        "history_availability"
    ].values["unavailable"]

    for kwargs, match in (
        ({"stage": 99}, "stage"),
        ({"candidates": bad_candidates}, "real action kind"),
        ({"history_len": max(0, len(sample.history) - 1) if len(sample.history) else -1}, "history_len"),
        ({"global_features": bad_global, "history_len": max(1, sample.history_len)}, "Unavailable"),
    ):
        d = _mock_decision(**kwargs)
        req = DecisionRequest(spec.game_id, spec.seed, "N", d)
        beh = Behavior(decision_key(req), 1, 0, -0.5)
        with pytest.raises(ValueError, match=match):
            Collector(1, "ppo", adapter=adapter_for_encoding(2)).accept(
                AcceptedDecision(req, 0, False, beh)
            )


def test_v2_cpu_e2e_smoke_pretrained_dropout_and_random_init(tmp_path):
    # 1) Pretrained checkpoint with dropout=0.1 -> normalized to dropout=0.0 in PPO.
    pretrained_cfg = replace(SMALL_V2, dropout=0.1)
    pretrained_model = build_policy(pretrained_cfg, seed=11)
    pretrained_path = tmp_path / "pretrained_dropout.pt"
    bc_io.save_checkpoint(pretrained_path, pretrained_model, role="best")

    cfg_path = tmp_path / "rl_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "games_per_iteration": 3,
                "mode_weights": [1, 1, 1],
                "concurrent_games": 2,
                "batch_size": 8,
                "minibatch_size": 32,
                "epochs": 1,
                "warmup_iterations": 1,
                "ppo_iterations": 1,
                "history_capacity": 1,
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "v2-pretrained-run"
    assert (
        cli.main(
            [
                "train",
                "--checkpoint",
                str(pretrained_path),
                "--config",
                str(cfg_path),
                "--iteration-limit",
                "1",
                "--run-dir",
                str(run_dir),
            ]
        )
        == 0
    )
    warmup = read_commit(run_dir)
    assert warmup["progress"]["warmup"] == 1 and warmup["progress"]["ppo"] == 0
    assert not warmup["optimizers"]["actor"]["state"]
    assert warmup["optimizers"]["critic"]["state"]
    for k, v in pretrained_model.state_dict().items():
        torch.testing.assert_close(v, warmup["models"]["actor"][k], rtol=0, atol=0)
        torch.testing.assert_close(v, warmup["models"]["reference"][k], rtol=0, atol=0)

    # Unlink original checkpoint and resume + extend PPO budget.
    pretrained_path.unlink()
    assert cli.main(["resume", "--ppo-iterations", "2", "--run-dir", str(run_dir)]) == 0
    final = read_commit(run_dir)
    assert final["progress"]["ppo"] == 2 and final["progress"]["version"] == 3
    assert any(
        not torch.equal(v, final["models"]["actor"][k])
        for k, v in pretrained_model.state_dict().items()
    )
    assert cli.main(["verify-history", "--run-dir", str(run_dir)]) == 0

    export_path = tmp_path / "v2_exported.pt"
    assert cli.main(["export", "--run-dir", str(run_dir), "--out", str(export_path)]) == 0
    loaded = load_policy_checkpoint(export_path)
    assert loaded.encoding_version == 2
    assert loaded.model_config.dropout == 0.0
    _assert_zero_dropout(loaded.model)

    # Exported policy evaluates cleanly in Arena vs Native Teacher.
    val_seed = next(
        s for s in range(100) if mahjong_eval.seed_split(s) == "validation"
    )
    arena_dir = tmp_path / "v2-arena"
    assert (
        eval_cli.main(
            [
                "arena",
                "--policy",
                f"v2=checkpoint:{export_path}",
                "--policy",
                "teacher=native_teacher",
                "--matchup",
                "2v2",
                "--split",
                "validation",
                "--seeds",
                str(val_seed),
                "--out",
                str(arena_dir),
                "--concurrent-games",
                "2",
            ]
        )
        == 0
    )
    assert arena.summarize_arena_run(arena_dir)["games"] == 6

    # 2) Random initialization via CLI --model-config (dropout=0.0 required).
    bad_model_cfg = tmp_path / "bad_model.json"
    bad_model_cfg.write_text(json.dumps(pretrained_cfg.to_dict()), encoding="utf-8")
    assert (
        cli.main(
            [
                "train",
                "--model-config",
                str(bad_model_cfg),
                "--config",
                str(cfg_path),
                "--run-dir",
                str(tmp_path / "reject-dropout"),
            ]
        )
        == 1
    )
    assert not (tmp_path / "reject-dropout" / COMMIT_NAME).exists()

    good_model_cfg = tmp_path / "good_model.json"
    good_model_cfg.write_text(json.dumps(SMALL_V2.to_dict()), encoding="utf-8")
    rand_dir = tmp_path / "v2-random-run"
    assert (
        cli.main(
            [
                "train",
                "--model-config",
                str(good_model_cfg),
                "--config",
                str(cfg_path),
                "--run-dir",
                str(rand_dir),
            ]
        )
        == 0
    )
    rand_commit = read_commit(rand_dir)
    assert rand_commit["progress"]["version"] == 2
    assert rand_commit["initial_checkpoint"]["encoding_version"] == 2
    rand_export = tmp_path / "v2_random_exported.pt"
    assert cli.main(["export", "--run-dir", str(rand_dir), "--out", str(rand_export)]) == 0
    assert load_policy_checkpoint(rand_export).encoding_version == 2


def test_v2_atomic_recovery_replay_and_profiling(tmp_path, v2_checkpoint, monkeypatch):
    config = TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 1, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=32,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
    )
    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="b" * 32))
    control = tmp_path / "control"
    interrupted = tmp_path / "interrupted"

    control_res = run.train(v2_checkpoint, control, config=config)
    assert len(control_res["performance"]) == 2
    for perf in control_res["performance"]:
        assert perf["rollout_seconds"] > 0
        assert perf["optimize_seconds"] > 0
        assert perf["throughput"]["rollout_decisions_per_second"] > 0
        assert perf["history_length_distribution"]["count"] > 0
        assert perf["gpu_memory"] is None

    run.train(v2_checkpoint, interrupted, config=config, iteration_limit=1)
    real_write = run.write_commit

    def fail_commit(path, state):
        if state["progress"]["version"] == 2:
            raise OSError("injected v2 commit failure")
        real_write(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_commit)
        with pytest.raises(OSError, match="injected v2 commit"):
            run.resume(interrupted)

    profile_dir = tmp_path / "v2-profile"
    run.resume(
        interrupted,
        profiling=profiling.ProfileOptions(profile_dir, trace=True),
    )

    c_state = read_commit(control)
    r_state = read_commit(interrupted)
    for k, v in c_state["models"]["actor"].items():
        torch.testing.assert_close(v, r_state["models"]["actor"][k], rtol=0, atol=0)
    for k, v in c_state["models"]["critic"].items():
        torch.testing.assert_close(v, r_state["models"]["critic"][k], rtol=0, atol=0)
    assert c_state["last_diagnostics"] == r_state["last_diagnostics"]

    prof = json.loads((profile_dir / "iteration-000002.json").read_text(encoding="utf-8"))
    assert prof["rollout_seconds"] > 0
    assert prof["optimize_seconds"] > 0
    assert prof["optimize_rows_per_second"] > 0
    assert prof["history_length_distribution"] == r_state["last_diagnostics"]["history_length_distribution"]
    assert prof["gpu_memory"] is None
    assert prof["rollout"]["learner_valid_history_events"] <= prof["rollout"]["learner_padded_history_events"]
    assert prof["optimize"]["valid_history_events"] <= prof["optimize"]["padded_history_events"]
    assert prof["trace"] == "iteration-000002.trace.json.gz"


@pytest.mark.parametrize("window", [0, 16])
def test_v2_history_window_consistency_across_training_recovery_and_inference(
    tmp_path, window,
):
    config = TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 1, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=32,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
        max_history_len=window,
        history_batch_capacity=window,
        candidate_batch_capacity=16,
    )
    run_dir = tmp_path / "window-run"
    run.train(
        None, run_dir, config=config, model_config=SMALL_V2, iteration_limit=1
    )
    run.resume(run_dir)
    commit = read_commit(run_dir)
    dist = commit["last_diagnostics"]["history_length_distribution"]
    assert dist["max_history_len"] == window
    assert dist["windowed_max"] <= window
    assert dist["max"] > window
    assert dist["truncated_decisions"] > 0

    export = tmp_path / "window_policy.pt"
    run.export_policy(run_dir, export)
    loaded = load_policy_checkpoint(export)
    assert loaded.metrics["max_history_len"] == window

    policy = FrozenPolicy(export)
    assert policy.max_history_len == window

    # Compare inference on a full decision against explicit recent-event padding.
    env = mahjong_eval.Env(encoding_version=2)
    d = env.reset(7)
    long_decision = None
    while not isinstance(d, mahjong_eval.Terminal):
        if d.candidate_count > 1 and d.history_len > window + 5:
            long_decision = d
            break
        d = env.step(d.decision_id, 0)
    assert long_decision is not None

    expected_batch = pad_decision_inputs_v2([long_decision], max_history_len=window)
    with torch.no_grad():
        expected_idx = int(
            loaded.model(expected_batch)[0, : long_decision.candidate_count].argmax()
        )
    assert policy.select_indices([long_decision]) == [expected_idx]

    # Conflicting history windows are rejected in inference and downstream RL.
    with pytest.raises(ConfigurationError, match="max_history_len"):
        FrozenPolicy(export, max_history_len=window + 4)
    with pytest.raises(ValueError, match="max_history_len"):
        run.train(
            export,
            tmp_path / "mismatch-run",
            config=replace(config, max_history_len=window + 4),
        )


def test_mixed_v1_v2_self_play_and_recovery(tmp_path, bc_checkpoint, v2_checkpoint):
    # 1) v2 Transformer learner with frozen v1 ResNet opponent + Native Teacher.
    v1_copy = tmp_path / "external_v1.pt"
    shutil.copyfile(bc_checkpoint, v1_copy)
    v2_run_dir = tmp_path / "v2-vs-v1"
    cfg_v2 = TrainConfig(
        games_per_iteration=6,
        mode_weights=(1, 4, 1),
        concurrent_games=3,
        batch_size=8,
        epochs=1,
        minibatch_size=32,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
        frozen_opponents=(str(v1_copy),),
    )
    run.train(v2_checkpoint, v2_run_dir, config=cfg_v2, iteration_limit=1)
    # Remove original external v1 file; resume must load from run snapshots by SHA-256.
    v1_copy.unlink()
    run.resume(v2_run_dir)
    assert run.verify_history(v2_run_dir)["verified_iterations"] == 2
    full = run.status(v2_run_dir, include_games=True)
    opponents = [
        g["opponent"]
        for it in full["iterations"]
        for g in it["games"]
        if g["opponent"] is not None
    ]
    assert any(opp.get("encoding_version") == 1 for opp in opponents)
    assert any("publication_index" in opp for opp in opponents)
    assert len(read_commit(v2_run_dir)["frozen_opponents"]) == 1

    # 2) v1 ResNet learner with frozen v2 Transformer opponent + Native Teacher.
    v1_run_dir = tmp_path / "v1-vs-v2"
    cfg_v1 = TrainConfig(
        games_per_iteration=4,
        mode_weights=(0, 3, 1),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=32,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
        frozen_opponents=(str(v2_checkpoint),),
    )
    run.train(bc_checkpoint, v1_run_dir, config=cfg_v1)
    assert run.verify_history(v1_run_dir)["verified_iterations"] == 2
    v1_full = run.status(v1_run_dir, include_games=True)
    v1_opps = [
        g["opponent"]
        for it in v1_full["iterations"]
        for g in it["games"]
        if g["opponent"] is not None
    ]
    assert any(opp.get("encoding_version") == 2 for opp in v1_opps)


@CUDA
def test_v2_cuda_smoke_telemetry_and_cuda_graph_readiness(tmp_path):
    # CUDA Graph capture and SDPA fast paths do not require deterministic cuBLAS;
    # temporarily relax session deterministic flag for this GPU test.
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        config = TrainConfig(
            device="cuda:0",
            games_per_iteration=3,
            mode_weights=(1, 1, 1),
            concurrent_games=3,
            batch_size=16,
            epochs=1,
            minibatch_size=32,
            warmup_iterations=1,
            ppo_iterations=1,
            history_capacity=1,
            max_history_len=32,
            history_batch_capacity=32,
            candidate_batch_capacity=24,
        )
        run_dir = tmp_path / "v2-cuda"
        profile_dir = tmp_path / "v2-cuda-profile"
        result = run.train(
            None,
            run_dir,
            config=config,
            model_config=SMALL_V2,
            profiling=profiling.ProfileOptions(profile_dir, skip=1, iterations=1),
        )
        assert result["progress"]["ppo"] == 1
        assert len(result["performance"]) == 2
        gpu_mem = result["performance"][-1]["gpu_memory"]
        assert gpu_mem is not None
        assert gpu_mem["max_allocated_bytes"] > 0
        assert gpu_mem["max_reserved_bytes"] >= gpu_mem["max_allocated_bytes"]

        prof = json.loads(
            (profile_dir / "iteration-000002.json").read_text(encoding="utf-8")
        )
        assert prof["gpu_memory"]["max_allocated_bytes"] > 0
        assert prof["rollout_seconds"] > 0
        assert prof["optimize_seconds"] > 0

        # Verify static-capacity v2 Actor & Critic forward with validate=False
        # captures and replays cleanly in a CUDA Graph (zero host sync in forward).
        env = mahjong_eval.Env(encoding_version=2)
        d = env.reset(7)
        samples = []
        while not isinstance(d, mahjong_eval.Terminal) and len(samples) < 4:
            if d.candidate_count > 1:
                samples.append(d)
            d = env.step(d.decision_id, 0)
        static_batch = pad_decision_inputs_v2(
            samples,
            max_history_len=32,
            history_capacity=32,
            candidate_capacity=24,
        ).to("cuda:0")

        policy = build_policy(SMALL_V2, seed=41).to("cuda:0").eval()
        critic = MahjongValueNetwork.from_policy(policy).to("cuda:0").eval()
        with torch.no_grad():
            eager_logits = policy.score(static_batch, validate=False)
            eager_values = critic(static_batch, validate=False)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                policy.score(static_batch, validate=False)
                critic(static_batch, validate=False)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            g_logits = policy.score(static_batch, validate=False)
            g_values = critic(static_batch, validate=False)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(g_logits, eager_logits, rtol=0, atol=1e-5)
        torch.testing.assert_close(g_values, eager_values, rtol=0, atol=1e-5)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
