"""Asymmetric privileged Critic, hidden channel isolation, and recovery tests."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import mahjong_eval
import numpy as np
import pytest
import torch
from mahjong_bc import TransformerConfig, build_policy, load_policy_checkpoint
from mahjong_eval.execution import (
    AcceptedDecision,
    GameSpec,
    execute_games,
)
from mahjong_rl import _optimize_runtime, rollout, run, training
from mahjong_rl.asymmetric import (
    HIDDEN_EXCHANGE_SENTINEL,
    PrivilegedCritic,
    PrivilegedInputs,
    PrivilegedState,
    capture_privileged_state,
)
from mahjong_rl.config import TrainConfig
from mahjong_rl.encoding import PrepackedV2Table, StepV2
from mahjong_rl.model import FiniteChecks, critic_values
from mahjong_rl.planning import Snapshot, build_plan
from mahjong_rl.recovery import Models, read_commit, write_commit
from mahjong_rl.profiling import ProfileOptions
from mahjong_rl.rollout import LearnerSelector

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
PRIVILEGED = dict(
    critic_architecture="privileged",
    critic_d_model=32,
    critic_layers=1,
    critic_heads=4,
    critic_ffn_hidden=64,
)


@pytest.fixture
def small_v2_model():
    return build_policy(SMALL_V2, seed=29)


def _privileged_inputs(batch: int = 3, *, seed: int = 0) -> PrivilegedInputs:
    gen = torch.Generator().manual_seed(seed)
    return PrivilegedInputs(
        tiles=torch.zeros((batch, 27, 27), dtype=torch.uint8),
        players=torch.zeros((batch, 4, 21), dtype=torch.uint8),
        player_scores=torch.randint(-32, 32, (batch, 4), generator=gen, dtype=torch.int32),
        global_features=torch.zeros((batch, 20), dtype=torch.uint8),
        hand_counts=torch.randint(0, 5, (batch, 4, 27), generator=gen, dtype=torch.uint8),
        pass_locks=torch.randint(0, 2, (batch, 4), generator=gen, dtype=torch.uint8),
        exchanges=torch.randint(
            0, 27, (batch, 4, 3), generator=gen, dtype=torch.uint8
        ),
        exchange_complete=torch.ones(batch, dtype=torch.uint8),
    )


def test_privileged_config_validation_round_trip_and_v1_rejection(
    tmp_path: Path, bc_checkpoint: Path
):
    cfg = TrainConfig.from_dict(
        {
            **PRIVILEGED,
            "critic_d_model": 48,
            "critic_layers": 2,
            "critic_heads": 6,
            "critic_ffn_hidden": 96,
        }
    )
    assert cfg.critic_architecture == "privileged"
    assert cfg.critic_d_model == 48 and cfg.critic_layers == 2
    assert TrainConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()
    for change in (
        {"critic_architecture": "unknown"},
        {"critic_d_model": 0},
        {"critic_layers": 0},
        {"critic_heads": 0},
        {"actor_gradient_probe_interval": -1},
        {"critic_ffn_hidden": 0},
        {"critic_d_model": 33, "critic_heads": 4},
        {"critic_architecture": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            TrainConfig.from_dict(change)
    with pytest.raises(ValueError, match="Encoding v2"):
        run.train(
            bc_checkpoint,
            tmp_path / "v1-aac",
            config=TrainConfig(**PRIVILEGED),
        )


def test_training_hidden_channel_matches_public_facts_without_wall_or_decision_fields():
    assert mahjong_eval.TrainingHidden is mahjong_eval._native.TrainingHidden
    env = mahjong_eval.Env(encoding_version=2)
    decision = env.reset(7)
    names = {name for name in dir(decision) if not name.startswith("__")}
    assert "training_hidden" not in names and "privileged" not in names
    assert "wall" not in names
    hidden_names = {
        name
        for name in dir(env.training_hidden_view())
        if not name.startswith("__")
    }
    assert hidden_names == {"exchange_complete", "exchanges", "hand_counts", "pass_locks"}
    assert not hasattr(env.training_hidden_view(), "wall_remaining_tiles")

    stages = set()
    exchange_seen = False
    concealed_col = mahjong_eval.encoding_v2_contract()["tensors"]["players"]["fields"].index(
        "concealed_count"
    )
    while not isinstance(decision, mahjong_eval.Terminal):
        hidden = env.training_hidden_view()
        assert hidden.hand_counts.dtype == np.uint8
        assert hidden.hand_counts.shape == (4, 27)
        assert hidden.pass_locks.shape == (4,)
        assert hidden.exchanges.shape == (4, 3)
        assert hidden.pass_locks.max() <= 1
        np.testing.assert_array_equal(
            hidden.hand_counts.sum(axis=1), decision.players[:, concealed_col]
        )
        # Own concealed hand counts are the same public tiles the policy sees.
        np.testing.assert_array_equal(
            hidden.hand_counts[0], decision.tiles[:, 3]
        )
        if hidden.exchange_complete:
            exchange_seen = True
            assert (hidden.exchanges < HIDDEN_EXCHANGE_SENTINEL).all()
        else:
            assert (hidden.exchanges == HIDDEN_EXCHANGE_SENTINEL).all()
        stages.add(decision.stage)
        # Mutating the owned hidden snapshot must not affect authoritative state.
        hidden.hand_counts[:] = 255
        decision = env.step(decision.decision_id, 0)
    assert exchange_seen and {0, 1, 2, 3} <= stages


def test_privileged_critic_is_lightweight_history_free_and_checks_inputs(
    small_v2_model,
):
    cfg = TrainConfig(**PRIVILEGED)
    models = Models.create(small_v2_model, cfg)
    assert isinstance(models.critic, PrivilegedCritic)
    assert not hasattr(models.critic, "state_encoder")
    assert not any("history" in key for key in models.critic.state_dict())
    full = Models.create(build_policy(SMALL_V2, seed=29), TrainConfig())
    assert sum(p.numel() for p in models.critic.parameters()) < sum(
        p.numel() for p in full.critic.parameters()
    )
    inputs = _privileged_inputs()
    assert "history" not in {field.name for field in fields(PrivilegedInputs)}
    values = models.critic(inputs)
    assert values.shape == (3,) and torch.isfinite(values).all()
    checks = FiniteChecks()
    critic_values(models.critic, inputs, checks=checks, validate=False)
    checks.validate()

    # Privileged facts must affect valuations; the actor never receives them.
    changed = replace(
        inputs,
        hand_counts=torch.flip(inputs.hand_counts, dims=[1]),
        pass_locks=1 - inputs.pass_locks,
    )
    assert not torch.allclose(models.critic(inputs), models.critic(changed))
    values.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in models.critic.parameters()
    )
    bad = replace(inputs, exchange_complete=torch.full((3,), 27, dtype=torch.uint8))
    with pytest.raises(ValueError, match="boolean"):
        models.critic(bad)
    bad = replace(inputs, hand_counts=inputs.hand_counts[:, :3])
    with pytest.raises(ValueError, match="shape"):
        models.critic(bad)


def test_privileged_state_capture_validates_and_copies():
    env = mahjong_eval.Env(encoding_version=2)
    env.reset(7)
    native = env.training_hidden_view()
    owned = capture_privileged_state(native, trusted_native=True)
    for name in ("hand_counts", "pass_locks", "exchanges"):
        assert getattr(owned, name) is getattr(native, name)
        assert not getattr(owned, name).flags.writeable

    hidden = SimpleNamespace(
        hand_counts=np.ones((4, 27), dtype=np.uint8),
        pass_locks=np.zeros(4, dtype=np.uint8),
        exchanges=np.full((4, 3), HIDDEN_EXCHANGE_SENTINEL, dtype=np.uint8),
        exchange_complete=False,
    )
    state = capture_privileged_state(hidden)
    assert isinstance(state, PrivilegedState)
    assert state is not None and not state.hand_counts.flags.writeable
    hidden.hand_counts[:] = 2
    assert state.hand_counts.max() == 1
    for change in (
        {"hand_counts": np.ones((4, 26), dtype=np.uint8)},
        {"hand_counts": np.full((4, 27), 5, dtype=np.uint8)},
        {"pass_locks": np.full(4, 2, dtype=np.uint8)},
        {"exchange_complete": True},
        {"exchange_complete": 1},
    ):
        bad = SimpleNamespace(
            hand_counts=hidden.hand_counts,
            pass_locks=hidden.pass_locks,
            exchanges=hidden.exchanges,
            exchange_complete=False,
        )
        vars(bad).update(change)
        with pytest.raises(ValueError):
            capture_privileged_state(bad)


def _plan(config: TrainConfig, snapshot: Snapshot):
    return build_plan(
        config,
        "aac-test",
        1,
        0,
        {"2N2P": 0, "2N2T": 0},
        (snapshot,),
        random.Random(7),
    )[0]


def test_rollout_never_evaluates_critic_and_hidden_channel_is_opt_in(
    small_v2_model, monkeypatch
):
    snapshot = Snapshot("aac-rollout", 0, "0" * 64)
    base = dict(
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        history_capacity=1,
    )
    for architecture, expected_mode in (("full", False), ("privileged", True)):
        cfg = TrainConfig(**base, critic_architecture=architecture)
        if architecture == "privileged":
            cfg = replace(cfg, **PRIVILEGED)
        models = Models.create(build_policy(SMALL_V2, seed=29), cfg)
        plan = _plan(cfg, snapshot)
        gen = torch.Generator().manual_seed(7)

        def poisoned(*args, **kwargs):
            raise AssertionError("Critic must not run during rollout")

        monkeypatch.setattr(models.critic, "forward", poisoned)
        learner = LearnerSelector(
            models.actor,
            torch.device("cpu"),
            gen,
            1,
        )
        collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
        steps = [step for traj in collected.trajectories for step in traj.steps]
        assert steps and all(isinstance(step, StepV2) for step in steps)
        assert all((step.privileged is not None) is expected_mode for step in steps)
        for step in steps:
            assert step.behavior.log_prob <= 0.0
            if expected_mode:
                assert not step.privileged.hand_counts.flags.writeable
        monkeypatch.undo()
        # Batched pre-optimize valuation succeeds after the Critic is restored.
        opt = _optimize_runtime.OptimizeRuntime(models, cfg)
        warmup, _, values = opt._prepare_batches(collected, 1, ppo=False)
        assert hasattr(warmup.table, "_history") is not expected_mode
        assert hasattr(warmup.table, "_candidates") is not expected_mode
        assert values.shape == (len(steps),) and torch.isfinite(values).all()
        # Control and privileged actors sample with identical public inputs.
        if architecture == "full":
            control_public = [
                (s.tiles.copy(), s.players.copy(), s.global_features.copy())
                for s in steps[:4]
            ]
        else:
            privileged_public = [
                (s.tiles.copy(), s.players.copy(), s.global_features.copy())
                for s in steps[:4]
            ]
    assert all(
        np.array_equal(a, b)
        for left, right in zip(control_public, privileged_public, strict=True)
        for a, b in zip(left, right, strict=True)
    )


def test_gradient_variance_detects_opposite_equal_norm_vectors():
    vectors = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    stats = training.gradient_statistics(iter(vectors))
    assert stats["actor_gradient_variance"] == 2.0
    assert stats["actor_gradient_mean_norm_sq"] == 0
    assert stats["actor_gradient_noise_ratio"] is None
    vectors = torch.tensor([[1.0, 2.0], [-1.0, 1.0], [2.0, 3.0]])
    stats = training.gradient_statistics(iter(vectors))
    assert stats["actor_gradient_variance"] == pytest.approx(vectors.var(dim=0).sum().item())
    assert stats["actor_gradient_mean_norm_sq"] == pytest.approx(vectors.mean(0).square().sum().item())


def test_values_are_batched_before_ppo_and_diagnostics_are_recorded(
    small_v2_model, monkeypatch,
):
    cfg = TrainConfig(
        length_bucketing=True,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        epochs=1,
        history_capacity=1,
        **PRIVILEGED,
    )
    models = Models.create(small_v2_model, cfg)
    snapshot = Snapshot("aac-values", 0, "0" * 64)
    plan = _plan(cfg, snapshot)
    gen = torch.Generator().manual_seed(7)
    learner = LearnerSelector(
        models.actor,
        torch.device("cpu"),
        gen,
        1,
    )
    collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    rows = training.rollout_rows(collected, 1)
    opt = _optimize_runtime.OptimizeRuntime(models, cfg)
    batches, targets, values = opt._prepare_batches(collected, 1, ppo=True)
    groups = training.gradient_probe_positions(rows, seed=cfg.run_seed, max_rows=16)
    assert len(groups) == 2 and all(len(g) == 16 for g in groups)
    game_sets = [{rows[i].behavior.key[0] for i in g.tolist()} for g in groups]
    assert game_sets[0].isdisjoint(game_sets[1])
    assert not training.gradient_probe_positions(rows[:1], seed=0, max_rows=16)
    rng = torch.get_rng_state()
    expected = opt._actor_gradient_probe(batches, targets, 0)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in models.actor.parameters())
    assert not models.actor_optimizer.state
    probed = _optimize_runtime.OptimizeRuntime(
        deepcopy(models), replace(cfg, actor_gradient_probe_interval=1)
    )
    assert not torch.equal(batches.eval_order, torch.arange(len(rows)))
    batch = batches.batch(batches.eval_positions[0], training=True)
    assert batch.critic_inputs.tiles is batch.policy.inputs.tiles
    assert values.shape == (len(rows),)
    for index, row in enumerate(rows[:4]):
        solo = opt.adapter.pad_decisions([row])
        privileged = PrivilegedInputs(
            tiles=solo.tiles,
            players=solo.players,
            player_scores=solo.player_scores,
            global_features=solo.global_features,
            hand_counts=torch.tensor(row.privileged.hand_counts[None]),
            pass_locks=torch.tensor(row.privileged.pass_locks[None]),
            exchanges=torch.tensor(row.privileged.exchanges[None]),
            exchange_complete=torch.tensor(
                [int(row.privileged.exchange_complete)], dtype=torch.uint8
            ),
        )
        assert critic_values(models.critic, privileged)[0].item() == pytest.approx(
            values[index].item(), abs=2e-5
        )

    original = PrepackedV2Table.__init__
    calls = []

    def observe(table, steps, *args, **kwargs):
        calls.append(len(steps))
        original(table, steps, *args, **kwargs)

    monkeypatch.setattr(PrepackedV2Table, "__init__", observe)
    diagnostics = opt.optimize(
        collected, 1, torch.Generator().manual_seed(7), ppo_step=0
    )
    assert calls == [len(rows)]
    assert "actor_gradient_variance" not in diagnostics
    measured = probed.optimize(
        collected, 1, torch.Generator().manual_seed(7), ppo_step=0
    )
    assert expected["actor_gradient_variance"] > 0
    for key, value in expected.items():
        assert measured.pop(key) == value
    assert measured == diagnostics
    for a, b in zip(models.actor.parameters(), probed.models.actor.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert diagnostics["out_of_sample_explained_variance"] == pytest.approx(
        training.explained_variance(values.double(), training.prepare_targets(
            collected, 1, cfg, values
        ).mc)
    )
    for name in (
        "actor_grad_norm_mean",
        "actor_grad_norm_variance",
        "critic_grad_norm_mean",
        "critic_grad_norm_variance",
    ):
        assert diagnostics[name] is not None and torch.isfinite(
            torch.tensor(diagnostics[name])
        )


def test_aac_cpu_train_recovery_export_and_replay(tmp_path, small_v2_model, monkeypatch):
    config = TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 0, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
        actor_gradient_probe_interval=1,
        **PRIVILEGED,
    )
    control = tmp_path / "control"
    interrupted = tmp_path / "interrupted"
    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="c" * 32))
    result = run.train(None, control, config=config, model_config=SMALL_V2)
    assert result["progress"]["version"] == 2
    commit = read_commit(control)
    assert commit["config"]["critic_architecture"] == "privileged"
    assert commit["config"]["critic_d_model"] == 32
    assert any(key.startswith("hidden_proj") for key in commit["models"]["critic"])
    assert "out_of_sample_explained_variance" in commit["last_diagnostics"]
    assert not any(
        key.startswith("state_encoder") for key in commit["models"]["critic"]
    )
    exported = tmp_path / "policy.pt"
    run.export_policy(control, exported)
    loaded = load_policy_checkpoint(exported)
    assert isinstance(loaded.model, type(small_v2_model))
    assert loaded.encoding_version == 2

    run.train(None, interrupted, config=config, model_config=SMALL_V2, iteration_limit=1)
    real_write = run.write_commit

    def fail_commit(path, state):
        if state["progress"]["version"] == 2:
            raise OSError("injected AAC commit failure")
        real_write(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_commit)
        with pytest.raises(OSError, match="injected AAC commit failure"):
            run.resume(interrupted)
    replay = run.resume(interrupted)
    assert replay["progress"]["version"] == 2
    assert run.verify_history(interrupted)["verified_iterations"] == 2
    left, right = read_commit(control), read_commit(interrupted)
    for group in ("actor", "critic", "reference"):
        for key, value in left["models"][group].items():
            torch.testing.assert_close(value, right["models"][group][key], rtol=0, atol=0)
    assert left["last_diagnostics"] == right["last_diagnostics"]

    # Changing only heads leaves all parameter and optimizer shapes intact.
    right["config"]["critic_heads"] = 8
    write_commit(interrupted, right)
    with pytest.raises(ValueError, match="Critic architecture"):
        run.resume(interrupted, ppo_iterations=2)


def test_hidden_observer_is_separate_and_aligned_even_with_forced_decisions():
    observed = []
    public = []

    class Selector:
        encoding_version = 2
        requires_training_hidden = True  # A selector cannot opt itself in.

        def select(self, requests):
            assert all(not hasattr(r, "training_hidden") for r in requests)
            return [0] * len(requests)

    def capture(event: AcceptedDecision, hidden):
        assert not event.forced
        assert event.request.policy_id == "A"
        assert not hasattr(event.request, "training_hidden")
        decision = event.request.decision
        np.testing.assert_array_equal(hidden.hand_counts[0], decision.tiles[:, 3])
        observed.append(decision.decision_id)

    spec = GameSpec("hidden-g", 7, ("A", "B", "A", "B"))
    execute_games(
        [spec],
        policies={"A": Selector(), "B": Selector()},
        training_observers={"A": capture},
        on_decision=public.append,
    )
    assert any(event.forced for event in public)
    assert observed and observed == [
        event.request.decision.decision_id for event in public
        if not event.forced and event.request.policy_id == "A"
    ]
    assert all(not hasattr(event.request, "training_hidden") for event in public)


def test_benchmark_reports_configured_critic():
    from scripts.benchmark_transformer import _system_info

    for cfg in (TrainConfig(), TrainConfig(**PRIVILEGED)):
        info = _system_info(torch.device("cpu"), SMALL_V2, cfg)["model"]
        models = Models.create(build_policy(SMALL_V2, seed=7), cfg)
        assert info["critic_architecture"] == cfg.critic_architecture
        assert info["critic_params"] == sum(p.numel() for p in models.critic.parameters())


def test_aac_trace_preserves_training_channel(tmp_path):
    cfg = TrainConfig(games_per_iteration=1, mode_weights=(1, 0, 0), **PRIVILEGED)
    result = run.train(
        None, tmp_path / "trace-run", config=cfg, model_config=SMALL_V2,
        iteration_limit=1, profiling=ProfileOptions(tmp_path / "profile", trace=True),
    )
    assert result["progress"]["warmup"] == 1
    assert list((tmp_path / "profile").glob("*.trace.json.gz"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_aac_cuda_amp_cuda_graph_smoke(tmp_path):
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        config = TrainConfig(
            device="cuda:0",
            games_per_iteration=2,
            mode_weights=(1, 1, 1),
            concurrent_games=2,
            batch_size=16,
            epochs=1,
            minibatch_size=32,
            warmup_iterations=1,
            ppo_iterations=1,
            history_capacity=1,
            amp=True,
            length_bucketing=True,
            cuda_graphs=True,
            actor_gradient_probe_interval=1,
            **PRIVILEGED,
        )
        result = run.train(
            None, tmp_path / "aac-cuda", config=config, model_config=SMALL_V2
        )
        assert result["progress"]["ppo"] == 1
        diagnostics = result["last_diagnostics"]
        assert "out_of_sample_explained_variance" in diagnostics
        assert diagnostics["actor_gradient_variance"] > 0
        assert diagnostics["actor_grad_norm_variance"] is not None
        assert diagnostics["critic_grad_norm_variance"] is not None
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
