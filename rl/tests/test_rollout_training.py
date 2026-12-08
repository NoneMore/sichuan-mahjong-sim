import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mahjong_bc.data import DecisionInputs, pad_decision_inputs
from mahjong_eval.execution import (
    AcceptedDecision,
    DecisionRequest,
    GameResult,
    GameSpec,
)
from mahjong_rl import _optimize_batches, training
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import ScheduleConfig, TrainConfig
from mahjong_rl.model import FiniteChecks, legal_log_probs
from mahjong_rl.planning import PlannedGame
from mahjong_rl.recovery import Models
from mahjong_rl.rollout import Behavior, Collector, LearnerSelector, decision_key
from torch import nn

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def request(game, seat, decision_id, kinds, marker=0.0, stage=2):
    features = np.zeros((len(kinds), 39), dtype=np.float32)
    features[np.arange(len(kinds)), kinds] = 1
    features[:, -1] = marker
    state = np.zeros(1013, dtype=np.float32)
    state[0] = marker
    decision = SimpleNamespace(
        candidate_count=len(kinds),
        candidate_features=features,
        state=state,
        actor_seat=seat,
        decision_id=decision_id,
        stage=stage,
    )
    return DecisionRequest(game.game_id, game.seed, game.seat_policies[seat], decision)


def eligible(req, index, value, version=1):
    return AcceptedDecision(
        req, index, False, Behavior(decision_key(req), version, index, -0.7, value)
    )


def complete_example():
    spec = GameSpec("game-a", 7, ("N", "N", "T", "T"))
    other = GameSpec("game-b", 8, ("N", "T", "T", "N"))
    collector = Collector(1, "warmup")
    first = request(spec, 0, 1, [7, 8], marker=0.25)
    win = request(spec, 0, 3, [7, 8], marker=0.5)
    collector.accept(eligible(first, 1, 0.25))
    collector.accept(AcceptedDecision(request(spec, 1, 2, [2]), 0, True))
    collector.accept(eligible(win, 0, 0.5))
    first.decision.candidate_features.fill(8)
    first.decision.state.fill(8)
    collector.accept(AcceptedDecision(request(spec, 2, 4, [2]), 0, True))
    collector.accept(AcceptedDecision(request(spec, 3, 5, [7, 8]), 1, False))
    collector.accept(AcceptedDecision(request(other, 3, 3, [7]), 0, True))
    collector.accept(eligible(request(other, 0, 4, [2, 2, 2], marker=0.75), 2, -0.5))
    plan = [PlannedGame(spec, "2N2T", None), PlannedGame(other, "2N2T", None)]
    # Seat 0 already used Hu. The complete wall settlement includes the later refund.
    games = (
        GameResult(
            spec.game_id,
            spec.seed,
            spec.seat_policies,
            (32, -8, -16, -8),
            (0,),
            "wall_exhausted",
            (2, 1, 1, 1),
            (0, 1, 1, 0),
        ),
        GameResult(
            other.game_id,
            other.seed,
            other.seat_policies,
            (-16, 0, 16, 0),
            (),
            "wall_exhausted",
            (1, 0, 0, 1),
            (0, 0, 0, 1),
        ),
    )
    return collector, plan, games


def test_complete_settlement_supplies_each_learner_seats_return():
    collector, plan, games = complete_example()
    rollout = collector.complete(plan, games)
    assert [len(t.steps) for t in rollout.trajectories] == [2, 1]
    assert [t.terminal_reward for t in rollout.trajectories] == [2.0, -1.0]
    assert [record["game_id"] for record in rollout.games] == ["game-a", "game-b"]
    assert rollout.games[0]["non_forced_by_seat"] == (2, 0, 0, 1)
    assert rollout.games[0]["forced_by_seat"] == (0, 1, 1, 0)
    assert rollout.diagnostics["mode_counts"]["2N2T"] == {
        "games": 2,
        "eligible": 3,
        "forced": 2,
    }
    assert rollout.diagnostics["mode_counts"]["2N2P"] == {
        "games": 0,
        "eligible": 0,
        "forced": 0,
    }
    assert rollout.diagnostics["hu_opportunities"] == 2
    assert rollout.diagnostics["hu_decline_rate"] == 0.5
    assert rollout.diagnostics["learner_action_kinds"]["forced"]["hu"] == 1
    assert rollout.diagnostics["learner_action_kinds"]["eligible"]["hu"] == 1
    first, second = rollout.trajectories[0].steps
    assert first.state[0] == first.candidate_features[0, -1] == 0.25
    assert second.candidate_features[0, -1] == 0.5
    assert not first.state.flags.writeable
    assert not first.candidate_features.flags.writeable
    inputs = pad_decision_inputs([first, second, rollout.trajectories[1].steps[0]])
    assert torch.equal(inputs.mask[0], inputs.mask[1])
    assert not torch.equal(inputs.candidates[0], inputs.candidates[1])
    targets = training.prepare_targets(rollout, 1, TrainConfig(gae_lambda=0.5))
    torch.testing.assert_close(targets.returns, torch.tensor([1.25, 2.0, -1.0]))
    torch.testing.assert_close(targets.mc, torch.tensor([2.0, 2.0, -1.0]))


def test_collector_rejects_bad_metadata_features_and_empty_rollouts():
    spec = GameSpec("g", 12, ("N", "N", "T", "T"))
    item = PlannedGame(spec, "2N2T", None)
    req = request(spec, 0, 1, [2, 2])
    event = eligible(req, 0, 0.0)
    for metadata in (
        None,
        replace(event.metadata, version=2),
        replace(event.metadata, key=("wrong", 0, 1)),
        replace(event.metadata, index=1),
        replace(event.metadata, log_prob=float("inf")),
    ):
        with pytest.raises(ValueError, match="metadata"):
            Collector(1, "warmup").accept(replace(event, metadata=metadata))
    req.decision.state[0] = float("nan")
    with pytest.raises(ValueError, match="features must be finite"):
        Collector(1, "warmup").accept(event)
    collector = Collector(1, "warmup")
    collector.accept(AcceptedDecision(request(spec, 0, 1, [2]), 0, True))
    game = GameResult(
        spec.game_id,
        12,
        spec.seat_policies,
        (0,) * 4,
        (),
        "wall_exhausted",
        (1, 0, 0, 0),
        (1, 0, 0, 0),
    )
    with pytest.raises(ValueError, match="no eligible"):
        collector.complete([item], [game])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stage": -1}, "shape or stage"),
        ({"candidate_count": 3}, "shape or stage"),
        ({"state": np.zeros(1013, dtype=np.float64)}, "shape and dtype"),
        ({"state": np.zeros(1, dtype=np.float32)}, "shape and dtype"),
        (
            {"candidate_features": np.zeros((2, 39), dtype=np.float32)},
            "one-hot action kind",
        ),
    ],
)
def test_collector_preserves_shape_dtype_and_kind_validation(change, message):
    spec = GameSpec("g", 12, ("N",) * 4)
    req = request(spec, 0, 1, [2, 2])
    vars(req.decision).update(change)
    with pytest.raises(ValueError, match=message):
        Collector(1, "warmup").accept(eligible(req, 0, 0.0))


def test_learner_sampling_log_prob_matches_recollated_ppo(small_model):
    config = TrainConfig()
    models = Models.create(small_model, config)
    spec = GameSpec("parity", 0, ("N",) * 4)
    requests = [
        request(spec, 0, 1, [2, 3], marker=0.75),
        request(spec, 1, 2, [2, 3, 4, 5], marker=0.5),
        request(spec, 2, 3, [2, 3], marker=0.25),
    ]
    selector = LearnerSelector(
        models.actor,
        models.critic,
        torch.device("cpu"),
        torch.Generator().manual_seed(17),
        1,
    )
    choices = selector.select(requests)
    assert all(
        0 <= choice.index < req.decision.candidate_count
        for choice, req in zip(choices, requests)
    )
    assert all(isinstance(choice.metadata.log_prob, float) for choice in choices)
    for req, choice in zip(requests, choices):
        inputs = pad_decision_inputs([req.decision])
        logs = legal_log_probs(models.actor, inputs)
        # float32 CPU GEMM may round differently after padding and batching.
        assert logs[0, choice.index].item() == pytest.approx(
            choice.metadata.log_prob, abs=2e-6
        )
        assert models.critic(inputs.states).item() == pytest.approx(
            choice.metadata.value, abs=2e-6
        )
    with torch.no_grad():
        models.critic.head.bias.fill_(float("inf"))
    with pytest.raises(ValueError, match="Critic values"):
        selector.select(requests)
    with torch.no_grad():
        next(models.actor.parameters()).fill_(float("nan"))
    with pytest.raises(ValueError, match="candidate logits"):
        selector.select(requests)


def test_gae_and_normalization():
    assert training.trajectory_targets([1, 2, 3], 5, 0.5) == (
        [2, 2, 2],
        [3, 4, 5],
        [5, 5, 5],
    )
    assert training.trajectory_targets([1, 2, 3], 5, 1.0)[1] == [5, 5, 5]
    assert training.trajectory_targets([1, 2, 3], 5, 0.0)[1] == [2, 3, 5]
    torch.testing.assert_close(
        training.normalize(torch.tensor([1.0, 2.0, 3.0])),
        torch.tensor([-1.2247449, 0, 1.2247449]),
    )
    for advantages in (torch.tensor([9.0]), torch.full((7,), 0.1)):
        assert torch.equal(training.normalize(advantages), torch.zeros_like(advantages))


@CUDA
@pytest.mark.parametrize("ppo", [False, True])
def test_cuda_batches_match_host_layout(ppo, monkeypatch):
    collector, plan, games = complete_example()
    rollout = collector.complete(plan, games)
    targets = training.prepare_targets(rollout, 1, TrainConfig())
    device = torch.device("cuda")
    staging = _optimize_batches.StagingBuffer(device)
    staged = _optimize_batches.OptimizeBatches(
        targets, "cuda", ppo=ppo, staging=staging
    )
    assert staged.staged_bytes > 0
    monkeypatch.setattr(_optimize_batches, "MAX_STAGED_BYTES", 0)
    fallback = _optimize_batches.OptimizeBatches(
        targets, "cuda", ppo=ppo, staging=staging
    )
    assert fallback.staged_bytes == 0

    def assert_same(actual, expected):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    # The shorter batch also has a smaller local max candidate count.
    for indices in (torch.tensor([2, 0]), torch.tensor([1])):
        host = pad_decision_inputs([targets.rows[i] for i in indices.tolist()])
        for batches in (staged, fallback):
            batch = batches.batch(indices, training=True)
            assert_same(batch.states, host.states)
            assert_same(
                batch.critic_targets, (targets.returns if ppo else targets.mc)[indices]
            )
            metrics = batches.batch(indices, training=False)
            assert_same(metrics.states, host.states)
            assert metrics.critic_targets is None
            if ppo:
                for policy in (batch.policy, metrics.policy):
                    assert_same(policy.inputs.candidates, host.candidates)
                    assert_same(policy.inputs.mask, host.mask)
                    assert_same(policy.selected, targets.indices[indices])
                    assert_same(policy.old_logs, targets.old_logs[indices])
                assert_same(batch.policy.advantages, targets.advantages[indices])
                assert metrics.policy.advantages is None
            else:
                assert batch.policy is metrics.policy is None


@CUDA
@pytest.mark.parametrize("case", ["short", "wide", "budget"])
def test_optimize_graph_fallbacks(case, small_model, monkeypatch):
    collector, plan, games = complete_example()
    rollout = collector.complete(plan, games)
    config = TrainConfig(device="cuda", minibatch_size=2, epochs=1)
    if case == "budget":
        monkeypatch.setattr(_optimize_batches, "MAX_STAGED_BYTES", 0)
    if case == "wide":
        rollout = replace(
            rollout,
            trajectories=tuple(
                replace(
                    trajectory,
                    steps=tuple(
                        replace(
                            step,
                            candidate_features=np.repeat(
                                step.candidate_features[:1], 129, axis=0
                            ),
                        )
                        for step in trajectory.steps
                    ),
                )
                for trajectory in rollout.trajectories
            ),
        )
    models = Models.create(small_model, config)
    runtime = OptimizeRuntime(models, config)
    result = runtime.optimize(rollout, 1, torch.Generator().manual_seed(7), ppo_step=0)
    assert len(result["actor_grad_norms"]) == len(result["critic_grad_norms"]) == 2
    assert bool(runtime.graphs) == (case == "short")
    for optimizer in (models.actor_optimizer, models.critic_optimizer):
        assert all(slot["step"].item() == 2 for slot in optimizer.state.values())


@CUDA
def test_optimize_graph_replay_uses_updated_lr_and_entropy(small_model):
    collector, plan, games = complete_example()
    rollout = collector.complete(plan, games)
    stop = ScheduleConfig("linear", end_factor=0.0, horizon=1)
    config = TrainConfig(
        device="cuda",
        minibatch_size=3,
        epochs=1,
        actor_lr_schedule=stop,
        critic_lr_schedule=stop,
        entropy_coef=0.1,
        entropy_schedule=replace(stop, horizon=2),
    )
    models = Models.create(small_model, config)
    runtime = OptimizeRuntime(models, config)
    params = [*models.actor.parameters(), *models.critic.parameters()]
    shuffle = torch.Generator().manual_seed(7)
    runtime.optimize(rollout, 1, shuffle, ppo_step=0)
    captured = dict(runtime.graphs)
    assert captured
    trained = [param.detach().clone() for param in params]

    # Reuse the same full batch at zero LR to isolate the entropy loss term.
    half = runtime.optimize(rollout, 1, shuffle, ppo_step=1)
    zero = runtime.optimize(rollout, 1, shuffle, ppo_step=2)
    torch.testing.assert_close(params, trained, rtol=0, atol=0)
    assert zero["actor_loss"] - half["actor_loss"] == pytest.approx(
        0.05 * half["entropy"], abs=1e-7
    )
    assert runtime.graphs == captured


class Logits(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, states, candidates, mask):
        return self.values


def test_policy_objective_uses_every_legal_action_and_masks_padding():
    actor = Logits([[math.log(3), 0, float("nan")], [0, 0, math.log(2)]])
    reference = Logits([[0, 0, float("inf")], [0, 0, 0]]).requires_grad_(False)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    inputs = DecisionInputs(torch.zeros((2, 1013)), torch.zeros((2, 3, 39)), mask)
    checks = FiniteChecks()
    ratio, _, kl, entropy = training.policy_terms(
        legal_log_probs(actor, inputs, checks=checks),
        legal_log_probs(reference, inputs, checks=checks),
        mask,
        torch.tensor([0, 1]),
        torch.tensor([math.log(0.5), math.log(0.5)]),
        checks=checks,
    )
    checks.validate()
    torch.testing.assert_close(ratio, torch.tensor([1.5, 0.5]))
    expected_kl = [
        0.75 * math.log(1.5) + 0.25 * math.log(0.5),
        0.5 * math.log(0.75) + 0.5 * math.log(1.5),
    ]
    expected_entropy = [
        -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)),
        -0.5 * (math.log(0.25) + math.log(0.5)),
    ]
    assert kl.tolist() == pytest.approx(expected_kl, abs=1e-7)
    assert entropy.tolist() == pytest.approx(expected_entropy, abs=1e-7)
    config = TrainConfig(kl_coef=0.25, entropy_coef=0.1)
    loss = training.actor_loss(
        ratio, torch.tensor([2.0, -1.0]), kl, entropy, config, config.entropy_coef
    )
    expected_loss = (
        -2.4 + 0.8 + 0.25 * sum(expected_kl) - 0.1 * sum(expected_entropy)
    ) / 2
    assert loss.item() == pytest.approx(expected_loss)
    loss.backward()
    assert torch.isfinite(actor.values.grad).all() and actor.values.grad[0, 2] == 0


@pytest.mark.parametrize("failure", ["reference", "ratio"])
def test_invalid_policy_terms_abort_before_backward(failure):
    actor = Logits([[0, 0]])
    reference = Logits([[0, 0]]).requires_grad_(False)
    inputs = DecisionInputs(
        torch.zeros((1, 1013)),
        torch.zeros((1, 2, 39)),
        torch.ones((1, 2), dtype=torch.bool),
    )
    old = torch.tensor([math.log(0.5)])
    if failure == "reference":
        with torch.no_grad():
            reference.values[0, 1] = -math.inf
        match = "legal log probabilities"
    else:
        old.fill_(-1e20)
        match = "PPO ratios"
    checks = FiniteChecks()
    ratio, _, kl, entropy = training.policy_terms(
        legal_log_probs(actor, inputs, checks=checks),
        legal_log_probs(reference, inputs, checks=checks),
        inputs.mask,
        torch.tensor([0]),
        old,
        checks=checks,
    )
    config = TrainConfig()
    loss = training.actor_loss(
        ratio, torch.ones(1), kl, entropy, config, config.entropy_coef
    )
    if failure == "ratio":
        # Clipping can hide an overflowing ratio in an otherwise finite loss.
        assert loss.isfinite()
    optimizer = torch.optim.AdamW(actor.parameters())
    loss.register_hook(lambda _: pytest.fail("invalid policy terms reached backward"))
    with pytest.raises(ValueError, match=match):
        training.update(actor, optimizer, loss, 0.5, checks=checks)
    assert not optimizer.state
    assert actor.values.grad is None


def test_training_keeps_fixed_targets_and_disjoint_parameter_storage(
    small_model, monkeypatch
):
    collector, plan, games = complete_example()
    rollout = collector.complete(plan, games)
    config = TrainConfig(epochs=2, minibatch_size=2)
    with pytest.raises(ValueError, match="stale rollout"):
        training.prepare_targets(rollout, 2, config)
    trajectory = rollout.trajectories[0]
    step = replace(
        trajectory.steps[0], behavior=replace(trajectory.steps[0].behavior, version=2)
    )
    mixed = replace(
        rollout,
        trajectories=(replace(trajectory, steps=(step,)), *rollout.trajectories[1:]),
    )
    with pytest.raises(ValueError, match="mixed learner"):
        training.prepare_targets(mixed, 1, config)
    targets = training.prepare_targets(rollout, 1, config)
    saved = [
        tensor.clone()
        for tensor in (
            targets.old_logs,
            targets.advantages,
            targets.returns,
            targets.mc,
        )
    ]
    calls = []

    def fixed_targets(*args):
        calls.append(args)
        return targets

    monkeypatch.setattr(training, "prepare_targets", fixed_targets)
    models = Models.create(small_model, config)
    all_parameters = (
        list(models.actor.parameters())
        + list(models.critic.parameters())
        + list(models.reference.parameters())
    )
    assert len({p.untyped_storage().data_ptr() for p in all_parameters}) == len(
        all_parameters
    )
    assert all(not p.requires_grad for p in models.reference.parameters())
    reference = [p.clone() for p in models.reference.parameters()]
    real_update = training.update
    observations = []

    def observe(model, optimizer, loss, maximum, **kwargs):
        other_model = models.critic if model is models.actor else models.actor
        assert all(p.grad is None for p in other_model.parameters())
        observations.append((model, loss.item()))
        return real_update(model, optimizer, loss, maximum, **kwargs)

    monkeypatch.setattr(training, "update", observe)
    result = OptimizeRuntime(models, config).optimize(
        rollout, 1, torch.Generator().manual_seed(7), ppo_step=0
    )
    assert len(calls) == 1
    for old, new in zip(
        saved, (targets.old_logs, targets.advantages, targets.returns, targets.mc)
    ):
        assert torch.equal(old, new)
    for old, new in zip(reference, models.reference.parameters()):
        assert torch.equal(old, new) and new.grad is None
    for model, name in ((models.actor, "actor"), (models.critic, "critic")):
        losses = [loss for target, loss in observations if model is target]
        assert len(result[f"{name}_grad_norms"]) == 4
        assert result[f"{name}_loss"] == pytest.approx(
            sum(loss * size for loss, size in zip(losses, (2, 1, 2, 1))) / 6
        )


def test_nonfinite_gradients_do_not_step_adam():
    model = nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    with torch.no_grad():
        model.weight.zero_()
    with pytest.raises(RuntimeError, match="non-finite"):
        training.update(
            model, optimizer, model.weight.sqrt().sum(), 0.5, checks=FiniteChecks()
        )
    assert not optimizer.state


def test_collector_forced_from_terminal_validation():
    spec = GameSpec("game-a", 7, ("N", "N", "T", "T"))
    collector = Collector(1, "warmup", forced_from_terminal=True)
    with pytest.raises(ValueError, match="unexpected forced"):
        collector.accept(AcceptedDecision(request(spec, 0, 1, [2]), 0, True))

    missing = GameResult(
        spec.game_id,
        spec.seed,
        spec.seat_policies,
        (16, -16, 0, 0),
        (0,),
        "wall_exhausted",
        (1, 1, 1, 1),
        (1, 1, 1, 1),
    )
    with pytest.raises(ValueError, match="missing aggregated forced"):
        collector.complete([PlannedGame(spec, "2N2T", None)], [missing])


@pytest.mark.parametrize("schedule", ["lockstep", "fast_forward"])
def test_rl_collect_selector_only_matches_observing_all_decisions(small_model, schedule):
    import mahjong_eval
    from mahjong_eval.execution import NativeTeacher, execute_games
    from mahjong_rl import rollout as rollout_mod
    from mahjong_rl._rollout_runtime import RolloutRuntime
    from mahjong_rl.planning import LEARNER, TEACHER, Snapshot, build_plan
    from mahjong_rl.recovery import Models

    config = TrainConfig(
        games_per_iteration=6,
        mode_weights=(2, 2, 2),
        concurrent_games=4,
        batch_size=8,
        rollout_schedule=schedule,
        teacher_cache_bytes=27_787_264,
    )
    models = Models.create(small_model, config)
    snapshot = Snapshot("eq-run", 0, "0" * 64)
    plan, _, _ = build_plan(
        config,
        "eq-run",
        1,
        0,
        {"2N2P": 0, "2N2T": 0},
        (snapshot,),
        __import__("random").Random(7),
    )

    def run_collect(use_slow_on_decision: bool):
        gen = torch.Generator().manual_seed(99)
        runtime = RolloutRuntime(
            models.actor,
            models.critic,
            torch.device("cpu"),
            gen,
            config.history_capacity,
            cuda_graphs=False,
        )
        runtime.adopt(snapshot, models.actor)
        history = runtime.history_selectors(plan)
        learner = LearnerSelector(
            models.actor,
            models.critic,
            torch.device("cpu"),
            gen,
            1,
            runtime=runtime,
        )
        cache = mahjong_eval.TeacherCache(config.teacher_cache_bytes)
        if not use_slow_on_decision:
            out, diag = rollout_mod.collect(
                plan, learner, history, config, "ppo", cache
            )
            return out, diag, cache.status(), gen.get_state()

        collector = Collector(1, "ppo", forced_from_terminal=False)
        result = execute_games(
            [item.spec for item in plan],
            policies={LEARNER: learner, **history, TEACHER: NativeTeacher()},
            teacher_cache=cache,
            batch_size=config.batch_size,
            concurrent_games=config.concurrent_games,
            decision_limit=config.decision_limit,
            schedule=config.rollout_schedule,
            on_decision=collector.accept,
            diagnostics=True,
        )
        return (
            collector.complete(plan, result.games),
            result.diagnostics,
            cache.status(),
            gen.get_state(),
        )

    fast_out, _, fast_cache, fast_rng = run_collect(use_slow_on_decision=False)
    slow_out, _, slow_cache, slow_rng = run_collect(use_slow_on_decision=True)

    assert fast_cache == slow_cache
    assert torch.equal(fast_rng, slow_rng)
    assert fast_out.diagnostics == slow_out.diagnostics
    assert fast_out.games == slow_out.games
    assert len(fast_out.trajectories) == len(slow_out.trajectories)
    for fast_traj, slow_traj in zip(
        fast_out.trajectories, slow_out.trajectories, strict=True
    ):
        assert fast_traj.terminal_reward == slow_traj.terminal_reward
        assert len(fast_traj.steps) == len(slow_traj.steps)
        for fast_step, slow_step in zip(
            fast_traj.steps, slow_traj.steps, strict=True
        ):
            assert fast_step.stage == slow_step.stage
            assert fast_step.behavior == slow_step.behavior
            assert not fast_step.state.flags.writeable
            assert not fast_step.candidate_features.flags.writeable
            assert fast_step.state.flags["OWNDATA"]
            assert fast_step.candidate_features.flags["OWNDATA"]
            np.testing.assert_array_equal(
                fast_step.state.view(np.uint32), slow_step.state.view(np.uint32)
            )
            np.testing.assert_array_equal(
                fast_step.candidate_features.view(np.uint32),
                slow_step.candidate_features.view(np.uint32),
            )


def test_trusted_native_collector_zero_copy_behavior_checks_and_fallback():
    import mahjong_eval

    env = mahjong_eval.Env()
    decision = env.reset(0)
    spec = GameSpec("native-g", 0, ("N", "N", "N", "N"))
    req = DecisionRequest(spec.game_id, spec.seed, "N", decision)
    good = Behavior(decision_key(req), 1, 0, -0.5, 0.25)

    # A genuine native snapshot doesn't make stale behavior metadata valid.
    with pytest.raises(ValueError, match="metadata"):
        Collector(1, "ppo", trusted_native=True).accept(
            AcceptedDecision(req, 0, False, replace(good, version=2))
        )

    # Trusted native path reuses owned native arrays without copying and freezes them.
    original_state = decision.state
    original_features = decision.candidate_features
    collector = Collector(1, "ppo", trusted_native=True)
    collector.accept(AcceptedDecision(req, 0, False, good))
    stored = collector.steps[(spec.game_id, decision.actor_seat)][0]
    assert stored.state is original_state
    assert stored.candidate_features is original_features
    assert not stored.state.flags.writeable
    assert not stored.candidate_features.flags.writeable

    # Non-native Decision objects still fall back to full validation and copying.
    fake_req = request(spec, 0, 1, [2, 2], marker=0.5)
    fake_req.decision.state[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        Collector(1, "ppo", trusted_native=True).accept(eligible(fake_req, 0, 0.0))

    clean_req = request(spec, 0, 1, [2, 2], marker=0.5)
    fallback = Collector(1, "ppo", trusted_native=True)
    fallback.accept(eligible(clean_req, 0, 0.0))
    clean_req.decision.state.fill(9.0)
    assert fallback.steps[(spec.game_id, 0)][0].state[0] == 0.5
