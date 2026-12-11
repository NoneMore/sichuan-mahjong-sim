from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mahjong_bc.data import pad_decision_inputs
from mahjong_bc.policy import sample_indices
from mahjong_eval.execution import DecisionRequest
from mahjong_rl._rollout_runtime import RolloutRuntime
from mahjong_rl.model import Critic
from mahjong_rl.planning import Snapshot
from mahjong_rl.rollout import LearnerSelector


def requests(counts):
    rng = np.random.default_rng(17)
    return tuple(
        DecisionRequest(
            f"g{i}",
            i,
            "N",
            SimpleNamespace(
                actor_seat=0,
                decision_id=1,
                candidate_count=count,
                state=rng.uniform(0, 1, size=1013).astype(np.float32),
                candidate_features=rng.uniform(-1, 1, size=(count, 39)).astype(
                    np.float32
                ),
            ),
        )
        for i, count in enumerate(counts)
    )


def runtime(actor, device="cpu", *, capacity=1):
    device = torch.device(device)
    actor.to(device)
    critic = Critic(actor).to(device)
    generator = torch.Generator(device).manual_seed(21)
    return RolloutRuntime(actor, device, generator, capacity), critic


def snapshot(index):
    return Snapshot("test-run", index, str(index))


@torch.no_grad()
def test_learner_and_history_match_reference_sampling_and_rng(small_model):
    rt, critic = runtime(small_model, "cpu")
    rt.adopt(snapshot(0), small_model)
    historical = rt.history[snapshot(0)]
    ref_rng = torch.Generator("cpu").set_state(rt.generator.get_state())
    learner = LearnerSelector(small_model, critic, torch.device("cpu"), rt.generator, 1)
    for batch in (requests([5, 2, 3]), requests([2]), requests([17, 3, 4] * 3)):
        choices = learner.select(batch)
        inputs = pad_decision_inputs([req.decision for req in batch])
        logits = small_model(inputs.states, inputs.candidates, inputs.mask)
        reference = sample_indices(logits, inputs.mask, generator=ref_rng).tolist()
        assert [choice.index for choice in choices] == reference
        assert torch.equal(ref_rng.get_state(), rt.generator.get_state())
        hist_reference = sample_indices(logits, inputs.mask, generator=ref_rng).tolist()
        assert historical.select(batch) == hist_reference
        assert torch.equal(ref_rng.get_state(), rt.generator.get_state())


@torch.no_grad()
def test_nonfinite_actor_precedes_critic_and_historical_rejects(small_model):
    rt, critic = runtime(small_model, "cpu")
    rt.adopt(snapshot(0), small_model)
    learner = LearnerSelector(small_model, critic, torch.device("cpu"), rt.generator, 1)
    sample = requests([3, 11])
    learner.select(sample)
    historical = rt.history[snapshot(0)]
    historical.select(sample)

    critic.head.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="Critic values must be finite"):
        learner.select(sample)
    small_model.candidate_scorer[-1].bias.fill_(float("inf"))
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        learner.select(sample)
    historical.select(sample)
    rt.adopt(snapshot(1), small_model)
    assert snapshot(0) not in rt.history
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        rt.history[snapshot(1)].select(sample)
