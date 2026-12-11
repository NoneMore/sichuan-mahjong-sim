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
    return RolloutRuntime(actor, critic, device, generator, capacity)


def snapshot(index):
    return Snapshot("test-run", index, str(index))


@torch.no_grad()
def test_runtime_matches_standalone_on_same_inputs_rng(small_model):
    rt = runtime(small_model, "cpu")
    rt.adopt(snapshot(0), small_model)
    historical = rt.history[snapshot(0)]
    ref_rng = torch.Generator("cpu").set_state(rt.generator.get_state())
    args = (small_model, rt.critic, torch.device("cpu"), ref_rng, 1)
    direct = LearnerSelector(*args)
    optimized = LearnerSelector(*args, runtime=rt)
    for batch in (requests([5, 2, 3]), requests([2]), requests([17, 3, 4] * 3)):
        assert direct.select(batch) == optimized.select(batch)
        inputs = pad_decision_inputs([req.decision for req in batch])
        logits = small_model(inputs.states, inputs.candidates, inputs.mask)
        reference = sample_indices(logits, inputs.mask, generator=ref_rng).tolist()
        assert historical.select(batch) == reference
        assert torch.equal(ref_rng.get_state(), rt.generator.get_state())


@torch.no_grad()
def test_nonfinite_actor_precedes_critic_and_historical_rejects(small_model):
    rt = runtime(small_model, "cpu")
    rt.adopt(snapshot(0), small_model)
    sample = requests([3, 11])
    rt.sample_learner(sample, None)
    historical = rt.history[snapshot(0)]
    historical.select(sample)

    rt.critic.head.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="Critic values must be finite"):
        rt.sample_learner(sample, None)
    small_model.candidate_scorer[-1].bias.fill_(float("inf"))
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        rt.sample_learner(sample, None)
    historical.select(sample)
    rt.adopt(snapshot(1), small_model)
    assert snapshot(0) not in rt.history
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        rt.history[snapshot(1)].select(sample)
