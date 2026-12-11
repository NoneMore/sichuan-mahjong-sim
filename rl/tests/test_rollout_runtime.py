from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mahjong_bc.constants import CANDIDATE_WIDTH, STATE_WIDTH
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
                state=rng.uniform(0, 1, size=STATE_WIDTH).astype(np.float32),
                candidate_features=rng.uniform(
                    -1, 1, size=(count, CANDIDATE_WIDTH)
                ).astype(np.float32),
            ),
        )
        for i, count in enumerate(counts)
    )


def snapshot(index):
    return Snapshot("test-run", index, str(index))


@pytest.fixture
def learner_and_history(small_model):
    device = torch.device("cpu")
    generator = torch.Generator(device).manual_seed(21)
    learner = LearnerSelector(small_model, Critic(small_model), device, generator, 1)
    history = RolloutRuntime(small_model, device, generator, 1)
    history.adopt(snapshot(0), small_model)
    return learner, history


@torch.no_grad()
def test_learner_and_history_match_reference_sampling_and_rng(
    small_model, learner_and_history
):
    learner, history = learner_and_history
    historical = history.history[snapshot(0)]
    rng = learner.generator
    ref_rng = torch.Generator().set_state(rng.get_state())
    for batch in (requests([5, 2, 3]), requests([2]), requests([17, 3, 4] * 3)):
        inputs = pad_decision_inputs([req.decision for req in batch])
        logits = small_model(inputs.states, inputs.candidates, inputs.mask)
        reference = sample_indices(logits, inputs.mask, generator=ref_rng).tolist()
        assert [choice.index for choice in learner.select(batch)] == reference
        assert torch.equal(ref_rng.get_state(), rng.get_state())
        hist_reference = sample_indices(logits, inputs.mask, generator=ref_rng).tolist()
        assert historical.select(batch) == hist_reference
        assert torch.equal(ref_rng.get_state(), rng.get_state())


@torch.no_grad()
def test_nonfinite_actor_rejected_before_sampling_or_critic(
    small_model, learner_and_history
):
    learner, history = learner_and_history
    sample = requests([3, 11])
    learner.critic.head.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="Critic values must be finite"):
        learner.select(sample)

    small_model.candidate_scorer[-1].bias.fill_(float("inf"))
    before = learner.generator.get_state()
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        learner.select(sample)
    assert torch.equal(learner.generator.get_state(), before)

    # The old opponent is still usable; the new snapshot must reject bad logits.
    history.history[snapshot(0)].select(sample)
    history.adopt(snapshot(1), small_model)
    before = learner.generator.get_state()
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        history.history[snapshot(1)].select(sample)
    assert torch.equal(learner.generator.get_state(), before)
