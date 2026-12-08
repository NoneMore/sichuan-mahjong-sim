import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mahjong_bc.data import pad_decision_inputs
from mahjong_bc.policy import sample_indices
from mahjong_eval.execution import DecisionRequest
from mahjong_rl._rollout_runtime import _HISTORY_GRAPH_CAP, RolloutRuntime
from mahjong_rl.model import Critic, legal_log_probs
from mahjong_rl.planning import Snapshot
from mahjong_rl.rollout import LearnerSelector

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available()
    or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"),
    reason="requires CUDA with a deterministic cuBLAS workspace",
)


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


def runtime(actor, device, *, capacity=1, cuda_graphs=True):
    device = torch.device(device)
    actor.to(device)
    critic = Critic(actor).to(device)
    generator = torch.Generator(device).manual_seed(21)
    return RolloutRuntime(
        actor, critic, device, generator, capacity, cuda_graphs=cuda_graphs
    )


def snapshot(index):
    return Snapshot("test-run", index, str(index))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
@torch.no_grad()
def test_eager_and_standalone_are_exact_on_same_inputs_rng(small_model, device):
    rt = runtime(small_model, device, cuda_graphs=False)
    rt.adopt(snapshot(0), small_model)
    historical = rt.history[snapshot(0)]
    ref_rng = torch.Generator(device).set_state(rt.generator.get_state())
    args = (small_model, rt.learner.critic, torch.device(device), ref_rng, 1)
    direct = LearnerSelector(*args)
    optimized = LearnerSelector(*args, runtime=rt)
    for batch in (requests([5, 2, 3]), requests([2]), requests([17, 3, 4] * 3)):
        assert direct.select(batch) == optimized.select(batch)
        inputs = pad_decision_inputs([req.decision for req in batch]).to(device)
        logits = small_model(inputs.states, inputs.candidates, inputs.mask)
        reference = sample_indices(logits, inputs.mask, generator=ref_rng).tolist()
        assert historical.select(batch) == reference
        assert torch.equal(ref_rng.get_state(), rt.generator.get_state())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
@torch.no_grad()
def test_nonfinite_actor_precedes_critic_and_historical_rejects(small_model, device):
    rt = runtime(small_model, device)
    rt.adopt(snapshot(0), small_model)
    sample = requests([3, 11])
    rt.sample_learner(sample, None)
    historical = rt.history[snapshot(0)]
    historical.select(sample)

    rt.learner.critic.head.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="Critic values must be finite"):
        rt.sample_learner(sample, None)
    small_model.candidate_scorer[-1].bias.fill_(float("inf"))
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        rt.sample_learner(sample, None)
    # The existing historical slot is unaffected until adopting a new snapshot.
    historical.select(sample)
    rt.adopt(snapshot(1), small_model)
    assert snapshot(0) not in rt.history
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        rt.history[snapshot(1)].select(sample)


@CUDA
@torch.no_grad()
def test_graph_outputs_match_eager_and_reflect_weight_updates(small_model):
    rt = runtime(small_model, "cuda:0", capacity=2)
    rt.adopt(snapshot(0), small_model)
    rt.adopt(snapshot(1), small_model)
    old_slot = rt.history[snapshot(0)].network
    other_slot = rt.history[snapshot(1)].network
    rng = rt.generator.get_state()

    def compare(network, batch):
        inputs = pad_decision_inputs([req.decision for req in batch]).to("cuda:0")
        score = network.score(rt.padder, batch)
        rows, columns = inputs.mask.shape
        bucket = network.bucket(rows, columns)
        assert bucket is not None
        padded_eager = network.eager(bucket.inputs)
        torch.testing.assert_close(
            score.logs, padded_eager.logs[:rows, :columns], rtol=0, atol=0
        )
        actual = score.logs[inputs.mask].cpu()
        expected = legal_log_probs(network.actor, inputs)[inputs.mask].cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
        values = None
        if network.critic is not None:
            torch.testing.assert_close(
                score.values, padded_eager.values[:rows], rtol=0, atol=0
            )
            values = score.values.cpu()
            torch.testing.assert_close(
                values, network.critic(inputs.states).cpu(), rtol=0, atol=1e-4
            )
        return actual, values

    a, b = requests([3, 17, 9]), requests([3] * 9)
    before, values = compare(rt.learner, a)
    frozen, _ = compare(old_slot, a)
    compare(rt.learner, b)
    compare(other_slot, b)
    compare(other_slot, a)
    # Revisit buckets across slots and in a different order from capture.
    torch.testing.assert_close(compare(old_slot, a)[0], frozen, rtol=0, atol=0)
    torch.testing.assert_close(compare(rt.learner, a)[0], before, rtol=0, atol=0)
    assert torch.equal(rt.generator.get_state(), rng)
    # Sampling uses the true batch shape, and capture consumes no RNG.
    reference_rng = torch.Generator("cuda:0").set_state(rng)
    probs = torch.ones((3, 17), device="cuda:0")
    rt.sample_learner(a, None)
    rt.history[snapshot(0)].select(a)
    for _ in range(2):
        torch.multinomial(probs, 1, generator=reference_rng)
    assert torch.equal(rt.generator.get_state(), reference_rng.get_state())

    old_bucket = old_slot.bucket(3, 17)
    learner_bucket = rt.learner.bucket(3, 17)
    small_model.candidate_scorer[-1].weight.mul_(2)
    rt.learner.critic.head.bias.add_(0.5)
    rt.adopt(snapshot(2), small_model)
    assert tuple(rt.history) == (snapshot(1), snapshot(2))
    assert rt.history[snapshot(2)].network is old_slot
    assert rt.learner.bucket(3, 17) is learner_bucket
    assert old_slot.bucket(3, 17) is old_bucket
    changed, new_values = compare(rt.learner, a)
    assert not torch.equal(changed, before)
    assert not torch.equal(new_values, values)
    assert not torch.equal(compare(old_slot, a)[0], frozen)
    torch.testing.assert_close(compare(other_slot, a)[0], frozen, rtol=0, atol=0)


@CUDA
@torch.no_grad()
def test_history_readback_samples_only_current_rows(small_model):
    rt = runtime(small_model, "cuda:0")
    rt.adopt(snapshot(0), small_model)
    historical = rt.history[snapshot(0)]
    reference = torch.Generator("cuda:0").set_state(rt.generator.get_state())
    for batch in (
        requests([12, 2, 3, 4]),
        requests([10, 2, 3]),
        requests([15, 11, 2, 4]),
    ):
        scores = historical.network.score(rt.padder, batch)
        expected = (
            torch.multinomial(scores.probs, 1, generator=reference).flatten().tolist()
        )
        assert historical.select(batch) == expected
        assert torch.equal(rt.generator.get_state(), reference.get_state())


@CUDA
@torch.no_grad()
def test_graph_checks_ignore_padded_rows_and_candidate_columns(small_model):
    def poison_cols(module, args, output):
        output[:, 3:] = float("nan")
        return output

    def poison_rows(module, args, output):
        output[3:] = float("nan")
        return output

    rt = runtime(small_model, "cuda:0")
    rt.adopt(snapshot(0), deepcopy(small_model))
    historical = rt.history[snapshot(0)]
    rt.learner.critic.head.register_forward_hook(poison_rows)
    for actor in (small_model, historical.network.actor):
        actor.candidate_scorer[-1].register_forward_hook(poison_cols)
        actor.candidate_scorer[-1].register_forward_hook(poison_rows)
    sample = requests([3, 2, 2])
    assert (
        len(rt.sample_learner(sample, None)[0]) == len(historical.select(sample)) == 3
    )
    # Push the same captured graphs' poisoned columns into the valid mask.
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        rt.sample_learner(requests([4, 2, 2]), None)
    with pytest.raises(ValueError, match="valid candidate logits must be finite"):
        historical.select(requests([4, 2, 2]))


@CUDA
@torch.no_grad()
def test_eager_fallback_over_bucket_grid_and_historical_slot_cap(small_model):
    rt = runtime(small_model, "cuda:0", capacity=_HISTORY_GRAPH_CAP + 1)
    rt.adopt(snapshot(0), small_model)
    historical = rt.history[snapshot(0)]
    assert len(historical.select(requests([3]))) == 1
    assert not historical.network.buckets and historical.network.graphs is None
    for batch in (requests([2] * 65), requests([129])):
        assert len(rt.sample_learner(batch, None)[0]) == len(batch)
        assert not rt.learner.buckets
    assert len(rt.sample_learner(requests([2]), None)[0]) == 1
    assert rt.learner.buckets.keys() == {(8, 16)}

    graphs = runtime(small_model, "cuda:0")
    graphs.adopt(snapshot(0), small_model)
    historical = graphs.history[snapshot(0)]
    for batch in (requests([2] * 17), requests([129])):
        assert len(historical.select(batch)) == len(batch)
        assert not historical.network.buckets


def test_host_padder_native_decisions_match_reference():
    import mahjong_eval
    from mahjong_rl._rollout_runtime import _HostPadder

    decisions = [mahjong_eval.Env().reset(seed) for seed in (0, 1, 2)]
    counts = [d.candidate_count for d in decisions]
    ref = pad_decision_inputs(decisions)
    padder = _HostPadder(torch.device("cpu"))

    exact = padder.pad(decisions, counts, (len(decisions), max(counts)))
    assert torch.equal(exact.states, ref.states)
    assert torch.equal(exact.candidates, ref.candidates)
    assert torch.equal(exact.mask, ref.mask)

    bucketed = padder.pad(decisions, counts, (8, max(counts) + 4))
    assert torch.equal(bucketed.states[:3], ref.states)
    assert torch.equal(bucketed.states[3:], torch.zeros_like(bucketed.states[3:]))
    assert torch.equal(bucketed.candidates[:3, : max(counts)], ref.candidates)
    assert torch.equal(
        bucketed.candidates[:3, max(counts) :],
        torch.zeros_like(bucketed.candidates[:3, max(counts) :]),
    )
    assert torch.equal(
        bucketed.candidates[3:], torch.zeros_like(bucketed.candidates[3:])
    )
    assert torch.equal(bucketed.mask[:3, : max(counts)], ref.mask)
    assert not bucketed.mask[:3, max(counts) :].any()
    assert bucketed.mask[3:, 0].all()
    assert not bucketed.mask[3:, 1:].any()

    # A truncated native snapshot must not broadcast its sole row to every candidate.
    assert counts[0] > 1
    decisions[0].candidate_features.resize((1, 39), refcheck=False)
    with pytest.raises(ValueError, match="candidate shape"):
        padder.pad(decisions, counts, (len(decisions), max(counts)))
