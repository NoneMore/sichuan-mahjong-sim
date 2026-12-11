from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from mahjong_bc import (
    CANDIDATE_WIDTH,
    STATE_WIDTH,
    CandidatePolicy,
    ConfigurationError,
    DataError,
    ModelConfig,
    build_policy,
    derive_target_kind,
    greedy_indices,
    masked_log_probs,
    pad_decision_inputs,
    sample_indices,
)


@dataclass
class _DummyDecision:
    state: np.ndarray
    candidate_features: np.ndarray


@pytest.mark.parametrize("architecture", ("mlp", "suit-rank-resnet"))
def test_policy_padding_invariance_and_candidate_permutation(architecture: str) -> None:
    config = ModelConfig(
        architecture=architecture, state_hidden=(32,), scorer_hidden=(16,)
    )
    policy = build_policy(config, seed=7).eval()

    states = torch.randn(2, STATE_WIDTH)
    candidates = torch.randn(2, 4, CANDIDATE_WIDTH)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])

    logits_zero = policy(states, candidates, mask)
    corrupted = candidates.clone()
    corrupted[~mask] = 999.0
    logits_corrupted = policy(states, corrupted, mask)
    assert torch.allclose(logits_zero[mask], logits_corrupted[mask], atol=1e-6)

    perm = torch.tensor([1, 0, 2, 3])
    logits_perm = policy(states, candidates[:, perm], mask[:, perm])
    assert torch.allclose(
        logits_perm[mask[:, perm]], logits_zero[:, perm][mask[:, perm]], atol=1e-6
    )


def test_greedy_tie_breaking_and_sampling() -> None:
    logits = torch.tensor([[1.0, 2.0, 2.0, 10.0], [-5.0, -5.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    assert greedy_indices(logits, mask).tolist() == [1, 0]

    gen = torch.Generator().manual_seed(11)
    sampled = sample_indices(logits, mask, generator=gen)
    assert sampled.shape == (2,)
    assert mask[0, sampled[0]] and mask[1, sampled[1]]

    log_probs = masked_log_probs(logits, mask)
    assert torch.isneginf(log_probs[~mask]).all()
    assert torch.allclose(log_probs.exp().sum(dim=-1), torch.ones(2), atol=1e-6)


def test_pad_decision_inputs_and_derive_target_kind() -> None:
    d1 = _DummyDecision(
        state=np.zeros(STATE_WIDTH, dtype=np.float32),
        candidate_features=np.ones((2, CANDIDATE_WIDTH), dtype=np.float32),
    )
    d2 = _DummyDecision(
        state=np.ones(STATE_WIDTH, dtype=np.float32),
        candidate_features=np.full((4, CANDIDATE_WIDTH), 2.0, dtype=np.float32),
    )
    inputs = pad_decision_inputs([d1, d2])
    assert inputs.states.shape == (2, STATE_WIDTH)
    assert inputs.candidates.shape == (2, 4, CANDIDATE_WIDTH)
    assert inputs.mask.tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]
    assert torch.all(inputs.candidates[0, 2:] == 0.0)

    with pytest.raises(DataError):
        pad_decision_inputs([])

    features = np.zeros((2, CANDIDATE_WIDTH), dtype=np.float32)
    features[1, 4] = 1.0
    assert derive_target_kind(features, 1) == 4


def test_model_config_validation() -> None:
    mlp = ModelConfig()
    assert mlp.model_format_version == 1
    assert "architecture" not in mlp.to_dict()
    assert ModelConfig.from_dict(mlp.to_dict()) == mlp

    resnet = ModelConfig(architecture="suit-rank-resnet")
    assert resnet.model_format_version == 2
    assert ModelConfig.from_dict(resnet.to_dict()) == resnet

    with pytest.raises(ConfigurationError):
        ModelConfig(architecture="unknown")
    with pytest.raises(ConfigurationError):
        ModelConfig(activation="swish")
    assert isinstance(CandidatePolicy(resnet), CandidatePolicy)
