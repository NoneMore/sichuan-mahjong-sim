"""Independent value model and the shared T=1 legal distribution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

import torch
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import CandidatePolicy, masked_log_probs
from torch import Tensor, nn

from .config import AdamWConfig


def require_finite(values: Tensor, name: str) -> None:
    if not bool(torch.isfinite(values).all()):
        raise ValueError(f"{name} must be finite")


class Critic(nn.Module):
    def __init__(self, actor: CandidatePolicy) -> None:
        super().__init__()
        self.state_encoder = deepcopy(actor.state_encoder)
        self.head = nn.Linear(
            actor.config.state_hidden[-1], 1, device="cpu", dtype=torch.float32
        )

    def forward(self, states: Tensor) -> Tensor:
        values = self.head(self.state_encoder(states)).squeeze(-1)
        require_finite(values, "Critic values")
        return values


def frozen(actor: CandidatePolicy) -> CandidatePolicy:
    return deepcopy(actor).eval().requires_grad_(False)


def legal_log_probs(actor: CandidatePolicy, inputs: DecisionInputs) -> Tensor:
    logits = actor(inputs.states, inputs.candidates, inputs.mask)
    logs = masked_log_probs(logits, inputs.mask)
    require_finite(logs.masked_fill(~inputs.mask, 0), "legal log probabilities")
    return logs


def make_optimizer(model: nn.Module, config: AdamWConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), **asdict(config))
