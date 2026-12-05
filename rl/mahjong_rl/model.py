"""Independent value model and the shared T=1 legal distribution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

import torch
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import (
    CandidatePolicy,
    _masked_log_softmax,
    _SuitRankEncoder,
    masked_log_probs,
)
from torch import Tensor, nn

from .config import AdamWConfig


def require_finite(values: Tensor, name: str) -> None:
    if not bool(torch.isfinite(values).all()):
        raise ValueError(f"{name} must be finite")


class FiniteChecks:
    """Reduce checks from one device together; resolve their names only on failure."""

    def __init__(self) -> None:
        self._checks: list[tuple[Tensor, str]] = []

    def add(self, values: Tensor, message: str, *, mask: Tensor | None = None) -> None:
        finite = torch.isfinite(values)
        if mask is not None:
            finite = finite | ~mask
        self._checks.append((finite.all(), message))

    def validate(self) -> None:
        flags = torch.stack([flag for flag, _ in self._checks])
        if not bool(flags.all()):
            for (_, message), ok in zip(self._checks, flags.tolist(), strict=True):
                if not ok:
                    raise ValueError(message)


class Critic(nn.Module):
    def __init__(self, actor: CandidatePolicy) -> None:
        super().__init__()
        self.state_encoder = deepcopy(actor.state_encoder)
        self.head = nn.Linear(
            actor.config.state_hidden[-1], 1, device="cpu", dtype=torch.float32
        )

    def forward(self, states: Tensor, *, checks: FiniteChecks | None = None) -> Tensor:
        values = self._values(states)
        if checks is None:
            require_finite(values, "Critic values")
        else:
            checks.add(values, "Critic values must be finite")
        return values

    def _values(
        self, states: Tensor, features: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        if features is None:
            encoded = self.state_encoder(states)
        else:
            assert isinstance(self.state_encoder, _SuitRankEncoder)
            encoded = self.state_encoder._encode_features(*features)
        return self.head(encoded).squeeze(-1)


def frozen(actor: CandidatePolicy) -> CandidatePolicy:
    return deepcopy(actor).eval().requires_grad_(False)


def legal_log_probs(
    actor: CandidatePolicy,
    inputs: DecisionInputs,
    *,
    checks: FiniteChecks | None = None,
) -> Tensor:
    logits = actor(inputs.states, inputs.candidates, inputs.mask)
    if checks is None:
        logs = masked_log_probs(logits, inputs.mask)
        require_finite(logs.masked_fill(~inputs.mask, 0), "legal log probabilities")
        return logs
    # CandidatePolicy already validates the mask. Nonfinite legal logits
    # necessarily leave nonfinite legal log probabilities.
    logs = _masked_log_softmax(logits, inputs.mask)
    checks.add(logs, "legal log probabilities must be finite", mask=inputs.mask)
    return logs


def make_optimizer(model: nn.Module, config: AdamWConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), **asdict(config))
