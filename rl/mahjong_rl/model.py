"""Independent value model and the shared T=1 legal distribution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

import torch
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import (
    CandidatePolicy,
    _masked_log_softmax,
    _validate_logits_mask_structure,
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
        self._flags: list[Tensor] = []
        self._names: list[str] = []

    def add(self, values: Tensor, name: str, *, mask: Tensor | None = None) -> None:
        finite = torch.isfinite(values)
        if mask is not None:
            finite = finite | ~mask
        self._flags.append(finite.all())
        self._names.append(name)

    def validate(self) -> None:
        flags = torch.stack(self._flags)
        if not bool(flags.all()):
            name = next(
                name
                for name, ok in zip(self._names, flags.tolist(), strict=True)
                if not ok
            )
            raise ValueError(f"{name} must be finite")


class Critic(nn.Module):
    def __init__(self, actor: CandidatePolicy) -> None:
        super().__init__()
        self.state_encoder = deepcopy(actor.state_encoder)
        self.head = nn.Linear(
            actor.config.state_hidden[-1], 1, device="cpu", dtype=torch.float32
        )

    def forward(self, states: Tensor, *, checks: FiniteChecks | None = None) -> Tensor:
        values = self.head(self.state_encoder(states)).squeeze(-1)
        if checks is None:
            require_finite(values, "Critic values")
        else:
            checks.add(values, "Critic values")
        return values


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
    # Optimize batches construct a nonempty legal mask on the host. The
    # rollout path above still uses BC's strict public validation.
    _validate_logits_mask_structure(logits, inputs.mask)
    checks.add(logits, "valid candidate logits", mask=inputs.mask)
    logs = _masked_log_softmax(logits, inputs.mask)
    checks.add(logs, "legal log probabilities", mask=inputs.mask)
    return logs


def make_optimizer(model: nn.Module, config: AdamWConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), **asdict(config))
