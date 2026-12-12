"""Independent value models and the shared T=1 legal distribution for v1 and v2."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace

import torch
from mahjong_bc.config import AnyModelConfig, TransformerConfig
from mahjong_bc.data import DecisionInputs
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.policy import (
    CandidatePolicy,
    PolicyModel,
    _masked_log_softmax,
    masked_log_probs,
)
from mahjong_bc.transformer import (
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    MultiHeadAttention,
)
from torch import Tensor, nn

from .config import AdamWConfig
from .encoding import BatchInputs

CriticModel = "Critic | MahjongValueNetwork"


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
        values = self.head(self.state_encoder(states)).squeeze(-1)
        if checks is None:
            require_finite(values, "Critic values")
        else:
            checks.add(values, "Critic values must be finite")
        return values


def rl_model_config(config: AnyModelConfig) -> AnyModelConfig:
    """Resolve the active RL model configuration (PPO always uses dropout=0)."""
    if isinstance(config, TransformerConfig) and config.dropout != 0.0:
        return replace(config, dropout=0.0)
    return config


def enforce_zero_dropout(model: nn.Module) -> None:
    """Ensure all dropout probabilities on an RL model are strictly zero."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
        elif isinstance(module, MultiHeadAttention):
            module.dropout = 0.0


def build_critic(actor: PolicyModel) -> Critic | MahjongValueNetwork:
    """Build an independent value network matching the actor architecture."""
    if isinstance(actor, MahjongTransformerPolicy):
        critic = MahjongValueNetwork.from_policy(actor, share_encoder=False)
        enforce_zero_dropout(critic)
        return critic
    if isinstance(actor, CandidatePolicy):
        return Critic(actor)
    raise TypeError(f"unsupported actor model type {type(actor).__name__}")


def frozen(actor: PolicyModel) -> PolicyModel:
    copy = deepcopy(actor).eval().requires_grad_(False)
    enforce_zero_dropout(copy)
    return copy


def score_policy(
    actor: nn.Module,
    inputs: BatchInputs,
    *,
    validate: bool = True,
) -> Tensor:
    """Score padded candidates for v1, v2, or test-mock policies."""
    if isinstance(actor, MahjongTransformerPolicy):
        assert isinstance(inputs, DecisionInputsV2)
        return actor.score(inputs, validate=validate)
    if isinstance(actor, CandidatePolicy):
        assert isinstance(inputs, DecisionInputs)
        return actor.score(
            inputs.states, inputs.candidates, inputs.mask, validate=validate
        )
    if isinstance(inputs, DecisionInputsV2):
        return actor(inputs)
    return actor(inputs.states, inputs.candidates, inputs.mask)


def legal_log_probs(
    actor: nn.Module,
    inputs: BatchInputs,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
) -> Tensor:
    logits = score_policy(actor, inputs, validate=validate)
    if checks is None:
        logs = masked_log_probs(logits, inputs.mask)
        require_finite(logs.masked_fill(~inputs.mask, 0), "legal log probabilities")
        return logs
    # Nonfinite legal logits necessarily leave nonfinite legal log probabilities.
    logs = _masked_log_softmax(logits, inputs.mask)
    checks.add(logs, "legal log probabilities must be finite", mask=inputs.mask)
    return logs


def critic_values(
    critic: nn.Module,
    inputs: Tensor | DecisionInputs | DecisionInputsV2,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
) -> Tensor:
    """Evaluate v1 or v2 critic values and register/enforce finiteness."""
    if isinstance(critic, MahjongValueNetwork):
        assert isinstance(inputs, DecisionInputsV2)
        values = critic(inputs, validate=validate)
        if checks is None:
            require_finite(values, "Critic values")
        else:
            checks.add(values, "Critic values must be finite")
        return values
    states = inputs.states if isinstance(inputs, DecisionInputs) else inputs
    return critic(states, checks=checks)


def make_optimizer(model: nn.Module, config: AdamWConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), **asdict(config))
