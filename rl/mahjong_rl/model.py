"""Independent value models and the shared T=1 legal distribution for v1 and v2."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace

import torch
from mahjong_bc.config import AnyModelConfig, TransformerConfig
from mahjong_bc.data import DecisionInputs
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.policy import CandidatePolicy, PolicyModel
from mahjong_bc.transformer import (
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    PackedDecisionInputsV2,
)
from mahjong_infer import FiniteChecks, amp_context, legal_log_probs
from torch import Tensor, nn

from .asymmetric import PrivilegedCritic, PrivilegedInputs
from .config import AdamWConfig, TrainConfig
from .encoding import CriticInputs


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


CriticModel = Critic | MahjongValueNetwork | PrivilegedCritic


def build_critic(actor: PolicyModel, config: TrainConfig) -> CriticModel:
    """Build the configured independent value network for this actor."""
    if config.critic_architecture == "privileged":
        if not isinstance(actor, MahjongTransformerPolicy):
            raise ValueError(
                "privileged Critic requires an Encoding v2 Transformer actor"
            )
        return PrivilegedCritic(
            d_model=config.critic_d_model,
            layers=config.critic_layers,
            heads=config.critic_heads,
            ffn_hidden=config.critic_ffn_hidden,
            norm_eps=actor.config.norm_eps,
        )
    if isinstance(actor, MahjongTransformerPolicy):
        return MahjongValueNetwork.from_policy(actor, share_encoder=False)
    if isinstance(actor, CandidatePolicy):
        return Critic(actor)
    raise TypeError(f"unsupported actor model type {type(actor).__name__}")


def frozen(actor: PolicyModel) -> PolicyModel:
    return deepcopy(actor).eval().requires_grad_(False)


def critic_values(
    critic: nn.Module,
    inputs: CriticInputs | DecisionInputs,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
    amp: bool = False,
) -> Tensor:
    """Evaluate any supported critic values and register/enforce finiteness."""
    if isinstance(critic, (MahjongValueNetwork, PrivilegedCritic)):
        assert isinstance(
            inputs, (DecisionInputsV2, PackedDecisionInputsV2, PrivilegedInputs)
        )
        with amp_context(inputs.tiles.device, amp):
            values = critic(inputs, validate=validate).float()
        if checks is None:
            require_finite(values, "Critic values")
        else:
            checks.add(values, "Critic values must be finite")
        return values
    states = inputs.states if isinstance(inputs, DecisionInputs) else inputs
    with amp_context(states.device, amp):
        values = critic(states, checks=checks)
    return values.float()


def make_optimizer(model: nn.Module, config: AdamWConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), **asdict(config))
