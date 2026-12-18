"""Independent value models and the shared T=1 legal distribution for v1 and v2."""

from __future__ import annotations

from contextlib import nullcontext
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
    score_policy,
)
from mahjong_bc.transformer import (
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    PackedDecisionInputsV2,
)
from torch import Tensor, nn

from .asymmetric import PrivilegedCritic, PrivilegedInputs
from .config import AdamWConfig, TrainConfig
from .distributional import HLGaussValueHead
from .encoding import BatchInputs, CriticInputs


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

    def extend(self, other: FiniteChecks) -> None:
        self._checks.extend(other._checks)

    def sample(self, logs: Tensor, generator: torch.Generator) -> Tensor:
        # Reject invalid policy or value outputs before advancing the sampling RNG.
        self.validate()
        return torch.multinomial(logs.exp(), 1, generator=generator).squeeze(1)

    def validate(self) -> None:
        if not self._checks:
            return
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


CriticModel = Critic | MahjongValueNetwork | PrivilegedCritic


def hl_gauss_head(critic: nn.Module) -> HLGaussValueHead | None:
    """Return the HL-Gauss value head when ``critic`` is distributional."""
    head = getattr(critic, "value_head", None)
    return head if isinstance(head, HLGaussValueHead) else None


def is_distributional_critic(critic: nn.Module) -> bool:
    return hl_gauss_head(critic) is not None


def _build_hl_gauss_head(
    model_config: TransformerConfig, config: TrainConfig
) -> HLGaussValueHead:
    return HLGaussValueHead(
        model_config,
        num_bins=config.critic_hl_gauss_bins,
        v_min=config.critic_hl_gauss_v_min,
        v_max=config.critic_hl_gauss_v_max,
        sigma=config.critic_hl_gauss_sigma,
    )


def build_critic(actor: PolicyModel, config: TrainConfig) -> CriticModel:
    """Build the configured independent value network for this actor."""
    if config.critic_architecture == "privileged":
        if not isinstance(actor, MahjongTransformerPolicy):
            raise ValueError(
                "privileged Critic requires an Encoding v2 Transformer actor"
            )
        value_head = None
        if config.distributional_critic:
            critic_config = TransformerConfig(
                d_model=config.critic_d_model,
                layers=config.critic_layers,
                heads=config.critic_heads,
                ffn_hidden=config.critic_ffn_hidden,
                decoder_layers=1,
                dropout=0.0,
                norm_eps=actor.config.norm_eps,
            )
            value_head = _build_hl_gauss_head(critic_config, config)
        return PrivilegedCritic(
            d_model=config.critic_d_model,
            layers=config.critic_layers,
            heads=config.critic_heads,
            ffn_hidden=config.critic_ffn_hidden,
            norm_eps=actor.config.norm_eps,
            value_head=value_head,
        )
    if isinstance(actor, MahjongTransformerPolicy):
        if config.distributional_critic:
            value_head = _build_hl_gauss_head(actor.config, config).to(
                device=next(actor.parameters()).device
            )
            return MahjongValueNetwork.from_policy(
                actor, share_encoder=False, value_head=value_head
            )
        return MahjongValueNetwork.from_policy(actor, share_encoder=False)
    if isinstance(actor, CandidatePolicy):
        if config.distributional_critic:
            raise ValueError(
                "HL-Gauss distributional Critic requires an Encoding v2 Transformer actor"
            )
        return Critic(actor)
    raise TypeError(f"unsupported actor model type {type(actor).__name__}")


def frozen(actor: PolicyModel) -> PolicyModel:
    return deepcopy(actor).eval().requires_grad_(False)


def amp_context(device: torch.device, enabled: bool):
    """Enable CUDA FP16 autocast while keeping CPU and disabled paths in FP32.

    ``cache_enabled=False`` prevents stale FP16 weight caching across optimizer
    steps even when called inside an outer ``torch.autocast(..., enabled=False)``.
    """
    if device.type == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.float16, cache_enabled=False)
    return nullcontext()


def legal_log_probs(
    actor: nn.Module,
    inputs: BatchInputs,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
    amp: bool = False,
) -> Tensor:
    with amp_context(inputs.mask.device, amp):
        logits = score_policy(actor, inputs, validate=validate).float()
    if checks is None:
        logs = masked_log_probs(logits, inputs.mask)
        require_finite(logs.masked_fill(~inputs.mask, 0), "legal log probabilities")
        return logs
    # Nonfinite legal logits necessarily leave nonfinite legal log probabilities.
    logs = _masked_log_softmax(logits, inputs.mask)
    checks.add(logs, "legal log probabilities must be finite", mask=inputs.mask)
    return logs


def legal_log_probs_with_static_tokens(
    actor: MahjongTransformerPolicy,
    inputs: DecisionInputsV2 | PackedDecisionInputsV2,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
    amp: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute legal log probabilities and final normalized static tokens in one pass."""
    with amp_context(inputs.mask.device, amp):
        raw_logits, static_tokens = actor.score_with_static_tokens(
            inputs, validate=validate
        )
    logits = raw_logits.float()
    if checks is None:
        logs = masked_log_probs(logits, inputs.mask)
        require_finite(logs.masked_fill(~inputs.mask, 0), "legal log probabilities")
        return logs, static_tokens
    logs = _masked_log_softmax(logits, inputs.mask)
    checks.add(logs, "legal log probabilities must be finite", mask=inputs.mask)
    return logs, static_tokens


def actor_static_tokens(
    actor: MahjongTransformerPolicy,
    inputs: DecisionInputsV2 | PackedDecisionInputsV2,
    *,
    validate: bool = True,
    amp: bool = False,
) -> Tensor:
    """Compute final normalized static tokens without running the candidate decoder."""
    with amp_context(inputs.tiles.device, amp):
        return actor.encode_static_tokens(inputs, validate=validate)


def critic_logits(
    critic: nn.Module,
    inputs: CriticInputs,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
    amp: bool = False,
) -> Tensor:
    """Evaluate distributional Critic bin logits in FP32 and register/enforce finiteness."""
    if hl_gauss_head(critic) is None:
        raise TypeError("critic_logits requires a distributional HL-Gauss Critic")
    assert isinstance(critic, (MahjongValueNetwork, PrivilegedCritic))
    assert isinstance(
        inputs, (DecisionInputsV2, PackedDecisionInputsV2, PrivilegedInputs)
    )
    with amp_context(inputs.tiles.device, amp):
        logits = critic(inputs, validate=validate).float()
    if checks is None:
        require_finite(logits, "Critic logits")
    else:
        checks.add(logits, "Critic logits must be finite")
    return logits


def critic_values(
    critic: nn.Module,
    inputs: CriticInputs | DecisionInputs,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
    amp: bool = False,
) -> Tensor:
    """Evaluate any supported critic values and register/enforce finiteness."""
    head = hl_gauss_head(critic)
    if head is not None:
        assert isinstance(
            inputs, (DecisionInputsV2, PackedDecisionInputsV2, PrivilegedInputs)
        )
        logits = critic_logits(
            critic, inputs, checks=checks, validate=validate, amp=amp
        )
        values = head.expected_value(logits)
        if checks is None:
            require_finite(values, "Critic values")
        else:
            checks.add(values, "Critic values must be finite")
        return values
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
