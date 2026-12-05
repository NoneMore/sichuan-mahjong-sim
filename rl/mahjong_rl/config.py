"""Validated, resolved training settings stored in every RL commit."""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import Literal

import mahjong_eval
import torch
from mahjong_bc.train import resolve_device

U64_MAX = 2**64 - 1
MODES = ("4N", "2N2P", "2N2T")


def integer(
    value: object, name: str, minimum: int = 1, maximum: int = sys.maxsize
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


@dataclass(frozen=True)
class AdamWConfig:
    lr: float
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    amsgrad: bool = False
    foreach: bool = False
    fused: bool = False
    capturable: bool = False
    differentiable: bool = False
    maximize: bool = False

    def __post_init__(self) -> None:
        for name in ("lr", "eps", "weight_decay"):
            object.__setattr__(self, name, number(getattr(self, name), name))
        if self.lr <= 0 or self.eps <= 0 or self.weight_decay < 0:
            raise ValueError(
                "AdamW requires positive lr and eps and nonnegative weight_decay"
            )
        if not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2:
            raise ValueError("AdamW betas must contain two numbers")
        betas = tuple(number(beta, "AdamW beta") for beta in self.betas)
        if any(not 0 <= beta < 1 for beta in betas):
            raise ValueError("AdamW betas must be in [0, 1)")
        object.__setattr__(self, "betas", betas)
        if type(self.amsgrad) is not bool:
            raise ValueError("AdamW amsgrad must be a boolean")
        for name in ("foreach", "fused", "capturable", "differentiable", "maximize"):
            if getattr(self, name) is not False:
                raise ValueError(f"AdamW {name} must be false")


@dataclass(frozen=True)
class TrainConfig:
    run_seed: int = 7
    train_seed_start: int = 0
    games_per_iteration: int = 8
    mode_weights: tuple[float, float, float] = (50, 25, 25)
    concurrent_games: int = 64
    batch_size: int = 64
    decision_limit: int = field(
        default_factory=lambda: mahjong_eval.DEFAULT_DECISION_LIMIT
    )
    teacher_cache_bytes: int = 0
    device: str = "cpu"
    warmup_iterations: int = 1
    ppo_iterations: int = 2
    epochs: int = 2
    minibatch_size: int = 128
    actor_optimizer: AdamWConfig = field(default_factory=lambda: AdamWConfig(lr=1e-4))
    critic_optimizer: AdamWConfig = field(default_factory=lambda: AdamWConfig(lr=3e-4))
    actor_max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 0.5
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    kl_coef: float = 0.02
    entropy_coef: float = 0.01
    huber_delta: float = 1.0
    history_capacity: int = 4
    publication_interval: int = 1
    rollout_schedule: Literal["lockstep", "fast_forward"] = "fast_forward"
    rollout_cuda_graphs: bool = True

    def __post_init__(self) -> None:
        if type(self.rollout_cuda_graphs) is not bool:
            raise ValueError("rollout_cuda_graphs must be a boolean")
        if not isinstance(self.rollout_schedule, str) or self.rollout_schedule not in (
            "lockstep",
            "fast_forward",
        ):
            raise ValueError("rollout_schedule must be lockstep or fast_forward")
        for name in ("run_seed", "train_seed_start"):
            integer(getattr(self, name), name, 0, U64_MAX)
        integer(self.decision_limit, "decision_limit", 1, U64_MAX)
        integer(self.teacher_cache_bytes, "teacher_cache_bytes", 0)
        if self.teacher_cache_bytes:
            # The native constructor validates the allocation range without allocating the table.
            mahjong_eval.TeacherCache(self.teacher_cache_bytes)
        for name in (
            "games_per_iteration",
            "concurrent_games",
            "batch_size",
            "warmup_iterations",
            "ppo_iterations",
            "epochs",
            "minibatch_size",
            "history_capacity",
            "publication_interval",
        ):
            integer(getattr(self, name), name)

        if not isinstance(self.mode_weights, (list, tuple)) or len(
            self.mode_weights
        ) != len(MODES):
            raise ValueError(
                "mode_weights must contain three weights in 4N, 2N2P, 2N2T order"
            )
        weights = tuple(number(weight, "mode weight") for weight in self.mode_weights)
        if any(weight < 0 for weight in weights) or not any(weights):
            raise ValueError("mode_weights must be nonnegative with a positive total")
        object.__setattr__(self, "mode_weights", weights)

        for name in ("actor_optimizer", "critic_optimizer"):
            if not isinstance(getattr(self, name), AdamWConfig):
                raise TypeError(f"{name} must be an AdamWConfig")
        for name in (
            "actor_max_grad_norm",
            "critic_max_grad_norm",
            "gae_lambda",
            "clip_epsilon",
            "kl_coef",
            "entropy_coef",
            "huber_delta",
        ):
            object.__setattr__(self, name, number(getattr(self, name), name))
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_epsilon < 1:
            raise ValueError("gae_lambda must be in [0, 1] and clip_epsilon in (0, 1)")
        if self.kl_coef < 0 or self.entropy_coef < 0:
            raise ValueError("kl_coef and entropy_coef must be nonnegative")
        if (
            min(self.actor_max_grad_norm, self.critic_max_grad_norm, self.huber_delta)
            <= 0
        ):
            raise ValueError("gradient norm limits and huber_delta must be positive")

        if not isinstance(self.device, str):
            raise TypeError("device must be a string")
        device = resolve_device(self.device)
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        object.__setattr__(self, "device", str(device))

    @classmethod
    def from_dict(cls, values: dict) -> TrainConfig:
        """Resolve a partial JSON configuration against the defaults."""
        if not isinstance(values, dict):
            raise TypeError("configuration must be a JSON object")
        values = dict(values)
        for name, lr in (("actor_optimizer", 1e-4), ("critic_optimizer", 3e-4)):
            if name in values:
                settings = values[name]
                if not isinstance(settings, dict):
                    raise ValueError(f"{name} must be an object")
                values[name] = AdamWConfig(**{"lr": lr, **settings})
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    def extend(self, total: int) -> TrainConfig:
        integer(total, "ppo_iterations")
        if total < self.ppo_iterations:
            raise ValueError("the total PPO budget cannot decrease")
        return replace(self, ppo_iterations=total)


def allocate_games(total: int, weights: tuple[float, float, float]) -> dict[str, int]:
    """Round quotas computed exactly from the resolved float weights."""
    exact = [Fraction(weight) for weight in weights]
    quotas = [weight * total / sum(exact) for weight in exact]
    counts = [int(quota) for quota in quotas]
    remainder_order = sorted(range(len(MODES)), key=lambda i: counts[i] - quotas[i])
    for i in remainder_order[: total - sum(counts)]:
        counts[i] += 1
    return dict(zip(MODES, counts, strict=True))
