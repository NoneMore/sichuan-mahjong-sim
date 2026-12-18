"""Validated, resolved training settings stored in every RL commit."""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import Literal, Self

import mahjong_eval
import torch
from mahjong_bc import resolve_device

from .distributional import (
    DEFAULT_HL_GAUSS_BINS,
    DEFAULT_HL_GAUSS_V_MAX,
    DEFAULT_HL_GAUSS_V_MIN,
    default_hl_gauss_sigma,
)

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


def training_device(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("device must be a string")
    device = resolve_device(name)
    if device.type == "cpu":
        return "cpu"
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return str(device)


@dataclass(frozen=True)
class AdamWConfig:
    lr: float
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    amsgrad: bool = False
    foreach: bool = False
    fused: bool | None = None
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
        if type(self.foreach) is not bool:
            raise ValueError("AdamW foreach must be a boolean")
        if self.fused is not None and type(self.fused) is not bool:
            raise ValueError("AdamW fused must be a boolean")
        for name in ("differentiable", "maximize"):
            if getattr(self, name) is not False:
                raise ValueError(f"AdamW {name} must be false")

    def resolve(self, device: str) -> AdamWConfig:
        is_cuda = device.startswith("cuda:")
        fused = self.fused
        if fused is None:
            fused = is_cuda and not self.foreach
        if (fused or self.foreach) and not is_cuda:
            raise ValueError("AdamW fused and foreach require CUDA")
        if fused and self.foreach:
            raise ValueError("AdamW fused and foreach are mutually exclusive")
        return replace(self, fused=fused)


@dataclass(frozen=True)
class ScheduleConfig:
    kind: Literal["constant", "linear", "cosine"] = "constant"
    end_factor: float = 1.0
    horizon: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("constant", "linear", "cosine"):
            raise ValueError("schedule kind must be 'constant', 'linear', or 'cosine'")
        end_factor = number(self.end_factor, "schedule end_factor")
        if end_factor < 0:
            raise ValueError("schedule end_factor must be nonnegative")
        object.__setattr__(self, "end_factor", end_factor)
        if self.kind == "constant":
            if self.horizon is not None or end_factor != 1.0:
                raise ValueError(
                    "constant schedule requires end_factor=1.0 and horizon=None"
                )
        else:
            integer(self.horizon, "schedule horizon")

    def value(self, base: float, ppo_step: int) -> float:
        if self.horizon is None or ppo_step == 0:
            return base
        if ppo_step >= self.horizon:
            return base * self.end_factor
        progress = ppo_step / self.horizon
        if self.kind == "cosine":
            progress = math.sin(math.pi * progress / 2) ** 2
        return base * ((1.0 - progress) + self.end_factor * progress)


@dataclass(frozen=True)
class TrainSettings:
    """Training settings for a declared target, independent of local hardware."""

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
    critic_architecture: str = "full"
    critic_value_head: Literal["scalar", "hl_gauss"] = "scalar"
    critic_hl_gauss_bins: int = DEFAULT_HL_GAUSS_BINS
    critic_hl_gauss_v_min: float = DEFAULT_HL_GAUSS_V_MIN
    critic_hl_gauss_v_max: float = DEFAULT_HL_GAUSS_V_MAX
    critic_hl_gauss_sigma: float | None = None
    critic_d_model: int = 64
    critic_layers: int = 2
    critic_heads: int = 4
    critic_ffn_hidden: int = 128
    actor_lr_schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    critic_lr_schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    actor_gradient_probe_interval: int = 0
    actor_max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 0.5
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    kl_coef: float = 0.02
    entropy_coef: float = 0.01
    entropy_schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    huber_delta: float = 1.0
    history_capacity: int = 4
    publication_interval: int = 1
    max_history_len: int | None = None
    history_batch_capacity: int | None = None
    candidate_batch_capacity: int | None = None
    frozen_opponents: tuple[str, ...] = ()
    amp: bool = False
    length_bucketing: bool = False
    cuda_graphs: bool = False
    packed_attention: bool = True
    torch_compile: bool = False
    suit_augmentation: bool = False
    actor_suit_augmentation: bool | None = None
    critic_suit_augmentation: bool | None = None
    collect_belief_targets: bool = False
    belief_aux_hand_coef: float = 0.0
    belief_aux_tenpai_coef: float = 0.0
    belief_aux_danger_coef: float = 0.0
    belief_aux_optimizer: AdamWConfig | None = None
    reward_mode: Literal["terminal", "immediate"] = "terminal"
    opponent_sampling: Literal["uniform", "pfsp"] = "uniform"
    pfsp_power: float = 2.0
    pfsp_score_scale: float = 0.25
    pfsp_ema_decay: float = 0.9
    history_retention: Literal["fifo", "anchor_fifo"] = "fifo"

    def __post_init__(self) -> None:
        for name in ("run_seed", "train_seed_start"):
            integer(getattr(self, name), name, 0, U64_MAX)
        integer(self.decision_limit, "decision_limit", 1, U64_MAX)
        integer(self.teacher_cache_bytes, "teacher_cache_bytes", 0)
        integer(self.actor_gradient_probe_interval, "actor_gradient_probe_interval", 0)
        if self.teacher_cache_bytes:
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
            "critic_d_model",
            "critic_layers",
            "critic_heads",
            "critic_ffn_hidden",
        ):
            integer(getattr(self, name), name)
        if self.critic_architecture not in ("full", "privileged"):
            raise ValueError(
                "critic_architecture must be 'full' or 'privileged'"
            )
        if self.critic_value_head not in ("scalar", "hl_gauss"):
            raise ValueError("critic_value_head must be 'scalar' or 'hl_gauss'")
        integer(self.critic_hl_gauss_bins, "critic_hl_gauss_bins", 2)
        v_min = number(self.critic_hl_gauss_v_min, "critic_hl_gauss_v_min")
        v_max = number(self.critic_hl_gauss_v_max, "critic_hl_gauss_v_max")
        if v_min >= v_max:
            raise ValueError(
                "critic_hl_gauss_v_min must be strictly less than critic_hl_gauss_v_max"
            )
        object.__setattr__(self, "critic_hl_gauss_v_min", v_min)
        object.__setattr__(self, "critic_hl_gauss_v_max", v_max)
        if self.critic_hl_gauss_sigma is not None:
            sigma = number(self.critic_hl_gauss_sigma, "critic_hl_gauss_sigma")
            if sigma <= 0.0:
                raise ValueError("critic_hl_gauss_sigma must be positive")
            object.__setattr__(self, "critic_hl_gauss_sigma", sigma)
        elif self.critic_value_head == "hl_gauss":
            object.__setattr__(
                self,
                "critic_hl_gauss_sigma",
                default_hl_gauss_sigma(v_min, v_max, self.critic_hl_gauss_bins),
            )
        if self.critic_d_model % self.critic_heads:
            raise ValueError("critic_d_model must be divisible by critic_heads")

        if self.max_history_len is not None:
            integer(self.max_history_len, "max_history_len", 0)
        if self.history_batch_capacity is not None:
            integer(self.history_batch_capacity, "history_batch_capacity", 0)
        if self.candidate_batch_capacity is not None:
            integer(self.candidate_batch_capacity, "candidate_batch_capacity", 1)
        if isinstance(self.frozen_opponents, (str, bytes)) or not isinstance(
            self.frozen_opponents, (list, tuple)
        ):
            raise ValueError(
                "frozen_opponents must be a sequence of checkpoint path strings"
            )
        opponents = tuple(self.frozen_opponents)
        if any(not isinstance(path, str) or not path for path in opponents):
            raise ValueError("frozen_opponents entries must be nonempty path strings")
        object.__setattr__(self, "frozen_opponents", opponents)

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
            "belief_aux_hand_coef",
            "belief_aux_tenpai_coef",
            "belief_aux_danger_coef",
        ):
            object.__setattr__(self, name, number(getattr(self, name), name))
        if (
            self.belief_aux_hand_coef < 0
            or self.belief_aux_tenpai_coef < 0
            or self.belief_aux_danger_coef < 0
        ):
            raise ValueError("belief auxiliary loss coefficients must be nonnegative")
        if self.belief_aux_optimizer is not None and not isinstance(
            self.belief_aux_optimizer, AdamWConfig
        ):
            raise TypeError("belief_aux_optimizer must be an AdamWConfig or None")
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_epsilon < 1:
            raise ValueError("gae_lambda must be in [0, 1] and clip_epsilon in (0, 1)")
        if self.kl_coef < 0 or self.entropy_coef < 0:
            raise ValueError("kl_coef and entropy_coef must be nonnegative")
        for name, base in (
            ("actor_lr_schedule", self.actor_optimizer.lr),
            ("critic_lr_schedule", self.critic_optimizer.lr),
            ("entropy_schedule", self.entropy_coef),
        ):
            schedule = getattr(self, name)
            if not isinstance(schedule, ScheduleConfig):
                raise TypeError(f"{name} must be a ScheduleConfig")
            if max(base, base * schedule.end_factor) > torch.finfo(torch.float32).max:
                raise ValueError(f"{name} values must fit in float32")
        if (
            min(self.actor_max_grad_norm, self.critic_max_grad_norm, self.huber_delta)
            <= 0
        ):
            raise ValueError("gradient norm limits and huber_delta must be positive")

        if self.device != "cpu" and not self.device.startswith("cuda:"):
            raise ValueError("settings require an explicit CPU or indexed CUDA target")
        for name in (
            "amp",
            "length_bucketing",
            "cuda_graphs",
            "packed_attention",
            "torch_compile",
            "suit_augmentation",
            "collect_belief_targets",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("actor_suit_augmentation", "critic_suit_augmentation"):
            val = getattr(self, name)
            if val is not None and type(val) is not bool:
                raise ValueError(f"{name} must be a boolean or None")
        actor_aug = (
            self.suit_augmentation
            if self.actor_suit_augmentation is None
            else self.actor_suit_augmentation
        )
        critic_aug = (
            self.suit_augmentation
            if self.critic_suit_augmentation is None
            else self.critic_suit_augmentation
        )
        object.__setattr__(self, "actor_suit_augmentation", actor_aug)
        object.__setattr__(self, "critic_suit_augmentation", critic_aug)
        object.__setattr__(self, "suit_augmentation", actor_aug and critic_aug)
        if self.reward_mode not in ("terminal", "immediate"):
            raise ValueError("reward_mode must be 'terminal' or 'immediate'")
        if self.opponent_sampling not in ("uniform", "pfsp"):
            raise ValueError("opponent_sampling must be 'uniform' or 'pfsp'")
        for name in ("pfsp_power", "pfsp_score_scale", "pfsp_ema_decay"):
            object.__setattr__(self, name, number(getattr(self, name), name))
        if self.pfsp_power < 0:
            raise ValueError("pfsp_power must be nonnegative")
        if self.pfsp_score_scale <= 0:
            raise ValueError("pfsp_score_scale must be positive")
        if not 0 < self.pfsp_ema_decay < 1:
            raise ValueError("pfsp_ema_decay must be in (0, 1)")
        if self.history_retention not in ("fifo", "anchor_fifo"):
            raise ValueError("history_retention must be 'fifo' or 'anchor_fifo'")
        if self.belief_aux_enabled:
            object.__setattr__(self, "collect_belief_targets", True)
            if self.belief_aux_optimizer is None:
                object.__setattr__(self, "belief_aux_optimizer", AdamWConfig(lr=1e-3))
        if (
            self.amp or self.cuda_graphs or self.torch_compile
        ) and not self.device.startswith("cuda:"):
            raise ValueError("amp, cuda_graphs, and torch_compile require CUDA")
        for name in ("actor_optimizer", "critic_optimizer"):
            self.resolved_optimizer(name)
        if self.belief_aux_optimizer is not None:
            self.resolved_optimizer("belief_aux_optimizer")

    @property
    def distributional_critic(self) -> bool:
        return self.critic_value_head == "hl_gauss"

    @property
    def belief_aux_enabled(self) -> bool:
        return (
            self.belief_aux_hand_coef > 0.0
            or self.belief_aux_tenpai_coef > 0.0
            or self.belief_aux_danger_coef > 0.0
        )

    def resolved_optimizer(self, name: str) -> AdamWConfig:
        return getattr(self, name).resolve(self.device)

    @classmethod
    def from_dict(cls, values: dict) -> Self:
        """Resolve a partial JSON configuration against the defaults."""
        if not isinstance(values, dict):
            raise TypeError("configuration must be a JSON object")
        values = dict(values)
        for name, lr in (
            ("actor_optimizer", 1e-4),
            ("critic_optimizer", 3e-4),
            ("belief_aux_optimizer", 1e-3),
        ):
            if name in values and values[name] is not None:
                settings = values[name]
                if not isinstance(settings, dict):
                    raise ValueError(f"{name} must be an object")
                values[name] = AdamWConfig(**{"lr": lr, **settings})
        for name in ("actor_lr_schedule", "critic_lr_schedule", "entropy_schedule"):
            if name in values:
                settings = values[name]
                if not isinstance(settings, dict):
                    raise ValueError(f"{name} must be an object")
                values[name] = ScheduleConfig(**settings)
        return cls(**values)

    def to_dict(self) -> dict:
        result = asdict(self)
        for name in ("actor_optimizer", "critic_optimizer"):
            result[name] = asdict(self.resolved_optimizer(name))
        result["frozen_opponents"] = list(self.frozen_opponents)
        # Preserve legacy resolved-config dicts/hashes when opt-in features stay at defaults.
        if result["suit_augmentation"]:
            del result["actor_suit_augmentation"]
            del result["critic_suit_augmentation"]
        else:
            del result["suit_augmentation"]
            if not result["actor_suit_augmentation"]:
                del result["actor_suit_augmentation"]
            if not result["critic_suit_augmentation"]:
                del result["critic_suit_augmentation"]
        if not result["collect_belief_targets"]:
            del result["collect_belief_targets"]
        if self.belief_aux_enabled:
            result["belief_aux_optimizer"] = asdict(
                self.resolved_optimizer("belief_aux_optimizer")
            )
            for name in (
                "belief_aux_hand_coef",
                "belief_aux_tenpai_coef",
                "belief_aux_danger_coef",
            ):
                if result[name] == 0.0:
                    del result[name]
        else:
            del result["belief_aux_hand_coef"]
            del result["belief_aux_tenpai_coef"]
            del result["belief_aux_danger_coef"]
            del result["belief_aux_optimizer"]
        if not self.distributional_critic:
            del result["critic_value_head"]
            del result["critic_hl_gauss_bins"]
            del result["critic_hl_gauss_v_min"]
            del result["critic_hl_gauss_v_max"]
            del result["critic_hl_gauss_sigma"]
        for name, default in (
            ("reward_mode", "terminal"),
            ("history_retention", "fifo"),
        ):
            if result[name] == default:
                del result[name]
        if result["opponent_sampling"] == "uniform":
            del result["opponent_sampling"]
            for name, default in (
                ("pfsp_power", 2.0),
                ("pfsp_score_scale", 0.25),
                ("pfsp_ema_decay", 0.9),
            ):
                if result[name] == default:
                    del result[name]
        return result

    def with_overrides(self, patch: dict) -> Self:
        """Preserve resolved optimizer and schedule fields in partial JSON overrides."""
        values = self.to_dict()
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(values.get(key), dict):
                value = {**values[key], **value}
            values[key] = value
        return type(self).from_dict(values)


@dataclass(frozen=True)
class TrainConfig(TrainSettings):
    """Executable settings require a device available on this host."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", training_device(self.device))
        super().__post_init__()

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
