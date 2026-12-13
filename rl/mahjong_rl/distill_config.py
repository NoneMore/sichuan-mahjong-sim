"""Validated configuration for Encoding v1 -> v2 policy distillation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

import mahjong_eval
import torch

from .config import U64_MAX, AdamWConfig, ScheduleConfig, integer, number, training_device


@dataclass(frozen=True)
class DistillConfig:
    """Resolved, immutable policy distillation hyperparameters and runtime settings."""

    run_seed: int = 7
    train_seed_start: int = 0
    val_seed_start: int = 0
    iterations: int = 4
    games_per_iteration: int = 16
    val_games: int = 8
    concurrent_games: int = 64
    batch_size: int = 64
    decision_limit: int = field(default_factory=lambda: mahjong_eval.DEFAULT_DECISION_LIMIT)
    device: str = "cpu"
    epochs: int = 2
    minibatch_size: int = 128
    optimizer: AdamWConfig = AdamWConfig(lr=3e-4)
    lr_schedule: ScheduleConfig = ScheduleConfig()
    max_grad_norm: float = 1.0
    max_history_len: int | None = None
    history_batch_capacity: int | None = None
    candidate_batch_capacity: int | None = None
    verify_candidate_alignment: bool = False
    amp: bool = False
    length_bucketing: bool = False

    def __post_init__(self) -> None:
        for name in ("run_seed", "train_seed_start", "val_seed_start"):
            integer(getattr(self, name), name, 0, U64_MAX)
        integer(self.decision_limit, "decision_limit", 1, U64_MAX)
        for name in (
            "iterations",
            "games_per_iteration",
            "val_games",
            "concurrent_games",
            "batch_size",
            "epochs",
            "minibatch_size",
        ):
            integer(getattr(self, name), name)

        if self.max_history_len is not None:
            integer(self.max_history_len, "max_history_len", 0)
        if self.history_batch_capacity is not None:
            integer(self.history_batch_capacity, "history_batch_capacity", 0)
        if self.candidate_batch_capacity is not None:
            integer(self.candidate_batch_capacity, "candidate_batch_capacity", 1)
        if type(self.verify_candidate_alignment) is not bool:
            raise ValueError("verify_candidate_alignment must be a boolean")

        if not isinstance(self.optimizer, AdamWConfig):
            raise TypeError("optimizer must be an AdamWConfig")
        if not isinstance(self.lr_schedule, ScheduleConfig):
            raise TypeError("lr_schedule must be a ScheduleConfig")
        base_lr = self.optimizer.lr
        if (
            max(base_lr, base_lr * self.lr_schedule.end_factor)
            > torch.finfo(torch.float32).max
        ):
            raise ValueError("lr_schedule values must fit in float32")

        max_grad_norm = number(self.max_grad_norm, "max_grad_norm")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        object.__setattr__(self, "max_grad_norm", max_grad_norm)

        object.__setattr__(self, "device", training_device(self.device))
        for name in ("amp", "length_bucketing"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.amp and not self.device.startswith("cuda:"):
            raise ValueError("amp requires CUDA")
        object.__setattr__(self, "optimizer", self.optimizer.resolve(self.device))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> DistillConfig:
        if not isinstance(values, dict):
            raise TypeError("distillation configuration must be a JSON object")
        resolved = dict(values)
        if "optimizer" in resolved:
            settings = resolved["optimizer"]
            if not isinstance(settings, dict):
                raise ValueError("optimizer must be an object")
            resolved["optimizer"] = AdamWConfig(**{"lr": 3e-4, **settings})
        if "lr_schedule" in resolved:
            settings = resolved["lr_schedule"]
            if not isinstance(settings, dict):
                raise ValueError("lr_schedule must be an object")
            resolved["lr_schedule"] = ScheduleConfig(**settings)
        return cls(**resolved)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def extend(self, total: int) -> DistillConfig:
        integer(total, "iterations")
        if total < self.iterations:
            raise ValueError("the total distillation iteration budget cannot decrease")
        return replace(self, iterations=total)
