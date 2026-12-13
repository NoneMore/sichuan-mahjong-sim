"""Validated configuration for Encoding v1 -> v2 policy distillation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import mahjong_eval
import torch
from mahjong_bc import resolve_device

from .config import U64_MAX, AdamWConfig, ScheduleConfig, integer, number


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
    decision_limit: int = mahjong_eval.DEFAULT_DECISION_LIMIT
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

        if not isinstance(self.device, str):
            raise TypeError("device must be a string")
        device = resolve_device(self.device)
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        object.__setattr__(self, "device", str(device))
        self.resolved_optimizer()

    def resolved_optimizer(self) -> AdamWConfig:
        options = self.optimizer
        is_cuda = self.device.startswith("cuda:")
        fused = options.fused
        if fused is None:
            fused = is_cuda and not options.foreach
        if (fused or options.foreach) and not is_cuda:
            raise ValueError("AdamW fused and foreach require CUDA")
        if fused and options.foreach:
            raise ValueError("AdamW fused and foreach are mutually exclusive")
        return replace(options, fused=fused)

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
        result = asdict(self)
        result["optimizer"] = asdict(self.resolved_optimizer())
        return result

    def extend(self, total: int) -> DistillConfig:
        integer(total, "iterations")
        if total < self.iterations:
            raise ValueError("the total distillation iteration budget cannot decrease")
        return replace(self, iterations=total)
