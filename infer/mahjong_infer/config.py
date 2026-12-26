"""Validated inference runtime configuration for CPU and CUDA policy execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from mahjong_bc import resolve_device
from mahjong_bc.errors import ConfigurationError

__all__ = ["InferenceConfig"]


def _require_bool(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ConfigurationError(f"{name} must be a boolean, got {value!r}")


def _require_optional_int(value: object, name: str, *, minimum: int) -> None:
    if value is None:
        return
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConfigurationError(
            f"{name} must be an integer >= {minimum} or None, got {value!r}"
        )


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Runtime execution options shared across evaluation, RL rollout, and distillation."""

    device: str = "cpu"
    amp: bool = False
    cuda_graphs: bool = False
    packed_attention: bool = True
    max_history_len: int | None = None
    history_batch_capacity: int | None = None
    candidate_batch_capacity: int | None = None

    def __post_init__(self) -> None:
        target = resolve_device(self.device)
        object.__setattr__(self, "device", str(target))
        _require_bool(self.amp, "amp")
        _require_bool(self.cuda_graphs, "cuda_graphs")
        _require_bool(self.packed_attention, "packed_attention")
        _require_optional_int(self.max_history_len, "max_history_len", minimum=0)
        _require_optional_int(
            self.history_batch_capacity, "history_batch_capacity", minimum=0
        )
        _require_optional_int(
            self.candidate_batch_capacity, "candidate_batch_capacity", minimum=1
        )
        if target.type != "cuda":
            if self.amp:
                raise ConfigurationError("amp requires a CUDA device")
            if self.cuda_graphs:
                raise ConfigurationError("cuda_graphs requires a CUDA device")

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @classmethod
    def for_device(
        cls,
        device: str | torch.device = "cpu",
        *,
        amp: bool | None = None,
        cuda_graphs: bool | None = None,
        packed_attention: bool | None = None,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> InferenceConfig:
        """Build a config with CUDA acceleration defaults (FP32, packed, CUDA Graphs)."""

        target = resolve_device(device)
        is_cuda = target.type == "cuda"
        return cls(
            device=str(target),
            amp=False if amp is None else amp,
            cuda_graphs=is_cuda if cuda_graphs is None else cuda_graphs,
            packed_attention=True if packed_attention is None else packed_attention,
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "amp": self.amp,
            "cuda_graphs": self.cuda_graphs,
            "packed_attention": self.packed_attention,
            "max_history_len": self.max_history_len,
            "history_batch_capacity": self.history_batch_capacity,
            "candidate_batch_capacity": self.candidate_batch_capacity,
        }
