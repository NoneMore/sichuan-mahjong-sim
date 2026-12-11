"""Architecture-agnostic minibatch construction for RL Optimize."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mahjong_bc.constants import CANDIDATE_WIDTH
from mahjong_bc.data import DecisionInputs
from torch import Tensor

if TYPE_CHECKING:
    from .rollout import Step
    from .training import Targets


@dataclass(frozen=True)
class PolicyBatch:
    inputs: DecisionInputs
    selected: Tensor
    old_logs: Tensor
    advantages: Tensor | None


@dataclass(frozen=True)
class OptimizeBatch:
    states: Tensor
    critic_targets: Tensor | None
    policy: PolicyBatch | None


class OptimizeBatches:
    """Slice and pad rollout rows into model-agnostic minibatches."""

    def __init__(self, targets: Targets, device: str, *, ppo: bool) -> None:
        self._rows = targets.rows
        self._device = torch.device(device)
        self._counts = (
            np.array([len(row.candidate_features) for row in self._rows])
            if ppo
            else None
        )
        self._selected = targets.indices
        self._old_logs = targets.old_logs
        self._advantages = targets.advantages
        self._critic_targets = targets.returns if ppo else targets.mc

    def _load_inputs(
        self, rows: Sequence[Step], counts: np.ndarray | None
    ) -> tuple[Tensor, DecisionInputs | None]:
        states = torch.from_numpy(np.stack([row.state for row in rows])).to(
            self._device
        )
        if counts is None:
            return states, None
        width = int(counts.max())
        candidates = np.zeros((len(rows), width, CANDIDATE_WIDTH), dtype=np.float32)
        for dest, row, count in zip(candidates, rows, counts, strict=True):
            dest[:count] = row.candidate_features
        mask = np.arange(width) < counts[:, None]
        return states, DecisionInputs(
            states,
            torch.from_numpy(candidates).to(self._device),
            torch.from_numpy(mask).to(self._device),
        )

    def batch(self, positions: Tensor | slice, *, training: bool) -> OptimizeBatch:
        if isinstance(positions, slice):
            rows = self._rows[positions]
            counts = None if self._counts is None else self._counts[positions]
        else:
            rows = [self._rows[i] for i in positions.tolist()]
            counts = None if self._counts is None else self._counts[positions.numpy()]
        states, inputs = self._load_inputs(rows, counts)
        critic_targets = (
            self._select(self._critic_targets, positions) if training else None
        )
        policy = (
            PolicyBatch(
                inputs,
                self._select(self._selected, positions),
                self._select(self._old_logs, positions),
                self._select(self._advantages, positions) if training else None,
            )
            if inputs is not None
            else None
        )
        return OptimizeBatch(states, critic_targets, policy)

    def _select(self, target: Tensor, positions: Tensor | slice) -> Tensor:
        selected = (
            target[positions]
            if isinstance(positions, slice)
            else target.index_select(0, positions)
        )
        return selected.to(self._device)
