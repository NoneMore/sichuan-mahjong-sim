"""Transient Optimize batches with bounded CUDA rollout residency."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mahjong_bc.constants import CANDIDATE_WIDTH, STATE_WIDTH
from mahjong_bc.data import DecisionInputs
from torch import Tensor

if TYPE_CHECKING:
    from .rollout import Step
    from .training import Targets

# Bound extra residency independently of CUDA allocator history or free memory.
# Oversized rollouts keep per-minibatch transfers and the same scoring shapes.
MAX_STAGED_BYTES = 128 * 2**20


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
        self._states: Tensor | None = None
        self._inputs: DecisionInputs | None = None
        self.staged_bytes = 0
        if self._device.type != "cuda":
            return

        row_bytes = STATE_WIDTH * 4 + 4  # states and Critic targets
        if self._counts is not None:
            width = int(self._counts.max())
            row_bytes += width * (CANDIDATE_WIDTH * 4 + 1) + 8 + 2 * 4
        if len(self._rows) * row_bytes > MAX_STAGED_BYTES:
            return

        self._states, self._inputs = self._load_inputs(self._rows, self._counts)
        self._critic_targets = self._critic_targets.to(self._device)
        if ppo:
            self._selected = self._selected.to(self._device)
            self._old_logs = self._old_logs.to(self._device)
            self._advantages = self._advantages.to(self._device)
        self.staged_bytes = len(self._rows) * row_bytes

    def _load_inputs(
        self, rows: Sequence[Step], counts: np.ndarray | None
    ) -> tuple[Tensor, DecisionInputs | None]:
        # Collector has already validated the copied Encoding v1 rows.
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

    def batch(self, positions: Tensor, *, training: bool) -> OptimizeBatch:
        counts = self._counts[positions.numpy()] if self._counts is not None else None
        if self._states is None:
            indices = positions
            states, inputs = self._load_inputs(
                [self._rows[i] for i in positions.tolist()], counts
            )
        else:
            indices = positions.to(self._device)
            states = self._states.index_select(0, indices)
            inputs = None
            if self._inputs is not None:
                assert counts is not None
                # Preserve per-minibatch shapes without waiting on a GPU reduction.
                width = int(counts.max())
                inputs = DecisionInputs(
                    states,
                    self._inputs.candidates[:, :width].index_select(0, indices),
                    self._inputs.mask[:, :width].index_select(0, indices),
                )
        critic_targets = (
            self._select(self._critic_targets, indices) if training else None
        )
        policy = (
            PolicyBatch(
                inputs,
                self._select(self._selected, indices),
                self._select(self._old_logs, indices),
                self._select(self._advantages, indices) if training else None,
            )
            if inputs is not None
            else None
        )
        return OptimizeBatch(states, critic_targets, policy)

    def _select(self, target: Tensor, indices: Tensor) -> Tensor:
        return target.index_select(0, indices).to(self._device)
