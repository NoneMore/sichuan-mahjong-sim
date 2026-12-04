"""Transient Optimize batches with bounded CUDA rollout residency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mahjong_bc.constants import CANDIDATE_WIDTH, STATE_WIDTH
from mahjong_bc.data import DecisionInputs, pad_decision_inputs
from torch import Tensor

if TYPE_CHECKING:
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
        self._ppo = ppo
        self._selected = targets.indices
        self._old_logs = targets.old_logs
        self._advantages = targets.advantages
        self._critic_targets = targets.returns if ppo else targets.mc
        self._states: Tensor | None = None
        self._candidates: Tensor | None = None
        self._mask: Tensor | None = None
        self.staged_bytes = 0
        if self._device.type != "cuda":
            return

        row_bytes = STATE_WIDTH * 4 + 4  # states and Critic targets
        if ppo:
            self._counts = np.array([len(row.candidate_features) for row in self._rows])
            width = int(self._counts.max())
            row_bytes += width * (CANDIDATE_WIDTH * 4 + 1) + 8 + 2 * 4
        if len(self._rows) * row_bytes > MAX_STAGED_BYTES:
            return

        self._states = torch.from_numpy(np.stack([row.state for row in self._rows])).to(
            self._device
        )
        self._critic_targets = self._critic_targets.to(self._device)
        if ppo:
            candidates = np.zeros(
                (len(self._rows), width, CANDIDATE_WIDTH), dtype=np.float32
            )
            for dest, row in zip(candidates, self._rows, strict=True):
                dest[: len(row.candidate_features)] = row.candidate_features
            mask = np.arange(width)[None, :] < self._counts[:, None]
            self._candidates = torch.from_numpy(candidates).to(self._device)
            self._mask = torch.from_numpy(mask).to(self._device)
            self._selected = self._selected.to(self._device)
            self._old_logs = self._old_logs.to(self._device)
            self._advantages = self._advantages.to(self._device)
        self.staged_bytes = len(self._rows) * row_bytes

    def batch(self, positions: Tensor, *, training: bool) -> OptimizeBatch:
        inputs = None
        if self._states is None:
            indices = positions
            rows = [self._rows[i] for i in positions.tolist()]
            if self._ppo:
                inputs = pad_decision_inputs(rows).to(self._device)
                states = inputs.states
            else:
                states = torch.from_numpy(np.stack([row.state for row in rows])).to(
                    self._device
                )
        else:
            indices = positions.to(self._device)
            states = self._states.index_select(0, indices)
            if self._candidates is not None:
                assert self._mask is not None
                # Keep the original local padding width, including for the
                # final short batch. GPU-side max would force a host wait.
                width = int(self._counts[positions.numpy()].max())
                inputs = DecisionInputs(
                    states,
                    self._candidates[:, :width].index_select(0, indices),
                    self._mask[:, :width].index_select(0, indices),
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
