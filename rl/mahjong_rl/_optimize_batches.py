"""Encoding-agnostic minibatch construction for RL Optimize."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mahjong_bc.encoding_v2 import DecisionInputsV2
from torch import Tensor

from .encoding import (
    BatchInputs,
    EncodingAdapter,
    adapter_for_encoding,
)

if TYPE_CHECKING:
    from .training import Targets


@dataclass(frozen=True)
class PolicyBatch:
    inputs: BatchInputs
    selected: Tensor
    old_logs: Tensor
    advantages: Tensor | None


@dataclass(frozen=True)
class OptimizeBatch:
    critic_inputs: Tensor | DecisionInputsV2
    critic_targets: Tensor | None
    policy: PolicyBatch | None

    @property
    def states(self) -> Tensor | DecisionInputsV2:
        return self.critic_inputs


class OptimizeBatches:
    """Slice and pad rollout rows into encoding-agnostic minibatches."""

    def __init__(
        self,
        targets: Targets,
        device: str,
        *,
        ppo: bool,
        adapter: EncodingAdapter | None = None,
    ) -> None:
        self._rows = targets.rows
        self._device = torch.device(device)
        self._ppo = ppo
        self._adapter = (
            adapter
            if adapter is not None
            else adapter_for_encoding(self._rows[0].encoding_version)
        )
        self._selected = targets.indices
        self._old_logs = targets.old_logs
        self._advantages = targets.advantages
        self._critic_targets = targets.returns if ppo else targets.mc

    def batch(self, positions: Tensor | slice, *, training: bool) -> OptimizeBatch:
        if isinstance(positions, slice):
            rows = self._rows[positions]
        else:
            rows = [self._rows[i] for i in positions.tolist()]
        critic_inputs, policy_inputs = self._adapter.collate_steps(
            rows, self._device, include_candidates=self._ppo
        )
        critic_targets = (
            self._select(self._critic_targets, positions) if training else None
        )
        policy = (
            PolicyBatch(
                policy_inputs,
                self._select(self._selected, positions),
                self._select(self._old_logs, positions),
                self._select(self._advantages, positions) if training else None,
            )
            if policy_inputs is not None
            else None
        )
        return OptimizeBatch(critic_inputs, critic_targets, policy)

    def _select(self, target: Tensor, positions: Tensor | slice) -> Tensor:
        selected = (
            target[positions]
            if isinstance(positions, slice)
            else target.index_select(0, positions)
        )
        return selected.to(self._device)
