"""Encoding-agnostic minibatch construction for RL Optimize."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mahjong_bc.encoding_v2 import DecisionInputsV2
from torch import Tensor

from .encoding import (
    BatchInputs,
    EncodingAdapter,
    PrepackedV2Table,
    SnapshotV2,
    V2Adapter,
)

if TYPE_CHECKING:
    from .training import Targets


@dataclass(frozen=True)
class PolicyBatch:
    inputs: BatchInputs
    selected: Tensor
    old_logs: Tensor
    advantages: Tensor | None
    reference_logs: Tensor | None = None


@dataclass(frozen=True)
class OptimizeBatch:
    critic_inputs: Tensor | DecisionInputsV2
    critic_targets: Tensor | None
    policy: PolicyBatch | None


class OptimizeBatches:
    """Slice and pad rollout rows into encoding-agnostic minibatches.

    For Encoding v2, flat rollout tables are prepacked onto the target device
    once per iteration and gathered per minibatch on device.
    """

    def __init__(
        self,
        targets: Targets,
        device: str,
        *,
        ppo: bool,
        adapter: EncodingAdapter,
    ) -> None:
        self._rows = targets.rows
        self._device = torch.device(device)
        self._ppo = ppo
        self._adapter = adapter
        self._ref_logs_flat: Tensor | None = None
        if isinstance(adapter, V2Adapter):
            self._v2_table: PrepackedV2Table | None = PrepackedV2Table(
                cast(tuple[SnapshotV2, ...], targets.rows),
                adapter,
                self._device,
                include_candidates=ppo,
            )
            self._selected = targets.indices.to(self._device, non_blocking=True)
            self._old_logs = targets.old_logs.to(self._device, non_blocking=True)
            self._advantages = targets.advantages.to(self._device, non_blocking=True)
            self._critic_targets = (
                targets.returns if ppo else targets.mc
            ).to(self._device, non_blocking=True)
        else:
            self._v2_table = None
            self._selected = targets.indices
            self._old_logs = targets.old_logs
            self._advantages = targets.advantages
            self._critic_targets = targets.returns if ppo else targets.mc

    @property
    def supports_precomputed_reference(self) -> bool:
        return self._v2_table is not None and self._ppo

    @property
    def total_candidates(self) -> int:
        assert self._v2_table is not None
        return self._v2_table.total_candidates

    def set_precomputed_reference_logs(self, flat_ref_logs: Tensor | None) -> None:
        """Attach packed reference log-probs (length ``total_candidates + 1``, last slot 0.0)."""
        self._ref_logs_flat = flat_ref_logs

    def gather_v2(
        self, positions: Tensor | slice
    ) -> tuple[DecisionInputsV2, Tensor, Tensor | None]:
        assert self._v2_table is not None
        return self._v2_table.gather(positions)

    def batch(self, positions: Tensor | slice, *, training: bool) -> OptimizeBatch:
        if self._v2_table is not None:
            inputs, idx, candidate_idx = self._v2_table.gather(positions)
            critic_targets = (
                self._critic_targets.index_select(0, idx) if training else None
            )
            if not self._ppo:
                return OptimizeBatch(inputs, critic_targets, None)
            reference_logs = (
                self._ref_logs_flat[candidate_idx]
                if (self._ref_logs_flat is not None and candidate_idx is not None)
                else None
            )
            policy = PolicyBatch(
                inputs,
                self._selected.index_select(0, idx),
                self._old_logs.index_select(0, idx),
                self._advantages.index_select(0, idx) if training else None,
                reference_logs=reference_logs,
            )
            return OptimizeBatch(inputs, critic_targets, policy)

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
