"""Encoding-agnostic minibatch construction for RL Optimize."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.transformer import PackedDecisionInputsV2
from torch import Tensor

from .asymmetric import PrivilegedInputs
from .encoding import (
    BatchInputs,
    EncodingAdapter,
    PrepackedV2Table,
    RolloutStep,
    SnapshotV2,
    V2Adapter,
)

if TYPE_CHECKING:
    from .config import TrainConfig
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
    critic_inputs: Tensor | DecisionInputsV2 | PackedDecisionInputsV2 | PrivilegedInputs
    critic_targets: Tensor | None
    policy: PolicyBatch | None


class OptimizeBatches:
    """Keep v2 rollout data and its packed reference distribution on device."""

    def __init__(
        self,
        rows: tuple[RolloutStep, ...],
        config: TrainConfig,
        *,
        ppo: bool,
        adapter: EncodingAdapter,
        packed: bool = False,
        privileged: bool = False,
    ) -> None:
        self._rows = rows
        self._device = torch.device(config.device)
        self._ppo = ppo
        self._adapter = adapter
        self._privileged = privileged
        if privileged and not isinstance(adapter, V2Adapter):
            raise ValueError("privileged Critic requires an Encoding v2 adapter")
        self.table: PrepackedV2Table | None = None
        self._use_packed = packed
        self.reference_logs: Tensor | None = None
        self.history_lengths = None
        size = config.minibatch_size
        if isinstance(adapter, V2Adapter):
            self.table = PrepackedV2Table(
                cast(tuple[SnapshotV2, ...], rows),
                adapter,
                self._device,
                include_candidates=ppo,
                static_only=privileged and not ppo,
            )
            if privileged and not self.table.has_privileged:
                raise ValueError("privileged Critic requires training hidden state")
            if self._device.type == "cuda":
                size = max(size, 1024 if self._use_packed else 512)
            if config.length_bucketing:
                self.history_lengths = self.table.history_counts

        self.eval_order = (
            torch.from_numpy(self.history_lengths.argsort(kind="stable"))
            if self.history_lengths is not None
            else torch.arange(len(rows))
        )
        self.eval_positions = self.eval_order.split(size)

    def valuation_inputs(
        self, positions: Tensor
    ) -> Tensor | DecisionInputsV2 | PackedDecisionInputsV2 | PrivilegedInputs:
        if self.table is None:
            rows = [self._rows[i] for i in positions.tolist()]
            return self._adapter.collate_steps(
                rows, self._device, include_candidates=False
            )[0]
        if self._privileged:
            return self.table.gather_privileged(positions)
        return self.gather_inputs(positions, state_only=True)[0]

    def bind_targets(self, targets: Targets) -> None:
        """Attach fixed training targets after the pre-update value pass."""
        self.eval_mc = targets.mc.index_select(0, self.eval_order)

        def store(tensor: Tensor) -> Tensor:
            return tensor.to(self._device, non_blocking=True) if self.table else tensor

        self._critic_targets = store(targets.returns if self._ppo else targets.mc)
        if self._ppo:
            self._selected = store(targets.indices)
            self._old_logs = store(targets.old_logs)
            self._advantages = store(targets.advantages)

    def gather_inputs(
        self, positions: Tensor, *, state_only: bool = False
    ) -> tuple[DecisionInputsV2 | PackedDecisionInputsV2, Tensor, Tensor | None]:
        assert self.table is not None
        if self._use_packed:
            return self.table.gather_packed(positions, state_only=state_only)
        return self.table.gather(positions, state_only=state_only)

    def batch(self, positions: Tensor, *, training: bool) -> OptimizeBatch:
        reference = None
        if self.table is not None:
            gathered_inputs = None
            candidate_idx = None
            if self._ppo or not self._privileged:
                gathered_inputs, indices, candidate_idx = self.gather_inputs(positions)
            else:
                indices = positions.to(self._device, non_blocking=True)
            critic_inputs = (
                self.table.gather_privileged(indices, gathered_inputs)
                if self._privileged
                else gathered_inputs
            )
            policy_inputs = gathered_inputs if self._ppo else None
            if self.reference_logs is not None:
                assert candidate_idx is not None
                reference = self.reference_logs[candidate_idx]
        else:
            indices = positions
            rows = [self._rows[i] for i in positions.tolist()]
            critic_inputs, policy_inputs = self._adapter.collate_steps(
                rows, self._device, include_candidates=self._ppo
            )

        def select(target: Tensor) -> Tensor:
            return target.index_select(0, indices).to(self._device)

        policy = None
        if policy_inputs is not None:
            policy = PolicyBatch(
                policy_inputs,
                select(self._selected),
                select(self._old_logs),
                select(self._advantages) if training else None,
                reference,
            )
        return OptimizeBatch(
            critic_inputs, select(self._critic_targets) if training else None, policy
        )
