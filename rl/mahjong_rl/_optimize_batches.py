"""Encoding-agnostic minibatch construction for RL Optimize."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import torch
from mahjong_bc.data import DecisionInputs
from mahjong_bc.encoding_v2 import DecisionInputsV2, permute_suits_v2
from mahjong_bc.transformer import PackedDecisionInputsV2
from torch import Tensor

from .asymmetric import PrivilegedInputs, permute_privileged_suits
from .belief import BeliefTargets, permute_belief_targets

from .encoding import (
    BatchInputs,
    CriticInputs,
    EncodingAdapter,
    PrepackedV2Table,
    RolloutStep,
    SnapshotV2,
    Step,
    V1Adapter,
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
    belief_targets: BeliefTargets | None = None


@dataclass(frozen=True)
class OptimizeBatch:
    critic_inputs: CriticInputs
    critic_targets: Tensor | None
    policy: PolicyBatch | None


def permute_optimize_batch(
    batch: OptimizeBatch,
    perm: Sequence[int],
    *,
    permute_actor: bool = True,
    permute_critic: bool = True,
) -> OptimizeBatch:
    """Apply one S3 suit permutation to Actor and/or Critic inputs."""
    if (not permute_actor and not permute_critic) or tuple(perm) == (0, 1, 2):
        return batch
    policy = batch.policy
    permuted_policy_inputs: DecisionInputsV2 | PackedDecisionInputsV2 | None = None
    if permute_actor and policy is not None:
        if not isinstance(policy.inputs, (DecisionInputsV2, PackedDecisionInputsV2)):
            raise ValueError("suit_augmentation requires Encoding v2 inputs")
        permuted_policy_inputs = permute_suits_v2(policy.inputs, perm)
        permuted_belief = (
            permute_belief_targets(policy.belief_targets, perm)
            if policy.belief_targets is not None
            else None
        )
        policy = replace(
            policy, inputs=permuted_policy_inputs, belief_targets=permuted_belief
        )
    critic_inputs: CriticInputs = batch.critic_inputs
    if permute_critic:
        if isinstance(critic_inputs, PrivilegedInputs):
            critic_inputs = permute_privileged_suits(
                critic_inputs, perm, public=permuted_policy_inputs
            )
        elif isinstance(critic_inputs, (DecisionInputsV2, PackedDecisionInputsV2)):
            if (
                permuted_policy_inputs is not None
                and batch.policy is not None
                and critic_inputs is batch.policy.inputs
            ):
                critic_inputs = permuted_policy_inputs
            else:
                critic_inputs = permute_suits_v2(critic_inputs, perm)
        else:
            raise ValueError("suit_augmentation requires Encoding v2 inputs")
    return OptimizeBatch(critic_inputs, batch.critic_targets, policy)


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
    ) -> None:
        self._rows = rows
        self._device = torch.device(config.device)
        self._ppo = ppo
        self._adapter = adapter
        self._privileged = config.critic_architecture == "privileged"
        self._belief_targets = config.collect_belief_targets
        self.table: PrepackedV2Table | None = None
        self._use_packed = packed
        self.reference_logs: Tensor | None = None
        self.eval_pre_logits: Tensor | None = None
        self.history_lengths = None
        size = config.minibatch_size
        if isinstance(adapter, V2Adapter):
            self.table = PrepackedV2Table(
                cast(tuple[SnapshotV2, ...], rows),
                adapter,
                self._device,
                include_candidates=ppo,
                privileged=self._privileged,
                belief_targets=self._belief_targets,
            )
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

    def v1_inputs(
        self, positions: Tensor, *, include_candidates: bool
    ) -> tuple[Tensor, DecisionInputs | None]:
        assert isinstance(self._adapter, V1Adapter)
        steps = cast(tuple[Step, ...], self._rows)
        rows = [steps[i] for i in positions.tolist()]
        return self._adapter.collate_steps(
            rows, self._device, include_candidates=include_candidates
        )

    def valuation_inputs(self, positions: Tensor) -> CriticInputs:
        if self.table is None:
            return self.v1_inputs(positions, include_candidates=False)[0]
        if self._privileged:
            return self.table.gather_privileged(positions)
        return self.gather_inputs(positions, state_only=True)[0]

    def bind_targets(self, targets: Targets) -> None:
        """Attach fixed training targets after the pre-update value pass."""
        self.eval_mc = targets.mc.index_select(0, self.eval_order)
        critic_targets = targets.returns if self._ppo else targets.mc
        self.eval_critic_targets = critic_targets.index_select(0, self.eval_order)

        def store(tensor: Tensor) -> Tensor:
            return tensor.to(self._device, non_blocking=True) if self.table else tensor

        self._critic_targets = store(critic_targets)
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
        if self.table is None:
            indices = positions
            critic_inputs, policy_inputs = self.v1_inputs(
                positions, include_candidates=self._ppo
            )
        elif self._privileged and not self._ppo:
            indices = positions.to(self._device, non_blocking=True)
            critic_inputs = self.table.gather_privileged(indices)
            policy_inputs = None
        else:
            public, indices, candidate_idx = self.gather_inputs(positions)
            policy_inputs = public if self._ppo else None
            critic_inputs = (
                self.table.gather_privileged(indices, public)
                if self._privileged
                else public
            )
            if self.reference_logs is not None:
                assert candidate_idx is not None
                reference = self.reference_logs[candidate_idx]

        def select(target: Tensor) -> Tensor:
            return target.index_select(0, indices).to(self._device)

        policy = None
        if policy_inputs is not None:
            belief = (
                self.table.gather_belief_targets(indices)
                if self._belief_targets and self.table is not None
                else None
            )
            policy = PolicyBatch(
                policy_inputs,
                select(self._selected),
                select(self._old_logs),
                select(self._advantages) if training else None,
                reference,
                belief,
            )
        return OptimizeBatch(
            critic_inputs, select(self._critic_targets) if training else None, policy
        )
