"""Transient Optimize batches with bounded CUDA rollout residency."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mahjong_bc.constants import CANDIDATE_WIDTH, STATE_WIDTH
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import (
    _GLOBAL_FIELDS,
    _RANKS,
    _SUITS,
    _TILE_PLANES,
    _suit_rank_features,
)
from torch import Tensor

if TYPE_CHECKING:
    from .rollout import Step
    from .training import Targets

# Bound extra residency independently of CUDA allocator history or free memory.
# Oversized rollouts keep per-minibatch transfers and the same scoring shapes.
MAX_STAGED_BYTES = 128 * 2**20
CANDIDATE_BUCKETS = (32, 64, 128)


class StagingBuffer:
    """Reuse packed pinned storage after its last asynchronous transfer."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.storage: Tensor | None = None
        self.copied = torch.cuda.Event()

    def load(self, rows: Sequence[Step], counts: np.ndarray | None, width: int):
        n = len(rows)
        state_end = n * STATE_WIDTH * 4
        candidate_end = state_end + n * width * CANDIDATE_WIDTH * 4
        size = candidate_end + n * width
        if self.storage is not None:
            self.copied.synchronize()
        if self.storage is None or size > self.storage.numel():
            former = 0 if self.storage is None else self.storage.numel()
            self.storage = torch.empty(
                max(size, min(former * 2, MAX_STAGED_BYTES)),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )

        def views(buffer):
            states = buffer[:state_end].view(torch.float32).view(n, STATE_WIDTH)
            if counts is None:
                return states, None
            return states, DecisionInputs(
                states,
                buffer[state_end:candidate_end]
                .view(torch.float32)
                .view(n, width, CANDIDATE_WIDTH),
                buffer[candidate_end:size].view(torch.bool).view(n, width),
            )

        host = self.storage[:size]
        states, policy = views(host)
        np.stack([row.state for row in rows], out=states.numpy())
        if policy is not None:
            candidates = policy.candidates.numpy()
            candidates.fill(0)
            for dest, row, count in zip(candidates, rows, counts, strict=True):
                dest[:count] = row.candidate_features
            np.less(np.arange(width), counts[:, None], out=policy.mask.numpy())
        device = host.to(self.device, non_blocking=True)
        self.copied.record(torch.cuda.current_stream(self.device))
        return views(device)


@dataclass(frozen=True)
class PolicyBatch:
    inputs: DecisionInputs
    selected: Tensor
    old_logs: Tensor
    advantages: Tensor | None
    reference_logs: Tensor | None = None


@dataclass(frozen=True)
class OptimizeBatch:
    states: Tensor
    critic_targets: Tensor | None
    policy: PolicyBatch | None
    features: tuple[Tensor, Tensor] | None = None


class OptimizeBatches:
    def __init__(
        self,
        targets: Targets,
        device: str,
        *,
        ppo: bool,
        staging: StagingBuffer | None = None,
        fast: bool = False,
        graphs: bool = False,
    ) -> None:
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
        self._planes: Tensor | None = None
        self._globals: Tensor | None = None
        self.reference_logs: Tensor | None = None
        self.fast = fast
        self.staged_bytes = 0
        if self._device.type != "cuda":
            return

        row_bytes = STATE_WIDTH * 4 + 4  # states and Critic targets
        width = 0
        self._columns = 0
        if self._counts is not None:
            self._columns = int(self._counts.max())
            width = self._columns
            if graphs:
                width = next((c for c in CANDIDATE_BUCKETS if width <= c), width)
            row_bytes += width * (CANDIDATE_WIDTH * 4 + 1) + 8 + 2 * 4
        if staging is not None:
            row_bytes += (_TILE_PLANES * _SUITS * _RANKS + _GLOBAL_FIELDS) * 4
            if ppo and fast:
                row_bytes += width * 4  # Frozen reference log probabilities.
        if len(self._rows) * row_bytes > MAX_STAGED_BYTES:
            return

        if staging is None:
            self._states, self._inputs = self._load_inputs(self._rows, self._counts)
        else:
            self._states, self._inputs = staging.load(self._rows, self._counts, width)
            self._planes, self._globals = _suit_rank_features(self._states)
            if not fast:
                # index_select gathers a contiguous NHWC backing allocation;
                # indexing a channels_last NCHW view would lose that format.
                self._planes = self._planes.permute(0, 2, 3, 1).contiguous()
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

    def width(self, positions: Tensor | slice) -> int:
        if self._counts is None:
            return 0
        index = positions if isinstance(positions, slice) else positions.numpy()
        return int(self._counts[index].max())

    @property
    def columns(self) -> int:
        return self._columns

    @property
    def storage_columns(self) -> int:
        return 0 if self._inputs is None else self._inputs.mask.shape[1]

    def gather_into(self, batch: OptimizeBatch, indices: Tensor) -> None:
        """Gather directly into fixed Graph inputs, without temporary batches."""
        planes, globals_ = batch.features
        torch.index_select(self._planes, 0, indices, out=planes)
        torch.index_select(self._globals, 0, indices, out=globals_)
        torch.index_select(self._critic_targets, 0, indices, out=batch.critic_targets)
        if batch.policy is not None:
            policy = batch.policy
            width = policy.inputs.mask.shape[1]
            for src, dst in (
                (self._selected, policy.selected),
                (self._old_logs, policy.old_logs),
                (self._advantages, policy.advantages),
                (self._inputs.candidates[:, :width], policy.inputs.candidates),
                (self._inputs.mask[:, :width], policy.inputs.mask),
                (self.reference_logs[:, :width], policy.reference_logs),
            ):
                torch.index_select(src, 0, indices, out=dst)

    def batch(
        self,
        positions: Tensor | slice,
        *,
        training: bool,
        device_positions: Tensor | None = None,
        width: int | None = None,
    ) -> OptimizeBatch:
        features = reference = None
        if self._states is None:
            indices = positions
            if isinstance(positions, slice):
                rows = self._rows[positions]
                counts = None if self._counts is None else self._counts[positions]
            else:
                rows = [self._rows[i] for i in positions.tolist()]
                counts = (
                    None if self._counts is None else self._counts[positions.numpy()]
                )
            states, inputs = self._load_inputs(rows, counts)
        else:
            if isinstance(positions, slice):
                indices = positions
            else:
                indices = (
                    positions.to(self._device)
                    if device_positions is None
                    else device_positions
                )
            states = self._select(self._states, indices)
            inputs = None
            if self._planes is not None:
                planes = self._select(self._planes, indices)
                if not self.fast:
                    planes = planes.permute(0, 3, 1, 2)
                features = planes, self._select(self._globals, indices)
            if self._inputs is not None:
                # Retain a compact candidate layout even for a row slice at a
                # narrower width than the resident padded rollout.
                width = self.width(positions) if width is None else width
                inputs = DecisionInputs(
                    states,
                    self._select(
                        self._inputs.candidates[:, :width], indices
                    ).contiguous(),
                    self._select(self._inputs.mask[:, :width], indices).contiguous(),
                )
                if self.reference_logs is not None:
                    reference = self._select(self.reference_logs[:, :width], indices)
        critic_targets = (
            self._select(self._critic_targets, indices) if training else None
        )
        policy = (
            PolicyBatch(
                inputs,
                self._select(self._selected, indices),
                self._select(self._old_logs, indices),
                self._select(self._advantages, indices) if training else None,
                reference,
            )
            if inputs is not None
            else None
        )
        return OptimizeBatch(states, critic_targets, policy, features)

    def _select(self, target: Tensor, indices: Tensor | slice) -> Tensor:
        selected = (
            target[indices]
            if isinstance(indices, slice)
            else target.index_select(0, indices)
        )
        return selected.to(self._device)
