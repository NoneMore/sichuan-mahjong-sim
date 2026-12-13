"""Encoding-agnostic RL decision storage, validation, action semantics, and batching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.constants import (
    ACTION_KIND_COUNT,
    ACTION_KIND_NAMES,
    ACTION_KIND_WIDTH,
    CANDIDATE_WIDTH,
    ENCODING_V2_VERSION,
    ENCODING_VERSION,
    STAGE_NAMES,
    STATE_WIDTH,
)
from mahjong_bc.data import DecisionInputs, derive_target_kind, pad_decision_inputs
from mahjong_bc.encoding_v2 import (
    CANDIDATE_FEATURE_WIDTH,
    CANDIDATE_FIELDS,
    CANDIDATE_PADDING_ROW,
    HISTORY_PADDING_ROW,
    VOCABS,
    DecisionInputsV2,
    pad_decision_inputs_v2,
)
from mahjong_bc.transformer import PackedDecisionInputsV2
from torch import Tensor

BatchInputs = DecisionInputs | DecisionInputsV2 | PackedDecisionInputsV2

_V2_ACTION_KIND_COL = CANDIDATE_FIELDS["kind"]

_V2_ACTION_KIND_TO_UNIFIED = np.full(
    VOCABS["action_kind"].size, -1, dtype=np.int64
)
for _unified_id, _kind_name in enumerate(ACTION_KIND_NAMES):
    _V2_ACTION_KIND_TO_UNIFIED[VOCABS["action_kind"].values[_kind_name]] = _unified_id

_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)
_V1_CANDIDATE_PAD = np.zeros(CANDIDATE_WIDTH, dtype=np.float32)


def _pad_steps(
    rows: list[np.ndarray], padding: np.ndarray, capacity: int | None
) -> tuple[Tensor, Tensor]:
    """Batch validated, read-only rollout arrays without per-row tensors."""
    counts = np.fromiter(map(len, rows), dtype=np.intp, count=len(rows))
    width = max(capacity or 0, int(counts.max()))
    padded = np.broadcast_to(padding, (len(rows), width, len(padding))).copy()
    for dest, row in zip(padded, rows, strict=True):
        dest[: len(row)] = row
    mask = np.arange(width) < counts[:, None]
    return torch.from_numpy(padded), torch.from_numpy(mask)


def shuffled_minibatches(
    rows: int,
    size: int,
    generator: torch.Generator,
    *,
    history_lengths: Sequence[int] | None = None,
) -> Sequence[Tensor]:
    """Mix stages within coarse length quantiles, keeping one tail batch per epoch."""
    order = torch.randperm(rows, generator=generator)
    if history_lengths is None or rows <= size:
        return order.split(size)

    # Randomize ties before sorting, then align quantile boundaries to full
    # minibatch sizes so no batch crosses a bucket seam. Place the single
    # remainder tail in a random quantile so long games are not biased.
    indices = order.tolist()
    indices.sort(key=history_lengths.__getitem__)
    ordered = torch.tensor(indices, dtype=torch.int64)
    full_batches, remainder = divmod(rows, size)
    bucket_count = min(3, full_batches)
    base, extra = divmod(full_batches, bucket_count)
    sizes = [base * size] * bucket_count
    for i in range(extra):
        sizes[i] += size
    if remainder:
        tail_bucket = torch.randint(bucket_count, (), generator=generator).item()
        sizes[tail_bucket] += remainder

    batches: list[Tensor] = []
    for bucket in ordered.split(sizes):
        perm = bucket[torch.randperm(len(bucket), generator=generator)]
        batches.extend(perm.split(size))
    return [
        batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()
    ]


@dataclass(frozen=True, slots=True)
class Behavior:
    key: tuple[str, int, int]
    version: int
    index: int
    log_prob: float
    value: float


@dataclass(frozen=True, slots=True)
class Step:
    """Eligible Encoding v1 learner step; compatible with ``pad_decision_inputs``."""

    state: np.ndarray
    candidate_features: np.ndarray
    stage: int
    behavior: Behavior

    @property
    def encoding_version(self) -> int:
        return ENCODING_VERSION

    @property
    def candidate_count(self) -> int:
        return int(self.candidate_features.shape[0])


@dataclass(frozen=True, slots=True)
class SnapshotV2:
    """Owned Encoding v2 inputs with the original, pre-window history length."""

    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int
    stage: int

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    @property
    def candidate_count(self) -> int:
        return int(self.candidates.shape[0])


@dataclass(frozen=True, slots=True)
class StepV2(SnapshotV2):
    behavior: Behavior


RolloutStep = Step | StepV2


class V1Adapter:
    """RL input and batching adapter for Encoding v1."""

    encoding_version: int = ENCODING_VERSION
    max_history_len: int | None = None
    history_batch_capacity: int | None = None

    def __init__(self, *, candidate_batch_capacity: int | None = None) -> None:
        self.candidate_batch_capacity = candidate_batch_capacity

    def pad_decisions(self, decisions: Sequence[object]) -> DecisionInputs:
        capacity = self.candidate_batch_capacity
        if (
            decisions
            and (capacity is None or (type(capacity) is int and capacity > 0))
            and all(type(d) is mahjong_eval.Decision for d in decisions)
        ):
            states = torch.from_numpy(np.stack([d.state for d in decisions]))
            candidates, mask = _pad_steps(
                [d.candidate_features for d in decisions], _V1_CANDIDATE_PAD, capacity
            )
            return DecisionInputs(states=states, candidates=candidates, mask=mask)
        for decision in decisions:
            version = getattr(decision, "encoding_version", ENCODING_VERSION)
            if version != ENCODING_VERSION:
                raise ValueError(
                    f"expected Encoding v{ENCODING_VERSION} decision, got {version!r}"
                )
        return pad_decision_inputs(decisions, candidate_capacity=capacity)

    def validate_forced_decision(self, decision: Any) -> None:
        version = getattr(decision, "encoding_version", ENCODING_VERSION)
        if version != ENCODING_VERSION:
            raise ValueError(
                f"expected Encoding v{ENCODING_VERSION} decision, got {version!r}"
            )
        features = decision.candidate_features
        stage = decision.stage
        if features.shape != (decision.candidate_count, CANDIDATE_WIDTH) or not (
            0 <= stage < len(STAGE_NAMES)
        ):
            raise ValueError("learner decision candidate shape or stage is invalid")

    def chosen_action_kind(self, decision: Any, index: int) -> int:
        return derive_target_kind(decision.candidate_features, index)

    def extract_step(
        self, decision: Any, behavior: Behavior, *, trusted_native: bool
    ) -> Step:
        stage = decision.stage
        state = decision.state
        features = decision.candidate_features
        if not (trusted_native and type(decision) is mahjong_eval.Decision):
            self.validate_forced_decision(decision)
            derive_target_kind(features, behavior.index)
            if (
                state.shape != (STATE_WIDTH,)
                or state.dtype != np.float32
                or features.dtype != np.float32
            ):
                raise ValueError(
                    "eligible learner features must match Encoding v1 shape and dtype"
                )
            if not np.isfinite(state).all() or not np.isfinite(features).all():
                raise ValueError("eligible learner features must be finite")
            state, features = state.copy(), features.copy()
        state.setflags(write=False)
        features.setflags(write=False)
        return Step(state, features, stage, behavior)

    def action_kinds_for_steps(self, steps: Sequence[Step]) -> np.ndarray:
        rows = np.concatenate(
            [step.candidate_features[:, :ACTION_KIND_WIDTH] for step in steps]
        )
        return (rows == 1.0).argmax(axis=1)

    def collate_steps(
        self,
        steps: Sequence[Step],
        device: torch.device,
        *,
        include_candidates: bool,
    ) -> tuple[Tensor, DecisionInputs | None]:
        states = torch.from_numpy(np.stack([step.state for step in steps])).to(device)
        if not include_candidates:
            return states, None
        candidates, mask = _pad_steps(
            [step.candidate_features for step in steps],
            _V1_CANDIDATE_PAD,
            self.candidate_batch_capacity,
        )
        return states, DecisionInputs(states, candidates.to(device), mask.to(device))

    def history_length_distribution(
        self, steps: Sequence[RolloutStep]
    ) -> dict[str, Any] | None:
        return None


def _validate_v2_candidates(candidates: np.ndarray, candidate_count: int) -> None:
    if (
        not isinstance(candidates, np.ndarray)
        or candidates.dtype != np.uint8
        or candidates.shape != (candidate_count, CANDIDATE_FEATURE_WIDTH)
        or candidate_count < 1
    ):
        raise ValueError("learner v2 decision candidates shape or dtype is invalid")
    raw_kinds = candidates[:, _V2_ACTION_KIND_COL]
    if (raw_kinds >= ACTION_KIND_COUNT).any():
        raise ValueError("learner v2 candidate action kind must be a real action kind")


def native_v2_decisions(
    decisions: Sequence[object],
) -> TypeGuard[Sequence[mahjong_eval.DecisionV2]]:
    return bool(decisions) and all(type(d) is mahjong_eval.DecisionV2 for d in decisions)


class V2Adapter:
    """RL input and batching adapter for Encoding v2."""

    encoding_version: int = ENCODING_V2_VERSION

    def __init__(
        self,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> None:
        self.max_history_len = max_history_len
        self.history_batch_capacity = history_batch_capacity
        self.candidate_batch_capacity = candidate_batch_capacity

    def pad_decisions(self, decisions: Sequence[object]) -> DecisionInputsV2:
        if native_v2_decisions(decisions):
            histories = [self.window(d.history) for d in decisions]
            return self._pad_rows(decisions, histories, include_candidates=True)
        return pad_decision_inputs_v2(
            decisions,
            max_history_len=self.max_history_len,
            history_capacity=self.history_batch_capacity,
            candidate_capacity=self.candidate_batch_capacity,
        )

    def validate_forced_decision(self, decision: Any) -> None:
        version = getattr(decision, "encoding_version", None)
        if version != ENCODING_V2_VERSION:
            raise ValueError(
                f"expected Encoding v{ENCODING_V2_VERSION} decision, got {version!r}"
            )
        stage = decision.stage
        if not (0 <= stage < len(STAGE_NAMES)):
            raise ValueError("learner decision stage is invalid")
        _validate_v2_candidates(decision.candidates, decision.candidate_count)

    def chosen_action_kind(self, decision: Any, index: int) -> int:
        candidates = decision.candidates
        if index < 0 or index >= len(candidates):
            raise ValueError(f"candidate index {index} is out of range")
        raw = int(candidates[index, _V2_ACTION_KIND_COL])
        return int(_V2_ACTION_KIND_TO_UNIFIED[raw])

    def extract_step(
        self, decision: Any, behavior: Behavior, *, trusted_native: bool
    ) -> StepV2:
        return StepV2(
            **self.snapshot_fields(decision, trusted_native=trusted_native), behavior=behavior
        )

    def snapshot_fields(self, decision: Any, *, trusted_native: bool) -> dict[str, Any]:
        owned = trusted_native and type(decision) is mahjong_eval.DecisionV2
        if not owned:
            self.validate_forced_decision(decision)
            # Validate the observation before discarding any old events.
            pad_decision_inputs_v2([decision])

        def snapshot(array: np.ndarray) -> np.ndarray:
            # Copy window views so they don't retain discarded history prefixes.
            if not owned or not array.flags.owndata:
                array = array.copy()
            array.setflags(write=False)
            return array

        history = decision.history
        length = int(getattr(decision, "history_len", len(history)))
        return dict(
            tiles=snapshot(decision.tiles),
            players=snapshot(decision.players),
            player_scores=snapshot(decision.player_scores),
            global_features=snapshot(decision.global_features),
            history=snapshot(self.window(history)),
            candidates=snapshot(decision.candidates),
            history_len=length,
            stage=decision.stage,
        )

    def action_kinds_for_steps(self, steps: Sequence[StepV2]) -> np.ndarray:
        raw = np.concatenate([step.candidates[:, _V2_ACTION_KIND_COL] for step in steps])
        return _V2_ACTION_KIND_TO_UNIFIED[raw]

    def collate_steps(
        self,
        steps: Sequence[SnapshotV2],
        device: torch.device,
        *,
        include_candidates: bool,
    ) -> tuple[DecisionInputsV2, DecisionInputsV2 | None]:
        # Replay exactly the histories stored at sampling, without re-windowing.
        inputs = self._pad_rows(
            steps, [step.history for step in steps], include_candidates=include_candidates
        ).to(device)
        return inputs, inputs if include_candidates else None

    def window(self, history: np.ndarray) -> np.ndarray:
        if self.max_history_len is None or len(history) <= self.max_history_len:
            return history
        return history[len(history) - self.max_history_len :]

    def _pad_rows(
        self,
        steps: Sequence[SnapshotV2 | mahjong_eval.DecisionV2],
        histories: list[np.ndarray],
        *,
        include_candidates: bool,
    ) -> DecisionInputsV2:
        history, history_mask = _pad_steps(
            histories, _HISTORY_PAD_NP, self.history_batch_capacity
        )
        if include_candidates:
            candidates, mask = _pad_steps(
                [step.candidates for step in steps],
                _CANDIDATE_PAD_NP,
                self.candidate_batch_capacity,
            )
        else:
            # The state-only Critic needs no candidate padding during warmup.
            candidates = torch.from_numpy(
                np.stack([step.candidates[:1] for step in steps])
            )
            mask = torch.ones((len(steps), 1), dtype=torch.bool)

        return DecisionInputsV2(
            tiles=torch.from_numpy(np.stack([step.tiles for step in steps])),
            players=torch.from_numpy(np.stack([step.players for step in steps])),
            player_scores=torch.from_numpy(
                np.stack([step.player_scores for step in steps])
            ),
            global_features=torch.from_numpy(
                np.stack([step.global_features for step in steps])
            ),
            history_lengths=torch.tensor(
                [step.history_len for step in steps], dtype=torch.int32
            ),
            history=history,
            history_mask=history_mask,
            candidates=candidates,
            candidate_mask=mask,
        )

    def history_length_distribution(
        self, steps: Sequence[SnapshotV2]
    ) -> dict[str, Any]:
        lengths = np.fromiter(
            (step.history_len for step in steps), dtype=np.int64, count=len(steps)
        )
        stored = np.fromiter(
            (len(step.history) for step in steps), dtype=np.int64, count=len(steps)
        )
        p50, p90, p99 = np.percentile(lengths, [50, 90, 99]).tolist()
        return {
            "count": len(steps),
            "min": int(lengths.min()),
            "p50": p50,
            "p90": p90,
            "p99": p99,
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "windowed_max": int(stored.max()),
            "truncated_decisions": int((stored < lengths).sum()),
            "max_history_len": self.max_history_len,
        }


class PrepackedV2Table:
    """Device-resident flat Encoding v2 sample tables with on-device padded gathering."""

    def __init__(
        self,
        steps: Sequence[SnapshotV2],
        adapter: V2Adapter,
        device: torch.device,
        *,
        include_candidates: bool = True,
    ) -> None:
        if not steps:
            raise ValueError("cannot prepack an empty Encoding v2 dataset")
        self.size = len(steps)
        self.device = device
        self.include_candidates = include_candidates
        self.history_batch_capacity = adapter.history_batch_capacity
        self.candidate_batch_capacity = adapter.candidate_batch_capacity

        def upload(array: np.ndarray) -> Tensor:
            return torch.from_numpy(array).to(device, non_blocking=True)

        self._tiles = upload(np.stack([s.tiles for s in steps]))
        self._players = upload(np.stack([s.players for s in steps]))
        self._player_scores = upload(np.stack([s.player_scores for s in steps]))
        self._global_features = upload(np.stack([s.global_features for s in steps]))
        self._history_lengths = upload(
            np.asarray([s.history_len for s in steps], np.int32)
        )

        # Offsets use stored window lengths, not the original lengths fed to the model.
        self.history_counts = np.asarray([len(s.history) for s in steps], np.int64)
        self.candidate_counts = np.asarray([s.candidate_count for s in steps], np.int64)
        self.total_candidates = int(self.candidate_counts.sum())
        counts = np.column_stack((self.history_counts, self.candidate_counts))
        offsets = counts.cumsum(axis=0) - counts
        self._h_starts_np = offsets[:, 0].astype(np.int64)
        self._c_starts_np = offsets[:, 1].astype(np.int64)
        self._spans = upload(np.column_stack((offsets, counts)))

        # The final row pads every batch, including all-empty histories.
        self._history = upload(
            np.concatenate([*(s.history for s in steps), _HISTORY_PAD_NP[None]])
        )
        if include_candidates:
            self._candidates = upload(
                np.concatenate([*(s.candidates for s in steps), _CANDIDATE_PAD_NP[None]])
            )
        else:
            # The state-only Critic needs no candidate padding during warmup.
            self._candidates = upload(np.stack([s.candidates[:1] for s in steps]))

    def _padded_indices(
        self,
        start: Tensor,
        count: Tensor,
        max_len: int,
        capacity: int | None,
        padding_index: int,
    ) -> tuple[Tensor, Tensor]:
        width = max(capacity or 0, max_len)
        columns = torch.arange(width, device=self.device)
        mask = columns < count[:, None]
        return torch.where(mask, start[:, None] + columns, padding_index), mask

    def gather(
        self, positions: Tensor
    ) -> tuple[DecisionInputsV2, Tensor, Tensor | None]:
        """Return inputs, device row indices and aligned flat candidate indices."""
        rows = positions.cpu().numpy()
        idx = positions.to(self.device, non_blocking=True)
        h_start, c_start, h_count, c_count = self._spans.index_select(0, idx).unbind(1)
        history_idx, history_mask = self._padded_indices(
            h_start,
            h_count,
            int(self.history_counts[rows].max()),
            self.history_batch_capacity,
            len(self._history) - 1,
        )
        if self.include_candidates:
            candidate_idx, candidate_mask = self._padded_indices(
                c_start,
                c_count,
                int(self.candidate_counts[rows].max()),
                self.candidate_batch_capacity,
                self.total_candidates,
            )
            candidates = self._candidates[candidate_idx]
        else:
            candidate_idx = None
            candidates = self._candidates.index_select(0, idx)
            candidate_mask = torch.ones(
                (len(idx), 1), dtype=torch.bool, device=self.device
            )
        inputs = DecisionInputsV2(
            tiles=self._tiles.index_select(0, idx),
            players=self._players.index_select(0, idx),
            player_scores=self._player_scores.index_select(0, idx),
            global_features=self._global_features.index_select(0, idx),
            history_lengths=self._history_lengths.index_select(0, idx),
            history=self._history[history_idx],
            history_mask=history_mask,
            candidates=candidates,
            candidate_mask=candidate_mask,
        )
        return inputs, idx, candidate_idx

    def _upload_1d(
        self, dtype: torch.dtype, arrays: list[np.ndarray]
    ) -> list[Tensor]:
        lengths = [len(a) for a in arrays]
        if sum(lengths) == 0:
            return [torch.empty((0,), dtype=dtype, device=self.device) for _ in arrays]
        merged = np.concatenate(arrays) if len(arrays) > 1 else arrays[0]
        gpu = torch.from_numpy(merged).to(self.device, non_blocking=True)
        return list(gpu.split(lengths))

    def gather_packed(
        self, positions: Tensor
    ) -> tuple[PackedDecisionInputsV2, Tensor, Tensor | None]:
        """Return unpadded packed CUDA inputs, device row indices and candidate indices."""
        rows = positions.cpu().numpy()
        b = len(rows)
        device = self.device

        h_counts = self.history_counts[rows]
        max_h = int(h_counts.max())
        cu_h = np.empty(b + 1, dtype=np.int32)
        cu_h[0] = 0
        np.cumsum(h_counts, out=cu_h[1:])
        total_h = int(cu_h[-1])
        cu_t = cu_h + np.arange(b + 1, dtype=np.int32) * 32
        static_indices_np = (
            cu_t[:-1, None] + np.arange(32, dtype=np.int32)
        ).reshape(-1).astype(np.int64)

        i32_parts: list[np.ndarray] = [cu_t]
        i64_parts: list[np.ndarray] = [rows.astype(np.int64, copy=False), static_indices_np]

        if total_h > 0:
            h_row_ids = np.repeat(np.arange(b, dtype=np.int32), h_counts)
            h_pos_np = np.arange(total_h, dtype=np.int32) - cu_h[h_row_ids]
            h_rec_np = (h_counts[h_row_ids].astype(np.int32) - 1) - h_pos_np
            h_gather_np = (self._h_starts_np[rows][h_row_ids] + h_pos_np).astype(
                np.int64
            )
            h_indices_np = (cu_t[h_row_ids] + 32 + h_pos_np).astype(np.int64)
            i32_parts.extend((h_pos_np, h_rec_np))
            i64_parts.extend((h_gather_np, h_indices_np))

        max_c = 0
        cand_mask_np: np.ndarray | None = None
        if self.include_candidates:
            c_counts = self.candidate_counts[rows]
            max_c = int(c_counts.max())
            cu_c = np.empty(b + 1, dtype=np.int32)
            cu_c[0] = 0
            np.cumsum(c_counts, out=cu_c[1:])
            total_c = int(cu_c[-1])
            c_row_ids = np.repeat(np.arange(b, dtype=np.int32), c_counts)
            c_pos = np.arange(total_c, dtype=np.int32) - cu_c[c_row_ids]
            c_gather_np = (self._c_starts_np[rows][c_row_ids] + c_pos).astype(np.int64)
            c_slot_np = c_row_ids.astype(np.int64) * max_c + c_pos
            cand_mask_np = np.arange(max_c)[None, :] < c_counts[:, None]
            cand_idx_np = np.full(b * max_c, self.total_candidates, dtype=np.int64)
            cand_idx_np[c_slot_np] = c_gather_np
            i32_parts.append(cu_c)
            i64_parts.extend((c_gather_np, c_slot_np, cand_idx_np))

        i32_gpu = self._upload_1d(torch.int32, i32_parts)
        i64_gpu = self._upload_1d(torch.int64, i64_parts)

        cu_seqlens_t = i32_gpu[0]
        i32_k = 1
        idx = i64_gpu[0]
        static_indices = i64_gpu[1]
        i64_k = 2

        if total_h > 0:
            history_pos = i32_gpu[i32_k]
            history_recency = i32_gpu[i32_k + 1]
            i32_k += 2
            history = self._history.index_select(0, i64_gpu[i64_k])
            history_indices = i64_gpu[i64_k + 1]
            i64_k += 2
        else:
            history = self._history[:0]
            history_pos = torch.empty((0,), dtype=torch.int32, device=device)
            history_recency = torch.empty((0,), dtype=torch.int32, device=device)
            history_indices = torch.empty((0,), dtype=torch.int64, device=device)

        candidates = None
        cu_seqlens_c = None
        candidate_mask = None
        candidate_slot_indices = None
        candidate_idx = None
        if self.include_candidates:
            assert cand_mask_np is not None
            cu_seqlens_c = i32_gpu[i32_k]
            candidates = self._candidates.index_select(0, i64_gpu[i64_k])
            candidate_slot_indices = i64_gpu[i64_k + 1]
            candidate_idx = i64_gpu[i64_k + 2].view(b, max_c)
            candidate_mask = torch.from_numpy(cand_mask_np).to(
                device, non_blocking=True
            )

        inputs = PackedDecisionInputsV2(
            tiles=self._tiles.index_select(0, idx),
            players=self._players.index_select(0, idx),
            player_scores=self._player_scores.index_select(0, idx),
            global_features=self._global_features.index_select(0, idx),
            history_lengths=self._history_lengths.index_select(0, idx),
            history=history,
            history_pos=history_pos,
            history_recency=history_recency,
            max_history_len=max_h,
            cu_seqlens_t=cu_seqlens_t,
            max_seqlen_t=32 + max_h,
            static_indices=static_indices,
            history_indices=history_indices,
            cu_seqlens_pooled=torch.arange(b + 1, dtype=torch.int32, device=device),
            candidates=candidates,
            cu_seqlens_c=cu_seqlens_c,
            max_seqlen_c=max_c,
            candidate_mask=candidate_mask,
            candidate_slot_indices=candidate_slot_indices,
        )
        return inputs, idx, candidate_idx


EncodingAdapter = V1Adapter | V2Adapter


def adapter_for_encoding(
    encoding_version: int,
    *,
    max_history_len: int | None = None,
    history_batch_capacity: int | None = None,
    candidate_batch_capacity: int | None = None,
) -> V1Adapter | V2Adapter:
    """Return the RL input adapter for an encoding version."""
    if encoding_version == ENCODING_VERSION:
        if max_history_len is not None or history_batch_capacity is not None:
            raise ValueError(
                "max_history_len and history_batch_capacity require Encoding v2"
            )
        return V1Adapter(candidate_batch_capacity=candidate_batch_capacity)
    if encoding_version == ENCODING_V2_VERSION:
        return V2Adapter(
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )
    raise ValueError(f"unsupported RL encoding version {encoding_version!r}")
