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
from mahjong_bc.transformer import STATIC_TOKEN_COUNT, PackedDecisionInputsV2
from torch import Tensor

from .asymmetric import PrivilegedInputs
from .belief import BeliefTargets, collate_belief_targets, freeze_native_belief_targets

BatchInputs = DecisionInputs | DecisionInputsV2 | PackedDecisionInputsV2
CriticInputs = Tensor | DecisionInputsV2 | PackedDecisionInputsV2 | PrivilegedInputs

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
    privileged: mahjong_eval.TrainingHidden | None = None
    belief_targets: mahjong_eval.TrainingBeliefTargets | None = None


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
        self,
        decision: Any,
        behavior: Behavior,
        *,
        trusted_native: bool,
        training_hidden: mahjong_eval.TrainingHidden | None = None,
        belief_targets: mahjong_eval.TrainingBeliefTargets | None = None,
    ) -> Step:
        if training_hidden is not None:
            raise ValueError("Encoding v1 does not support training hidden state")
        if belief_targets is not None:
            raise ValueError("Encoding v1 does not support belief targets")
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
        if not native_v2_decisions(decisions):
            return pad_decision_inputs_v2(
                decisions,
                max_history_len=self.max_history_len,
                history_capacity=self.history_batch_capacity,
                candidate_capacity=self.candidate_batch_capacity,
            )
        history, history_mask = _pad_steps(
            [self.window(d.history) for d in decisions],
            _HISTORY_PAD_NP,
            self.history_batch_capacity,
        )
        candidates, mask = _pad_steps(
            [d.candidates for d in decisions],
            _CANDIDATE_PAD_NP,
            self.candidate_batch_capacity,
        )
        return DecisionInputsV2(
            tiles=torch.from_numpy(np.stack([d.tiles for d in decisions])),
            players=torch.from_numpy(np.stack([d.players for d in decisions])),
            player_scores=torch.from_numpy(
                np.stack([d.player_scores for d in decisions])
            ),
            global_features=torch.from_numpy(
                np.stack([d.global_features for d in decisions])
            ),
            history_lengths=torch.tensor(
                [d.history_len for d in decisions], dtype=torch.int32
            ),
            history=history,
            history_mask=history_mask,
            candidates=candidates,
            candidate_mask=mask,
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
        self,
        decision: Any,
        behavior: Behavior,
        *,
        trusted_native: bool,
        training_hidden: mahjong_eval.TrainingHidden | None = None,
        belief_targets: mahjong_eval.TrainingBeliefTargets | None = None,
    ) -> StepV2:
        if training_hidden is not None:
            # Only the training observer receives this fresh, owned native snapshot.
            if not isinstance(training_hidden, mahjong_eval.TrainingHidden):
                raise ValueError("expected a native training snapshot")
            for array in (
                training_hidden.hand_counts,
                training_hidden.pass_locks,
                training_hidden.exchanges,
            ):
                array.setflags(write=False)
        if belief_targets is not None:
            freeze_native_belief_targets(belief_targets)
        return StepV2(
            **self.snapshot_fields(decision, trusted_native=trusted_native),
            behavior=behavior,
            privileged=training_hidden,
            belief_targets=belief_targets,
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

    def window(self, history: np.ndarray) -> np.ndarray:
        if self.max_history_len is None or len(history) <= self.max_history_len:
            return history
        return history[len(history) - self.max_history_len :]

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


def _packed_positions(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cumulative lengths, row ids and row-local offsets (also for H=0)."""
    cu = np.empty(len(counts) + 1, dtype=np.int32)
    cu[0] = 0
    np.cumsum(counts, out=cu[1:])
    rows = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    positions = np.arange(len(rows), dtype=np.int32) - cu[rows]
    return cu, rows, positions


def packed_history_layout(counts: np.ndarray):
    cu, rows, pos = _packed_positions(counts)
    # [Global, Players, Tiles, History...] per row; temporal offsets are local
    # to the stored window, not the original history length used by Global.
    cu += np.arange(len(cu), dtype=np.int32) * STATIC_TOKEN_COUNT
    static = cu[:-1, None] + np.arange(STATIC_TOKEN_COUNT, dtype=np.int32)
    history = cu[rows] + STATIC_TOKEN_COUNT + pos
    recency = counts[rows].astype(np.int32) - 1 - pos
    return cu, rows, pos, recency, static.ravel(), history


def packed_candidate_layout(counts: np.ndarray, width: int):
    cu, rows, pos = _packed_positions(counts)
    slots = rows * width + pos
    mask = np.arange(width) < counts[:, None]
    return cu, rows, pos, slots, mask


class PrepackedV2Table:
    """Device-resident Encoding v2 tables for padded and packed minibatches."""

    def __init__(
        self,
        steps: Sequence[SnapshotV2],
        adapter: V2Adapter,
        device: torch.device,
        *,
        include_candidates: bool = True,
        privileged: bool = False,
        belief_targets: bool = False,
    ) -> None:
        if not steps:
            raise ValueError("cannot prepack an empty Encoding v2 dataset")
        self.size = len(steps)
        self.device = device
        self.include_candidates = include_candidates
        self.history_batch_capacity = adapter.history_batch_capacity
        self.candidate_batch_capacity = adapter.candidate_batch_capacity
        self._belief_targets: BeliefTargets | None = None

        def upload(array: np.ndarray) -> Tensor:
            return torch.from_numpy(array).to(device, non_blocking=True)

        self._tiles = upload(np.stack([s.tiles for s in steps]))
        self._players = upload(np.stack([s.players for s in steps]))
        self._player_scores = upload(np.stack([s.player_scores for s in steps]))
        self._global_features = upload(np.stack([s.global_features for s in steps]))
        # Even fixed-size warmup keeps lengths on CPU for the same shuffle order.
        self.history_counts = np.asarray([len(s.history) for s in steps], np.int64)
        if belief_targets:
            collected = []
            for step in steps:
                if not isinstance(step, StepV2) or step.belief_targets is None:
                    raise ValueError(
                        "belief targets batching requires collected belief targets"
                    )
                collected.append(step.belief_targets)
            self._belief_targets = collate_belief_targets(
                collected, device=device, non_blocking=True
            )
        if privileged:
            hidden = []
            for step in steps:
                if not isinstance(step, StepV2) or step.privileged is None:
                    raise ValueError("privileged Critic requires training hidden state")
                hidden.append(step.privileged)
            self._hand_counts = upload(np.stack([s.hand_counts for s in hidden]))
            self._pass_locks = upload(np.stack([s.pass_locks for s in hidden]))
            self._exchanges = upload(np.stack([s.exchanges for s in hidden]))
            self._exchange_complete = upload(
                np.asarray([s.exchange_complete for s in hidden], dtype=np.uint8)
            )
            if not include_candidates:
                return

        self._history_lengths = upload(
            np.asarray([s.history_len for s in steps], np.int32)
        )

        # Offsets use stored window lengths, not the original lengths fed to the model.
        self.candidate_counts = np.asarray([s.candidate_count for s in steps], np.int64)
        self.total_candidates = int(self.candidate_counts.sum())
        counts = np.column_stack((self.history_counts, self.candidate_counts))
        offsets = counts.cumsum(axis=0) - counts
        self._h_starts, self._c_starts = offsets.T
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
        self, positions: Tensor, *, state_only: bool = False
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
        if self.include_candidates and not state_only:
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
            candidates = (
                self._candidates[:1].expand(len(idx), 1, -1)
                if self.include_candidates
                else self._candidates.index_select(0, idx)
            )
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

    def gather_privileged(
        self, idx: Tensor, public: DecisionInputsV2 | PackedDecisionInputsV2 | None = None
    ) -> PrivilegedInputs:
        """Return fixed-size public state plus the separate privileged channel."""
        idx = idx.to(self.device, non_blocking=True)
        return PrivilegedInputs(
            tiles=public.tiles if public is not None else self._tiles.index_select(0, idx),
            players=public.players if public is not None else self._players.index_select(0, idx),
            player_scores=(
                public.player_scores if public is not None
                else self._player_scores.index_select(0, idx)
            ),
            global_features=(
                public.global_features if public is not None
                else self._global_features.index_select(0, idx)
            ),
            hand_counts=self._hand_counts.index_select(0, idx),
            pass_locks=self._pass_locks.index_select(0, idx),
            exchanges=self._exchanges.index_select(0, idx),
            exchange_complete=self._exchange_complete.index_select(0, idx),
        )

    def gather_belief_targets(self, idx: Tensor) -> BeliefTargets:
        """Return batched actor-relative belief supervision targets."""
        if self._belief_targets is None:
            raise ValueError("table was built without belief targets")
        idx = idx.to(self.device, non_blocking=True)
        return self._belief_targets.index_select(idx)

    def gather_packed(
        self, positions: Tensor, *, state_only: bool = False
    ) -> tuple[PackedDecisionInputsV2, Tensor, Tensor | None]:
        """Gather flat tokens, retaining rectangular indices for aligned PPO logs."""
        rows = positions.cpu().numpy()
        h_counts = self.history_counts[rows]
        cu_t, h_rows, pos, recency, static, history = packed_history_layout(h_counts)
        h_gather = self._h_starts[rows][h_rows] + pos

        # Batch small host-to-device transfers by index dtype. Empty histories
        # simply produce empty slices, including in Critic-only warmup.
        def upload(*arrays: np.ndarray, dtype: np.dtype) -> tuple[Tensor, ...]:
            merged = np.concatenate(arrays, dtype=dtype)
            data = torch.from_numpy(merged).to(self.device, non_blocking=True)
            return data.split([len(a) for a in arrays])

        include_candidates = self.include_candidates and not state_only
        c_counts = (
            self.candidate_counts[rows]
            if include_candidates
            else np.zeros_like(h_counts)
        )
        width = int(c_counts.max())
        cu_c, c_rows, c_pos, slots, mask = packed_candidate_layout(c_counts, width)
        c_gather = self._c_starts[rows][c_rows] + c_pos
        aligned = np.full(mask.size, self.total_candidates, dtype=np.int64)
        aligned[slots] = c_gather

        cu_t, pos, recency, cu_c = upload(cu_t, pos, recency, cu_c, dtype=np.int32)
        idx, static, history, h_gather, slots, c_gather, aligned = upload(
            rows, static, history, h_gather, slots, c_gather, aligned, dtype=np.int64
        )
        inputs = PackedDecisionInputsV2(
            tiles=self._tiles.index_select(0, idx),
            players=self._players.index_select(0, idx),
            player_scores=self._player_scores.index_select(0, idx),
            global_features=self._global_features.index_select(0, idx),
            history_lengths=self._history_lengths.index_select(0, idx),
            history=self._history.index_select(0, h_gather),
            history_pos=pos,
            history_recency=recency,
            max_history_len=int(h_counts.max()),
            cu_seqlens_t=cu_t,
            static_indices=static,
            history_indices=history,
            cu_seqlens_pooled=torch.arange(
                len(rows) + 1, dtype=torch.int32, device=self.device
            ),
            candidates=self._candidates.index_select(0, c_gather),
            cu_seqlens_c=cu_c,
            max_seqlen_c=width,
            candidate_mask=torch.from_numpy(mask).to(self.device, non_blocking=True),
            candidate_slot_indices=slots,
        )
        return (
            inputs,
            idx,
            aligned.view(len(rows), width) if include_candidates else None,
        )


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
