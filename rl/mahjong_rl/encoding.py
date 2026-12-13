"""Encoding-agnostic RL decision storage, validation, action semantics, and batching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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
from torch import Tensor

BatchInputs = DecisionInputs | DecisionInputsV2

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


def bucketed_minibatches(
    lengths: Sequence[int],
    minibatch_size: int,
    generator: torch.Generator,
    *,
    num_buckets: int = 3,
) -> list[Tensor]:
    """Partition into coarse length-quantile buckets, then shuffle within and across buckets.

    Coarse quantile bucketing (default 3 buckets) eliminates most history and
    opening-exchange candidate padding waste while keeping early stages mixed
    enough to preserve SGD learning dynamics. Every sample is visited exactly
    once per epoch without truncating history.
    """
    n = len(lengths)
    perm = torch.randperm(n, generator=generator).tolist()
    perm.sort(key=lengths.__getitem__)
    buckets = max(1, min(num_buckets, (n + minibatch_size - 1) // minibatch_size))
    chunks: list[list[int]] = []
    for b in range(buckets):
        lo = (b * n) // buckets
        hi = ((b + 1) * n) // buckets
        sub = perm[lo:hi]
        if not sub:
            continue
        sub_order = torch.randperm(len(sub), generator=generator).tolist()
        shuffled = [sub[i] for i in sub_order]
        for start in range(0, len(shuffled), minibatch_size):
            chunks.append(shuffled[start : start + minibatch_size])
    chunk_order = torch.randperm(len(chunks), generator=generator).tolist()
    return [torch.tensor(chunks[i], dtype=torch.int64) for i in chunk_order]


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
        for decision in decisions:
            version = getattr(decision, "encoding_version", ENCODING_VERSION)
            if version != ENCODING_VERSION:
                raise ValueError(
                    f"expected Encoding v{ENCODING_VERSION} decision, got {version!r}"
                )
        return pad_decision_inputs(
            decisions, candidate_capacity=self.candidate_batch_capacity
        )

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
        if decisions and all(type(d) is mahjong_eval.DecisionV2 for d in decisions):
            if self.max_history_len is None:
                histories = [d.history for d in decisions]
            else:
                limit = self.max_history_len
                histories = [
                    d.history[max(0, len(d.history) - limit) :] for d in decisions
                ]
            history, history_mask = _pad_steps(
                histories, _HISTORY_PAD_NP, self.history_batch_capacity
            )
            candidates, candidate_mask = _pad_steps(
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
                candidate_mask=candidate_mask,
            )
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
        if self.max_history_len is not None and len(history) > self.max_history_len:
            history = history[len(history) - self.max_history_len :]
        return dict(
            tiles=snapshot(decision.tiles),
            players=snapshot(decision.players),
            player_scores=snapshot(decision.player_scores),
            global_features=snapshot(decision.global_features),
            history=snapshot(history),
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
        # Steps already own the exact recent window used during sampling.
        history, history_mask = _pad_steps(
            [step.history for step in steps], _HISTORY_PAD_NP, self.history_batch_capacity
        )
        if include_candidates:
            candidates, mask = _pad_steps(
                [step.candidates for step in steps],
                _CANDIDATE_PAD_NP,
                self.candidate_batch_capacity,
            )
        else:
            # The state-only Critic needs no candidate padding during warmup.
            candidates = torch.from_numpy(np.stack([step.candidates[:1] for step in steps]))
            mask = torch.ones((len(steps), 1), dtype=torch.bool)

        inputs = DecisionInputsV2(
            tiles=torch.from_numpy(np.stack([step.tiles for step in steps])),
            players=torch.from_numpy(np.stack([step.players for step in steps])),
            player_scores=torch.from_numpy(np.stack([step.player_scores for step in steps])),
            global_features=torch.from_numpy(np.stack([step.global_features for step in steps])),
            history_lengths=torch.tensor([step.history_len for step in steps], dtype=torch.int32),
            history=history,
            history_mask=history_mask,
            candidates=candidates,
            candidate_mask=mask,
        ).to(device)
        return inputs, inputs if include_candidates else None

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
