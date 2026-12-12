"""Encoding-agnostic RL decision storage, validation, action semantics, and batching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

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
    GLOBAL_FEATURE_WIDTH,
    GLOBAL_FIELDS,
    HISTORY_FEATURE_WIDTH,
    HISTORY_PADDING_ROW,
    HISTORY_UNAVAILABLE_ID,
    PLAYER_FEATURE_WIDTH,
    PLAYER_TOKEN_COUNT,
    TILE_FEATURE_WIDTH,
    TILE_TOKEN_COUNT,
    VOCABS,
    DecisionInputsV2,
    pad_decision_inputs_v2,
)
from mahjong_bc.policy import CandidatePolicy, PolicyModel
from mahjong_bc.transformer import MahjongTransformerPolicy
from torch import Tensor

BatchInputs = DecisionInputs | DecisionInputsV2

_V2_ACTION_KIND_COL = CANDIDATE_FIELDS["kind"]
_V2_HIST_AVAIL_COL = GLOBAL_FIELDS["history_availability"]
_V2_DRAWS_AVAIL_COL = GLOBAL_FIELDS["own_draws_availability"]
_V2_HIST_AVAIL_VOCAB = VOCABS["history_availability"].size

_V2_ACTION_KIND_TO_UNIFIED = np.full(
    VOCABS["action_kind"].size, -1, dtype=np.int64
)
for _unified_id, _kind_name in enumerate(ACTION_KIND_NAMES):
    _V2_ACTION_KIND_TO_UNIFIED[VOCABS["action_kind"].values[_kind_name]] = _unified_id

_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)
_WARMUP_CANDIDATE_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8).copy()
_WARMUP_CANDIDATE_NP[_V2_ACTION_KIND_COL] = VOCABS["action_kind"].values["pass"]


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
class StepV2:
    """Eligible Encoding v2 learner step; compatible with ``pad_decision_inputs_v2``."""

    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int
    stage: int
    behavior: Behavior

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    @property
    def candidate_count(self) -> int:
        return int(self.candidates.shape[0])


RolloutStep = Step | StepV2


class EncodingAdapter(Protocol):
    """Unified interface isolating rollout, storage, stats, and minibatching from layout."""

    encoding_version: int
    max_history_len: int | None
    history_batch_capacity: int | None
    candidate_batch_capacity: int | None

    def pad_decisions(self, decisions: Sequence[object]) -> BatchInputs: ...

    def validate_forced_decision(self, decision: Any) -> None: ...

    def chosen_action_kind(self, decision: Any, index: int) -> int: ...

    def extract_step(
        self, decision: Any, behavior: Behavior, *, trusted_native: bool
    ) -> RolloutStep: ...

    def action_kinds_for_steps(
        self, steps: Sequence[RolloutStep]
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def collate_steps(
        self,
        steps: Sequence[RolloutStep],
        device: torch.device,
        *,
        include_candidates: bool,
    ) -> tuple[Tensor | DecisionInputsV2, BatchInputs | None]: ...

    def history_length_distribution(
        self, steps: Sequence[RolloutStep]
    ) -> dict[str, Any] | None: ...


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

    def action_kinds_for_steps(
        self, steps: Sequence[RolloutStep]
    ) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.empty(len(steps), dtype=np.intp)
        offsets[0] = 0
        np.cumsum([step.candidate_count for step in steps[:-1]], out=offsets[1:])
        rows = np.concatenate(
            [step.candidate_features[:, :ACTION_KIND_WIDTH] for step in steps]
        )
        kinds = (rows == 1.0).argmax(axis=1)
        return offsets, kinds

    def collate_steps(
        self,
        steps: Sequence[RolloutStep],
        device: torch.device,
        *,
        include_candidates: bool,
    ) -> tuple[Tensor, DecisionInputs | None]:
        states = torch.from_numpy(np.stack([step.state for step in steps])).to(device)
        if not include_candidates:
            return states, None
        counts = np.fromiter(
            (step.candidate_count for step in steps), dtype=np.intp, count=len(steps)
        )
        width = max(self.candidate_batch_capacity or 0, int(counts.max()))
        candidates = np.zeros((len(steps), width, CANDIDATE_WIDTH), dtype=np.float32)
        for dest, step, count in zip(candidates, steps, counts, strict=True):
            dest[:count] = step.candidate_features
        mask = np.arange(width) < counts[:, None]
        return states, DecisionInputs(
            states,
            torch.from_numpy(candidates).to(device),
            torch.from_numpy(mask).to(device),
        )

    def history_length_distribution(
        self, steps: Sequence[RolloutStep]
    ) -> dict[str, Any] | None:
        return None


def _validate_v2_history(
    global_features: np.ndarray, history_len: int, history_rows: int
) -> None:
    public = int(global_features[_V2_HIST_AVAIL_COL])
    draws = int(global_features[_V2_DRAWS_AVAIL_COL])
    if public >= _V2_HIST_AVAIL_VOCAB or draws >= _V2_HIST_AVAIL_VOCAB:
        raise ValueError("invalid history_availability or own_draws_availability")
    if public == HISTORY_UNAVAILABLE_ID and history_len != 0:
        raise ValueError("Unavailable history cannot carry a nonzero history_len")
    if history_len < history_rows:
        raise ValueError(
            "history_len cannot be smaller than the number of history events"
        )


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
        for decision in decisions:
            version = getattr(decision, "encoding_version", None)
            if version != ENCODING_V2_VERSION:
                raise ValueError(
                    f"expected Encoding v{ENCODING_V2_VERSION} decision, got {version!r}"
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

    def _validate_full_decision(self, decision: Any) -> int:
        self.validate_forced_decision(decision)
        tiles = decision.tiles
        players = decision.players
        player_scores = decision.player_scores
        global_features = decision.global_features
        history = decision.history
        if (
            not isinstance(tiles, np.ndarray)
            or tiles.dtype != np.uint8
            or tiles.shape != (TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH)
            or not isinstance(players, np.ndarray)
            or players.dtype != np.uint8
            or players.shape != (PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH)
            or not isinstance(player_scores, np.ndarray)
            or player_scores.dtype != np.int32
            or player_scores.shape != (PLAYER_TOKEN_COUNT,)
            or not isinstance(global_features, np.ndarray)
            or global_features.dtype != np.uint8
            or global_features.shape != (GLOBAL_FEATURE_WIDTH,)
            or not isinstance(history, np.ndarray)
            or history.dtype != np.uint8
            or history.ndim != 2
            or history.shape[1] != HISTORY_FEATURE_WIDTH
        ):
            raise ValueError(
                "eligible learner features must match Encoding v2 shape and dtype"
            )
        length = getattr(decision, "history_len", len(history))
        if (
            not isinstance(length, (int, np.integer))
            or isinstance(length, bool)
            or not (0 <= int(length) <= np.iinfo(np.int32).max)
        ):
            raise ValueError(f"history_len must be a nonnegative int32, got {length!r}")
        history_len = int(length)
        _validate_v2_history(global_features, history_len, len(history))
        return history_len

    def chosen_action_kind(self, decision: Any, index: int) -> int:
        candidates = decision.candidates
        if index < 0 or index >= len(candidates):
            raise ValueError(f"candidate index {index} is out of range")
        raw = int(candidates[index, _V2_ACTION_KIND_COL])
        if raw >= len(_V2_ACTION_KIND_TO_UNIFIED) or _V2_ACTION_KIND_TO_UNIFIED[raw] < 0:
            raise ValueError(f"invalid v2 action kind {raw}")
        return int(_V2_ACTION_KIND_TO_UNIFIED[raw])

    def _window_history(self, history: np.ndarray, *, copy: bool) -> np.ndarray:
        if self.max_history_len is None:
            return history.copy() if copy else history
        if self.max_history_len == 0:
            return np.empty((0, HISTORY_FEATURE_WIDTH), dtype=np.uint8)
        if len(history) > self.max_history_len:
            return np.ascontiguousarray(history[-self.max_history_len :]).copy()
        return history.copy() if copy else history

    def extract_step(
        self, decision: Any, behavior: Behavior, *, trusted_native: bool
    ) -> StepV2:
        stage = decision.stage
        if trusted_native and type(decision) is mahjong_eval.DecisionV2:
            tiles = decision.tiles
            players = decision.players
            player_scores = decision.player_scores
            global_features = decision.global_features
            history = self._window_history(decision.history, copy=False)
            candidates = decision.candidates
            history_len = int(decision.history_len)
        else:
            history_len = self._validate_full_decision(decision)
            self.chosen_action_kind(decision, behavior.index)
            tiles = decision.tiles.copy()
            players = decision.players.copy()
            player_scores = decision.player_scores.copy()
            global_features = decision.global_features.copy()
            history = self._window_history(decision.history, copy=True)
            candidates = decision.candidates.copy()
        for arr in (
            tiles,
            players,
            player_scores,
            global_features,
            history,
            candidates,
        ):
            arr.setflags(write=False)
        return StepV2(
            tiles=tiles,
            players=players,
            player_scores=player_scores,
            global_features=global_features,
            history=history,
            candidates=candidates,
            history_len=history_len,
            stage=stage,
            behavior=behavior,
        )

    def action_kinds_for_steps(
        self, steps: Sequence[RolloutStep]
    ) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.empty(len(steps), dtype=np.intp)
        offsets[0] = 0
        np.cumsum([step.candidate_count for step in steps[:-1]], out=offsets[1:])
        raw = np.concatenate(
            [step.candidates[:, _V2_ACTION_KIND_COL] for step in steps]
        )
        kinds = _V2_ACTION_KIND_TO_UNIFIED[raw]
        return offsets, kinds

    def collate_steps(
        self,
        steps: Sequence[RolloutStep],
        device: torch.device,
        *,
        include_candidates: bool,
    ) -> tuple[DecisionInputsV2, DecisionInputsV2 | None]:
        batch = len(steps)
        tiles = np.stack([step.tiles for step in steps])
        players = np.stack([step.players for step in steps])
        player_scores = np.stack([step.player_scores for step in steps])
        global_features = np.stack([step.global_features for step in steps])
        history_lengths = np.fromiter(
            (step.history_len for step in steps), dtype=np.int32, count=batch
        )

        if self.max_history_len is None:
            histories = [step.history for step in steps]
        elif self.max_history_len == 0:
            histories = [step.history[:0] for step in steps]
        else:
            limit = self.max_history_len
            histories = [
                step.history[-limit:] if len(step.history) > limit else step.history
                for step in steps
            ]
        h_counts = np.fromiter(
            (len(hist) for hist in histories), dtype=np.intp, count=batch
        )
        h_width = max(self.history_batch_capacity or 0, int(h_counts.max()))
        history = np.broadcast_to(
            _HISTORY_PAD_NP, (batch, h_width, HISTORY_FEATURE_WIDTH)
        ).copy()
        history_mask = np.zeros((batch, h_width), dtype=np.bool_)
        for i, (hist, count) in enumerate(zip(histories, h_counts, strict=True)):
            if count:
                history[i, :count] = hist
                history_mask[i, :count] = True

        if include_candidates:
            c_counts = np.fromiter(
                (step.candidate_count for step in steps), dtype=np.intp, count=batch
            )
            c_width = max(self.candidate_batch_capacity or 0, int(c_counts.max()))
            candidates = np.broadcast_to(
                _CANDIDATE_PAD_NP, (batch, c_width, CANDIDATE_FEATURE_WIDTH)
            ).copy()
            candidate_mask = np.zeros((batch, c_width), dtype=np.bool_)
            for i, (step, count) in enumerate(zip(steps, c_counts, strict=True)):
                candidates[i, :count] = step.candidates
                candidate_mask[i, :count] = True
        else:
            candidates = np.broadcast_to(
                _WARMUP_CANDIDATE_NP, (batch, 1, CANDIDATE_FEATURE_WIDTH)
            ).copy()
            candidate_mask = np.ones((batch, 1), dtype=np.bool_)

        inputs = DecisionInputsV2(
            tiles=torch.from_numpy(tiles).to(device),
            players=torch.from_numpy(players).to(device),
            player_scores=torch.from_numpy(player_scores).to(device),
            global_features=torch.from_numpy(global_features).to(device),
            history_lengths=torch.from_numpy(history_lengths).to(device),
            history=torch.from_numpy(history).to(device),
            history_mask=torch.from_numpy(history_mask).to(device),
            candidates=torch.from_numpy(candidates).to(device),
            candidate_mask=torch.from_numpy(candidate_mask).to(device),
        )
        return inputs, inputs if include_candidates else None

    def history_length_distribution(
        self, steps: Sequence[RolloutStep]
    ) -> dict[str, Any]:
        lengths = np.fromiter(
            (step.history_len for step in steps), dtype=np.int64, count=len(steps)
        )
        stored = np.fromiter(
            (len(step.history) for step in steps), dtype=np.int64, count=len(steps)
        )
        return {
            "count": int(len(steps)),
            "min": int(lengths.min()),
            "p50": float(np.percentile(lengths, 50)),
            "p90": float(np.percentile(lengths, 90)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "windowed_max": int(stored.max()),
            "truncated_decisions": int((stored < lengths).sum()),
            "max_history_len": self.max_history_len,
        }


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


def adapter_for_model(
    model: PolicyModel | object,
    *,
    max_history_len: int | None = None,
    history_batch_capacity: int | None = None,
    candidate_batch_capacity: int | None = None,
) -> V1Adapter | V2Adapter:
    """Select the RL input adapter matching a policy model."""
    if isinstance(model, MahjongTransformerPolicy):
        version = ENCODING_V2_VERSION
    elif isinstance(model, CandidatePolicy):
        version = ENCODING_VERSION
    else:
        version = getattr(model, "encoding_version", ENCODING_VERSION)
    return adapter_for_encoding(
        version,
        max_history_len=max_history_len,
        history_batch_capacity=history_batch_capacity,
        candidate_batch_capacity=candidate_batch_capacity,
    )
