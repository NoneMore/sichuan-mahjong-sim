"""Label-free padded model inputs and action-kind helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from .constants import ACTION_KIND_WIDTH, CANDIDATE_WIDTH, STATE_WIDTH
from .errors import DataError


def derive_target_kind(candidate_features: np.ndarray, target: int) -> int:
    """Return the one-hot action kind of the chosen candidate."""

    if candidate_features.ndim != 2 or candidate_features.shape[1] != CANDIDATE_WIDTH:
        raise DataError(
            f"candidate_features must have shape [N, {CANDIDATE_WIDTH}], "
            f"got {candidate_features.shape}"
        )
    if target < 0 or target >= candidate_features.shape[0]:
        raise DataError(
            f"target {target} is outside {candidate_features.shape[0]} candidates"
        )
    kinds = np.asarray(candidate_features[target, :ACTION_KIND_WIDTH]).tolist()
    if kinds.count(1.0) != 1:
        raise DataError(
            "the target candidate does not contain exactly one one-hot action kind"
        )
    return kinds.index(1.0)


@dataclass(frozen=True)
class DecisionInputs:
    """Label-free padded model inputs for a batch of decisions.

    ``states`` is ``[B, STATE_WIDTH]``; ``candidates`` is
    ``[B, max_candidates, CANDIDATE_WIDTH]`` with zero-valued padding; ``mask``
    is a boolean ``[B, max_candidates]`` valid-candidate mask.
    """

    states: Tensor
    candidates: Tensor
    mask: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.states.shape[0])

    @property
    def candidate_count(self) -> int:
        return int(self.candidates.shape[1])

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> DecisionInputs:
        target = torch.device(device)
        return DecisionInputs(
            states=self.states.to(target, non_blocking=non_blocking),
            candidates=self.candidates.to(target, non_blocking=non_blocking),
            mask=self.mask.to(target, non_blocking=non_blocking),
        )

    def index_select(self, indices: Tensor) -> DecisionInputs:
        return DecisionInputs(
            states=self.states.index_select(0, indices),
            candidates=self.candidates.index_select(0, indices),
            mask=self.mask.index_select(0, indices),
        )


def _as_float32_tensor(value: object) -> Tensor:
    if isinstance(value, Tensor):
        return value.detach().to(dtype=torch.float32)
    return torch.tensor(value, dtype=torch.float32)


def _decision_arrays(decision: object) -> tuple[Tensor, Tensor]:
    try:
        state = decision.state  # type: ignore[attr-defined]
        candidate_features = decision.candidate_features  # type: ignore[attr-defined]
    except AttributeError as exc:
        raise DataError(
            "a decision must expose state and candidate_features arrays"
        ) from exc
    try:
        state_tensor = _as_float32_tensor(state)
        candidates_tensor = _as_float32_tensor(candidate_features)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise DataError(f"decision features must be numeric arrays: {exc}") from exc
    if state_tensor.shape != (STATE_WIDTH,):
        raise DataError(
            f"decision state must have shape ({STATE_WIDTH},), "
            f"got {tuple(state_tensor.shape)}"
        )
    if (
        candidates_tensor.ndim != 2
        or candidates_tensor.shape[1] != CANDIDATE_WIDTH
    ):
        raise DataError(
            f"decision candidates must have shape [N, {CANDIDATE_WIDTH}], "
            f"got {tuple(candidates_tensor.shape)}"
        )
    if candidates_tensor.shape[0] < 1:
        raise DataError("a decision must have at least one candidate")
    return state_tensor, candidates_tensor


def pad_decision_inputs(
    decisions: Sequence[object],
    *,
    candidate_capacity: int | None = None,
) -> DecisionInputs:
    """Pad decision states and candidate features to the batch maximum.

    Accepts any objects exposing ``state`` and ``candidate_features`` arrays.
    Valid scores and canonical candidate order are preserved, and padding rows
    are zero-filled.
    """

    if not decisions:
        raise DataError("cannot pad an empty batch of decisions")
    if candidate_capacity is not None and (
        not isinstance(candidate_capacity, int)
        or isinstance(candidate_capacity, bool)
        or candidate_capacity < 1
    ):
        raise DataError("candidate_capacity must be a positive integer or None")
    arrays = [_decision_arrays(decision) for decision in decisions]
    batch_size = len(arrays)
    max_candidates = max(
        candidate_capacity or 0,
        max(int(features.shape[0]) for _, features in arrays),
    )
    states = torch.empty((batch_size, STATE_WIDTH), dtype=torch.float32)
    candidates = torch.zeros(
        (batch_size, max_candidates, CANDIDATE_WIDTH), dtype=torch.float32
    )
    mask = torch.zeros((batch_size, max_candidates), dtype=torch.bool)
    for row, (state, features) in enumerate(arrays):
        count = int(features.shape[0])
        states[row].copy_(state)
        candidates[row, :count].copy_(features)
        mask[row, :count] = True
    return DecisionInputs(states=states, candidates=candidates, mask=mask)
