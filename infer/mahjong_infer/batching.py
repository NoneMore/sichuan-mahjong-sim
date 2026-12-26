"""Fast native batch padding and packed-varlen layout builders for Encoding v1/v2."""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np
import torch
from mahjong_bc.constants import (
    CANDIDATE_WIDTH,
    ENCODING_V2_VERSION,
    ENCODING_VERSION,
)
from mahjong_bc.data import DecisionInputs, pad_decision_inputs
from mahjong_bc.encoding_v2 import (
    CANDIDATE_PADDING_ROW,
    HISTORY_PADDING_ROW,
    DecisionInputsV2,
    pad_decision_inputs_v2,
)
from mahjong_bc.errors import DataError
from mahjong_bc.transformer import STATIC_TOKEN_COUNT
from torch import Tensor

_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)
_V1_CANDIDATE_PAD = np.zeros(CANDIDATE_WIDTH, dtype=np.float32)

__all__ = [
    "is_trusted_v1_decisions",
    "is_trusted_v2_decisions",
    "packed_candidate_layout",
    "packed_history_layout",
    "pad_v1_decisions",
    "pad_v2_decisions",
    "window_history",
]


def _native_decision_type(attr: str) -> type | None:
    """Resolve native decision classes without importing mahjong_eval."""

    module = sys.modules.get("mahjong_eval")
    if module is None:
        return None
    candidate = getattr(module, attr, None)
    return candidate if isinstance(candidate, type) else None


def is_trusted_v1_decisions(
    decisions: Sequence[object],
    *,
    trusted_types: tuple[type, ...] | None = None,
) -> bool:
    if not decisions:
        return False
    if trusted_types is None:
        native = _native_decision_type("Decision")
        if native is None:
            return False
        return all(type(d) is native for d in decisions)
    return bool(trusted_types) and all(type(d) in trusted_types for d in decisions)


def is_trusted_v2_decisions(
    decisions: Sequence[object],
    *,
    trusted_types: tuple[type, ...] | None = None,
) -> bool:
    if not decisions:
        return False
    if trusted_types is None:
        native = _native_decision_type("DecisionV2")
        if native is None:
            return False
        return all(type(d) is native for d in decisions)
    return bool(trusted_types) and all(type(d) in trusted_types for d in decisions)


def window_history(
    history: np.ndarray, max_history_len: int | None
) -> np.ndarray:
    """Return the most recent ``max_history_len`` history rows without copying."""

    if max_history_len is None or len(history) <= max_history_len:
        return history
    return history[len(history) - max_history_len :]


def _pad_arrays(
    rows: list[np.ndarray], padding: np.ndarray, capacity: int | None
) -> tuple[Tensor, Tensor]:
    """Batch validated NumPy arrays without per-row torch allocations."""

    counts = np.fromiter(map(len, rows), dtype=np.intp, count=len(rows))
    width = max(capacity or 0, int(counts.max()))
    padded = np.broadcast_to(padding, (len(rows), width, len(padding))).copy()
    for dest, row in zip(padded, rows, strict=True):
        dest[: len(row)] = row
    mask = np.arange(width) < counts[:, None]
    return torch.from_numpy(padded), torch.from_numpy(mask)


def pad_v1_decisions(
    decisions: Sequence[object],
    *,
    candidate_capacity: int | None = None,
    trusted_types: tuple[type, ...] | None = None,
) -> DecisionInputs:
    """Pad Encoding v1 decisions using the zero-validation fast path for native snapshots."""

    if (
        (
            candidate_capacity is None
            or (type(candidate_capacity) is int and candidate_capacity > 0)
        )
        and is_trusted_v1_decisions(decisions, trusted_types=trusted_types)
    ):
        states = torch.from_numpy(np.stack([d.state for d in decisions]))
        candidates, mask = _pad_arrays(
            [d.candidate_features for d in decisions],
            _V1_CANDIDATE_PAD,
            candidate_capacity,
        )
        return DecisionInputs(states=states, candidates=candidates, mask=mask)
    for decision in decisions:
        version = getattr(decision, "encoding_version", ENCODING_VERSION)
        if version != ENCODING_VERSION:
            raise DataError(
                f"expected Encoding v{ENCODING_VERSION}, got {version!r}"
            )
    return pad_decision_inputs(decisions, candidate_capacity=candidate_capacity)


def pad_v2_decisions(
    decisions: Sequence[object],
    *,
    max_history_len: int | None = None,
    history_capacity: int | None = None,
    candidate_capacity: int | None = None,
    trusted_types: tuple[type, ...] | None = None,
) -> DecisionInputsV2:
    """Pad Encoding v2 decisions using the zero-validation fast path for native snapshots."""

    if (
        (
            max_history_len is None
            or (type(max_history_len) is int and max_history_len >= 0)
        )
        and (
            history_capacity is None
            or (type(history_capacity) is int and history_capacity >= 0)
        )
        and (
            candidate_capacity is None
            or (type(candidate_capacity) is int and candidate_capacity >= 1)
        )
        and is_trusted_v2_decisions(decisions, trusted_types=trusted_types)
    ):
        history, history_mask = _pad_arrays(
            [window_history(d.history, max_history_len) for d in decisions],
            _HISTORY_PAD_NP,
            history_capacity,
        )
        candidates, mask = _pad_arrays(
            [d.candidates for d in decisions],
            _CANDIDATE_PAD_NP,
            candidate_capacity,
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
    for decision in decisions:
        version = getattr(decision, "encoding_version", ENCODING_V2_VERSION)
        if version != ENCODING_V2_VERSION:
            raise DataError(
                f"expected Encoding v{ENCODING_V2_VERSION}, got {version!r}"
            )
    return pad_decision_inputs_v2(
        decisions,
        max_history_len=max_history_len,
        history_capacity=history_capacity,
        candidate_capacity=candidate_capacity,
    )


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
