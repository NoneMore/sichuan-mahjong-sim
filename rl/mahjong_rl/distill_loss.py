"""Masked KL distillation loss, per-stage diagnostics, and v1/v2 candidate verification."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
from mahjong_bc.constants import (
    ACTION_KIND_NAMES,
    ACTION_KIND_WIDTH,
    CANDIDATE_WIDTH,
    STAGE_NAMES,
)
from mahjong_bc.encoding_v2 import (
    CANDIDATE_FEATURE_WIDTH,
    CANDIDATE_FIELDS,
    MAX_ACTION_TILES,
    TILE_TOKEN_COUNT,
    VOCABS,
)
from mahjong_bc.policy import _masked_log_softmax
from torch import Tensor

from .model import FiniteChecks

_SUIT_NAMES = tuple(
    name
    for name, value in sorted(VOCABS["suit"].values.items(), key=lambda item: item[1])
    if value < VOCABS["suit"].real_count
)
_V1_TILES_START = ACTION_KIND_WIDTH
_V1_TILES_END = _V1_TILES_START + TILE_TOKEN_COUNT
_V1_SUITS_START = _V1_TILES_END
_V1_SUITS_END = _V1_SUITS_START + len(_SUIT_NAMES)

_V2_KIND_ID_TO_NAME = {
    value: name for name, value in VOCABS["action_kind"].values.items()
}
_V2_SUIT_ID_TO_NAME = {
    value: name for name, value in VOCABS["suit"].values.items()
}
_V2_KIND_COL = CANDIDATE_FIELDS["kind"]
_V2_TILE_COLS = tuple(CANDIDATE_FIELDS[f"tile_{i}"] for i in range(MAX_ACTION_TILES))
_V2_TILE_COUNT_COL = CANDIDATE_FIELDS["tile_count"]
_V2_SUIT_COL = CANDIDATE_FIELDS["suit"]
_V2_SUIT_NA = VOCABS["suit"].not_applicable
_V2_TILE_NA = VOCABS["tile"].not_applicable

CanonicalCandidate = tuple[str, tuple[int, ...], str | None]


class DistillationTerms(NamedTuple):
    """Per-decision distillation metrics over masked legal candidate distributions."""

    kl: Tensor
    cross_entropy: Tensor
    teacher_entropy: Tensor
    student_entropy: Tensor
    top1_agreement: Tensor

    def metrics(self) -> np.ndarray:
        """Transfer all per-decision diagnostics in one batch, without the graph."""
        return torch.stack(self).detach().cpu().numpy()


def _validate_masked_inputs(
    student_logits: Tensor, teacher_log_probs: Tensor, mask: Tensor
) -> None:
    if (
        not isinstance(student_logits, Tensor)
        or not isinstance(teacher_log_probs, Tensor)
        or not isinstance(mask, Tensor)
    ):
        raise ValueError("student_logits, teacher_log_probs, and mask must be tensors")
    if student_logits.ndim != 2 or student_logits.shape[0] == 0 or student_logits.shape[1] == 0:
        raise ValueError(
            f"student_logits must have nonempty shape [B, C], got {tuple(student_logits.shape)}"
        )
    if teacher_log_probs.shape != student_logits.shape:
        raise ValueError(
            f"teacher_log_probs shape {tuple(teacher_log_probs.shape)} must match "
            f"student_logits shape {tuple(student_logits.shape)}"
        )
    if mask.dtype != torch.bool or mask.shape != student_logits.shape:
        raise ValueError(
            f"mask must be bool of shape {tuple(student_logits.shape)}, "
            f"got {mask.dtype} {tuple(mask.shape)}"
        )
    if (
        teacher_log_probs.device != student_logits.device
        or mask.device != student_logits.device
    ):
        raise ValueError("student_logits, teacher_log_probs, and mask must share a device")
    if not bool(mask.any(dim=1).all()):
        raise ValueError("every decision must have at least one legal candidate")


def masked_kl_terms(
    student_logits: Tensor,
    teacher_log_probs: Tensor,
    mask: Tensor,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
) -> DistillationTerms:
    """Compute exact Teacher -> Student masked KL divergence and diagnostics.

    ``kl = sum_{a in legal} p_T(a) * (log p_T(a) - log p_S(a))``.
    Padded entries (``~mask``) are masked before log-softmax and before
    multiplying by ``p_T``, guaranteeing zero contribution to both forward
    values and backward gradients with respect to padded logits.
    """
    if validate:
        _validate_masked_inputs(student_logits, teacher_log_probs, mask)

    student_log_probs = _masked_log_softmax(student_logits, mask)
    teacher_logs = teacher_log_probs.detach().masked_fill(~mask, float("-inf"))
    safe_student_logs = student_log_probs.masked_fill(~mask, 0.0)
    safe_teacher_logs = teacher_logs.masked_fill(~mask, 0.0)
    teacher_probs = teacher_logs.exp()
    kl = (teacher_probs * (safe_teacher_logs - safe_student_logs)).sum(dim=1)

    finite = checks if checks is not None else FiniteChecks()
    finite.add(safe_student_logs, "student legal log probabilities must be finite")
    finite.add(safe_teacher_logs, "teacher legal log probabilities must be finite")
    finite.add(kl, "distillation KL must be finite")
    if checks is None:
        finite.validate()

    with torch.no_grad():
        cross_entropy = -(teacher_probs * safe_student_logs).sum(dim=1)
        teacher_entropy = -(teacher_probs * safe_teacher_logs).sum(dim=1)
        student_entropy = -(student_log_probs.exp() * safe_student_logs).sum(dim=1)
        # argmax picks the first maximum, matching Arena's canonical tie-break.
        student_top1 = student_logits.masked_fill(~mask, float("-inf")).argmax(dim=1)
        top1_agree = student_top1 == teacher_logs.argmax(dim=1)
    return DistillationTerms(
        kl=kl,
        cross_entropy=cross_entropy,
        teacher_entropy=teacher_entropy,
        student_entropy=student_entropy,
        top1_agreement=top1_agree,
    )


def aggregate_distill_metrics(
    batches: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Summarize overall and per-stage distillation quality metrics."""
    values, codes = zip(*batches)
    metrics = np.concatenate(values, axis=1)
    stages = np.concatenate(codes)
    names = DistillationTerms._fields

    def summary(rows: np.ndarray) -> dict[str, Any]:
        count = rows.shape[1]
        means = rows.mean(axis=1, dtype=np.float64).tolist() if count else [None] * len(names)
        return {"count": count, **dict(zip(names, means, strict=True))}

    by_stage = {
        name: summary(metrics[:, stages == index]) for index, name in enumerate(STAGE_NAMES)
    }
    return {**summary(metrics), "by_stage": by_stage}


def decode_v1_candidates(
    candidate_features: np.ndarray,
) -> tuple[CanonicalCandidate, ...]:
    """Decode Encoding v1 float32 candidate rows into canonical semantic actions."""
    if (
        not isinstance(candidate_features, np.ndarray)
        or candidate_features.ndim != 2
        or candidate_features.shape[1] != CANDIDATE_WIDTH
    ):
        raise ValueError(
            f"v1 candidate_features must have shape [C, {CANDIDATE_WIDTH}]"
        )
    decoded: list[CanonicalCandidate] = []
    for row in candidate_features:
        kind_slice = row[:ACTION_KIND_WIDTH]
        kind_indices = np.flatnonzero(kind_slice == 1.0)
        if len(kind_indices) != 1:
            raise ValueError("v1 candidate row must have exactly one action kind active")
        kind_name = ACTION_KIND_NAMES[int(kind_indices[0])]

        tile_counts = np.rint(row[_V1_TILES_START:_V1_TILES_END] * 4.0).astype(np.int64)
        tiles: list[int] = []
        for tile_id, copies in enumerate(tile_counts.tolist()):
            if copies < 0 or copies > 4:
                raise ValueError(f"invalid v1 tile parameter count {copies}")
            tiles.extend([tile_id] * copies)

        suit_slice = row[_V1_SUITS_START:_V1_SUITS_END]
        suit_indices = np.flatnonzero(suit_slice == 1.0)
        if len(suit_indices) > 1:
            raise ValueError("v1 candidate row cannot activate multiple suits")
        suit_name = _SUIT_NAMES[int(suit_indices[0])] if len(suit_indices) == 1 else None
        decoded.append((kind_name, tuple(tiles), suit_name))
    return tuple(decoded)


def decode_v2_candidates(candidates: np.ndarray) -> tuple[CanonicalCandidate, ...]:
    """Decode Encoding v2 uint8 candidate rows into canonical semantic actions."""
    if (
        not isinstance(candidates, np.ndarray)
        or candidates.ndim != 2
        or candidates.shape[1] != CANDIDATE_FEATURE_WIDTH
    ):
        raise ValueError(
            f"v2 candidates must have shape [C, {CANDIDATE_FEATURE_WIDTH}]"
        )
    decoded: list[CanonicalCandidate] = []
    for row in candidates:
        kind_id = int(row[_V2_KIND_COL])
        kind_name = _V2_KIND_ID_TO_NAME.get(kind_id)
        if kind_name not in ACTION_KIND_NAMES:
            raise ValueError(f"invalid v2 candidate action kind {kind_id}")

        tile_count = int(row[_V2_TILE_COUNT_COL])
        if not 0 <= tile_count <= MAX_ACTION_TILES:
            raise ValueError(f"invalid v2 candidate tile_count {tile_count}")
        tiles: list[int] = []
        for slot, col in enumerate(_V2_TILE_COLS):
            tile_id = int(row[col])
            if slot < tile_count:
                if not 0 <= tile_id < TILE_TOKEN_COUNT:
                    raise ValueError(f"invalid v2 candidate tile id {tile_id}")
                tiles.append(tile_id)
            elif tile_id != _V2_TILE_NA:
                raise ValueError(f"expected NA tile sentinel in slot {slot}, got {tile_id}")

        suit_id = int(row[_V2_SUIT_COL])
        if suit_id == _V2_SUIT_NA:
            suit_name = None
        else:
            suit_name = _V2_SUIT_ID_TO_NAME.get(suit_id)
            if suit_name not in _SUIT_NAMES:
                raise ValueError(f"invalid v2 candidate suit id {suit_id}")
        decoded.append((kind_name, tuple(sorted(tiles)), suit_name))
    return tuple(decoded)


def verify_paired_decision_alignment(v1_decision: Any, v2_decision: Any) -> None:
    """Explicitly verify that v1 and v2 snapshots agree on header and semantic candidates."""
    for field in ("decision_id", "actor_seat", "stage", "candidate_count"):
        left = getattr(v1_decision, field)
        right = getattr(v2_decision, field)
        if left != right:
            raise ValueError(
                f"paired decision {field} mismatch: v1={left!r}, v2={right!r}"
            )
    v1_candidates = decode_v1_candidates(v1_decision.candidate_features)
    v2_candidates = decode_v2_candidates(v2_decision.candidates)
    if v1_candidates != v2_candidates:
        raise ValueError(
            f"paired decision canonical semantic candidates mismatch at decision "
            f"{v1_decision.decision_id}: v1={v1_candidates!r}, v2={v2_candidates!r}"
        )
