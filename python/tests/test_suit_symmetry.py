"""Tests for Encoding v2 S3 suit permutation symmetry primitives."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from mahjong_bc import (
    CANDIDATE_FIELDS,
    GLOBAL_FIELDS,
    HISTORY_FIELDS,
    PLAYER_FIELDS,
    SUIT_PERMUTATIONS,
    TILE_FIELDS,
    VOCABS,
    DataError,
    encoding_v2_contract,
    pad_decision_inputs_v2,
    permute_suits_v2,
    stack_suit_permutations_v2,
    validate_decision_inputs_v2,
)
from mahjong_bc.transformer import STATIC_TOKEN_COUNT, PackedDecisionInputsV2

TRACE = (
    Path(__file__).resolve().parents[2]
    / "crates/python/tests/fixtures/v2_trace_seed_61.json"
)


@dataclass
class _Snapshot:
    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int
    encoding_version: int


@pytest.fixture(scope="module")
def trace_batch():
    trace = json.loads(TRACE.read_text(encoding="utf-8"))
    tensors = encoding_v2_contract()["tensors"]
    items = []
    for item in trace["full_snapshots"]:
        arrays = {}
        for name in ("tiles", "players", "global_features", "history", "candidates"):
            shape = tuple(-1 if n is None else n for n in tensors[name]["shape"])
            data = bytearray.fromhex(item[f"{name}_hex"])
            arrays[name] = np.frombuffer(data, dtype=np.uint8).reshape(shape)
        scores = bytes.fromhex(item["player_scores_le_i32_hex"])
        items.append(
            _Snapshot(
                **arrays,
                player_scores=np.frombuffer(scores, dtype="<i4").astype(np.int32),
                history_len=item["history_len"],
                encoding_version=trace["encoding_version"],
            )
        )
    return pad_decision_inputs_v2(items)


def _inverse_perm(perm: tuple[int, int, int]) -> tuple[int, int, int]:
    inv = [0, 0, 0]
    for old_s, new_s in enumerate(perm):
        inv[new_s] = old_s
    return (inv[0], inv[1], inv[2])


def _compose_perm(
    outer: tuple[int, int, int], inner: tuple[int, int, int]
) -> tuple[int, int, int]:
    return (outer[inner[0]], outer[inner[1]], outer[inner[2]])


def _assert_inputs_equal(left, right) -> None:
    for name in (
        "tiles",
        "players",
        "player_scores",
        "global_features",
        "history_lengths",
        "history",
        "candidates",
        "candidate_mask",
    ):
        assert torch.equal(getattr(left, name), getattr(right, name)), name


def test_identity_returns_same_object(trace_batch):
    assert permute_suits_v2(trace_batch, (0, 1, 2)) is trace_batch


@pytest.mark.parametrize("perm", SUIT_PERMUTATIONS)
def test_suit_permutation_valid_and_invertible(trace_batch, perm):
    permuted = permute_suits_v2(trace_batch, perm)
    validate_decision_inputs_v2(permuted)

    # Canonical tile_id (0..26) and suit (0..2) headers remain ordered.
    expected_tile_ids = torch.arange(27, dtype=torch.uint8).expand(
        trace_batch.batch_size, 27
    )
    expected_suits = (
        torch.arange(3, dtype=torch.uint8)
        .repeat_interleave(9)
        .expand(trace_batch.batch_size, 27)
    )
    assert torch.equal(permuted.tiles[:, :, TILE_FIELDS["tile_id"]], expected_tile_ids)
    assert torch.equal(permuted.tiles[:, :, TILE_FIELDS["suit"]], expected_suits)

    # Own hand tile counts relocate exactly to the permuted suit block.
    hand_col = TILE_FIELDS["own_hand_count"]
    for old_s, new_s in enumerate(perm):
        assert torch.equal(
            permuted.tiles[:, new_s * 9 : (new_s + 1) * 9, hand_col],
            trace_batch.tiles[:, old_s * 9 : (old_s + 1) * 9, hand_col],
        )

    # Sentinels are never remapped into real values or across sentinel types.
    for col in (GLOBAL_FIELDS["drawn_tile"], GLOBAL_FIELDS["response_tile"]):
        orig_col = trace_batch.global_features[:, col]
        perm_col = permuted.global_features[:, col]
        sentinels = orig_col >= 27
        assert torch.equal(perm_col[sentinels], orig_col[sentinels])

    missing_col = PLAYER_FIELDS["missing_suit"]
    orig_missing = trace_batch.players[:, :, missing_col]
    perm_missing = permuted.players[:, :, missing_col]
    missing_sentinels = orig_missing >= 3
    assert torch.equal(perm_missing[missing_sentinels], orig_missing[missing_sentinels])

    cand_suit_col = CANDIDATE_FIELDS["suit"]
    orig_cs = trace_batch.candidates[:, :, cand_suit_col]
    perm_cs = permuted.candidates[:, :, cand_suit_col]
    cs_sentinels = orig_cs >= 3
    assert torch.equal(perm_cs[cs_sentinels], orig_cs[cs_sentinels])

    # Padding rows remain exact padding rows.
    assert torch.equal(
        permuted.history[~trace_batch.history_mask],
        trace_batch.history[~trace_batch.history_mask],
    )
    assert torch.equal(
        permuted.candidates[~trace_batch.candidate_mask],
        trace_batch.candidates[~trace_batch.candidate_mask],
    )

    # Applying the inverse recovers the exact original tensors.
    restored = permute_suits_v2(permuted, _inverse_perm(perm))
    _assert_inputs_equal(restored, trace_batch)


def test_suit_permutation_group_composition(trace_batch):
    for outer in SUIT_PERMUTATIONS:
        for inner in SUIT_PERMUTATIONS:
            stepwise = permute_suits_v2(permute_suits_v2(trace_batch, inner), outer)
            direct = permute_suits_v2(trace_batch, _compose_perm(outer, inner))
            _assert_inputs_equal(stepwise, direct)


def test_suit_permutation_supports_packed_inputs_and_empty_slices(trace_batch):
    batch = trace_batch.batch_size
    h_counts = trace_batch.history_mask.sum(dim=1).to(torch.int32)
    c_counts = trace_batch.candidate_mask.sum(dim=1).to(torch.int32)
    packed_history = trace_batch.history[trace_batch.history_mask]
    packed_candidates = trace_batch.candidates[trace_batch.candidate_mask]
    cu_t = torch.zeros(batch + 1, dtype=torch.int32)
    cu_t[1:] = (h_counts + STATIC_TOKEN_COUNT).cumsum(0)
    cu_c = torch.zeros(batch + 1, dtype=torch.int32)
    cu_c[1:] = c_counts.cumsum(0)
    packed = PackedDecisionInputsV2(
        tiles=trace_batch.tiles,
        players=trace_batch.players,
        player_scores=trace_batch.player_scores,
        global_features=trace_batch.global_features,
        history_lengths=trace_batch.history_lengths,
        history=packed_history,
        history_pos=torch.zeros(len(packed_history), dtype=torch.int32),
        history_recency=torch.zeros(len(packed_history), dtype=torch.int32),
        max_history_len=int(h_counts.max().item()),
        cu_seqlens_t=cu_t,
        static_indices=torch.arange(batch * STATIC_TOKEN_COUNT, dtype=torch.int64),
        history_indices=torch.arange(len(packed_history), dtype=torch.int64),
        cu_seqlens_pooled=torch.arange(batch + 1, dtype=torch.int32),
        candidates=packed_candidates,
        cu_seqlens_c=cu_c,
        max_seqlen_c=int(c_counts.max().item()),
        candidate_mask=trace_batch.candidate_mask,
        candidate_slot_indices=torch.arange(len(packed_candidates), dtype=torch.int64),
    )

    perm = (2, 0, 1)
    permuted = permute_suits_v2(packed, perm)
    dense_permuted = permute_suits_v2(trace_batch, perm)
    assert torch.equal(permuted.tiles, dense_permuted.tiles)
    assert torch.equal(permuted.history, dense_permuted.history[dense_permuted.history_mask])
    assert torch.equal(
        permuted.candidates, dense_permuted.candidates[dense_permuted.candidate_mask]
    )
    restored = permute_suits_v2(permuted, _inverse_perm(perm))
    _assert_inputs_equal(restored, packed)

    # Empty history and empty candidate slices (Critic warmup) work cleanly.
    empty_packed = PackedDecisionInputsV2(
        **{
            **packed.__dict__,
            "history": packed.history[:0],
            "candidates": packed.candidates[:0],
        }
    )
    empty_perm = permute_suits_v2(empty_packed, perm)
    assert empty_perm.history.shape == (0, len(HISTORY_FIELDS))
    assert empty_perm.candidates.shape == (0, len(CANDIDATE_FIELDS))


def test_stack_suit_permutations_and_invalid_inputs(trace_batch):
    stacked = stack_suit_permutations_v2(trace_batch, SUIT_PERMUTATIONS[:3])
    validate_decision_inputs_v2(stacked)
    assert stacked.batch_size == 3 * trace_batch.batch_size
    assert torch.equal(stacked.tiles[: trace_batch.batch_size], trace_batch.tiles)

    with pytest.raises(DataError):
        permute_suits_v2(trace_batch, (0, 0, 1))
    with pytest.raises(DataError):
        permute_suits_v2(trace_batch, (0, 1))
    with pytest.raises(DataError):
        permute_suits_v2(trace_batch, (True, 0, 2))
    with pytest.raises(DataError):
        stack_suit_permutations_v2(trace_batch, ())

    # Ensure VOCABS sentinel assumptions used by LUTs match contract.
    assert VOCABS["suit"].real_count == 3
    assert VOCABS["tile"].real_count == 27
