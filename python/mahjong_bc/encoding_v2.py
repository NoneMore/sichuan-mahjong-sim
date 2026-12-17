"""Batch structured decisions using the Rust-exported Encoding v2 contract."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Any, TypeVar

import numpy as np
import torch
from torch import Tensor

from .errors import DataError


@dataclass(frozen=True)
class VocabSpec:
    """Immutable discrete vocabulary definition sourced from Rust."""

    name: str
    size: int
    real_count: int
    not_applicable: int | None
    unknown: int | None
    padding: int | None
    values: Mapping[str, int]


_RAW_CONTRACT = json.loads(
    resources.files(__package__)
    .joinpath("_encoding_v2_contract.json")
    .read_text(encoding="utf-8")
)


def encoding_v2_contract() -> dict[str, Any]:
    """Return a fresh copy of the frozen Encoding v2 tensor contract."""

    return copy.deepcopy(_RAW_CONTRACT)


TENSOR_V2_CONTRACT_VERSION: int = int(_RAW_CONTRACT["contract_version"])
ENCODING_V2_VERSION: int = int(_RAW_CONTRACT["encoding_version"])

_COUNTS = _RAW_CONTRACT["counts"]
TILE_TOKEN_COUNT: int = int(_COUNTS["tile_tokens"])
PLAYER_TOKEN_COUNT: int = int(_COUNTS["player_tokens"])
MELD_SLOT_COUNT: int = int(_COUNTS["meld_slots"])
MAX_ACTION_TILES: int = int(_COUNTS["max_action_tiles"])
RANK_COUNT: int = int(_COUNTS["ranks"])
MAX_TILE_COPIES: int = int(_COUNTS["max_tile_copies"])
MAX_CONCEALED_TILES: int = int(_COUNTS["max_concealed_tiles"])
MAX_WALL_TILES: int = int(_COUNTS["max_wall_tiles"])
MAX_DISCARDS: int = int(_COUNTS["max_discards"])

_TENSORS = _RAW_CONTRACT["tensors"]
TILE_FEATURE_WIDTH: int = int(_TENSORS["tiles"]["shape"][1])
PLAYER_FEATURE_WIDTH: int = int(_TENSORS["players"]["shape"][1])
GLOBAL_FEATURE_WIDTH: int = int(_TENSORS["global_features"]["shape"][0])
HISTORY_FEATURE_WIDTH: int = int(_TENSORS["history"]["shape"][1])
CANDIDATE_FEATURE_WIDTH: int = int(_TENSORS["candidates"]["shape"][1])

TILE_FIELD_NAMES: tuple[str, ...] = tuple(_TENSORS["tiles"]["fields"])
PLAYER_FIELD_NAMES: tuple[str, ...] = tuple(_TENSORS["players"]["fields"])
GLOBAL_FIELD_NAMES: tuple[str, ...] = tuple(_TENSORS["global_features"]["fields"])
HISTORY_FIELD_NAMES: tuple[str, ...] = tuple(_TENSORS["history"]["fields"])
CANDIDATE_FIELD_NAMES: tuple[str, ...] = tuple(_TENSORS["candidates"]["fields"])


def _columns(names: tuple[str, ...]) -> Mapping[str, int]:
    return MappingProxyType({name: idx for idx, name in enumerate(names)})


TILE_FIELDS = _columns(TILE_FIELD_NAMES)
PLAYER_FIELDS = _columns(PLAYER_FIELD_NAMES)
GLOBAL_FIELDS = _columns(GLOBAL_FIELD_NAMES)
HISTORY_FIELDS = _columns(HISTORY_FIELD_NAMES)
CANDIDATE_FIELDS = _columns(CANDIDATE_FIELD_NAMES)

HISTORY_PADDING_ROW: tuple[int, ...] = tuple(_TENSORS["history"]["padding_row"])
CANDIDATE_PADDING_ROW: tuple[int, ...] = tuple(_TENSORS["candidates"]["padding_row"])

VOCABS: Mapping[str, VocabSpec] = MappingProxyType(
    {
        name: VocabSpec(
            name=name, **(spec | {"values": MappingProxyType(spec["values"])})
        )
        for name, spec in _RAW_CONTRACT["vocabularies"].items()
    }
)

HISTORY_UNAVAILABLE_ID: int = VOCABS["history_availability"].values["unavailable"]

_HISTORY_PADDING_TENSOR = torch.tensor(HISTORY_PADDING_ROW, dtype=torch.uint8)
_CANDIDATE_PADDING_TENSOR = torch.tensor(CANDIDATE_PADDING_ROW, dtype=torch.uint8)


@dataclass(frozen=True)
class DecisionInputsV2:
    """Batched v2 tensors with True for valid history events and candidates.

    history_lengths counts all events before windowing, not padding capacity.
    """

    tiles: Tensor
    players: Tensor
    player_scores: Tensor
    global_features: Tensor
    history_lengths: Tensor
    history: Tensor
    history_mask: Tensor
    candidates: Tensor
    candidate_mask: Tensor

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    @property
    def batch_size(self) -> int:
        return int(self.tiles.shape[0])

    @property
    def history_capacity(self) -> int:
        return int(self.history.shape[1])

    @property
    def candidate_count(self) -> int:
        return int(self.candidates.shape[1])

    @property
    def mask(self) -> Tensor:
        """Alias for ``candidate_mask`` matching v1 ``DecisionInputs.mask``."""

        return self.candidate_mask

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> DecisionInputsV2:
        return DecisionInputsV2(
            **{
                f.name: getattr(self, f.name).to(device, non_blocking=non_blocking)
                for f in fields(self)
            }
        )

    def index_select(self, indices: Tensor) -> DecisionInputsV2:
        return DecisionInputsV2(
            **{
                f.name: getattr(self, f.name).index_select(0, indices)
                for f in fields(self)
            }
        )


def _check_layout(name: str, tensor: Tensor, batch: int | None = None) -> None:
    spec = _TENSORS["history_len" if name == "history_lengths" else name]
    dtype = getattr(torch, spec["dtype"])
    if not isinstance(tensor, Tensor) or tensor.dtype != dtype:
        raise DataError(f"{name} must be a tensor of dtype {dtype}")
    shape = tuple(spec["shape"])
    if batch is not None:
        shape = (batch, *shape)
    if tensor.ndim != len(shape) or any(
        size is not None and size != actual for size, actual in zip(shape, tensor.shape)
    ):
        raise DataError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")


def _check_history(global_features: Tensor, lengths: Tensor, counts: Tensor) -> None:
    public = global_features[:, GLOBAL_FIELDS["history_availability"]]
    draws = global_features[:, GLOBAL_FIELDS["own_draws_availability"]]
    invalid = (public >= VOCABS["history_availability"].size) | (
        draws >= VOCABS["history_availability"].size
    )
    unavailable = (public == HISTORY_UNAVAILABLE_ID) & (lengths != 0)
    too_short = lengths < counts
    if (invalid | unavailable | too_short).any():
        if invalid.any():
            raise DataError("invalid history_availability or own_draws_availability")
        if unavailable.any():
            raise DataError("Unavailable history cannot carry a nonzero history_len")
        raise DataError(
            "history_len cannot be smaller than the number of history events"
        )


def validate_decision_inputs_v2(
    inputs: DecisionInputsV2, *, check_values: bool = True
) -> None:
    """Validate the batched contract, including manually constructed batches.

    Set ``check_values=False`` on hot paths whose tensors were already
    validated on CPU before device transfer so no data-dependent device
    synchronization occurs during forward execution.
    """

    if not isinstance(inputs, DecisionInputsV2):
        raise DataError("inputs must be a DecisionInputsV2 instance")
    if (
        not isinstance(inputs.tiles, Tensor)
        or not inputs.tiles.ndim
        or not inputs.batch_size
    ):
        raise DataError("DecisionInputsV2 requires a nonempty batch of tiles")
    for field in fields(inputs):
        tensor = getattr(inputs, field.name)
        _check_layout(field.name, tensor, inputs.batch_size)
        if tensor.device != inputs.tiles.device:
            raise DataError(f"{field.name} must be on the same device as tiles")
    if inputs.history_mask.shape != inputs.history.shape[:2]:
        raise DataError(
            "history_mask must match the history batch and event dimensions"
        )
    if inputs.candidate_mask.shape != inputs.candidates.shape[:2]:
        raise DataError(
            "candidate_mask must match the candidate batch and count dimensions"
        )
    if check_values:
        if not inputs.candidate_mask.any(dim=1).all():
            raise DataError("every decision must have at least one valid candidate")
        _check_history(
            inputs.global_features, inputs.history_lengths, inputs.history_mask.sum(1)
        )


def _decision_tensor(decision: object, name: str) -> Tensor:
    try:
        value = getattr(decision, name)
    except AttributeError as exc:
        raise DataError(f"a v2 decision must expose {name}") from exc
    if isinstance(value, Tensor):
        tensor = value.detach().cpu()
    else:
        array = np.asarray(value)
        if array.dtype != np.dtype(_TENSORS[name]["dtype"]):
            raise DataError(
                f"{name} must have dtype {_TENSORS[name]['dtype']}, got {array.dtype}"
            )
        contiguous = np.ascontiguousarray(array)
        if not contiguous.flags.writeable:
            contiguous = contiguous.copy()
        tensor = torch.from_numpy(contiguous)
    _check_layout(name, tensor)
    return tensor


def _pad_rows(
    rows: list[Tensor], padding: Tensor, *, min_width: int = 0
) -> tuple[Tensor, Tensor]:
    width = max(min_width, max(len(row) for row in rows))
    padded = padding.expand(len(rows), width, -1).clone()
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, row in enumerate(rows):
        padded[i, : len(row)] = row
        mask[i, : len(row)] = True
    return padded, mask


def _require_optional_capacity(
    value: int | None, name: str, *, minimum: int
) -> int:
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise DataError(f"{name} must be an integer >= {minimum} or None")
    return value


def pad_decision_inputs_v2(
    decisions: Sequence[object],
    *,
    max_history_len: int | None = None,
    history_capacity: int | None = None,
    candidate_capacity: int | None = None,
) -> DecisionInputsV2:
    """Pad legal candidates and the most recent history window with canonical rows."""

    if not decisions:
        raise DataError("cannot pad an empty batch of decisions")
    if max_history_len is not None and (
        not isinstance(max_history_len, int)
        or isinstance(max_history_len, bool)
        or max_history_len < 0
    ):
        raise DataError("max_history_len must be a nonnegative integer or None")
    min_history = _require_optional_capacity(
        history_capacity, "history_capacity", minimum=0
    )
    min_candidates = _require_optional_capacity(
        candidate_capacity, "candidate_capacity", minimum=1
    )

    histories = []
    candidates = []
    lengths = []
    for decision in decisions:
        version = getattr(decision, "encoding_version", ENCODING_V2_VERSION)
        if version != ENCODING_V2_VERSION:
            raise DataError(
                f"expected Encoding v{ENCODING_V2_VERSION}, got {version!r}"
            )
        history = _decision_tensor(decision, "history")
        actions = _decision_tensor(decision, "candidates")
        if not len(actions):
            raise DataError("a decision must have at least one candidate")
        length = getattr(decision, "history_len", None)
        if length is None:
            length = len(history)
        if (
            not isinstance(length, (int, np.integer))
            or isinstance(length, bool)
            or not (0 <= int(length) <= np.iinfo(np.int32).max)
        ):
            raise DataError(f"history_len must be a nonnegative int32, got {length!r}")
        histories.append(history)
        candidates.append(actions)
        lengths.append(int(length))

    def stack(name: str) -> Tensor:
        return torch.stack([_decision_tensor(d, name) for d in decisions])

    # Check original rows before truncation: a short window must not hide bad input.
    global_features = stack("global_features")
    history_lengths = torch.tensor(lengths, dtype=torch.int32)
    _check_history(
        global_features, history_lengths, torch.tensor([len(h) for h in histories])
    )
    if max_history_len is not None:
        histories = [h[max(0, len(h) - max_history_len) :] for h in histories]
    history, history_mask = _pad_rows(
        histories, _HISTORY_PADDING_TENSOR, min_width=min_history
    )
    actions, candidate_mask = _pad_rows(
        candidates, _CANDIDATE_PADDING_TENSOR, min_width=min_candidates
    )
    return DecisionInputsV2(
        tiles=stack("tiles"),
        players=stack("players"),
        player_scores=stack("player_scores"),
        global_features=global_features,
        history_lengths=history_lengths,
        history=history,
        history_mask=history_mask,
        candidates=actions,
        candidate_mask=candidate_mask,
    )


# ---------------------------------------------------------------------------
# Suit permutation symmetry (S3 over Wan / Tong / Tiao)

SUIT_PERMUTATIONS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (0, 2, 1),
    (2, 1, 0),
    (1, 0, 2),
)
SUIT_TTA_MODES: tuple[int, ...] = (1, 3, 6)
SUIT_TTA_PERMUTATIONS: Mapping[int, tuple[tuple[int, int, int], ...]] = MappingProxyType(
    {
        1: SUIT_PERMUTATIONS[:1],
        3: SUIT_PERMUTATIONS[:3],
        6: SUIT_PERMUTATIONS,
    }
)

_TILE_ID_COL = TILE_FIELDS["tile_id"]
_TILE_SUIT_COL = TILE_FIELDS["suit"]
_PLAYER_SUIT_COL = PLAYER_FIELDS["missing_suit"]
_PLAYER_TILE_COLS = tuple(
    PLAYER_FIELDS[f"meld_{i}_tile"] for i in range(MELD_SLOT_COUNT)
)
_GLOBAL_TILE_COLS = (
    GLOBAL_FIELDS["drawn_tile"],
    GLOBAL_FIELDS["response_tile"],
    *(GLOBAL_FIELDS[f"own_exchange_given_{i}"] for i in range(MAX_ACTION_TILES)),
    *(GLOBAL_FIELDS[f"own_exchange_received_{i}"] for i in range(MAX_ACTION_TILES)),
)
_HISTORY_TILE_COLS = (
    HISTORY_FIELDS["tile"],
    *(HISTORY_FIELDS[f"exchange_given_{i}"] for i in range(MAX_ACTION_TILES)),
    *(HISTORY_FIELDS[f"exchange_received_{i}"] for i in range(MAX_ACTION_TILES)),
)
_HISTORY_SUIT_COLS = tuple(
    HISTORY_FIELDS[f"missing_suit_seat_{i}"] for i in range(PLAYER_TOKEN_COUNT)
)
_CANDIDATE_TILE_COLS = tuple(
    CANDIDATE_FIELDS[f"tile_{i}"] for i in range(MAX_ACTION_TILES)
)
_CANDIDATE_SUIT_COL = CANDIDATE_FIELDS["suit"]

_InputsV2T = TypeVar("_InputsV2T")


def _normalize_suit_perm(perm: Sequence[int]) -> tuple[int, int, int]:
    if isinstance(perm, (str, bytes)) or len(perm) != 3:
        raise DataError(f"suit permutation must be a permutation of (0, 1, 2), got {perm!r}")
    items = tuple(perm)
    if any(type(x) is not int for x in items) or sorted(items) != [0, 1, 2]:
        raise DataError(f"suit permutation must be a permutation of (0, 1, 2), got {perm!r}")
    return (items[0], items[1], items[2])


@lru_cache(maxsize=64)
def _cached_suit_tables(
    device_str: str, perm: tuple[int, int, int]
) -> tuple[Tensor, Tensor, Tensor]:
    device = torch.device(device_str)
    suit_vocab = VOCABS["suit"].size
    tile_vocab = VOCABS["tile"].size

    suit_lut = list(range(suit_vocab))
    for old_s, new_s in enumerate(perm):
        suit_lut[old_s] = new_s

    tile_lut = list(range(tile_vocab))
    inv_perm = [0, 0, 0]
    for old_s, new_s in enumerate(perm):
        inv_perm[new_s] = old_s
        for rank in range(RANK_COUNT):
            tile_lut[old_s * RANK_COUNT + rank] = new_s * RANK_COUNT + rank

    inv_tile_idx = [
        inv_perm[new_s] * RANK_COUNT + rank
        for new_s in range(3)
        for rank in range(RANK_COUNT)
    ]
    return (
        torch.tensor(suit_lut, dtype=torch.uint8, device=device),
        torch.tensor(tile_lut, dtype=torch.uint8, device=device),
        torch.tensor(inv_tile_idx, dtype=torch.int64, device=device),
    )


def suit_permutation_tables(
    perm: Sequence[int], device: torch.device | str
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(suit_lut, tile_lut, inv_tile_idx)`` on ``device`` for ``perm``.

    ``perm[old_suit] == new_suit`` maps real suits ``0..2`` while preserving all
    sentinel codes (``NotApplicable``, ``Unknown``, ``Padding``).
    """

    normalized = _normalize_suit_perm(perm)
    return _cached_suit_tables(str(torch.device(device)), normalized)


def permute_suits_v2(inputs: _InputsV2T, perm: Sequence[int]) -> _InputsV2T:
    """Apply an exact S3 suit permutation to ``DecisionInputsV2`` or ``PackedDecisionInputsV2``.

    Candidate row slots are preserved in place so candidate indices and
    per-candidate log-probabilities stay aligned with the unpermuted decision.
    """

    normalized = _normalize_suit_perm(perm)
    if normalized == (0, 1, 2):
        return inputs

    device = inputs.tiles.device
    suit_lut, tile_lut, inv_tile_idx = _cached_suit_tables(str(device), normalized)

    tiles = inputs.tiles.index_select(1, inv_tile_idx)
    tiles[:, :, _TILE_ID_COL] = tile_lut[tiles[:, :, _TILE_ID_COL].long()]
    tiles[:, :, _TILE_SUIT_COL] = suit_lut[tiles[:, :, _TILE_SUIT_COL].long()]

    players = inputs.players.clone()
    players[:, :, _PLAYER_SUIT_COL] = suit_lut[players[:, :, _PLAYER_SUIT_COL].long()]
    players[:, :, _PLAYER_TILE_COLS] = tile_lut[players[:, :, _PLAYER_TILE_COLS].long()]

    global_features = inputs.global_features.clone()
    global_features[:, _GLOBAL_TILE_COLS] = tile_lut[
        global_features[:, _GLOBAL_TILE_COLS].long()
    ]

    history = inputs.history.clone()
    if history.numel():
        history[..., _HISTORY_TILE_COLS] = tile_lut[
            history[..., _HISTORY_TILE_COLS].long()
        ]
        history[..., _HISTORY_SUIT_COLS] = suit_lut[
            history[..., _HISTORY_SUIT_COLS].long()
        ]

    candidates = inputs.candidates.clone()
    if candidates.numel():
        candidates[..., _CANDIDATE_TILE_COLS] = tile_lut[
            candidates[..., _CANDIDATE_TILE_COLS].long()
        ]
        candidates[..., _CANDIDATE_SUIT_COL] = suit_lut[
            candidates[..., _CANDIDATE_SUIT_COL].long()
        ]

    return replace(
        inputs,
        tiles=tiles,
        players=players,
        global_features=global_features,
        history=history,
        candidates=candidates,
    )


def stack_suit_permutations_v2(
    inputs: DecisionInputsV2, perms: Sequence[Sequence[int]]
) -> DecisionInputsV2:
    """Concatenate suit-permuted copies of ``inputs`` along batch dimension 0."""

    if not perms:
        raise DataError("perms must be nonempty")
    views = [permute_suits_v2(inputs, perm) for perm in perms]
    if len(views) == 1:
        return views[0]
    return DecisionInputsV2(
        **{
            f.name: torch.cat([getattr(view, f.name) for view in views], dim=0)
            for f in fields(inputs)
        }
    )
