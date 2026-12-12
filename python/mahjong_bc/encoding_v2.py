"""Single-source-of-truth Encoding v2 tensor contract and batching helpers.

All discrete vocabularies, sentinel IDs, tensor shapes, dtypes, field orders,
and canonical padding rows are loaded directly from the Rust-verified contract
artifact ``_encoding_v2_contract.json`` so Rust and Python never maintain
separate discrete ID tables.

Missing and partial history boundaries
--------------------------------------
- **Full history**: ``history_availability == Present`` and
  ``own_draws_availability == Present`` with ``history_lengths == valid_events``.
- **Empty present history**: ``history_availability == Present`` and
  ``valid_events == 0`` (for example, opening exchange).
- **Unavailable (missing) history**: ``history_availability == Unavailable``.
  Must carry zero valid history events and ``history_lengths == 0``.
- **Partial history**: either public history without private draw identities
  (``history_availability == Present``, ``own_draws_availability == Unavailable``),
  or a downstream recent-event window where ``history_availability == Present``
  and ``history_lengths >= valid_events``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Any, Mapping, Sequence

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


def _load_contract() -> dict[str, Any]:
    raw = (
        resources.files(__package__)
        .joinpath("_encoding_v2_contract.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(raw)


_RAW_CONTRACT: dict[str, Any] = _load_contract()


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

TILE_FIELDS: Mapping[str, int] = MappingProxyType(
    {name: idx for idx, name in enumerate(TILE_FIELD_NAMES)}
)
PLAYER_FIELDS: Mapping[str, int] = MappingProxyType(
    {name: idx for idx, name in enumerate(PLAYER_FIELD_NAMES)}
)
GLOBAL_FIELDS: Mapping[str, int] = MappingProxyType(
    {name: idx for idx, name in enumerate(GLOBAL_FIELD_NAMES)}
)
HISTORY_FIELDS: Mapping[str, int] = MappingProxyType(
    {name: idx for idx, name in enumerate(HISTORY_FIELD_NAMES)}
)
CANDIDATE_FIELDS: Mapping[str, int] = MappingProxyType(
    {name: idx for idx, name in enumerate(CANDIDATE_FIELD_NAMES)}
)

HISTORY_PADDING_ROW: tuple[int, ...] = tuple(_TENSORS["history"]["padding_row"])
CANDIDATE_PADDING_ROW: tuple[int, ...] = tuple(_TENSORS["candidates"]["padding_row"])

VOCABS: Mapping[str, VocabSpec] = MappingProxyType(
    {
        name: VocabSpec(
            name=name,
            size=int(spec["size"]),
            real_count=int(spec["real_count"]),
            not_applicable=(
                None if spec["not_applicable"] is None else int(spec["not_applicable"])
            ),
            unknown=None if spec["unknown"] is None else int(spec["unknown"]),
            padding=None if spec["padding"] is None else int(spec["padding"]),
            values=MappingProxyType(
                {k: int(v) for k, v in spec["values"].items()}
            ),
        )
        for name, spec in _RAW_CONTRACT["vocabularies"].items()
    }
)

HISTORY_UNAVAILABLE_ID: int = VOCABS["history_availability"].values["unavailable"]
HISTORY_PRESENT_ID: int = VOCABS["history_availability"].values["present"]

_HISTORY_PADDING_TENSOR = torch.tensor(HISTORY_PADDING_ROW, dtype=torch.uint8)
_CANDIDATE_PADDING_TENSOR = torch.tensor(CANDIDATE_PADDING_ROW, dtype=torch.uint8)


@dataclass(frozen=True)
class DecisionInputsV2:
    """Batched, padded Encoding v2 structured integer inputs.

    Shapes and dtypes follow :func:`encoding_v2_contract`:
    - ``tiles``: ``uint8[B, 27, 27]``
    - ``players``: ``uint8[B, 4, 21]``
    - ``player_scores``: ``int32[B, 4]``
    - ``global_features``: ``uint8[B, 20]``
    - ``history_lengths``: ``int32[B]``
    - ``history``: ``uint8[B, H, 20]``
    - ``history_mask``: ``bool[B, H]`` (``True`` = valid event)
    - ``candidates``: ``uint8[B, C, 6]``
    - ``candidate_mask``: ``bool[B, C]`` (``True`` = valid candidate)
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
        target = torch.device(device)
        return DecisionInputsV2(
            tiles=self.tiles.to(target, non_blocking=non_blocking),
            players=self.players.to(target, non_blocking=non_blocking),
            player_scores=self.player_scores.to(target, non_blocking=non_blocking),
            global_features=self.global_features.to(target, non_blocking=non_blocking),
            history_lengths=self.history_lengths.to(target, non_blocking=non_blocking),
            history=self.history.to(target, non_blocking=non_blocking),
            history_mask=self.history_mask.to(target, non_blocking=non_blocking),
            candidates=self.candidates.to(target, non_blocking=non_blocking),
            candidate_mask=self.candidate_mask.to(target, non_blocking=non_blocking),
        )

    def index_select(self, indices: Tensor) -> DecisionInputsV2:
        """Select a subset of batch rows along dimension 0."""

        return DecisionInputsV2(
            tiles=self.tiles.index_select(0, indices),
            players=self.players.index_select(0, indices),
            player_scores=self.player_scores.index_select(0, indices),
            global_features=self.global_features.index_select(0, indices),
            history_lengths=self.history_lengths.index_select(0, indices),
            history=self.history.index_select(0, indices),
            history_mask=self.history_mask.index_select(0, indices),
            candidates=self.candidates.index_select(0, indices),
            candidate_mask=self.candidate_mask.index_select(0, indices),
        )


def validate_decision_inputs_v2(inputs: DecisionInputsV2) -> None:
    """Validate dtypes, shapes, devices, masks, and history boundaries."""

    if not isinstance(inputs, DecisionInputsV2):
        raise DataError("inputs must be a DecisionInputsV2 instance")

    fields = (
        ("tiles", inputs.tiles, torch.uint8, 3),
        ("players", inputs.players, torch.uint8, 3),
        ("player_scores", inputs.player_scores, torch.int32, 2),
        ("global_features", inputs.global_features, torch.uint8, 2),
        ("history_lengths", inputs.history_lengths, torch.int32, 1),
        ("history", inputs.history, torch.uint8, 3),
        ("history_mask", inputs.history_mask, torch.bool, 2),
        ("candidates", inputs.candidates, torch.uint8, 3),
        ("candidate_mask", inputs.candidate_mask, torch.bool, 2),
    )
    device = inputs.tiles.device if isinstance(inputs.tiles, Tensor) else None
    for name, tensor, expected_dtype, expected_ndim in fields:
        if not isinstance(tensor, Tensor):
            raise DataError(f"{name} must be a torch tensor")
        if tensor.dtype != expected_dtype:
            raise DataError(f"{name} must have dtype {expected_dtype}, got {tensor.dtype}")
        if tensor.ndim != expected_ndim:
            raise DataError(
                f"{name} must have {expected_ndim} dimensions, got {tuple(tensor.shape)}"
            )
        if tensor.device != device:
            raise DataError(
                f"all DecisionInputsV2 tensors must be on the same device; "
                f"{name} is on {tensor.device}, expected {device}"
            )

    batch = inputs.tiles.shape[0]
    if batch < 1:
        raise DataError("DecisionInputsV2 batch size must be at least 1")
    if inputs.tiles.shape != (batch, TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH):
        raise DataError(
            f"tiles must have shape ({batch}, {TILE_TOKEN_COUNT}, {TILE_FEATURE_WIDTH}), "
            f"got {tuple(inputs.tiles.shape)}"
        )
    if inputs.players.shape != (batch, PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH):
        raise DataError(
            f"players must have shape ({batch}, {PLAYER_TOKEN_COUNT}, {PLAYER_FEATURE_WIDTH}), "
            f"got {tuple(inputs.players.shape)}"
        )
    if inputs.player_scores.shape != (batch, PLAYER_TOKEN_COUNT):
        raise DataError(
            f"player_scores must have shape ({batch}, {PLAYER_TOKEN_COUNT}), "
            f"got {tuple(inputs.player_scores.shape)}"
        )
    if inputs.global_features.shape != (batch, GLOBAL_FEATURE_WIDTH):
        raise DataError(
            f"global_features must have shape ({batch}, {GLOBAL_FEATURE_WIDTH}), "
            f"got {tuple(inputs.global_features.shape)}"
        )
    if inputs.history_lengths.shape != (batch,):
        raise DataError(
            f"history_lengths must have shape ({batch},), "
            f"got {tuple(inputs.history_lengths.shape)}"
        )
    if inputs.history.shape[0] != batch or inputs.history.shape[2] != HISTORY_FEATURE_WIDTH:
        raise DataError(
            f"history must have shape ({batch}, H, {HISTORY_FEATURE_WIDTH}), "
            f"got {tuple(inputs.history.shape)}"
        )
    if inputs.history_mask.shape != inputs.history.shape[:2]:
        raise DataError(
            f"history_mask must have shape {tuple(inputs.history.shape[:2])}, "
            f"got {tuple(inputs.history_mask.shape)}"
        )
    if (
        inputs.candidates.shape[0] != batch
        or inputs.candidates.shape[2] != CANDIDATE_FEATURE_WIDTH
    ):
        raise DataError(
            f"candidates must have shape ({batch}, C, {CANDIDATE_FEATURE_WIDTH}), "
            f"got {tuple(inputs.candidates.shape)}"
        )
    if inputs.candidates.shape[1] < 1:
        raise DataError("each batch must have at least one candidate column")
    if inputs.candidate_mask.shape != inputs.candidates.shape[:2]:
        raise DataError(
            f"candidate_mask must have shape {tuple(inputs.candidates.shape[:2])}, "
            f"got {tuple(inputs.candidate_mask.shape)}"
        )
    if not bool(inputs.candidate_mask.any(dim=1).all()):
        raise DataError("every decision must have at least one valid candidate")

    valid_history = inputs.history_mask.sum(dim=1).to(dtype=torch.int32)
    if bool((inputs.history_lengths < 0).any()):
        raise DataError("history_lengths must be nonnegative")
    if bool((inputs.history_lengths < valid_history).any()):
        raise DataError("history_lengths cannot be smaller than valid history events")

    hist_avail = inputs.global_features[:, GLOBAL_FIELDS["history_availability"]]
    invalid_avail = (hist_avail != HISTORY_UNAVAILABLE_ID) & (
        hist_avail != HISTORY_PRESENT_ID
    )
    if bool(invalid_avail.any()):
        raise DataError("history_availability must be Unavailable (0) or Present (1)")
    unavailable = hist_avail == HISTORY_UNAVAILABLE_ID
    if bool((unavailable & ((valid_history != 0) | (inputs.history_lengths != 0))).any()):
        raise DataError(
            "history_availability=Unavailable cannot carry history events or nonzero history_len"
        )


def _as_typed_tensor(value: object, dtype: torch.dtype, name: str) -> Tensor:
    if isinstance(value, Tensor):
        if value.dtype != dtype:
            raise DataError(f"{name} must have dtype {dtype}, got {value.dtype}")
        return value.detach().to(device="cpu")
    array = np.asarray(value)
    expected_np = np.uint8 if dtype == torch.uint8 else np.int32
    if array.dtype != expected_np:
        raise DataError(
            f"{name} must have dtype {expected_np.__name__}, got {array.dtype}"
        )
    return torch.from_numpy(np.ascontiguousarray(array))


def _extract_v2_decision(
    decision: object,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, Tensor, Tensor]:
    version = getattr(decision, "encoding_version", ENCODING_V2_VERSION)
    if version != ENCODING_V2_VERSION:
        raise DataError(
            f"expected Encoding v{ENCODING_V2_VERSION} decision, got encoding_version={version!r}"
        )
    try:
        tiles_raw = decision.tiles  # type: ignore[attr-defined]
        players_raw = decision.players  # type: ignore[attr-defined]
        scores_raw = decision.player_scores  # type: ignore[attr-defined]
        global_raw = decision.global_features  # type: ignore[attr-defined]
        history_raw = decision.history  # type: ignore[attr-defined]
        candidates_raw = decision.candidates  # type: ignore[attr-defined]
    except AttributeError as exc:
        raise DataError(
            "a v2 decision must expose tiles, players, player_scores, "
            "global_features, history, and candidates arrays"
        ) from exc

    tiles = _as_typed_tensor(tiles_raw, torch.uint8, "tiles")
    players = _as_typed_tensor(players_raw, torch.uint8, "players")
    player_scores = _as_typed_tensor(scores_raw, torch.int32, "player_scores")
    global_features = _as_typed_tensor(global_raw, torch.uint8, "global_features")
    history = _as_typed_tensor(history_raw, torch.uint8, "history")
    candidates = _as_typed_tensor(candidates_raw, torch.uint8, "candidates")

    if tiles.shape != (TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH):
        raise DataError(
            f"tiles must have shape ({TILE_TOKEN_COUNT}, {TILE_FEATURE_WIDTH}), "
            f"got {tuple(tiles.shape)}"
        )
    if players.shape != (PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH):
        raise DataError(
            f"players must have shape ({PLAYER_TOKEN_COUNT}, {PLAYER_FEATURE_WIDTH}), "
            f"got {tuple(players.shape)}"
        )
    if player_scores.shape != (PLAYER_TOKEN_COUNT,):
        raise DataError(
            f"player_scores must have shape ({PLAYER_TOKEN_COUNT},), "
            f"got {tuple(player_scores.shape)}"
        )
    if global_features.shape != (GLOBAL_FEATURE_WIDTH,):
        raise DataError(
            f"global_features must have shape ({GLOBAL_FEATURE_WIDTH},), "
            f"got {tuple(global_features.shape)}"
        )
    if history.ndim != 2 or history.shape[1] != HISTORY_FEATURE_WIDTH:
        raise DataError(
            f"history must have shape [H, {HISTORY_FEATURE_WIDTH}], "
            f"got {tuple(history.shape)}"
        )
    if candidates.ndim != 2 or candidates.shape[1] != CANDIDATE_FEATURE_WIDTH:
        raise DataError(
            f"candidates must have shape [C, {CANDIDATE_FEATURE_WIDTH}], "
            f"got {tuple(candidates.shape)}"
        )
    if candidates.shape[0] < 1:
        raise DataError("a decision must have at least one candidate")

    raw_len = getattr(decision, "history_len", None)
    if raw_len is None:
        history_len = int(history.shape[0])
    else:
        if not isinstance(raw_len, (int, np.integer)) or isinstance(raw_len, bool):
            raise DataError(f"history_len must be an integer, got {raw_len!r}")
        history_len = int(raw_len)
        if history_len < int(history.shape[0]):
            raise DataError(
                f"history_len ({history_len}) cannot be smaller than history rows ({history.shape[0]})"
            )

    hist_avail = int(global_features[GLOBAL_FIELDS["history_availability"]].item())
    if hist_avail not in (HISTORY_UNAVAILABLE_ID, HISTORY_PRESENT_ID):
        raise DataError(f"invalid history_availability code {hist_avail}")
    if hist_avail == HISTORY_UNAVAILABLE_ID and (history.shape[0] != 0 or history_len != 0):
        raise DataError(
            "history_availability=Unavailable cannot carry history events or nonzero history_len"
        )

    return (
        tiles,
        players,
        player_scores,
        global_features,
        history_len,
        history,
        candidates,
    )


def pad_decision_inputs_v2(
    decisions: Sequence[object],
    *,
    max_history_len: int | None = None,
) -> DecisionInputsV2:
    """Batch and pad Encoding v2 decisions with canonical contract padding rows.

    When ``max_history_len`` is provided, longer histories are truncated to their
    most recent ``max_history_len`` events while retaining the original
    ``history_lengths`` count.
    """

    if not decisions:
        raise DataError("cannot pad an empty batch of decisions")
    if max_history_len is not None:
        if (
            not isinstance(max_history_len, int)
            or isinstance(max_history_len, bool)
            or max_history_len < 0
        ):
            raise DataError("max_history_len must be a nonnegative integer or None")

    extracted = [_extract_v2_decision(decision) for decision in decisions]
    batch = len(extracted)

    trimmed_histories: list[Tensor] = []
    for _, _, _, _, _, history, _ in extracted:
        if max_history_len is not None and history.shape[0] > max_history_len:
            trimmed_histories.append(
                history[-max_history_len:] if max_history_len > 0 else history[:0]
            )
        else:
            trimmed_histories.append(history)

    max_hist = max(int(h.shape[0]) for h in trimmed_histories)
    max_cands = max(int(item[6].shape[0]) for item in extracted)

    tiles = torch.empty((batch, TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH), dtype=torch.uint8)
    players = torch.empty(
        (batch, PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH), dtype=torch.uint8
    )
    player_scores = torch.empty((batch, PLAYER_TOKEN_COUNT), dtype=torch.int32)
    global_features = torch.empty((batch, GLOBAL_FEATURE_WIDTH), dtype=torch.uint8)
    history_lengths = torch.empty((batch,), dtype=torch.int32)

    history_buf = _HISTORY_PADDING_TENSOR.view(1, 1, HISTORY_FEATURE_WIDTH).expand(
        batch, max_hist, HISTORY_FEATURE_WIDTH
    ).clone()
    history_mask = torch.zeros((batch, max_hist), dtype=torch.bool)

    candidates_buf = _CANDIDATE_PADDING_TENSOR.view(1, 1, CANDIDATE_FEATURE_WIDTH).expand(
        batch, max_cands, CANDIDATE_FEATURE_WIDTH
    ).clone()
    candidate_mask = torch.zeros((batch, max_cands), dtype=torch.bool)

    for row, (
        (t, p, s, g, h_len, _, c),
        h_trimmed,
    ) in enumerate(zip(extracted, trimmed_histories, strict=True)):
        tiles[row].copy_(t)
        players[row].copy_(p)
        player_scores[row].copy_(s)
        global_features[row].copy_(g)
        history_lengths[row] = h_len
        h_count = int(h_trimmed.shape[0])
        if h_count > 0:
            history_buf[row, :h_count].copy_(h_trimmed)
            history_mask[row, :h_count] = True
        c_count = int(c.shape[0])
        candidates_buf[row, :c_count].copy_(c)
        candidate_mask[row, :c_count] = True

    return DecisionInputsV2(
        tiles=tiles,
        players=players,
        player_scores=player_scores,
        global_features=global_features,
        history_lengths=history_lengths,
        history=history_buf,
        history_mask=history_mask,
        candidates=candidates_buf,
        candidate_mask=candidate_mask,
    )
