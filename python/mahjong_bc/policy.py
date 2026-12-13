"""Shared float32 candidate-scoring policy and masked selection primitives.

The policy exposes logits for a batch of decisions. Candidate position is never
an input, so permuting candidate rows permutes logits without changing a
semantic decision.
"""

from __future__ import annotations

from typing import Callable, Union

import torch
from torch import Tensor, nn

from .config import AnyModelConfig, ModelConfig, TransformerConfig
from .data import DecisionInputs
from .encoding_v2 import DecisionInputsV2
from .errors import ConfigurationError, DataError
from .transformer import (
    MahjongTransformerPolicy,
    PackedDecisionInputsV2,
)

_ACTIVATION_FACTORIES: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


def _activation(name: str) -> nn.Module:
    try:
        return _ACTIVATION_FACTORIES[name]()
    except KeyError as exc:  # pragma: no cover - guarded by ModelConfig
        raise DataError(f"unsupported activation {name!r}") from exc


def _mlp(
    widths: tuple[int, ...], activation: str, *, activate_final: bool = True
) -> nn.Sequential:
    layers: list[nn.Module] = []
    pairs = list(zip(widths, widths[1:]))
    for index, (source, target) in enumerate(pairs):
        layers.append(nn.Linear(source, target))
        if activate_final or index + 1 < len(pairs):
            layers.append(_activation(activation))
    return nn.Sequential(*layers)


_SUITS = 3
_RANKS = 9
_TILES = _SUITS * _RANKS
_SEATS = 4
_MELD_SLOTS = 4
_MELD_FIELDS = 1 + _TILES + 4 + 5
_PLAYER_FIELDS = 7 + _MELD_SLOTS * _MELD_FIELDS
_DISCARD_PLANES = _SEATS * 3
_CONTEXT_FIELDS = 9
_RESPONSE_FIELDS = 1 + _TILES + 5
_TILE_PLANES = 1 + _DISCARD_PLANES + _SEATS * (4 + 5) + _SEATS + 1
_GLOBAL_FIELDS = _SEATS * 4 + _CONTEXT_FIELDS + 6


def _suit_rank_features(states: Tensor) -> tuple[Tensor, Tensor]:
    """Rearrange the Rust v1 state into tile planes and global scalars."""
    hand, players, discards, context, response = states.split(
        (
            _TILES,
            _SEATS * _PLAYER_FIELDS,
            _DISCARD_PLANES * _TILES,
            _CONTEXT_FIELDS,
            _RESPONSE_FIELDS,
        ),
        dim=1,
    )
    batch = states.shape[0]
    players = players.reshape(batch, _SEATS, _PLAYER_FIELDS)
    melds = players[..., 7:].reshape(batch, _SEATS, _MELD_SLOTS, _MELD_FIELDS)
    _, meld_tiles, meld_attributes = melds.split((1, _TILES, 4 + 5), dim=-1)
    # Within each owner's melds, a tile kind identifies at most one occupied
    # slot. This attaches kind and source to the tile without encoding slot order.
    meld_planes = (meld_tiles.transpose(-2, -1) @ meld_attributes).transpose(-2, -1)
    missing_suit = players[..., 1:4].unsqueeze(-1).expand(-1, -1, -1, _RANKS)
    response_present, response_tile, response_context = response.split(
        (1, _TILES, 5), dim=1
    )
    planes = torch.cat(
        (
            hand.unsqueeze(1),
            discards.reshape(batch, _DISCARD_PLANES, _TILES),
            meld_planes.reshape(batch, _SEATS * (4 + 5), _TILES),
            missing_suit.reshape(batch, _SEATS, _TILES),
            response_tile.unsqueeze(1),
        ),
        dim=1,
    )
    global_features = torch.cat(
        (
            players[..., :1].flatten(1),
            players[..., 4:7].reshape(batch, 3 * _SEATS),
            context,
            response_present,
            response_context,
        ),
        dim=1,
    )
    return planes.reshape(batch, _TILE_PLANES, _SUITS, _RANKS), global_features


class _RankResidualBlock(nn.Module):
    def __init__(self, channels: int, activation: str) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1)),
            _activation(activation),
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1)),
        )
        self.activation = _activation(activation)

    def forward(self, tiles: Tensor) -> Tensor:
        return self.activation(tiles + self.residual(tiles))


class _SuitRankEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        channels = 32
        self.ranks = nn.Sequential(
            nn.Conv2d(_TILE_PLANES, channels, (1, 3), padding=(0, 1)),
            _activation(config.activation),
            _RankResidualBlock(channels, config.activation),
            _RankResidualBlock(channels, config.activation),
        )
        self.fuse = _mlp(
            (channels * _TILES + _GLOBAL_FIELDS, *config.state_hidden),
            config.activation,
        )

    def forward(self, states: Tensor) -> Tensor:
        planes, global_features = _suit_rank_features(states)
        local = self.ranks(planes)
        local = local.permute(0, 2, 3, 1).flatten(1)
        return self.fuse(torch.cat((local, global_features), dim=1))


class CandidatePolicy(nn.Module):
    """Pointwise candidate scorer with one shared state representation."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        widths = (
            self.config.state_width,
            *self.config.state_hidden,
        )
        if self.config.architecture == "suit-rank-resnet":
            self.state_encoder = _SuitRankEncoder(self.config)
        else:
            self.state_encoder = _mlp(widths, self.config.activation)
        state_output = self.config.state_hidden[-1]
        scorer_widths = (
            state_output + self.config.candidate_width,
            *self.config.scorer_hidden,
            1,
        )
        self.candidate_scorer = _mlp(
            scorer_widths, self.config.activation, activate_final=False
        )
        self.float()

    @property
    def encoding_version(self) -> int:
        return self.config.encoding_version

    def state_representation(self, states: Tensor) -> Tensor:
        """Encode each decision state once."""

        if states.dim() != 2 or states.shape[1] != self.config.state_width:
            raise DataError(
                f"states must have shape [B, {self.config.state_width}], "
                f"got {tuple(states.shape)}"
            )
        return self.state_encoder(states)

    def score(
        self,
        states: Tensor,
        candidates: Tensor,
        mask: Tensor,
        *,
        validate: bool = True,
    ) -> Tensor:
        """Return one logit per padded candidate."""

        _validate_policy_inputs(
            self, states, candidates, mask, check_values=validate
        )
        return self._score_encoded(self.state_representation(states), candidates, mask)

    def _score_encoded(self, hidden: Tensor, candidates: Tensor, mask: Tensor) -> Tensor:
        expanded = hidden.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        padded_candidates = masked_candidate_inputs(candidates, mask)
        scorer_input = torch.cat((expanded, padded_candidates), dim=-1)
        return self.candidate_scorer(scorer_input).squeeze(-1)

    def forward(
        self,
        states: Tensor,
        candidates: Tensor,
        mask: Tensor,
        *,
        validate: bool = True,
    ) -> Tensor:
        return self.score(states, candidates, mask, validate=validate)


PolicyModel = Union[CandidatePolicy, MahjongTransformerPolicy]


def score_policy(
    model: nn.Module,
    inputs: DecisionInputs | DecisionInputsV2 | PackedDecisionInputsV2,
    *,
    validate: bool = True,
) -> Tensor:
    """Score a padded or packed batch, optionally skipping previously checked values."""
    if isinstance(inputs, (DecisionInputsV2, PackedDecisionInputsV2)):
        return model(inputs, validate=validate)
    args = inputs.states, inputs.candidates, inputs.mask
    if isinstance(model, CandidatePolicy):
        return model(*args, validate=validate)
    return model(*args)


def build_policy(
    config: AnyModelConfig | None = None, *, seed: int | None = None
) -> PolicyModel:
    """Create a float32 policy, optionally reseeding global torch RNG first."""

    if seed is not None:
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or seed < 0
            or seed > 2**64 - 1
        ):
            raise ConfigurationError("seed must fit in an unsigned 64-bit integer")
        torch.manual_seed(seed)
    if isinstance(config, TransformerConfig):
        return MahjongTransformerPolicy(config)
    if config is not None and not isinstance(config, ModelConfig):
        raise ConfigurationError(
            "config must be a ModelConfig, TransformerConfig, or None"
        )
    return CandidatePolicy(config)


def _validate_policy_inputs(
    model: CandidatePolicy,
    states: Tensor,
    candidates: Tensor,
    mask: Tensor,
    *,
    check_values: bool = True,
) -> None:
    config = model.config
    if not isinstance(states, Tensor) or not isinstance(candidates, Tensor):
        raise DataError("states and candidates must be torch tensors")
    if not isinstance(mask, Tensor):
        raise DataError("mask must be a torch tensor")
    if states.dtype != torch.float32:
        raise DataError(f"states must be float32, got {states.dtype}")
    if candidates.dtype != torch.float32:
        raise DataError(f"candidates must be float32, got {candidates.dtype}")
    if mask.dtype != torch.bool:
        raise DataError(f"mask must be bool, got {mask.dtype}")
    if states.dim() != 2 or states.shape[1] != config.state_width:
        raise DataError(
            f"states must have shape [B, {config.state_width}], "
            f"got {tuple(states.shape)}"
        )
    if candidates.dim() != 3 or candidates.shape[2] != config.candidate_width:
        raise DataError(
            f"candidates must have shape [B, C, {config.candidate_width}], "
            f"got {tuple(candidates.shape)}"
        )
    if candidates.shape[0] != states.shape[0]:
        raise DataError("states and candidates must have the same batch size")
    if candidates.shape[1] == 0:
        raise DataError("each batch must have at least one candidate column")
    if mask.shape != candidates.shape[:2]:
        raise DataError(
            f"mask must have shape {tuple(candidates.shape[:2])}, "
            f"got {tuple(mask.shape)}"
        )
    if check_values and not bool(mask.any(dim=1).all()):
        raise DataError("every decision must have at least one valid candidate")
    if states.device != candidates.device or states.device != mask.device:
        raise DataError("states, candidates, and mask must be on the same device")
    parameter = next(model.parameters(), None)
    if parameter is not None and parameter.dtype != torch.float32:
        raise DataError(
            f"policy parameters must be float32, got {parameter.dtype}"
        )


def masked_candidate_inputs(candidates: Tensor, mask: Tensor) -> Tensor:
    """Replace padded candidate rows with zeros before pointwise scoring."""

    return candidates.masked_fill(~mask.unsqueeze(-1), 0.0)


def _validate_mask_structure(
    mask: Tensor, shape: tuple[int, int], device: torch.device
) -> None:
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
        raise DataError("mask must be a boolean tensor")
    if mask.shape != shape:
        raise DataError(f"mask must have shape {shape}, got {tuple(mask.shape)}")
    if shape[1] == 0:
        raise DataError("each decision must have at least one candidate")
    if mask.device != device:
        raise DataError("logits and mask must be on the same device")


def _validate_logits_mask(logits: Tensor, mask: Tensor) -> None:
    if not isinstance(logits, Tensor) or logits.dtype != torch.float32:
        raise DataError("logits must be a float32 tensor")
    if logits.dim() != 2:
        raise DataError(f"logits must have shape [B, C], got {tuple(logits.shape)}")
    _validate_mask_structure(mask, tuple(logits.shape), logits.device)
    if not bool(mask.any(dim=1).all()):
        raise DataError("every decision must have at least one valid candidate")


def _require_finite_valid(logits: Tensor, mask: Tensor) -> None:
    if not bool((torch.isfinite(logits) | ~mask).all()):
        raise DataError("valid candidate logits must be finite")


def _masked_log_softmax(logits: Tensor, mask: Tensor) -> Tensor:
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def masked_log_probs(
    logits: Tensor,
    mask: Tensor,
    *,
    check_finite: bool = True,
) -> Tensor:
    """Log-softmax over valid candidates; padded entries become ``-inf``."""

    _validate_logits_mask(logits, mask)
    if check_finite:
        _require_finite_valid(logits, mask)
    return _masked_log_softmax(logits, mask)


def greedy_indices(logits: Tensor, mask: Tensor, *, check_finite: bool = True) -> Tensor:
    """Return the highest-logit valid candidate per decision (ties: lowest index)."""

    _validate_logits_mask(logits, mask)
    if check_finite:
        _require_finite_valid(logits, mask)
    masked = logits.masked_fill(~mask, float("-inf"))
    maxima = masked.max(dim=1, keepdim=True).values
    positions = torch.arange(logits.shape[1], device=logits.device)
    candidates = positions.unsqueeze(0).expand_as(logits)
    return torch.where(mask & (logits == maxima), candidates, logits.shape[1]).min(
        dim=1
    ).values


def sample_indices(
    logits: Tensor,
    mask: Tensor,
    *,
    generator: torch.Generator | None = None,
    check_finite: bool = True,
) -> Tensor:
    """Sample one valid candidate per decision from the masked softmax."""

    log_probs = masked_log_probs(logits, mask, check_finite=check_finite)
    probabilities = log_probs.exp()
    if generator is not None and generator.device != logits.device:
        raise DataError(
            f"generator device {generator.device} does not match logits device "
            f"{logits.device}"
        )
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
