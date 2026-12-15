"""Fixed-size, history-free privileged Critic for asymmetric Actor-Critic."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.encoding_v2 import (
    ENCODING_V2_VERSION,
    MAX_TILE_COPIES,
    PLAYER_TOKEN_COUNT,
    TILE_TOKEN_COUNT,
    VOCABS,
)
from mahjong_bc.transformer import (
    MahjongValueHead,
    RMSNorm,
    SharedDomainEmbeddings,
    TransformerEncoderLayer,
    _GlobalTokenEncoder,
    _PlayerTokenEncoder,
    _TileTokenEncoder,
    _init_transformer_module,
)
from torch import Tensor, nn

HIDDEN_SEAT_COUNT = PLAYER_TOKEN_COUNT
HIDDEN_TILE_COUNT = TILE_TOKEN_COUNT
HIDDEN_EXCHANGE_TILES = 3
HIDDEN_EXCHANGE_SENTINEL = TILE_TOKEN_COUNT  # 27, outside real tile IDs 0..=26
_STATIC_TOKEN_TYPES = 5  # global, players, tiles, unused history slot, privileged seats


@dataclass(frozen=True, slots=True)
class PrivilegedState:
    """Owned, immutable per-decision facts from ``TrainingHiddenView``.

    ``hand_counts`` is ``uint8[4, 27]`` and ``pass_locks`` is ``uint8[4]`` in
    actor-relative seat order. ``exchanges`` is ``uint8[4, 3]`` with real tile
    IDs when ``exchange_complete`` is true, otherwise all entries equal
    ``HIDDEN_EXCHANGE_SENTINEL``. Ordered wall tiles and future information are
    intentionally absent.
    """

    hand_counts: np.ndarray
    pass_locks: np.ndarray
    exchanges: np.ndarray
    exchange_complete: bool


def _frozen_array(values: object, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype != np.uint8 or array.shape != shape:
        raise ValueError(
            f"training hidden {name} must be uint8 with shape {shape}, "
            f"got {array.dtype} {array.shape}"
        )
    owned = np.array(array, dtype=np.uint8, copy=True)
    owned.setflags(write=False)
    return owned


def capture_privileged_state(
    hidden: object | None, *, trusted_native: bool = False
) -> PrivilegedState | None:
    """Take ownership of a fresh native snapshot; validate and copy other inputs."""
    if hidden is None:
        return None
    if trusted_native and type(hidden) is mahjong_eval.TrainingHidden:
        # The training observer is the only recipient of these owned arrays.
        hands, locks, exchanges = hidden.hand_counts, hidden.pass_locks, hidden.exchanges
        for array in (hands, locks, exchanges):
            array.setflags(write=False)
        return PrivilegedState(hands, locks, exchanges, hidden.exchange_complete)
    try:
        hand_counts = _frozen_array(
            hidden.hand_counts, "hand_counts", (HIDDEN_SEAT_COUNT, HIDDEN_TILE_COUNT)
        )
        pass_locks = _frozen_array(
            hidden.pass_locks, "pass_locks", (HIDDEN_SEAT_COUNT,)
        )
        exchanges = _frozen_array(
            hidden.exchanges,
            "exchanges",
            (HIDDEN_SEAT_COUNT, HIDDEN_EXCHANGE_TILES),
        )
    except AttributeError as exc:
        raise ValueError("training hidden snapshot is missing required fields") from exc
    if (hand_counts > MAX_TILE_COPIES).any():
        raise ValueError("training hidden hand counts must be in [0, 4]")
    if (pass_locks > 1).any():
        raise ValueError("training hidden pass locks must be boolean uint8")
    complete = hidden.exchange_complete
    if type(complete) is not bool:
        raise ValueError("training hidden exchange_complete must be a boolean")
    if complete:
        if (exchanges >= HIDDEN_EXCHANGE_SENTINEL).any():
            raise ValueError("completed training hidden exchanges must contain tile IDs")
    elif (exchanges != HIDDEN_EXCHANGE_SENTINEL).any():
        raise ValueError(
            "incomplete training hidden exchanges must contain the sentinel"
        )
    return PrivilegedState(hand_counts, pass_locks, exchanges, complete)


@dataclass(frozen=True)
class PrivilegedInputs:
    """Batched fixed-size public state plus the separate privileged channel."""

    tiles: Tensor  # uint8[B, 27, 27]
    players: Tensor  # uint8[B, 4, 21]
    player_scores: Tensor  # int32[B, 4]
    global_features: Tensor  # uint8[B, 20]
    hand_counts: Tensor  # uint8[B, 4, 27], actor-relative
    pass_locks: Tensor  # uint8[B, 4], actor-relative
    exchanges: Tensor  # uint8[B, 4, 3], tile IDs or 27 sentinel
    exchange_complete: Tensor  # uint8[B], 0/1

    @property
    def batch_size(self) -> int:
        return int(self.tiles.shape[0])

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> PrivilegedInputs:
        return PrivilegedInputs(
            tiles=self.tiles.to(device, non_blocking=non_blocking),
            players=self.players.to(device, non_blocking=non_blocking),
            player_scores=self.player_scores.to(device, non_blocking=non_blocking),
            global_features=self.global_features.to(
                device, non_blocking=non_blocking
            ),
            hand_counts=self.hand_counts.to(device, non_blocking=non_blocking),
            pass_locks=self.pass_locks.to(device, non_blocking=non_blocking),
            exchanges=self.exchanges.to(device, non_blocking=non_blocking),
            exchange_complete=self.exchange_complete.to(
                device, non_blocking=non_blocking
            ),
        )

    def index_select(self, indices: Tensor) -> PrivilegedInputs:
        return PrivilegedInputs(
            **{
                name: getattr(self, name).index_select(0, indices)
                for name in (
                    "tiles",
                    "players",
                    "player_scores",
                    "global_features",
                    "hand_counts",
                    "pass_locks",
                    "exchanges",
                    "exchange_complete",
                )
            }
        )


def validate_privileged_inputs(inputs: PrivilegedInputs, *, check_values: bool = True) -> None:
    if not isinstance(inputs, PrivilegedInputs):
        raise ValueError("privileged Critic inputs must be PrivilegedInputs")
    if not isinstance(inputs.tiles, Tensor) or inputs.tiles.ndim != 3:
        raise ValueError("privileged Critic tiles must be a nonempty 3-D tensor")
    batch = inputs.batch_size
    expected = {
        "tiles": (batch, TILE_TOKEN_COUNT, 27),
        "players": (batch, PLAYER_TOKEN_COUNT, 21),
        "player_scores": (batch, PLAYER_TOKEN_COUNT),
        "global_features": (batch, 20),
        "hand_counts": (batch, HIDDEN_SEAT_COUNT, HIDDEN_TILE_COUNT),
        "pass_locks": (batch, HIDDEN_SEAT_COUNT),
        "exchanges": (batch, HIDDEN_SEAT_COUNT, HIDDEN_EXCHANGE_TILES),
        "exchange_complete": (batch,),
    }
    device = inputs.tiles.device
    for name, shape in expected.items():
        tensor = getattr(inputs, name)
        if not isinstance(tensor, Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(
                f"privileged Critic {name} must have shape {shape}, "
                f"got {getattr(tensor, 'shape', None)}"
            )
        if tensor.device != device:
            raise ValueError(f"privileged Critic {name} must share the tiles device")
    if not check_values:
        return
    if (
        inputs.hand_counts.dtype != torch.uint8
        or inputs.pass_locks.dtype != torch.uint8
        or inputs.exchanges.dtype != torch.uint8
        or inputs.exchange_complete.dtype != torch.uint8
    ):
        raise ValueError("privileged hidden tensors must use uint8")
    if (inputs.hand_counts > MAX_TILE_COPIES).any():
        raise ValueError("privileged hand counts must be in [0, 4]")
    if (inputs.pass_locks > 1).any() or (inputs.exchange_complete > 1).any():
        raise ValueError("privileged boolean tensors must contain only 0 or 1")


class PrivilegedCritic(nn.Module):
    """Lightweight fixed-token value network with a separate hidden channel.

    Public Encoding v2 static tokens (global, players, tiles) are reused without
    changing the Actor. Four additional actor-relative tokens encode opponent
    and own concealed hands, all passed-Hu locks, and completed exchanges. No
    history sequence, candidate scoring, or packed execution is involved.
    """

    def __init__(
        self,
        *,
        d_model: int = 64,
        layers: int = 1,
        heads: int = 4,
        ffn_hidden: int = 128,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        from mahjong_bc.config import TransformerConfig

        config = TransformerConfig(
            d_model=d_model,
            layers=layers,
            heads=heads,
            ffn_hidden=ffn_hidden,
            decoder_layers=1,
            dropout=0.0,
            norm_eps=norm_eps,
        )
        self.config = config
        # Input schema v1. A head-count change preserves all parameter shapes.
        self.register_buffer(
            "privileged_spec",
            torch.tensor([1, d_model, layers, heads, ffn_hidden], dtype=torch.int64),
        )
        d_sem = max(8, d_model // 4)
        self.d_sem = d_sem
        self.embeddings = SharedDomainEmbeddings(d_sem)
        self.token_type_emb = nn.Embedding(_STATIC_TOKEN_TYPES, d_model)
        self.tile_encoder = _TileTokenEncoder(d_sem, d_model)
        self.player_encoder = _PlayerTokenEncoder(d_sem, d_model)
        self.global_encoder = _GlobalTokenEncoder(d_sem, d_model)
        hidden_width = TILE_TOKEN_COUNT + 2 + 2 * d_sem
        self.hidden_proj = nn.Linear(hidden_width, d_model)
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(config) for _ in range(layers)]
        )
        self.final_norm = RMSNorm(d_model, eps=norm_eps)
        self.value_head = MahjongValueHead(config)
        _init_transformer_module(self, residual_scale=1.0 / math.sqrt(2 * layers))

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    def forward(
        self, inputs: PrivilegedInputs, *, validate: bool = True
    ) -> Tensor:
        validate_privileged_inputs(inputs, check_values=validate)
        batch = inputs.batch_size
        device = inputs.tiles.device
        zero_history_lengths = torch.zeros(batch, dtype=torch.int32, device=device)
        global_tok = self.global_encoder(
            inputs.global_features, zero_history_lengths, self.embeddings
        )
        player_tok = self.player_encoder(
            inputs.players, inputs.player_scores, self.embeddings
        )
        tile_tok = self.tile_encoder(inputs.tiles, self.embeddings)
        dtype = global_tok.dtype

        hands = inputs.hand_counts.to(dtype=dtype) * (1.0 / float(MAX_TILE_COPIES))
        pass_locks = inputs.pass_locks.to(dtype=dtype).unsqueeze(-1)
        exchange_complete = (
            inputs.exchange_complete.to(dtype=dtype)[:, None, None].expand(batch, 4, 1)
        )
        seats = torch.arange(PLAYER_TOKEN_COUNT, device=device).unsqueeze(0).expand(
            batch, PLAYER_TOKEN_COUNT
        )
        seat_emb = self.embeddings.seat(seats).to(dtype=dtype)
        exchanges = inputs.exchanges.long()
        valid_exchange = exchanges < HIDDEN_EXCHANGE_SENTINEL
        padding_id = VOCABS["tile"].padding
        lookup = torch.where(
            valid_exchange,
            exchanges,
            torch.full_like(exchanges, padding_id),
        )
        tile_weight = self.embeddings.tile.weight.to(dtype=dtype)
        exchange_emb = (
            torch.nn.functional.embedding(lookup, tile_weight)
            * valid_exchange.unsqueeze(-1).to(dtype=dtype)
        ).sum(dim=-2)
        hidden_features = torch.cat(
            (hands, pass_locks, exchange_complete, seat_emb, exchange_emb),
            dim=-1,
        )
        hidden_tok = self.hidden_proj(hidden_features)

        type_weights = self.token_type_emb.weight.to(dtype=dtype)
        global_tok = global_tok + type_weights[0]
        player_tok = player_tok + type_weights[1]
        tile_tok = tile_tok + type_weights[2]
        hidden_tok = hidden_tok + type_weights[4]
        tokens = torch.cat((global_tok, player_tok, tile_tok, hidden_tok), dim=1)
        for layer in self.layers:
            tokens = layer(tokens, None)
        tokens = self.final_norm(tokens)
        return self.value_head(tokens[:, 0])
