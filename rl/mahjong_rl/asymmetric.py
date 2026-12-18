"""Fixed-size, history-free privileged Critic for asymmetric Actor-Critic."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from mahjong_bc.config import TransformerConfig
from mahjong_bc.encoding_v2 import (
    GLOBAL_FEATURE_WIDTH,
    MAX_CONCEALED_TILES,
    MAX_TILE_COPIES,
    PLAYER_FEATURE_WIDTH,
    PLAYER_FIELDS,
    PLAYER_TOKEN_COUNT,
    RANK_COUNT,
    TILE_FEATURE_WIDTH,
    TILE_TOKEN_COUNT,
    DecisionInputsV2,
    suit_permutation_tables,
)
from mahjong_bc.transformer import (
    MahjongValueHead,
    PackedDecisionInputsV2,
    RMSNorm,
    SharedDomainEmbeddings,
    TransformerEncoderLayer,
    _GlobalTokenEncoder,
    _PlayerTokenEncoder,
    _TileTokenEncoder,
    _init_transformer_module,
)
from torch import Tensor, nn

_SUIT_COUNT = TILE_TOKEN_COUNT // RANK_COUNT
_PRIVILEGED_RESIDUAL_INIT_SCALE = 0.05
PRIVILEGED_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class PrivilegedInputs:
    """Public static tokens plus native facts in actor-relative seat order."""

    tiles: Tensor
    players: Tensor
    player_scores: Tensor
    global_features: Tensor
    hand_counts: Tensor
    pass_locks: Tensor
    exchanges: Tensor
    exchange_complete: Tensor

    def validate(self) -> None:
        batch = len(self.tiles)
        for name, shape in (
            ("tiles", (TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH)),
            ("players", (PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH)),
            ("player_scores", (PLAYER_TOKEN_COUNT,)),
            ("global_features", (GLOBAL_FEATURE_WIDTH,)),
            ("hand_counts", (PLAYER_TOKEN_COUNT, TILE_TOKEN_COUNT)),
            ("pass_locks", (PLAYER_TOKEN_COUNT,)),
            ("exchanges", (PLAYER_TOKEN_COUNT, 3)),
            ("exchange_complete", ()),
        ):
            tensor = getattr(self, name)
            dtype = torch.int32 if name == "player_scores" else torch.uint8
            if tensor.shape != (batch, *shape) or tensor.dtype != dtype:
                raise ValueError(f"invalid privileged {name} shape or dtype")
            if tensor.device != self.tiles.device:
                raise ValueError(f"privileged {name} must share the tiles device")
        if (self.hand_counts > MAX_TILE_COPIES).any():
            raise ValueError("invalid concealed hand counts")
        if (self.pass_locks > 1).any() or (self.exchange_complete > 1).any():
            raise ValueError("privileged boolean tensors must contain only 0 or 1")
        complete = self.exchange_complete.bool()[:, None, None]
        if torch.where(
            complete, self.exchanges >= TILE_TOKEN_COUNT, self.exchanges != TILE_TOKEN_COUNT
        ).any():
            raise ValueError("exchange tiles must match exchange completion")


def permute_privileged_suits(
    inputs: PrivilegedInputs,
    perm: Sequence[int],
    *,
    public: DecisionInputsV2 | PackedDecisionInputsV2 | None = None,
) -> PrivilegedInputs:
    """Apply an exact S3 suit permutation to privileged Critic inputs."""
    if tuple(perm) == (0, 1, 2):
        return inputs
    suit_lut, tile_lut, inv_tile_idx = suit_permutation_tables(perm, inputs.tiles.device)
    if public is not None:
        tiles = public.tiles
        players = public.players
        player_scores = public.player_scores
        global_features = public.global_features
    else:
        from mahjong_bc.encoding_v2 import (
            _GLOBAL_TILE_COLS,
            _PLAYER_SUIT_COL,
            _PLAYER_TILE_COLS,
            _TILE_ID_COL,
            _TILE_SUIT_COL,
        )

        tiles = inputs.tiles.index_select(1, inv_tile_idx)
        tiles[:, :, _TILE_ID_COL] = tile_lut[tiles[:, :, _TILE_ID_COL].long()]
        tiles[:, :, _TILE_SUIT_COL] = suit_lut[tiles[:, :, _TILE_SUIT_COL].long()]
        players = inputs.players.clone()
        players[:, :, _PLAYER_SUIT_COL] = suit_lut[
            players[:, :, _PLAYER_SUIT_COL].long()
        ]
        players[:, :, _PLAYER_TILE_COLS] = tile_lut[
            players[:, :, _PLAYER_TILE_COLS].long()
        ]
        player_scores = inputs.player_scores
        global_features = inputs.global_features.clone()
        global_features[:, _GLOBAL_TILE_COLS] = tile_lut[
            global_features[:, _GLOBAL_TILE_COLS].long()
        ]
    return PrivilegedInputs(
        tiles=tiles,
        players=players,
        player_scores=player_scores,
        global_features=global_features,
        hand_counts=inputs.hand_counts.index_select(-1, inv_tile_idx),
        pass_locks=inputs.pass_locks,
        exchanges=tile_lut[inputs.exchanges.long()],
        exchange_complete=inputs.exchange_complete,
    )


class PrivilegedCritic(nn.Module):
    """Fuse hidden facts into the public player and tile tokens, without history."""

    _suit_ids: Tensor
    _tile_ids: Tensor

    def __init__(
        self,
        *,
        d_model: int = 64,
        layers: int = 2,
        heads: int = 4,
        ffn_hidden: int = 128,
        norm_eps: float = 1e-6,
        value_head: nn.Module | None = None,
    ) -> None:
        super().__init__()
        config = TransformerConfig(
            d_model=d_model,
            layers=layers,
            heads=heads,
            ffn_hidden=ffn_hidden,
            decoder_layers=1,
            dropout=0.0,
            norm_eps=norm_eps,
        )
        # Input/architecture schema v2. A head-count change preserves all
        # parameter shapes, so heads are persisted explicitly in this buffer.
        self.register_buffer(
            "privileged_spec",
            torch.tensor(
                [PRIVILEGED_SCHEMA_VERSION, d_model, layers, heads, ffn_hidden],
                dtype=torch.int64,
            ),
        )
        self.register_buffer(
            "_suit_ids",
            torch.arange(_SUIT_COUNT, dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "_tile_ids",
            torch.arange(TILE_TOKEN_COUNT, dtype=torch.uint8),
            persistent=False,
        )
        d_sem = max(8, d_model // 4)
        c_mid = max(16, d_sem)
        self.embeddings = SharedDomainEmbeddings(d_sem)
        self.token_type_emb = nn.Embedding(3, d_model)
        self.tile_encoder = _TileTokenEncoder(d_sem, d_model)
        self.player_encoder = _PlayerTokenEncoder(d_sem, d_model)
        self.global_encoder = _GlobalTokenEncoder(d_sem, d_model)

        self.count_emb = nn.Embedding(MAX_TILE_COPIES + 1, d_sem)
        self.suit_conv1 = nn.Conv1d(d_sem + 2, c_mid, kernel_size=3, padding=1)
        self.suit_conv2 = nn.Conv1d(c_mid, c_mid, kernel_size=3, padding=1)
        self.tile_seat_proj = nn.Linear(c_mid + d_sem, d_sem)

        tile_priv_dim = d_sem + 2 * PLAYER_TOKEN_COUNT + 1
        self.tile_priv_proj = nn.Linear(tile_priv_dim, d_model)

        player_priv_dim = _SUIT_COUNT + 1 + MAX_TILE_COPIES + 2 + d_sem + 2 * c_mid
        self.player_priv_proj = nn.Linear(player_priv_dim, d_model)

        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(config) for _ in range(layers)]
        )
        self.final_norm = RMSNorm(d_model, eps=norm_eps)
        self.value_head = (
            MahjongValueHead(config) if value_head is None else value_head
        )
        _init_transformer_module(self, residual_scale=1.0 / math.sqrt(2 * layers))
        # Keep public features dominant initially without cutting off hidden gradients.
        with torch.no_grad():
            for projection in (self.tile_priv_proj, self.player_priv_proj):
                projection.weight.mul_(_PRIVILEGED_RESIDUAL_INIT_SCALE)

    def _hand_shape(self, counts: Tensor, scaled: Tensor, missing: Tensor) -> Tensor:
        # Tile IDs are suit-major. Fold seats and suits into the batch so
        # convolution never crosses a suit boundary, then restore tile order.
        embedded = self.count_emb(counts.long()).to(scaled.dtype)
        copies = scaled.reshape(-1, RANK_COUNT, 1)
        flags = missing.reshape(-1, 1, 1).expand_as(copies)
        suits = embedded.reshape(-1, RANK_COUNT, embedded.size(-1))
        conv_input = torch.cat((suits, copies, flags), dim=-1).transpose(1, 2)
        hidden = F.silu(self.suit_conv1(conv_input))
        shape = F.silu(self.suit_conv2(hidden))
        return shape.transpose(1, 2).reshape(*counts.shape, shape.size(1))

    def _tile_residual(self, shape: Tensor, scaled: Tensor, exchanges: Tensor) -> Tensor:
        seats = self.embeddings.seat.weight[:PLAYER_TOKEN_COUNT].to(scaled.dtype)
        by_tile = shape.transpose(1, 2)
        seats = seats.expand(*by_tile.shape[:3], -1)
        local = F.silu(self.tile_seat_proj(torch.cat((by_tile, seats), dim=-1))).sum(2)

        # The unfinished sentinel is outside _tile_ids; repeated tiles count separately.
        exchanged = (exchanges.unsqueeze(-1) == self._tile_ids).sum(dim=2)
        exchanged = exchanged.transpose(1, 2).to(scaled.dtype) * (1.0 / exchanges.size(-1))
        copies = scaled.transpose(1, 2)
        total = copies.sum(dim=-1, keepdim=True)
        return self.tile_priv_proj(torch.cat((local, copies, total, exchanged), dim=-1))

    def _player_residual(
        self, inputs: PrivilegedInputs, shape: Tensor, missing: Tensor
    ) -> Tensor:
        dtype = missing.dtype
        counts = inputs.hand_counts
        suits = counts.unflatten(-1, (_SUIT_COUNT, RANK_COUNT))
        totals = suits.sum(dim=-1).to(dtype) * (1.0 / MAX_CONCEALED_TILES)
        missing_total = (totals * missing).sum(dim=-1, keepdim=True)
        multiplicities = torch.stack(
            [(counts == k).sum(dim=-1) for k in range(1, MAX_TILE_COPIES + 1)], dim=-1
        ).to(dtype) * (1.0 / MAX_CONCEALED_TILES)

        locks = inputs.pass_locks.to(dtype).unsqueeze(-1)
        complete = inputs.exchange_complete.to(dtype)[:, None, None].expand_as(locks)
        exchanged = self.embeddings.tile(inputs.exchanges.long()).to(dtype).sum(-2)
        features = (
            totals, missing_total, multiplicities, locks, complete, exchanged * complete,
            shape.mean(dim=2), shape.amax(dim=2),
        )
        return self.player_priv_proj(torch.cat(features, dim=-1))

    def forward(self, inputs: PrivilegedInputs, *, validate: bool = True) -> Tensor:
        if validate:
            inputs.validate()
        batch = len(inputs.tiles)
        zero_history_lengths = inputs.tiles.new_zeros((batch,), dtype=torch.int32)
        global_tok = self.global_encoder(
            inputs.global_features, zero_history_lengths, self.embeddings
        )
        player_tok = self.player_encoder(
            inputs.players, inputs.player_scores, self.embeddings
        )
        tile_tok = self.tile_encoder(inputs.tiles, self.embeddings)
        dtype = global_tok.dtype

        counts = inputs.hand_counts
        scaled = counts.to(dtype) / MAX_TILE_COPIES
        missing_suit = inputs.players[:, :, PLAYER_FIELDS["missing_suit"]]
        missing = (missing_suit.unsqueeze(-1) == self._suit_ids).to(dtype)
        shape = self._hand_shape(counts, scaled, missing)
        tile_tok = tile_tok + self._tile_residual(shape, scaled, inputs.exchanges)
        player_tok = player_tok + self._player_residual(inputs, shape, missing)

        type_weights = self.token_type_emb.weight.to(dtype=dtype)
        global_tok = global_tok + type_weights[0]
        player_tok = player_tok + type_weights[1]
        tile_tok = tile_tok + type_weights[2]
        tokens = torch.cat((global_tok, player_tok, tile_tok), dim=1)
        for layer in self.layers:
            tokens = layer(tokens, None, pooled_only=layer is self.layers[-1])
        tokens = self.final_norm(tokens)
        return self.value_head(tokens[:, 0])
