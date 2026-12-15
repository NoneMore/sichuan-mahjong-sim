"""Fixed-size, history-free privileged Critic for asymmetric Actor-Critic."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mahjong_bc.config import TransformerConfig
from mahjong_bc.encoding_v2 import (
    GLOBAL_FEATURE_WIDTH,
    MAX_TILE_COPIES,
    PLAYER_FEATURE_WIDTH,
    PLAYER_TOKEN_COUNT,
    TILE_FEATURE_WIDTH,
    TILE_TOKEN_COUNT,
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
        config = TransformerConfig(
            d_model=d_model,
            layers=layers,
            heads=heads,
            ffn_hidden=ffn_hidden,
            decoder_layers=1,
            dropout=0.0,
            norm_eps=norm_eps,
        )
        # Input schema v1. A head-count change preserves all parameter shapes.
        self.register_buffer(
            "privileged_spec",
            torch.tensor([1, d_model, layers, heads, ffn_hidden], dtype=torch.int64),
        )
        d_sem = max(8, d_model // 4)
        self.embeddings = SharedDomainEmbeddings(d_sem)
        # Preserve the v2 type IDs (3 is history) and privileged checkpoint layout.
        self.token_type_emb = nn.Embedding(5, d_model)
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

        hands = inputs.hand_counts.to(dtype) / MAX_TILE_COPIES
        pass_locks = inputs.pass_locks.to(dtype).unsqueeze(-1)
        exchange_complete = inputs.exchange_complete.to(dtype)[:, None, None].expand_as(
            pass_locks
        )
        seat_emb = self.embeddings.seat.weight[:PLAYER_TOKEN_COUNT].to(dtype)
        seat_emb = seat_emb.expand(batch, -1, -1)
        # Unfinished exchanges use the v2 not-applicable tile ID. Mask the
        # whole triple so no exchange contributes before joint resolution.
        exchange_emb = self.embeddings.tile(inputs.exchanges.long()).to(dtype).sum(-2)
        exchange_emb = exchange_emb * exchange_complete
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
            tokens = layer(tokens, None, pooled_only=layer is self.layers[-1])
        tokens = self.final_norm(tokens)
        return self.value_head(tokens[:, 0])
