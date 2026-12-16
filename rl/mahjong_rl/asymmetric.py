"""Fixed-size, history-free privileged Critic for asymmetric Actor-Critic."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from mahjong_bc.config import TransformerConfig
from mahjong_bc.encoding_v2 import (
    GLOBAL_FEATURE_WIDTH,
    MAX_TILE_COPIES,
    PLAYER_FEATURE_WIDTH,
    PLAYER_FIELDS,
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

_MISSING_SUIT_COL = PLAYER_FIELDS["missing_suit"]
_SUIT_COUNT = 3
_RANK_COUNT = 9
_MAX_HAND_TILES = 14.0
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


class PrivilegedCritic(nn.Module):
    """Lightweight 32-token value network with per-tile aligned privileged fusion.

    Public Encoding v2 static tokens (1 global, 4 players, 27 tiles) are reused
    without changing the Actor. Concealed hands are processed by a lightweight
    suit-and-seat-shared 1D ConvNet along the 9 ranks of each suit (conditioned
    on each seat's public missing suit) and fused directly onto the matching 27
    tile tokens and 4 player tokens alongside passed-Hu locks and completed
    exchanges. No history sequence, candidate scoring, or packed execution is
    involved.
    """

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
            torch.arange(_SUIT_COUNT, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_tile_ids",
            torch.arange(TILE_TOKEN_COUNT, dtype=torch.uint8),
            persistent=False,
        )
        d_sem = max(8, d_model // 4)
        self.d_sem = d_sem
        c_mid = max(16, d_sem)
        self.embeddings = SharedDomainEmbeddings(d_sem)
        self.token_type_emb = nn.Embedding(3, d_model)
        self.tile_encoder = _TileTokenEncoder(d_sem, d_model)
        self.player_encoder = _PlayerTokenEncoder(d_sem, d_model)
        self.global_encoder = _GlobalTokenEncoder(d_sem, d_model)

        self.count_emb = nn.Embedding(MAX_TILE_COPIES + 1, d_sem)
        # Weight-shared across all 4 seats x 3 suits along the 9 ranks.
        # Input channels: discrete count embedding + scaled count + seat missing-suit flag.
        self.suit_conv1 = nn.Conv1d(d_sem + 2, c_mid, kernel_size=3, padding=1)
        self.suit_conv2 = nn.Conv1d(c_mid, c_mid, kernel_size=3, padding=1)
        self.tile_seat_proj = nn.Linear(c_mid + d_sem, d_sem)

        # Per-tile residual: seat-aggregated local hand shape + 4 scaled seat
        # counts + total concealed copies + 4 per-tile exchange counts.
        tile_priv_dim = d_sem + PLAYER_TOKEN_COUNT + 1 + PLAYER_TOKEN_COUNT
        self.tile_priv_proj = nn.Linear(tile_priv_dim, d_model)

        # Per-player residual: 3 suit totals + missing-suit tile total +
        # 4 count multiplicities (1/2/3/4) + pass lock + exchange flag +
        # exchange tile embedding + mean/max pooled hand-shape conv features.
        player_priv_dim = _SUIT_COUNT + 1 + 4 + 2 + d_sem + 2 * c_mid
        self.player_priv_proj = nn.Linear(player_priv_dim, d_model)

        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(config) for _ in range(layers)]
        )
        self.final_norm = RMSNorm(d_model, eps=norm_eps)
        self.value_head = MahjongValueHead(config)
        _init_transformer_module(self, residual_scale=1.0 / math.sqrt(2 * layers))
        # Start privileged residuals at small scale so early warmup fits clean
        # public tokens without random hidden-hand noise while keeping step-1
        # gradients active into the conv/embedding branch.
        with torch.no_grad():
            self.tile_priv_proj.weight.mul_(_PRIVILEGED_RESIDUAL_INIT_SCALE)
            nn.init.zeros_(self.tile_priv_proj.bias)
            self.player_priv_proj.weight.mul_(_PRIVILEGED_RESIDUAL_INIT_SCALE)
            nn.init.zeros_(self.player_priv_proj.bias)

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

        hc_long = inputs.hand_counts.long()
        hc_f = inputs.hand_counts.to(dtype) * (1.0 / float(MAX_TILE_COPIES))
        count_e = self.count_emb(hc_long).to(dtype)

        missing_suit = inputs.players[:, :, _MISSING_SUIT_COL].long()
        is_missing_suit = (missing_suit.unsqueeze(-1) == self._suit_ids).to(dtype)

        # Shared suit-rank 1D convolutions over (B * 4 * 3, C, 9).
        ce_sr = count_e.view(batch * PLAYER_TOKEN_COUNT * _SUIT_COUNT, _RANK_COUNT, self.d_sem)
        cf_sr = hc_f.view(batch * PLAYER_TOKEN_COUNT * _SUIT_COUNT, _RANK_COUNT, 1)
        ms_sr = is_missing_suit.view(
            batch * PLAYER_TOKEN_COUNT * _SUIT_COUNT, 1, 1
        ).expand(-1, _RANK_COUNT, 1)
        conv_in = torch.cat((ce_sr, cf_sr, ms_sr), dim=-1).transpose(1, 2)
        conv_out = F.silu(self.suit_conv2(F.silu(self.suit_conv1(conv_in))))
        hand_shape = conv_out.transpose(1, 2).reshape(
            batch, PLAYER_TOKEN_COUNT, TILE_TOKEN_COUNT, -1
        )

        # Fuse per-seat hand shape, raw counts and exchanges onto the 27 tile tokens.
        seat_e = self.embeddings.seat.weight[:PLAYER_TOKEN_COUNT].to(dtype)
        seat_e_tile = seat_e.view(1, 1, PLAYER_TOKEN_COUNT, -1).expand(
            batch, TILE_TOKEN_COUNT, -1, -1
        )
        tile_seat_agg = F.silu(
            self.tile_seat_proj(
                torch.cat((hand_shape.transpose(1, 2), seat_e_tile), dim=-1)
            )
        ).sum(dim=2)

        ex_complete = inputs.exchange_complete.to(dtype)
        # Unfinished exchanges use sentinel TILE_TOKEN_COUNT (27), which never
        # matches _tile_ids (0..26). Also mask explicitly by ex_complete.
        ex_tile_flags = (
            (inputs.exchanges.unsqueeze(-1) == self._tile_ids)
            .sum(dim=2)
            .to(dtype)
            .transpose(1, 2)
            * ex_complete[:, None, None]
            * (1.0 / 3.0)
        )
        hc_t = hc_f.transpose(1, 2)
        total_concealed = hc_t.sum(dim=-1, keepdim=True)
        tile_priv = torch.cat(
            (tile_seat_agg, hc_t, total_concealed, ex_tile_flags), dim=-1
        )
        tile_tok = tile_tok + self.tile_priv_proj(tile_priv)

        # Fuse suit counts, missing-suit load, multiplicities, locks, exchanges
        # and pooled hand shape onto the 4 player tokens.
        suit_counts = (
            inputs.hand_counts.view(batch, PLAYER_TOKEN_COUNT, _SUIT_COUNT, _RANK_COUNT)
            .sum(dim=-1)
            .to(dtype)
            * (1.0 / _MAX_HAND_TILES)
        )
        missing_count = (suit_counts * is_missing_suit).sum(dim=-1, keepdim=True)
        mults = (
            torch.stack(
                [(inputs.hand_counts == k).sum(dim=-1) for k in (1, 2, 3, 4)], dim=-1
            ).to(dtype)
            * (1.0 / _MAX_HAND_TILES)
        )
        pass_locks = inputs.pass_locks.to(dtype).unsqueeze(-1)
        ex_flag = ex_complete[:, None, None].expand_as(pass_locks)
        ex_emb = (
            self.embeddings.tile(inputs.exchanges.long()).to(dtype).sum(-2) * ex_flag
        )
        player_conv = torch.cat(
            (hand_shape.mean(dim=2), hand_shape.amax(dim=2)), dim=-1
        )
        player_priv = torch.cat(
            (suit_counts, missing_count, mults, pass_locks, ex_flag, ex_emb, player_conv),
            dim=-1,
        )
        player_tok = player_tok + self.player_priv_proj(player_priv)

        type_weights = self.token_type_emb.weight.to(dtype=dtype)
        global_tok = global_tok + type_weights[0]
        player_tok = player_tok + type_weights[1]
        tile_tok = tile_tok + type_weights[2]
        tokens = torch.cat((global_tok, player_tok, tile_tok), dim=1)
        for layer in self.layers:
            tokens = layer(tokens, None, pooled_only=layer is self.layers[-1])
        tokens = self.final_norm(tokens)
        return self.value_head(tokens[:, 0])
