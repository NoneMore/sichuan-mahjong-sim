"""Encode player-visible state, then score each legal candidate independently."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import TransformerConfig
from .encoding_v2 import (
    CANDIDATE_FIELDS,
    ENCODING_V2_VERSION,
    GLOBAL_FIELDS,
    HISTORY_FIELDS,
    MAX_ACTION_TILES,
    MAX_CONCEALED_TILES,
    MAX_DISCARDS,
    MAX_TILE_COPIES,
    MAX_WALL_TILES,
    MELD_SLOT_COUNT,
    PLAYER_FIELDS,
    PLAYER_TOKEN_COUNT,
    RANK_COUNT,
    TILE_FIELDS,
    TILE_TOKEN_COUNT,
    VOCABS,
    DecisionInputsV2,
    validate_decision_inputs_v2,
)
from .errors import DataError

_TOKEN_TYPE_GLOBAL = 0
_TOKEN_TYPE_PLAYER = 1
_TOKEN_TYPE_TILE = 2
_TOKEN_TYPE_HISTORY = 3
_TOKEN_TYPE_COUNT = 4

_SCORE_SCALE = 16.0
_HISTORY_LEN_LOG_NORM = math.log(513.0)

def _cols_slice(cols: list[int]) -> slice:
    """Convert a uniformly spaced column list into a zero-copy slice view."""
    if not cols:
        return slice(0, 0)
    if len(cols) == 1:
        return slice(cols[0], cols[0] + 1)
    step = cols[1] - cols[0]
    if step <= 0 or any(b - a != step for a, b in zip(cols, cols[1:])):
        raise ValueError(f"column indices must be uniformly spaced: {cols}")
    return slice(cols[0], cols[-1] + step, step)


_TILE_COUNT_COLS_LIST = [
    TILE_FIELDS["own_hand_count"],
    TILE_FIELDS["public_visible_count"],
    TILE_FIELDS["actor_known_count"],
    *(
        TILE_FIELDS[f"discard_{kind}_seat_{seat}"]
        for kind in ("unclaimed", "meld_claimed", "hu_claimed")
        for seat in range(PLAYER_TOKEN_COUNT)
    ),
]
_TILE_COUNT_WIDTH = len(_TILE_COUNT_COLS_LIST)
_TILE_COUNT_COLS = _cols_slice(_TILE_COUNT_COLS_LIST)
_TILE_MELD_SEAT_COLS = _cols_slice(
    [TILE_FIELDS[f"meld_kind_seat_{i}"] for i in range(PLAYER_TOKEN_COUNT)]
)
_TILE_BOOL_COLS = _cols_slice(
    [
        TILE_FIELDS["is_drawn_tile"],
        TILE_FIELDS["is_response_tile"],
        TILE_FIELDS["is_own_missing_suit"],
    ]
)
_TILE_EX_COUNT_COLS = _cols_slice(
    [
        TILE_FIELDS["own_exchange_given_count"],
        TILE_FIELDS["own_exchange_received_count"],
    ]
)
_PLAYER_BOOL_COLS = _cols_slice(
    [
        PLAYER_FIELDS["has_won"],
        PLAYER_FIELDS["pass_locked"],
        PLAYER_FIELDS["is_response_source"],
    ]
)
_PLAYER_SCALAR_COLS = (
    PLAYER_FIELDS["concealed_count"],
    PLAYER_FIELDS["meld_count"],
    PLAYER_FIELDS["kong_count"],
    PLAYER_FIELDS["discard_count"],
)
_PLAYER_MELD_KIND_COLS = _cols_slice(
    [PLAYER_FIELDS[f"meld_{i}_kind"] for i in range(MELD_SLOT_COUNT)]
)
_PLAYER_MELD_TILE_COLS = _cols_slice(
    [PLAYER_FIELDS[f"meld_{i}_tile"] for i in range(MELD_SLOT_COUNT)]
)
_PLAYER_MELD_SRC_COLS = _cols_slice(
    [PLAYER_FIELDS[f"meld_{i}_source"] for i in range(MELD_SLOT_COUNT)]
)
_GLOBAL_SCALAR_COLS = _cols_slice(
    [
        GLOBAL_FIELDS["wall_count"],
        GLOBAL_FIELDS["active_player_count"],
        GLOBAL_FIELDS["total_discard_records"],
    ]
)
_GLOBAL_TILE_COLS = (
    GLOBAL_FIELDS["drawn_tile"],
    GLOBAL_FIELDS["response_tile"],
    *(GLOBAL_FIELDS[f"own_exchange_given_{i}"] for i in range(MAX_ACTION_TILES)),
    *(GLOBAL_FIELDS[f"own_exchange_received_{i}"] for i in range(MAX_ACTION_TILES)),
)
_HIST_SEAT_COLS = _cols_slice(
    [HISTORY_FIELDS["actor_seat"], HISTORY_FIELDS["target_seat"]]
)
_HIST_BOOL_COLS = _cols_slice(
    [HISTORY_FIELDS["is_replacement_draw"], HISTORY_FIELDS["after_kong"]]
)
_HIST_TILE_COLS = (
    HISTORY_FIELDS["tile"],
    *(HISTORY_FIELDS[f"exchange_given_{i}"] for i in range(MAX_ACTION_TILES)),
    *(HISTORY_FIELDS[f"exchange_received_{i}"] for i in range(MAX_ACTION_TILES)),
)
_HIST_MISSING_COLS = _cols_slice(
    [HISTORY_FIELDS[f"missing_suit_seat_{i}"] for i in range(PLAYER_TOKEN_COUNT)]
)
_CAND_TILE_COLS = _cols_slice(
    [CANDIDATE_FIELDS[f"tile_{i}"] for i in range(MAX_ACTION_TILES)]
)
_HAS_F_RMS_NORM = hasattr(F, "rms_norm")
_MELD_KIND_PADDING = VOCABS["meld_kind"].padding


def _embedding(name: str, dim: int) -> nn.Embedding:
    vocab = VOCABS[name]
    return nn.Embedding(vocab.size, dim, padding_idx=vocab.padding)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        if _HAS_F_RMS_NORM:
            return F.rms_norm(
                x, (x.shape[-1],), self.weight.to(dtype=x.dtype), self.eps
            )
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(
            x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normed.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, ffn_hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * ffn_hidden, bias=False)
        self.w_down = nn.Linear(ffn_hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class MultiHeadAttention(nn.Module):
    """Multi-head self- or cross-attention backed by PyTorch SDPA."""

    def __init__(self, d_model: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        *,
        key_mask: Tensor | None = None,
    ) -> Tensor:
        batch, q_len, _ = query.shape
        if query is context:
            # Fuse Q/K/V into one GEMM for self-attention while keeping separate
            # q_proj/k_proj/v_proj parameters for checkpoint compatibility.
            weight = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
            )
            qkv = F.linear(query, weight).view(
                batch, q_len, 3, self.heads, self.head_dim
            )
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        else:
            kv_len = context.shape[1]
            q = (
                self.q_proj(query)
                .view(batch, q_len, self.heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self.k_proj(context)
                .view(batch, kv_len, self.heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(context)
                .view(batch, kv_len, self.heads, self.head_dim)
                .transpose(1, 2)
            )

        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
        )
        out = out.transpose(1, 2).contiguous().view(batch, q_len, self.d_model)
        return self.out_proj(out)


class TransformerEncoderLayer(nn.Module):
    """Pre-RMSNorm Transformer encoder block with SDPA self-attention and SwiGLU."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.self_attn = MultiHeadAttention(
            config.d_model, config.heads, dropout=config.dropout
        )
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config.d_model, config.ffn_hidden, dropout=config.dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, token_mask: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, key_mask=token_mask))
        return x + self.dropout(self.ffn(self.norm2(x)))


class CandidateDecoderLayer(nn.Module):
    """Pre-RMSNorm Candidate Cross-Attention block (no candidate self-attention)."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.norm_q = RMSNorm(config.d_model, eps=config.norm_eps)
        self.norm_kv = RMSNorm(config.d_model, eps=config.norm_eps)
        self.cross_attn = MultiHeadAttention(
            config.d_model, config.heads, dropout=config.dropout
        )
        self.norm_ffn = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config.d_model, config.ffn_hidden, dropout=config.dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, candidates: Tensor, memory: Tensor, memory_mask: Tensor
    ) -> Tensor:
        attn_out = self.cross_attn(
            self.norm_q(candidates), self.norm_kv(memory), key_mask=memory_mask
        )
        candidates = candidates + self.dropout(attn_out)
        return candidates + self.dropout(self.ffn(self.norm_ffn(candidates)))


class SharedDomainEmbeddings(nn.Module):
    """Domain-semantic base embeddings shared across all token and candidate encoders."""

    def __init__(self, d_sem: int) -> None:
        super().__init__()
        self.d_sem = d_sem
        self.tile = _embedding("tile", d_sem)
        self.suit = _embedding("suit", d_sem)
        self.seat = _embedding("relative_seat", d_sem)
        self.meld_kind = _embedding("meld_kind", d_sem)
        self.bool_code = _embedding("bool", d_sem)
        self.exchange_dir = _embedding("exchange_direction", d_sem)


def _sinusoidal_table(positions: Tensor, dim: int, dtype: torch.dtype) -> Tensor:
    """Compute sinusoidal positional vectors for integer positions ``[B, H]``."""

    half = dim // 2
    if half == 0:
        return torch.zeros(
            (*positions.shape, dim), device=positions.device, dtype=dtype
        )
    exponents = torch.arange(half, device=positions.device, dtype=torch.float32)
    inv_freq = torch.exp(-math.log(10000.0) * exponents / max(half, 1))
    angles = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq
    encoded = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
    if encoded.shape[-1] < dim:
        pad = torch.zeros(
            (*positions.shape, 1), device=positions.device, dtype=torch.float32
        )
        encoded = torch.cat((encoded, pad), dim=-1)
    return encoded.to(dtype=dtype)


class _HistoryTemporalEncoding(nn.Module):
    """Temporal position encoding applied exclusively to History tokens.

    Combines absolute chronological index (from earliest valid event) and
    recency offset (distance from latest valid event), both derived solely from
    ``history_mask`` so padding length never alters valid history tokens.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, history_mask: Tensor, *, dtype: torch.dtype) -> Tensor:
        valid_int = history_mask.long()
        pos = (valid_int.cumsum(dim=1) - 1).clamp(min=0)
        total = valid_int.sum(dim=1, keepdim=True)
        recency = (total - 1 - pos).clamp(min=0)

        dim_pos = self.d_model // 2
        dim_rec = self.d_model - dim_pos
        raw = torch.cat(
            (
                _sinusoidal_table(pos, dim_pos, dtype),
                _sinusoidal_table(recency, dim_rec, dtype),
            ),
            dim=-1,
        )
        return self.proj(raw)


class _TileTokenEncoder(nn.Module):
    _seat_ids: Tensor

    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.rank_emb = nn.Embedding(RANK_COUNT, d_sem)
        self.exchange_count_emb = _embedding("exchange_tile_count", d_sem)
        self.seat_meld_proj = nn.Linear(2 * d_sem, d_sem)
        # tile + suit + rank + seat_melds_agg + 3 bools + 2 exchange counts + 15 scaled counts
        in_dim = 9 * d_sem + _TILE_COUNT_WIDTH
        self.proj = nn.Linear(in_dim, d_model)
        self.register_buffer(
            "_seat_ids",
            torch.arange(PLAYER_TOKEN_COUNT, dtype=torch.int32),
            persistent=False,
        )

    def forward(self, tiles: Tensor, embeddings: SharedDomainEmbeddings) -> Tensor:
        tile_int = tiles.int()
        tile_e = embeddings.tile(tile_int[..., TILE_FIELDS["tile_id"]])
        suit_e = embeddings.suit(tile_int[..., TILE_FIELDS["suit"]])
        rank_e = self.rank_emb(tile_int[..., TILE_FIELDS["rank"]])

        dtype = tile_e.dtype
        counts = tiles[..., _TILE_COUNT_COLS].to(dtype=dtype) * (
            1.0 / float(MAX_TILE_COPIES)
        )

        meld_e = embeddings.meld_kind(
            tile_int[..., _TILE_MELD_SEAT_COLS]
        )  # [B, 27, 4, d_sem]
        seat_e = (
            embeddings.seat(self._seat_ids)
            .view(1, 1, PLAYER_TOKEN_COUNT, -1)
            .expand_as(meld_e)
        )
        seat_meld_agg = F.silu(
            self.seat_meld_proj(torch.cat((meld_e, seat_e), dim=-1))
        ).sum(dim=-2)

        bool_e = embeddings.bool_code(tile_int[..., _TILE_BOOL_COLS]).flatten(-2)
        ex_counts_e = self.exchange_count_emb(
            tile_int[..., _TILE_EX_COUNT_COLS]
        ).flatten(-2)

        features = torch.cat(
            (
                tile_e,
                suit_e,
                rank_e,
                seat_meld_agg,
                bool_e,
                ex_counts_e,
                counts,
            ),
            dim=-1,
        )
        return self.proj(features)


class _PlayerTokenEncoder(nn.Module):
    _scalar_cols: Tensor
    _scalar_inv: Tensor

    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.meld_slot_proj = nn.Linear(3 * d_sem, d_sem)
        # seat + missing_suit + 3 bools + meld_set_agg + 5 numeric scalars
        in_dim = 6 * d_sem + 5
        self.proj = nn.Linear(in_dim, d_model)
        self.register_buffer(
            "_scalar_cols",
            torch.tensor(_PLAYER_SCALAR_COLS, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_scalar_inv",
            torch.tensor(
                (
                    1.0 / float(MAX_CONCEALED_TILES),
                    1.0 / float(MELD_SLOT_COUNT),
                    1.0 / float(MELD_SLOT_COUNT),
                    1.0 / float(MAX_DISCARDS),
                ),
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def forward(
        self,
        players: Tensor,
        player_scores: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        p_int = players.int()
        seat_e = embeddings.seat(p_int[..., PLAYER_FIELDS["relative_seat"]])
        missing_e = embeddings.suit(p_int[..., PLAYER_FIELDS["missing_suit"]])
        bool_e = embeddings.bool_code(p_int[..., _PLAYER_BOOL_COLS]).flatten(-2)

        # Order-invariant aggregation over occupied meld slots (padding slots masked out).
        m_kinds = p_int[..., _PLAYER_MELD_KIND_COLS]
        occupied = (m_kinds != _MELD_KIND_PADDING).unsqueeze(-1)
        slot_in = torch.cat(
            (
                embeddings.meld_kind(m_kinds),
                embeddings.tile(p_int[..., _PLAYER_MELD_TILE_COLS]),
                embeddings.seat(p_int[..., _PLAYER_MELD_SRC_COLS]),
            ),
            dim=-1,
        )
        dtype = seat_e.dtype
        meld_agg = (
            F.silu(self.meld_slot_proj(slot_in)) * occupied.to(dtype=dtype)
        ).sum(dim=-2)

        counts = players[..., self._scalar_cols].to(dtype=dtype) * self._scalar_inv.to(
            dtype=dtype
        )
        score_scaled = (
            torch.asinh(player_scores.float() * (1.0 / _SCORE_SCALE))
            .to(dtype=dtype)
            .unsqueeze(-1)
        )

        features = torch.cat(
            (seat_e, missing_e, bool_e, meld_agg, counts, score_scaled), dim=-1
        )
        return self.proj(features)


class _GlobalTokenEncoder(nn.Module):
    _tile_cols: Tensor
    _scalar_inv: Tensor

    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.stage_emb = _embedding("stage", d_sem)
        self.turn_kind_emb = _embedding("turn_kind", d_sem)
        self.response_kind_emb = _embedding("response_kind", d_sem)
        self.exchange_status_emb = _embedding("exchange_memory_status", d_sem)
        self.hist_avail_emb = _embedding("history_availability", d_sem)
        self.draws_avail_emb = _embedding("history_availability", d_sem)
        # 13 semantic vectors + 4 numeric scalars
        in_dim = 13 * d_sem + 4
        self.proj = nn.Linear(in_dim, d_model)
        self.register_buffer(
            "_tile_cols",
            torch.tensor(_GLOBAL_TILE_COLS, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_scalar_inv",
            torch.tensor(
                (
                    1.0 / float(MAX_WALL_TILES),
                    1.0 / float(PLAYER_TOKEN_COUNT),
                    1.0 / float(MAX_DISCARDS),
                ),
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def forward(
        self,
        global_features: Tensor,
        history_lengths: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        g_int = global_features.int()
        ex_dir_e = embeddings.exchange_dir(
            g_int[:, GLOBAL_FIELDS["exchange_direction"]]
        )
        stage_e = self.stage_emb(g_int[:, GLOBAL_FIELDS["stage"]])
        turn_e = self.turn_kind_emb(g_int[:, GLOBAL_FIELDS["turn_kind"]])
        resp_kind_e = self.response_kind_emb(g_int[:, GLOBAL_FIELDS["response_kind"]])
        resp_src_e = embeddings.seat(g_int[:, GLOBAL_FIELDS["response_source"]])
        pass_lock_e = embeddings.bool_code(g_int[:, GLOBAL_FIELDS["own_pass_locked"]])
        ex_status_e = self.exchange_status_emb(
            g_int[:, GLOBAL_FIELDS["own_exchange_status"]]
        )
        # Batch all shared tile lookups (drawn, response, and given/received exchange triples).
        tiles_all = embeddings.tile(g_int[:, self._tile_cols])
        drawn_e = tiles_all[:, 0]
        resp_tile_e = tiles_all[:, 1]
        ex_given_end = 2 + MAX_ACTION_TILES
        ex_given_e = tiles_all[:, 2:ex_given_end].sum(dim=-2)
        ex_recv_e = tiles_all[:, ex_given_end:].sum(dim=-2)
        hist_avail_e = self.hist_avail_emb(
            g_int[:, GLOBAL_FIELDS["history_availability"]]
        )
        draws_avail_e = self.draws_avail_emb(
            g_int[:, GLOBAL_FIELDS["own_draws_availability"]]
        )

        dtype = ex_dir_e.dtype
        counts = global_features[:, _GLOBAL_SCALAR_COLS].to(
            dtype=dtype
        ) * self._scalar_inv.to(dtype=dtype)
        hist_len_scaled = (
            torch.log1p(history_lengths.float()) * (1.0 / _HISTORY_LEN_LOG_NORM)
        ).to(dtype=dtype).unsqueeze(-1)

        features = torch.cat(
            (
                ex_dir_e,
                stage_e,
                turn_e,
                drawn_e,
                resp_kind_e,
                resp_tile_e,
                resp_src_e,
                pass_lock_e,
                ex_status_e,
                ex_given_e,
                ex_recv_e,
                hist_avail_e,
                draws_avail_e,
                counts,
                hist_len_scaled,
            ),
            dim=-1,
        )
        return self.proj(features).unsqueeze(1)  # [B, 1, d_model]


class _HistoryTokenEncoder(nn.Module):
    _tile_cols: Tensor

    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.kind_emb = _embedding("history_event_kind", d_sem)
        self.win_method_emb = _embedding("win_method", d_sem)
        self.win_fan_emb = _embedding("fan", d_sem)
        # 10 scalar fields + 2 exchange multiset sums + 4 per-seat missing suits = 16 * d_sem
        in_dim = 16 * d_sem
        self.proj = nn.Linear(in_dim, d_model)
        self.register_buffer(
            "_tile_cols",
            torch.tensor(_HIST_TILE_COLS, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        history: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        h_int = history.int()
        kind_e = self.kind_emb(h_int[..., HISTORY_FIELDS["kind"]])
        seats_e = embeddings.seat(h_int[..., _HIST_SEAT_COLS]).flatten(-2)
        tiles_all = embeddings.tile(h_int[..., self._tile_cols])
        tile_e = tiles_all[..., 0, :]
        ex_given_end = 1 + MAX_ACTION_TILES
        ex_given_e = tiles_all[..., 1:ex_given_end, :].sum(dim=-2)
        ex_recv_e = tiles_all[..., ex_given_end:, :].sum(dim=-2)
        bools_e = embeddings.bool_code(h_int[..., _HIST_BOOL_COLS]).flatten(-2)
        meld_e = embeddings.meld_kind(h_int[..., HISTORY_FIELDS["meld_kind"]])
        win_m_e = self.win_method_emb(h_int[..., HISTORY_FIELDS["win_method"]])
        win_f_e = self.win_fan_emb(h_int[..., HISTORY_FIELDS["win_fan"]])
        ex_dir_e = embeddings.exchange_dir(
            h_int[..., HISTORY_FIELDS["exchange_direction"]]
        )
        missing_e = embeddings.suit(h_int[..., _HIST_MISSING_COLS]).flatten(-2)

        features = torch.cat(
            (
                kind_e,
                seats_e,
                tile_e,
                bools_e,
                meld_e,
                win_m_e,
                win_f_e,
                ex_dir_e,
                ex_given_e,
                ex_recv_e,
                missing_e,
            ),
            dim=-1,
        )
        return self.proj(features)


@dataclass(frozen=True)
class EncodedState:
    """Encoded state token memory and pooled global representation."""

    tokens: Tensor  # [B, 32 + H, d_model]
    token_mask: Tensor  # bool[B, 32 + H]
    pooled: Tensor  # [B, d_model] (encoded Global token)


class MahjongStateEncoder(nn.Module):
    """Reusable Encoder-only Transformer over Global, Player, Tile, and History tokens."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.d_sem = max(8, config.d_model // 4)
        self.embeddings = SharedDomainEmbeddings(self.d_sem)
        self.token_type_emb = nn.Embedding(_TOKEN_TYPE_COUNT, config.d_model)
        self.tile_encoder = _TileTokenEncoder(self.d_sem, config.d_model)
        self.player_encoder = _PlayerTokenEncoder(self.d_sem, config.d_model)
        self.global_encoder = _GlobalTokenEncoder(self.d_sem, config.d_model)
        self.history_encoder = _HistoryTokenEncoder(self.d_sem, config.d_model)
        self.history_temporal = _HistoryTemporalEncoding(config.d_model)
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(config) for _ in range(config.layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        _init_transformer_module(
            self, residual_scale=1.0 / math.sqrt(2 * config.layers)
        )

    @property
    def output_dim(self) -> int:
        return self.config.d_model

    def forward(self, inputs: DecisionInputsV2) -> EncodedState:
        global_tok = self.global_encoder(
            inputs.global_features, inputs.history_lengths, self.embeddings
        )
        player_tok = self.player_encoder(
            inputs.players, inputs.player_scores, self.embeddings
        )
        tile_tok = self.tile_encoder(inputs.tiles, self.embeddings)
        type_weights = self.token_type_emb.weight.to(dtype=global_tok.dtype)
        global_tok = global_tok + type_weights[_TOKEN_TYPE_GLOBAL]
        player_tok = player_tok + type_weights[_TOKEN_TYPE_PLAYER]
        tile_tok = tile_tok + type_weights[_TOKEN_TYPE_TILE]
        # Keep empty history in the graph: even a zero-event window must
        # initialize the same AdamW slots as a fully masked padded batch.
        history = self.history_encoder(inputs.history, self.embeddings)
        temporal = self.history_temporal(inputs.history_mask, dtype=history.dtype)
        history = history + type_weights[_TOKEN_TYPE_HISTORY] + temporal

        # Padded positions are never attention keys. Clear them once at the output.
        tokens = torch.cat((global_tok, player_tok, tile_tok, history), dim=1)
        static_mask = torch.ones(
            (inputs.batch_size, 1 + PLAYER_TOKEN_COUNT + TILE_TOKEN_COUNT),
            device=tokens.device,
            dtype=torch.bool,
        )
        token_mask = torch.cat((static_mask, inputs.history_mask), dim=1)

        for layer in self.layers:
            tokens = layer(tokens, token_mask)
        tokens = self.final_norm(tokens)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return EncodedState(
            tokens=tokens, token_mask=token_mask, pooled=tokens[:, 0, :]
        )


class CandidateCrossAttentionDecoder(nn.Module):
    """Order- and position-independent Candidate Cross-Attention scorer.

    Shares ``tile`` and ``suit`` embeddings from :class:`SharedDomainEmbeddings`.
    Exchange tile parameters use order-invariant DeepSets multiset aggregation
    over valid tile slots (``tile_id < 27``).
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.d_sem = max(8, config.d_model // 4)
        self.action_kind_emb = _embedding("action_kind", self.d_sem)
        self.tile_count_emb = nn.Embedding(MAX_ACTION_TILES + 1, self.d_sem)
        self.tile_param_phi = nn.Linear(self.d_sem, self.d_sem)
        # action_kind + tile_multiset + tile_count + suit
        self.candidate_proj = nn.Linear(4 * self.d_sem, config.d_model)
        self.layers = nn.ModuleList(
            [CandidateDecoderLayer(config) for _ in range(config.decoder_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.logit_head = nn.Linear(config.d_model, 1)
        _init_transformer_module(
            self, residual_scale=1.0 / math.sqrt(2 * config.decoder_layers)
        )

    def encode_candidates(
        self,
        candidates: Tensor,
        candidate_mask: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        c_int = candidates.int()
        kind_e = self.action_kind_emb(c_int[..., CANDIDATE_FIELDS["kind"]])
        tile_ids = c_int[..., _CAND_TILE_COLS]
        real_tile_mask = (tile_ids < TILE_TOKEN_COUNT).unsqueeze(-1)
        tile_phi = F.silu(self.tile_param_phi(embeddings.tile(tile_ids)))
        # Order-invariant multiset sum over real tile parameters (0, 1, or 3 tiles).
        tile_multiset = (tile_phi * real_tile_mask.to(dtype=tile_phi.dtype)).sum(dim=-2)
        count_e = self.tile_count_emb(c_int[..., CANDIDATE_FIELDS["tile_count"]])
        suit_e = embeddings.suit(c_int[..., CANDIDATE_FIELDS["suit"]])

        features = torch.cat((kind_e, tile_multiset, count_e, suit_e), dim=-1)
        queries = self.candidate_proj(features)
        return queries.masked_fill(~candidate_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        candidates: Tensor,
        candidate_mask: Tensor,
        encoded_state: EncodedState,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        queries = self.encode_candidates(candidates, candidate_mask, embeddings)
        memory = encoded_state.tokens
        memory_mask = encoded_state.token_mask
        for layer in self.layers:
            queries = layer(queries, memory, memory_mask)
        queries = self.final_norm(queries)
        queries = queries.masked_fill(~candidate_mask.unsqueeze(-1), 0.0)
        return self.logit_head(queries).squeeze(-1)


class MahjongValueHead(nn.Module):
    """Reusable scalar value head operating on encoded state representations."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.hidden = nn.Linear(config.d_model, config.d_model)
        self.out = nn.Linear(config.d_model, 1)
        _init_transformer_module(self, residual_scale=1.0)

    def forward(self, state: EncodedState | Tensor) -> Tensor:
        pooled = state.pooled if isinstance(state, EncodedState) else state
        h = F.silu(self.hidden(self.norm(pooled)))
        return self.out(h).squeeze(-1)


class MahjongValueNetwork(nn.Module):
    """Value network pairing a reusable :class:`MahjongStateEncoder` and :class:`MahjongValueHead`."""

    def __init__(
        self,
        state_encoder: MahjongStateEncoder,
        value_head: MahjongValueHead | None = None,
    ) -> None:
        super().__init__()
        self.config = state_encoder.config
        self.state_encoder = state_encoder
        if value_head is None:
            value_head = MahjongValueHead(self.config).to(
                next(state_encoder.parameters())
            )
        self.value_head = value_head

    @classmethod
    def from_config(
        cls, config: TransformerConfig | None = None
    ) -> MahjongValueNetwork:
        resolved = config if config is not None else TransformerConfig()
        return cls(MahjongStateEncoder(resolved))

    @classmethod
    def from_policy(
        cls,
        policy: MahjongTransformerPolicy,
        *,
        share_encoder: bool = False,
    ) -> MahjongValueNetwork:
        """Create a value network reusing or cloning ``policy.state_encoder``."""

        encoder = (
            policy.state_encoder
            if share_encoder
            else copy.deepcopy(policy.state_encoder)
        )
        return cls(encoder)

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    def forward(
        self, inputs: DecisionInputsV2, *, validate: bool = True
    ) -> Tensor:
        validate_decision_inputs_v2(inputs, check_values=validate)
        encoded = self.state_encoder(inputs)
        return self.value_head(encoded)


class MahjongTransformerPolicy(nn.Module):
    """Unified Encoding v2 policy: Encoder-only Transformer + Candidate Cross-Attention."""

    def __init__(self, config: TransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else TransformerConfig()
        self.state_encoder = MahjongStateEncoder(self.config)
        self.candidate_decoder = CandidateCrossAttentionDecoder(self.config)
        self.float()

    @property
    def encoding_version(self) -> int:
        return self.config.encoding_version

    def encode_state(
        self, inputs: DecisionInputsV2, *, validate: bool = True
    ) -> EncodedState:
        """Encode the player-visible observation once for policy and/or value heads."""

        validate_decision_inputs_v2(inputs, check_values=validate)
        return self.state_encoder(inputs)

    def score_encoded(
        self,
        encoded_state: EncodedState,
        candidates: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Score candidate intents against an already encoded state memory."""

        if candidates.ndim != 3 or candidates.shape[0] != encoded_state.tokens.shape[0]:
            raise DataError(
                f"candidates batch shape {tuple(candidates.shape)} does not match "
                f"encoded state batch {encoded_state.tokens.shape[0]}"
            )
        if candidate_mask.shape != candidates.shape[:2]:
            raise DataError(
                "candidate_mask must match the candidate batch and count dimensions"
            )
        return self.candidate_decoder(
            candidates,
            candidate_mask,
            encoded_state,
            self.state_encoder.embeddings,
        )

    def score(
        self, inputs: DecisionInputsV2, *, validate: bool = True
    ) -> Tensor:
        """Return one logit per candidate position ``[B, C]``."""

        encoded = self.encode_state(inputs, validate=validate)
        return self.score_encoded(encoded, inputs.candidates, inputs.candidate_mask)

    def forward(
        self, inputs: DecisionInputsV2, *, validate: bool = True
    ) -> Tensor:
        return self.score(inputs, validate=validate)


def _init_transformer_module(module: nn.Module, *, residual_scale: float) -> None:
    for name, submodule in module.named_modules():
        if isinstance(submodule, nn.Linear):
            if name.endswith(("logit_head", "out")):
                nn.init.normal_(submodule.weight, mean=0.0, std=0.02)
            else:
                gain = residual_scale if name.endswith(("out_proj", "w_down")) else 1.0
                nn.init.xavier_uniform_(submodule.weight, gain=gain)
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)
        elif isinstance(submodule, nn.Embedding):
            std = min(0.1, 1.0 / math.sqrt(submodule.embedding_dim))
            nn.init.normal_(submodule.weight, mean=0.0, std=std)
            if submodule.padding_idx is not None:
                with torch.no_grad():
                    submodule.weight[submodule.padding_idx].zero_()
        elif isinstance(submodule, RMSNorm):
            nn.init.ones_(submodule.weight)
