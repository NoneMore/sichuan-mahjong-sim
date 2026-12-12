"""Unified Encoding v2 Mahjong Transformer architecture.

Architecture overview
---------------------
- **Shared domain-semantic embeddings** for core Mahjong concepts (tile, suit,
  relative seat, meld kind, 5-state boolean, exchange direction) shared across
  Tile, Player, Global, History, and Candidate encoders.
- **Independent token type embeddings** for Global, Player, Tile, and History
  token families.
- **Temporal position representation** applied *only* to the chronological
  History sequence (computed purely from valid history positions so padding
  length never alters valid representations).
- **Encoder-only Transformer** using Pre-RMSNorm, PyTorch SDPA, SwiGLU FFN, and
  residual connections.
- **Candidate Cross-Attention Decoder** that attends from each candidate query
  independently into the encoded state memory without candidate positional
  encodings or candidate-to-candidate order dependence. Exchange triple tile
  parameters use order-invariant multiset aggregation.
- **Reusable State Encoder and Value Head** supporting both independent-Critic
  and shared-backbone value estimation.
"""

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

_TILE_ID_COL = TILE_FIELDS["tile_id"]
_TILE_SUIT_COL = TILE_FIELDS["suit"]
_TILE_RANK_COL = TILE_FIELDS["rank"]
_TILE_COUNT_COLS = (
    TILE_FIELDS["own_hand_count"],
    TILE_FIELDS["public_visible_count"],
    TILE_FIELDS["actor_known_count"],
    TILE_FIELDS["discard_unclaimed_seat_0"],
    TILE_FIELDS["discard_unclaimed_seat_1"],
    TILE_FIELDS["discard_unclaimed_seat_2"],
    TILE_FIELDS["discard_unclaimed_seat_3"],
    TILE_FIELDS["discard_meld_claimed_seat_0"],
    TILE_FIELDS["discard_meld_claimed_seat_1"],
    TILE_FIELDS["discard_meld_claimed_seat_2"],
    TILE_FIELDS["discard_meld_claimed_seat_3"],
    TILE_FIELDS["discard_hu_claimed_seat_0"],
    TILE_FIELDS["discard_hu_claimed_seat_1"],
    TILE_FIELDS["discard_hu_claimed_seat_2"],
    TILE_FIELDS["discard_hu_claimed_seat_3"],
)
_TILE_MELD_SEAT_COLS = (
    TILE_FIELDS["meld_kind_seat_0"],
    TILE_FIELDS["meld_kind_seat_1"],
    TILE_FIELDS["meld_kind_seat_2"],
    TILE_FIELDS["meld_kind_seat_3"],
)
_TILE_BOOL_COLS = (
    TILE_FIELDS["is_drawn_tile"],
    TILE_FIELDS["is_response_tile"],
    TILE_FIELDS["is_own_missing_suit"],
)
_TILE_EX_GIVEN_COL = TILE_FIELDS["own_exchange_given_count"]
_TILE_EX_RECV_COL = TILE_FIELDS["own_exchange_received_count"]

_PLAYER_SEAT_COL = PLAYER_FIELDS["relative_seat"]
_PLAYER_CONCEALED_COL = PLAYER_FIELDS["concealed_count"]
_PLAYER_MISSING_SUIT_COL = PLAYER_FIELDS["missing_suit"]
_PLAYER_HAS_WON_COL = PLAYER_FIELDS["has_won"]
_PLAYER_PASS_LOCKED_COL = PLAYER_FIELDS["pass_locked"]
_PLAYER_IS_RESP_SRC_COL = PLAYER_FIELDS["is_response_source"]
_PLAYER_MELD_COUNT_COL = PLAYER_FIELDS["meld_count"]
_PLAYER_KONG_COUNT_COL = PLAYER_FIELDS["kong_count"]
_PLAYER_DISCARD_COUNT_COL = PLAYER_FIELDS["discard_count"]
_PLAYER_MELD_KIND_COLS = tuple(
    PLAYER_FIELDS[f"meld_{slot}_kind"] for slot in range(MELD_SLOT_COUNT)
)
_PLAYER_MELD_TILE_COLS = tuple(
    PLAYER_FIELDS[f"meld_{slot}_tile"] for slot in range(MELD_SLOT_COUNT)
)
_PLAYER_MELD_SRC_COLS = tuple(
    PLAYER_FIELDS[f"meld_{slot}_source"] for slot in range(MELD_SLOT_COUNT)
)

_GLOBAL_WALL_COL = GLOBAL_FIELDS["wall_count"]
_GLOBAL_ACTIVE_COL = GLOBAL_FIELDS["active_player_count"]
_GLOBAL_DISCARDS_COL = GLOBAL_FIELDS["total_discard_records"]
_GLOBAL_EX_DIR_COL = GLOBAL_FIELDS["exchange_direction"]
_GLOBAL_STAGE_COL = GLOBAL_FIELDS["stage"]
_GLOBAL_TURN_KIND_COL = GLOBAL_FIELDS["turn_kind"]
_GLOBAL_DRAWN_TILE_COL = GLOBAL_FIELDS["drawn_tile"]
_GLOBAL_RESP_KIND_COL = GLOBAL_FIELDS["response_kind"]
_GLOBAL_RESP_TILE_COL = GLOBAL_FIELDS["response_tile"]
_GLOBAL_RESP_SRC_COL = GLOBAL_FIELDS["response_source"]
_GLOBAL_PASS_LOCKED_COL = GLOBAL_FIELDS["own_pass_locked"]
_GLOBAL_EX_STATUS_COL = GLOBAL_FIELDS["own_exchange_status"]
_GLOBAL_EX_GIVEN_COLS = (
    GLOBAL_FIELDS["own_exchange_given_0"],
    GLOBAL_FIELDS["own_exchange_given_1"],
    GLOBAL_FIELDS["own_exchange_given_2"],
)
_GLOBAL_EX_RECV_COLS = (
    GLOBAL_FIELDS["own_exchange_received_0"],
    GLOBAL_FIELDS["own_exchange_received_1"],
    GLOBAL_FIELDS["own_exchange_received_2"],
)
_GLOBAL_HIST_AVAIL_COL = GLOBAL_FIELDS["history_availability"]
_GLOBAL_DRAWS_AVAIL_COL = GLOBAL_FIELDS["own_draws_availability"]

_HIST_KIND_COL = HISTORY_FIELDS["kind"]
_HIST_ACTOR_COL = HISTORY_FIELDS["actor_seat"]
_HIST_TARGET_COL = HISTORY_FIELDS["target_seat"]
_HIST_TILE_COL = HISTORY_FIELDS["tile"]
_HIST_REPL_COL = HISTORY_FIELDS["is_replacement_draw"]
_HIST_AFTER_KONG_COL = HISTORY_FIELDS["after_kong"]
_HIST_MELD_KIND_COL = HISTORY_FIELDS["meld_kind"]
_HIST_WIN_METHOD_COL = HISTORY_FIELDS["win_method"]
_HIST_WIN_FAN_COL = HISTORY_FIELDS["win_fan"]
_HIST_EX_DIR_COL = HISTORY_FIELDS["exchange_direction"]
_HIST_EX_GIVEN_COLS = (
    HISTORY_FIELDS["exchange_given_0"],
    HISTORY_FIELDS["exchange_given_1"],
    HISTORY_FIELDS["exchange_given_2"],
)
_HIST_EX_RECV_COLS = (
    HISTORY_FIELDS["exchange_received_0"],
    HISTORY_FIELDS["exchange_received_1"],
    HISTORY_FIELDS["exchange_received_2"],
)
_HIST_MISSING_COLS = (
    HISTORY_FIELDS["missing_suit_seat_0"],
    HISTORY_FIELDS["missing_suit_seat_1"],
    HISTORY_FIELDS["missing_suit_seat_2"],
    HISTORY_FIELDS["missing_suit_seat_3"],
)

_CAND_KIND_COL = CANDIDATE_FIELDS["kind"]
_CAND_TILE_COLS = (
    CANDIDATE_FIELDS["tile_0"],
    CANDIDATE_FIELDS["tile_1"],
    CANDIDATE_FIELDS["tile_2"],
)
_CAND_TILE_COUNT_COL = CANDIDATE_FIELDS["tile_count"]
_CAND_SUIT_COL = CANDIDATE_FIELDS["suit"]

_MELD_KIND_PADDING_ID = int(VOCABS["meld_kind"].padding)  # type: ignore[arg-type]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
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
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        if self.dropout > 0.0 and self.training:
            hidden = F.dropout(hidden, p=self.dropout, training=True)
        return self.w_down(hidden)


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
        kv_len = context.shape[1]

        q = self.q_proj(query).view(batch, q_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).view(batch, kv_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).view(batch, kv_len, self.heads, self.head_dim).transpose(1, 2)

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
        self.dropout = config.dropout

    def forward(self, x: Tensor, token_mask: Tensor) -> Tensor:
        h = self.norm1(x)
        attn_out = self.self_attn(h, h, key_mask=token_mask)
        if self.dropout > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.dropout, training=True)
        x = x + attn_out

        ffn_out = self.ffn(self.norm2(x))
        if self.dropout > 0.0 and self.training:
            ffn_out = F.dropout(ffn_out, p=self.dropout, training=True)
        return x + ffn_out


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
        self.dropout = config.dropout

    def forward(self, candidates: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        attn_out = self.cross_attn(
            self.norm_q(candidates), self.norm_kv(memory), key_mask=memory_mask
        )
        if self.dropout > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.dropout, training=True)
        candidates = candidates + attn_out

        ffn_out = self.ffn(self.norm_ffn(candidates))
        if self.dropout > 0.0 and self.training:
            ffn_out = F.dropout(ffn_out, p=self.dropout, training=True)
        return candidates + ffn_out


class SharedDomainEmbeddings(nn.Module):
    """Domain-semantic base embeddings shared across all token and candidate encoders."""

    def __init__(self, d_sem: int) -> None:
        super().__init__()
        self.d_sem = d_sem
        self.tile = nn.Embedding(
            VOCABS["tile"].size, d_sem, padding_idx=VOCABS["tile"].padding
        )
        self.suit = nn.Embedding(
            VOCABS["suit"].size, d_sem, padding_idx=VOCABS["suit"].padding
        )
        self.seat = nn.Embedding(
            VOCABS["relative_seat"].size,
            d_sem,
            padding_idx=VOCABS["relative_seat"].padding,
        )
        self.meld_kind = nn.Embedding(
            VOCABS["meld_kind"].size, d_sem, padding_idx=VOCABS["meld_kind"].padding
        )
        self.bool_code = nn.Embedding(
            VOCABS["bool"].size, d_sem, padding_idx=VOCABS["bool"].padding
        )
        self.exchange_dir = nn.Embedding(
            VOCABS["exchange_direction"].size,
            d_sem,
            padding_idx=VOCABS["exchange_direction"].padding,
        )


def _sinusoidal_table(positions: Tensor, dim: int, dtype: torch.dtype) -> Tensor:
    """Compute sinusoidal positional vectors for integer positions ``[B, H]``."""

    half = dim // 2
    if half == 0:
        return torch.zeros((*positions.shape, dim), device=positions.device, dtype=dtype)
    exponents = torch.arange(half, device=positions.device, dtype=torch.float32)
    inv_freq = torch.exp(-math.log(10000.0) * exponents / max(half, 1))
    angles = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq
    encoded = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
    if encoded.shape[-1] < dim:
        pad = torch.zeros((*positions.shape, 1), device=positions.device, dtype=torch.float32)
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
        batch, seq_len = history_mask.shape
        if seq_len == 0:
            return torch.empty(
                (batch, 0, self.d_model), device=history_mask.device, dtype=dtype
            )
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
        encoded = self.proj(raw)
        return encoded.masked_fill(~history_mask.unsqueeze(-1), 0.0)


class _TileTokenEncoder(nn.Module):
    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.rank_emb = nn.Embedding(RANK_COUNT, d_sem)
        self.exchange_count_emb = nn.Embedding(
            VOCABS["exchange_tile_count"].size,
            d_sem,
            padding_idx=VOCABS["exchange_tile_count"].padding,
        )
        self.seat_meld_proj = nn.Linear(2 * d_sem, d_sem)
        # tile + suit + rank + seat_melds_agg + 3 bools + 2 exchange counts + 15 scaled counts
        in_dim = 9 * d_sem + len(_TILE_COUNT_COLS)
        self.proj = nn.Linear(in_dim, d_model)

    def forward(self, tiles: Tensor, embeddings: SharedDomainEmbeddings) -> Tensor:
        tile_long = tiles.long()
        tile_e = embeddings.tile(tile_long[..., _TILE_ID_COL])
        suit_e = embeddings.suit(tile_long[..., _TILE_SUIT_COL])
        rank_e = self.rank_emb(tile_long[..., _TILE_RANK_COL])

        dtype = tile_e.dtype
        counts = tiles[..., list(_TILE_COUNT_COLS)].to(dtype=dtype) / float(MAX_TILE_COPIES)

        meld_kinds = tile_long[..., list(_TILE_MELD_SEAT_COLS)]
        meld_e = embeddings.meld_kind(meld_kinds)  # [B, 27, 4, d_sem]
        seat_ids = torch.arange(PLAYER_TOKEN_COUNT, device=tiles.device, dtype=torch.long)
        seat_e = embeddings.seat(seat_ids).view(1, 1, PLAYER_TOKEN_COUNT, -1).expand_as(meld_e)
        seat_meld_agg = F.silu(
            self.seat_meld_proj(torch.cat((meld_e, seat_e), dim=-1))
        ).sum(dim=-2)

        bool_e = embeddings.bool_code(tile_long[..., list(_TILE_BOOL_COLS)]).flatten(-2)
        ex_given_e = self.exchange_count_emb(tile_long[..., _TILE_EX_GIVEN_COL])
        ex_recv_e = self.exchange_count_emb(tile_long[..., _TILE_EX_RECV_COL])

        features = torch.cat(
            (tile_e, suit_e, rank_e, seat_meld_agg, bool_e, ex_given_e, ex_recv_e, counts),
            dim=-1,
        )
        return self.proj(features)


class _PlayerTokenEncoder(nn.Module):
    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.meld_slot_proj = nn.Linear(3 * d_sem, d_sem)
        # seat + missing_suit + 3 bools + meld_set_agg + 5 numeric scalars
        in_dim = 6 * d_sem + 5
        self.proj = nn.Linear(in_dim, d_model)

    def forward(
        self,
        players: Tensor,
        player_scores: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        p_long = players.long()
        seat_e = embeddings.seat(p_long[..., _PLAYER_SEAT_COL])
        missing_e = embeddings.suit(p_long[..., _PLAYER_MISSING_SUIT_COL])
        bool_e = torch.cat(
            (
                embeddings.bool_code(p_long[..., _PLAYER_HAS_WON_COL]),
                embeddings.bool_code(p_long[..., _PLAYER_PASS_LOCKED_COL]),
                embeddings.bool_code(p_long[..., _PLAYER_IS_RESP_SRC_COL]),
            ),
            dim=-1,
        )

        # Order-invariant aggregation over occupied meld slots (padding slots masked out).
        m_kinds = p_long[..., list(_PLAYER_MELD_KIND_COLS)]
        m_tiles = p_long[..., list(_PLAYER_MELD_TILE_COLS)]
        m_srcs = p_long[..., list(_PLAYER_MELD_SRC_COLS)]
        occupied = (m_kinds != _MELD_KIND_PADDING_ID).unsqueeze(-1)
        slot_in = torch.cat(
            (
                embeddings.meld_kind(m_kinds),
                embeddings.tile(m_tiles),
                embeddings.seat(m_srcs),
            ),
            dim=-1,
        )
        meld_agg = (
            F.silu(self.meld_slot_proj(slot_in)) * occupied.to(dtype=seat_e.dtype)
        ).sum(dim=-2)

        dtype = seat_e.dtype
        concealed = players[..., _PLAYER_CONCEALED_COL].to(dtype=dtype) / float(
            MAX_CONCEALED_TILES
        )
        meld_cnt = players[..., _PLAYER_MELD_COUNT_COL].to(dtype=dtype) / float(
            MELD_SLOT_COUNT
        )
        kong_cnt = players[..., _PLAYER_KONG_COUNT_COL].to(dtype=dtype) / float(
            MELD_SLOT_COUNT
        )
        disc_cnt = players[..., _PLAYER_DISCARD_COUNT_COL].to(dtype=dtype) / float(
            MAX_DISCARDS
        )
        score_scaled = torch.asinh(player_scores.float() / _SCORE_SCALE).to(dtype=dtype)
        scalars = torch.stack(
            (concealed, meld_cnt, kong_cnt, disc_cnt, score_scaled), dim=-1
        )

        features = torch.cat((seat_e, missing_e, bool_e, meld_agg, scalars), dim=-1)
        return self.proj(features)


class _GlobalTokenEncoder(nn.Module):
    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.stage_emb = nn.Embedding(
            VOCABS["stage"].size, d_sem, padding_idx=VOCABS["stage"].padding
        )
        self.turn_kind_emb = nn.Embedding(
            VOCABS["turn_kind"].size, d_sem, padding_idx=VOCABS["turn_kind"].padding
        )
        self.response_kind_emb = nn.Embedding(
            VOCABS["response_kind"].size,
            d_sem,
            padding_idx=VOCABS["response_kind"].padding,
        )
        self.exchange_status_emb = nn.Embedding(
            VOCABS["exchange_memory_status"].size,
            d_sem,
            padding_idx=VOCABS["exchange_memory_status"].padding,
        )
        self.hist_avail_emb = nn.Embedding(VOCABS["history_availability"].size, d_sem)
        self.draws_avail_emb = nn.Embedding(VOCABS["history_availability"].size, d_sem)
        # 13 semantic vectors + 4 numeric scalars
        in_dim = 13 * d_sem + 4
        self.proj = nn.Linear(in_dim, d_model)

    def forward(
        self,
        global_features: Tensor,
        history_lengths: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        g_long = global_features.long()
        ex_dir_e = embeddings.exchange_dir(g_long[:, _GLOBAL_EX_DIR_COL])
        stage_e = self.stage_emb(g_long[:, _GLOBAL_STAGE_COL])
        turn_e = self.turn_kind_emb(g_long[:, _GLOBAL_TURN_KIND_COL])
        drawn_e = embeddings.tile(g_long[:, _GLOBAL_DRAWN_TILE_COL])
        resp_kind_e = self.response_kind_emb(g_long[:, _GLOBAL_RESP_KIND_COL])
        resp_tile_e = embeddings.tile(g_long[:, _GLOBAL_RESP_TILE_COL])
        resp_src_e = embeddings.seat(g_long[:, _GLOBAL_RESP_SRC_COL])
        pass_lock_e = embeddings.bool_code(g_long[:, _GLOBAL_PASS_LOCKED_COL])
        ex_status_e = self.exchange_status_emb(g_long[:, _GLOBAL_EX_STATUS_COL])
        # Order-invariant multiset sums for given and received exchange triples.
        ex_given_e = embeddings.tile(g_long[:, list(_GLOBAL_EX_GIVEN_COLS)]).sum(dim=-2)
        ex_recv_e = embeddings.tile(g_long[:, list(_GLOBAL_EX_RECV_COLS)]).sum(dim=-2)
        hist_avail_e = self.hist_avail_emb(g_long[:, _GLOBAL_HIST_AVAIL_COL])
        draws_avail_e = self.draws_avail_emb(g_long[:, _GLOBAL_DRAWS_AVAIL_COL])

        dtype = ex_dir_e.dtype
        wall = global_features[:, _GLOBAL_WALL_COL].to(dtype=dtype) / float(MAX_WALL_TILES)
        active = global_features[:, _GLOBAL_ACTIVE_COL].to(dtype=dtype) / float(
            PLAYER_TOKEN_COUNT
        )
        discards = global_features[:, _GLOBAL_DISCARDS_COL].to(dtype=dtype) / float(
            MAX_DISCARDS
        )
        hist_len_scaled = (
            torch.log1p(history_lengths.float()) / _HISTORY_LEN_LOG_NORM
        ).to(dtype=dtype)
        scalars = torch.stack((wall, active, discards, hist_len_scaled), dim=-1)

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
                scalars,
            ),
            dim=-1,
        )
        return self.proj(features).unsqueeze(1)  # [B, 1, d_model]


class _HistoryTokenEncoder(nn.Module):
    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.kind_emb = nn.Embedding(
            VOCABS["history_event_kind"].size,
            d_sem,
            padding_idx=VOCABS["history_event_kind"].padding,
        )
        self.win_method_emb = nn.Embedding(
            VOCABS["win_method"].size, d_sem, padding_idx=VOCABS["win_method"].padding
        )
        self.win_fan_emb = nn.Embedding(
            VOCABS["fan"].size, d_sem, padding_idx=VOCABS["fan"].padding
        )
        # 10 scalar fields + 2 exchange multiset sums + 4 per-seat missing suits = 16 * d_sem
        in_dim = 16 * d_sem
        self.proj = nn.Linear(in_dim, d_model)

    def forward(
        self,
        history: Tensor,
        history_mask: Tensor,
        embeddings: SharedDomainEmbeddings,
        *,
        dtype: torch.dtype,
    ) -> Tensor:
        batch, seq_len, _ = history.shape
        if seq_len == 0:
            return torch.empty(
                (batch, 0, self.d_model), device=history.device, dtype=dtype
            )
        h_long = history.long()
        kind_e = self.kind_emb(h_long[..., _HIST_KIND_COL])
        actor_e = embeddings.seat(h_long[..., _HIST_ACTOR_COL])
        target_e = embeddings.seat(h_long[..., _HIST_TARGET_COL])
        tile_e = embeddings.tile(h_long[..., _HIST_TILE_COL])
        repl_e = embeddings.bool_code(h_long[..., _HIST_REPL_COL])
        after_kong_e = embeddings.bool_code(h_long[..., _HIST_AFTER_KONG_COL])
        meld_e = embeddings.meld_kind(h_long[..., _HIST_MELD_KIND_COL])
        win_m_e = self.win_method_emb(h_long[..., _HIST_WIN_METHOD_COL])
        win_f_e = self.win_fan_emb(h_long[..., _HIST_WIN_FAN_COL])
        ex_dir_e = embeddings.exchange_dir(h_long[..., _HIST_EX_DIR_COL])
        ex_given_e = embeddings.tile(h_long[..., list(_HIST_EX_GIVEN_COLS)]).sum(dim=-2)
        ex_recv_e = embeddings.tile(h_long[..., list(_HIST_EX_RECV_COLS)]).sum(dim=-2)
        missing_e = embeddings.suit(h_long[..., list(_HIST_MISSING_COLS)]).flatten(-2)

        features = torch.cat(
            (
                kind_e,
                actor_e,
                target_e,
                tile_e,
                repl_e,
                after_kong_e,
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
        tokens = self.proj(features)
        return tokens.masked_fill(~history_mask.unsqueeze(-1), 0.0)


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
        self._init_weights()

    @property
    def output_dim(self) -> int:
        return self.config.d_model

    def _init_weights(self) -> None:
        residual_scale = 1.0 / math.sqrt(2.0 * self.config.layers)
        _init_transformer_module(self, residual_scale=residual_scale)

    def forward(self, inputs: DecisionInputsV2) -> EncodedState:
        global_tok = self.global_encoder(
            inputs.global_features, inputs.history_lengths, self.embeddings
        )
        player_tok = self.player_encoder(
            inputs.players, inputs.player_scores, self.embeddings
        )
        tile_tok = self.tile_encoder(inputs.tiles, self.embeddings)
        history_tok = self.history_encoder(
            inputs.history,
            inputs.history_mask,
            self.embeddings,
            dtype=global_tok.dtype,
        )

        # Independent type embeddings per token family.
        type_weights = self.token_type_emb.weight.to(dtype=global_tok.dtype)
        global_tok = global_tok + type_weights[_TOKEN_TYPE_GLOBAL]
        player_tok = player_tok + type_weights[_TOKEN_TYPE_PLAYER]
        tile_tok = tile_tok + type_weights[_TOKEN_TYPE_TILE]
        if history_tok.shape[1] > 0:
            temporal = self.history_temporal(
                inputs.history_mask, dtype=history_tok.dtype
            )
            history_tok = (
                history_tok + type_weights[_TOKEN_TYPE_HISTORY] + temporal
            ).masked_fill(~inputs.history_mask.unsqueeze(-1), 0.0)

        tokens = torch.cat((global_tok, player_tok, tile_tok, history_tok), dim=1)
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
        return EncodedState(tokens=tokens, token_mask=token_mask, pooled=tokens[:, 0, :])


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
        self.action_kind_emb = nn.Embedding(
            VOCABS["action_kind"].size,
            self.d_sem,
            padding_idx=VOCABS["action_kind"].padding,
        )
        self.tile_count_emb = nn.Embedding(4, self.d_sem)
        self.tile_param_phi = nn.Linear(self.d_sem, self.d_sem)
        # action_kind + tile_multiset + tile_count + suit
        self.candidate_proj = nn.Linear(4 * self.d_sem, config.d_model)
        self.layers = nn.ModuleList(
            [CandidateDecoderLayer(config) for _ in range(config.decoder_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.logit_head = nn.Linear(config.d_model, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        residual_scale = 1.0 / math.sqrt(2.0 * self.config.decoder_layers)
        _init_transformer_module(self, residual_scale=residual_scale)

    def encode_candidates(
        self,
        candidates: Tensor,
        candidate_mask: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        c_long = candidates.long()
        kind_e = self.action_kind_emb(c_long[..., _CAND_KIND_COL])
        tile_ids = c_long[..., list(_CAND_TILE_COLS)]
        real_tile_mask = (tile_ids < TILE_TOKEN_COUNT).unsqueeze(-1)
        tile_phi = F.silu(self.tile_param_phi(embeddings.tile(tile_ids)))
        # Order-invariant multiset sum over real tile parameters (0, 1, or 3 tiles).
        tile_multiset = (tile_phi * real_tile_mask.to(dtype=tile_phi.dtype)).sum(dim=-2)
        count_e = self.tile_count_emb(c_long[..., _CAND_TILE_COUNT_COL])
        suit_e = embeddings.suit(c_long[..., _CAND_SUIT_COL])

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
        self.value_head = (
            value_head if value_head is not None else MahjongValueHead(self.config)
        )

    @classmethod
    def from_config(cls, config: TransformerConfig | None = None) -> MahjongValueNetwork:
        resolved = config if config is not None else TransformerConfig()
        return cls(MahjongStateEncoder(resolved), MahjongValueHead(resolved))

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
        return cls(encoder, MahjongValueHead(policy.config))

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    def forward(self, inputs: DecisionInputsV2) -> Tensor:
        validate_decision_inputs_v2(inputs)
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

    def encode_state(self, inputs: DecisionInputsV2) -> EncodedState:
        """Encode the player-visible observation once for policy and/or value heads."""

        validate_decision_inputs_v2(inputs)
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
        return self.candidate_decoder(
            candidates,
            candidate_mask,
            encoded_state,
            self.state_encoder.embeddings,
        )

    def score(self, inputs: DecisionInputsV2) -> Tensor:
        """Return one logit per candidate position ``[B, C]``."""

        encoded = self.encode_state(inputs)
        return self.score_encoded(encoded, inputs.candidates, inputs.candidate_mask)

    def forward(self, inputs: DecisionInputsV2) -> Tensor:
        return self.score(inputs)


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
