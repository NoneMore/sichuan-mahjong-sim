"""Encode player-visible state, then score each legal candidate independently."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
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
_HAS_VARLEN_EFFICIENT_ATTN = hasattr(
    torch.ops.aten, "_efficient_attention_forward"
) and hasattr(torch.ops.aten, "_efficient_attention_backward")
_MELD_KIND_PADDING = VOCABS["meld_kind"].padding
_STATIC_TOKEN_COUNT = 1 + PLAYER_TOKEN_COUNT + TILE_TOKEN_COUNT


def can_use_packed_attention(device: torch.device) -> bool:
    """Return True when packed varlen CUTLASS FMHA is available on ``device``."""
    return device.type == "cuda" and _HAS_VARLEN_EFFICIENT_ATTN


@dataclass(frozen=True)
class PackedDecisionInputsV2:
    """Unpadded CUDA batch for variable-length packed Transformer execution."""

    tiles: Tensor  # uint8[B, 27, 26]
    players: Tensor  # uint8[B, 4, 21]
    player_scores: Tensor  # int32[B, 4]
    global_features: Tensor  # uint8[B, 19]
    history_lengths: Tensor  # int32[B]
    history: Tensor  # uint8[total_h, 22]
    history_pos: Tensor  # int32[total_h]
    history_recency: Tensor  # int32[total_h]
    max_history_len: int
    cu_seqlens_t: Tensor  # int32[B + 1]
    max_seqlen_t: int
    static_indices: Tensor  # int64[B * 32]
    history_indices: Tensor  # int64[total_h]
    cu_seqlens_pooled: Tensor  # int32[B + 1], [0, 1, ..., B]
    candidates: Tensor | None = None  # uint8[total_c, 6]
    cu_seqlens_c: Tensor | None = None  # int32[B + 1]
    max_seqlen_c: int = 0
    candidate_mask: Tensor | None = None  # bool[B, C_max]
    candidate_slot_indices: Tensor | None = None  # int64[total_c]

    @property
    def batch_size(self) -> int:
        return int(self.tiles.shape[0])

    @property
    def mask(self) -> Tensor:
        assert self.candidate_mask is not None
        return self.candidate_mask


class _VarlenEfficientAttention(torch.autograd.Function):
    """Differentiable wrapper around CUTLASS varlen memory-efficient attention."""

    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> Tensor:
        need_grad = (
            ctx.needs_input_grad[0]
            or ctx.needs_input_grad[1]
            or ctx.needs_input_grad[2]
        )
        out, logsumexp, seed, offset, _, _ = (
            torch.ops.aten._efficient_attention_forward(
                q,
                k,
                v,
                None,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                0.0,
                0,
                need_grad,
            )
        )
        if need_grad:
            ctx.save_for_backward(
                q, k, v, out, cu_seqlens_q, cu_seqlens_k, logsumexp, seed, offset
            )
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            logsumexp,
            seed,
            offset,
        ) = ctx.saved_tensors
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad_out.contiguous(),
            q,
            k,
            v,
            None,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            logsumexp,
            0.0,
            seed,
            offset,
            0,
            False,
        )
        return dq, dk, dv, None, None, None, None


class _PackTokens(torch.autograd.Function):
    """Interleave disjoint static and history tokens with zero-atomic coalesced backward."""

    @staticmethod
    def forward(
        ctx,
        static_flat: Tensor,
        history_flat: Tensor,
        static_indices: Tensor,
        history_indices: Tensor,
    ) -> Tensor:
        out = torch.empty(
            (static_flat.shape[0] + history_flat.shape[0], static_flat.shape[1]),
            device=static_flat.device,
            dtype=static_flat.dtype,
        )
        out.index_copy_(0, static_indices, static_flat)
        if history_flat.shape[0] > 0:
            out.index_copy_(0, history_indices, history_flat)
        ctx.save_for_backward(static_indices, history_indices)
        ctx.has_history = history_flat.shape[0] > 0
        ctx.history_shape = history_flat.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        static_indices, history_indices = ctx.saved_tensors
        grad_static = grad_out.index_select(0, static_indices)
        if ctx.has_history:
            grad_history = grad_out.index_select(0, history_indices)
        else:
            grad_history = grad_out.new_empty(ctx.history_shape)
        return grad_static, grad_history, None, None


def _embedding(name: str, dim: int) -> nn.Embedding:
    vocab = VOCABS[name]
    return nn.Embedding(vocab.size, dim, padding_idx=vocab.padding)


def _build_unified_embedding_buffers(
    embs: Sequence[nn.Embedding],
    col_specs: Sequence[tuple[int, int]],
) -> tuple[Tensor, Tensor, Tensor]:
    """Precompute column indices, vocabulary offsets and padding mask for one fused lookup."""
    offsets: list[int] = []
    pad_rows: list[float] = []
    cur = 0
    for emb in embs:
        offsets.append(cur)
        rows = [1.0] * emb.num_embeddings
        if emb.padding_idx is not None:
            rows[emb.padding_idx] = 0.0
        pad_rows.extend(rows)
        cur += emb.num_embeddings
    col_idx = torch.tensor([col for col, _ in col_specs], dtype=torch.long)
    col_off = torch.tensor([offsets[e_i] for _, e_i in col_specs], dtype=torch.int32)
    pad_mask = torch.tensor(pad_rows, dtype=torch.float32).unsqueeze(1)
    return col_idx, col_off, pad_mask


def _unified_embedding(
    raw: Tensor,
    embs: Sequence[nn.Embedding],
    col_idx: Tensor,
    col_off: Tensor,
    pad_mask: Tensor,
) -> Tensor:
    w_all = torch.cat([emb.weight for emb in embs], dim=0) * pad_mask.to(
        dtype=embs[0].weight.dtype
    )
    ids = raw.index_select(-1, col_idx).int() + col_off
    return F.embedding(ids, w_all)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        if _HAS_F_RMS_NORM:
            if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
                # CUDA autocast promotes F.rms_norm to FP32 even though the native
                # FP16/BF16 CUDA kernel already accumulates variance in FP32.
                with torch.amp.autocast(x.device.type, enabled=False):
                    return F.rms_norm(
                        x, (x.shape[-1],), self.weight.to(dtype=x.dtype), self.eps
                    )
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
            kv_weight = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
            kv = F.linear(context, kv_weight).view(
                batch, kv_len, 2, self.heads, self.head_dim
            )
            k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)

        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
        )
        out = out.transpose(1, 2).contiguous().view(batch, q_len, self.d_model)
        return self.out_proj(out)

    def forward_packed(
        self,
        query: Tensor,
        context: Tensor,
        *,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> Tensor:
        total_q = query.shape[0]
        if query is context:
            weight = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
            )
            q, k, v = (
                F.linear(query, weight)
                .view(1, total_q, 3, self.heads, self.head_dim)
                .unbind(2)
            )
        else:
            total_k = context.shape[0]
            q = self.q_proj(query).view(1, total_q, self.heads, self.head_dim)
            kv_weight = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
            k, v = (
                F.linear(context, kv_weight)
                .view(1, total_k, 2, self.heads, self.head_dim)
                .unbind(2)
            )
        out = _VarlenEfficientAttention.apply(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
        )
        return self.out_proj(out.view(total_q, self.d_model))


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

    def forward(
        self, x: Tensor, token_mask: Tensor, *, pooled_only: bool = False
    ) -> Tensor:
        h = self.norm1(x)
        if pooled_only:
            x0 = x[:, :1, :] + self.dropout(
                self.self_attn(h[:, :1, :], h, key_mask=token_mask)
            )
            return x0 + self.dropout(self.ffn(self.norm2(x0)))
        x = x + self.dropout(self.self_attn(h, h, key_mask=token_mask))
        return x + self.dropout(self.ffn(self.norm2(x)))

    def forward_packed(
        self,
        x: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
        *,
        pooled_only: bool = False,
        cu_seqlens_pooled: Tensor | None = None,
    ) -> Tensor:
        h = self.norm1(x)
        if pooled_only:
            assert cu_seqlens_pooled is not None
            pooled_idx = cu_seqlens[:-1]
            x0 = x.index_select(0, pooled_idx) + self.dropout(
                self.self_attn.forward_packed(
                    h.index_select(0, pooled_idx),
                    h,
                    cu_seqlens_q=cu_seqlens_pooled,
                    cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=1,
                    max_seqlen_k=max_seqlen,
                )
            )
            return x0 + self.dropout(self.ffn(self.norm2(x0)))
        x = x + self.dropout(
            self.self_attn.forward_packed(
                h,
                h,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
            )
        )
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

    def forward_packed(
        self,
        candidates: Tensor,
        memory: Tensor,
        *,
        cu_seqlens_c: Tensor,
        cu_seqlens_t: Tensor,
        max_seqlen_c: int,
        max_seqlen_t: int,
    ) -> Tensor:
        attn_out = self.cross_attn.forward_packed(
            self.norm_q(candidates),
            self.norm_kv(memory),
            cu_seqlens_q=cu_seqlens_c,
            cu_seqlens_k=cu_seqlens_t,
            max_seqlen_q=max_seqlen_c,
            max_seqlen_k=max_seqlen_t,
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


_INITIAL_TEMPORAL_CACHE = 256


class _HistoryTemporalEncoding(nn.Module):
    """Temporal position encoding applied exclusively to History tokens.

    Combines absolute chronological index (from earliest valid event) and
    recency offset (distance from latest valid event), both derived solely from
    ``history_mask`` so padding length never alters valid history tokens.
    """

    _sin_pos_table: Tensor
    _sin_rec_table: Tensor

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self._dim_pos = d_model // 2
        self._dim_rec = d_model - self._dim_pos
        self.proj = nn.Linear(d_model, d_model, bias=False)
        idx = torch.arange(_INITIAL_TEMPORAL_CACHE, dtype=torch.long)
        self.register_buffer(
            "_sin_pos_table",
            _sinusoidal_table(idx, self._dim_pos, torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_sin_rec_table",
            _sinusoidal_table(idx, self._dim_rec, torch.float32),
            persistent=False,
        )

    def _sinusoidal_tables(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        if length <= self._sin_pos_table.shape[0]:
            pos_t = self._sin_pos_table[:length]
            rec_t = self._sin_rec_table[:length]
        else:
            idx = torch.arange(length, device=device, dtype=torch.long)
            pos_t = _sinusoidal_table(idx, self._dim_pos, torch.float32)
            rec_t = _sinusoidal_table(idx, self._dim_rec, torch.float32)
        return pos_t.to(dtype=dtype), rec_t.to(dtype=dtype)

    def _apply_tables(
        self, pos: Tensor, recency: Tensor, length: int, *, dtype: torch.dtype
    ) -> Tensor:
        pos_t, rec_t = self._sinusoidal_tables(length, pos.device, dtype)
        if not torch.is_grad_enabled():
            # In inference/eval, pre-projecting the small basis tables skips the
            # B*H GEMM and cat without triggering embedding_dense_backward.
            w_pos, w_rec = self.proj.weight.split((self._dim_pos, self._dim_rec), dim=1)
            return F.embedding(pos, F.linear(pos_t, w_pos)) + F.embedding(
                recency, F.linear(rec_t, w_rec)
            )
        raw = torch.cat((F.embedding(pos, pos_t), F.embedding(recency, rec_t)), dim=-1)
        return self.proj(raw)

    def forward(self, history_mask: Tensor, *, dtype: torch.dtype) -> Tensor:
        batch, h_len = history_mask.shape
        if h_len == 0:
            return self.proj(
                torch.empty(
                    (batch, 0, self.d_model), device=history_mask.device, dtype=dtype
                )
            )
        valid_int = history_mask.int()
        pos = (valid_int.cumsum(dim=1) - 1).clamp_(min=0)
        total = valid_int.sum(dim=1, keepdim=True)
        recency = (total - 1 - pos).clamp_(min=0)
        return self._apply_tables(pos, recency, h_len, dtype=dtype)

    def forward_packed(
        self, pos: Tensor, recency: Tensor, max_len: int, *, dtype: torch.dtype
    ) -> Tensor:
        if max_len == 0 or pos.numel() == 0:
            return self.proj(
                torch.empty((0, self.d_model), device=pos.device, dtype=dtype)
            )
        return self._apply_tables(pos, recency, max_len, dtype=dtype)


class _TileTokenEncoder(nn.Module):
    _col_idx: Tensor
    _col_off: Tensor
    _pad_mask: Tensor

    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.rank_emb = nn.Embedding(RANK_COUNT, d_sem)
        self.exchange_count_emb = _embedding("exchange_tile_count", d_sem)
        self.seat_meld_proj = nn.Linear(2 * d_sem, d_sem)
        # tile + suit + rank + seat_melds_agg + 3 bools + 2 exchange counts + 15 scaled counts
        in_dim = 9 * d_sem + _TILE_COUNT_WIDTH
        self.proj = nn.Linear(in_dim, d_model)
        # Embeddings order: 0=tile, 1=suit, 2=rank, 3=bool, 4=ex_count, 5=meld_kind, 6=seat
        specs = [
            (TILE_FIELDS["tile_id"], 0),
            (TILE_FIELDS["suit"], 1),
            (TILE_FIELDS["rank"], 2),
            (TILE_FIELDS["is_drawn_tile"], 3),
            (TILE_FIELDS["is_response_tile"], 3),
            (TILE_FIELDS["is_own_missing_suit"], 3),
            (TILE_FIELDS["own_exchange_given_count"], 4),
            (TILE_FIELDS["own_exchange_received_count"], 4),
            *(
                (TILE_FIELDS[f"meld_kind_seat_{i}"], 5)
                for i in range(PLAYER_TOKEN_COUNT)
            ),
        ]
        # Build buffers using vocab sizes matching SharedDomainEmbeddings
        dummy_embs = (
            _embedding("tile", 1),
            _embedding("suit", 1),
            self.rank_emb,
            _embedding("bool", 1),
            self.exchange_count_emb,
            _embedding("meld_kind", 1),
            _embedding("relative_seat", 1),
        )
        col_idx, col_off, pad_mask = _build_unified_embedding_buffers(dummy_embs, specs)
        self._seat_offset = sum(e.num_embeddings for e in dummy_embs[:-1])
        self.register_buffer("_col_idx", col_idx, persistent=False)
        self.register_buffer("_col_off", col_off, persistent=False)
        self.register_buffer("_pad_mask", pad_mask, persistent=False)

    def forward(self, tiles: Tensor, embeddings: SharedDomainEmbeddings) -> Tensor:
        embs = (
            embeddings.tile,
            embeddings.suit,
            self.rank_emb,
            embeddings.bool_code,
            self.exchange_count_emb,
            embeddings.meld_kind,
            embeddings.seat,
        )
        w_all = torch.cat([emb.weight for emb in embs], dim=0) * self._pad_mask.to(
            dtype=embs[0].weight.dtype
        )
        e_all = F.embedding(tiles.index_select(-1, self._col_idx).int() + self._col_off, w_all)
        dtype = e_all.dtype
        counts = tiles[..., _TILE_COUNT_COLS].to(dtype=dtype) * (
            1.0 / float(MAX_TILE_COPIES)
        )

        meld_e = e_all[..., 8:12, :]  # [B, 27, 4, d_sem]
        seat_e = (
            w_all[self._seat_offset : self._seat_offset + PLAYER_TOKEN_COUNT]
            .view(1, 1, PLAYER_TOKEN_COUNT, -1)
            .expand_as(meld_e)
        )
        seat_meld_agg = F.silu(
            self.seat_meld_proj(torch.cat((meld_e, seat_e), dim=-1))
        ).sum(dim=-2)

        features = torch.cat(
            (
                e_all[..., :3, :].flatten(-2),
                seat_meld_agg,
                e_all[..., 3:8, :].flatten(-2),
                counts,
            ),
            dim=-1,
        )
        return self.proj(features)


class _PlayerTokenEncoder(nn.Module):
    _scalar_cols: Tensor
    _scalar_inv: Tensor
    _col_idx: Tensor
    _col_off: Tensor
    _pad_mask: Tensor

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
        # Embeddings order: 0=seat, 1=suit, 2=bool, 3=meld_kind, 4=tile
        specs = [
            (PLAYER_FIELDS["relative_seat"], 0),
            (PLAYER_FIELDS["missing_suit"], 1),
            (PLAYER_FIELDS["has_won"], 2),
            (PLAYER_FIELDS["pass_locked"], 2),
            (PLAYER_FIELDS["is_response_source"], 2),
            *((PLAYER_FIELDS[f"meld_{i}_kind"], 3) for i in range(MELD_SLOT_COUNT)),
            *((PLAYER_FIELDS[f"meld_{i}_tile"], 4) for i in range(MELD_SLOT_COUNT)),
            *((PLAYER_FIELDS[f"meld_{i}_source"], 0) for i in range(MELD_SLOT_COUNT)),
        ]
        dummy_embs = (
            _embedding("relative_seat", 1),
            _embedding("suit", 1),
            _embedding("bool", 1),
            _embedding("meld_kind", 1),
            _embedding("tile", 1),
        )
        col_idx, col_off, pad_mask = _build_unified_embedding_buffers(dummy_embs, specs)
        self.register_buffer("_col_idx", col_idx, persistent=False)
        self.register_buffer("_col_off", col_off, persistent=False)
        self.register_buffer("_pad_mask", pad_mask, persistent=False)

    def forward(
        self,
        players: Tensor,
        player_scores: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        embs = (
            embeddings.seat,
            embeddings.suit,
            embeddings.bool_code,
            embeddings.meld_kind,
            embeddings.tile,
        )
        e_all = _unified_embedding(
            players, embs, self._col_idx, self._col_off, self._pad_mask
        )
        dtype = e_all.dtype

        # Order-invariant aggregation over occupied meld slots (padding slots masked out).
        m_kinds = players[..., _PLAYER_MELD_KIND_COLS]
        occupied = (m_kinds != _MELD_KIND_PADDING).unsqueeze(-1)
        slot_in = torch.cat(
            (e_all[..., 5:9, :], e_all[..., 9:13, :], e_all[..., 13:17, :]),
            dim=-1,
        )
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
            (e_all[..., :5, :].flatten(-2), meld_agg, counts, score_scaled), dim=-1
        )
        return self.proj(features)


class _GlobalTokenEncoder(nn.Module):
    _scalar_inv: Tensor
    _col_idx: Tensor
    _col_off: Tensor
    _pad_mask: Tensor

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
        # Embeddings order:
        # 0=exchange_dir, 1=stage, 2=turn_kind, 3=tile, 4=response_kind,
        # 5=seat, 6=bool, 7=exchange_status, 8=hist_avail, 9=draws_avail
        specs = [
            (GLOBAL_FIELDS["exchange_direction"], 0),
            (GLOBAL_FIELDS["stage"], 1),
            (GLOBAL_FIELDS["turn_kind"], 2),
            (GLOBAL_FIELDS["drawn_tile"], 3),
            (GLOBAL_FIELDS["response_kind"], 4),
            (GLOBAL_FIELDS["response_tile"], 3),
            (GLOBAL_FIELDS["response_source"], 5),
            (GLOBAL_FIELDS["own_pass_locked"], 6),
            (GLOBAL_FIELDS["own_exchange_status"], 7),
            (GLOBAL_FIELDS["history_availability"], 8),
            (GLOBAL_FIELDS["own_draws_availability"], 9),
            *(
                (GLOBAL_FIELDS[f"own_exchange_given_{i}"], 3)
                for i in range(MAX_ACTION_TILES)
            ),
            *(
                (GLOBAL_FIELDS[f"own_exchange_received_{i}"], 3)
                for i in range(MAX_ACTION_TILES)
            ),
        ]
        dummy_embs = (
            _embedding("exchange_direction", 1),
            self.stage_emb,
            self.turn_kind_emb,
            _embedding("tile", 1),
            self.response_kind_emb,
            _embedding("relative_seat", 1),
            _embedding("bool", 1),
            self.exchange_status_emb,
            self.hist_avail_emb,
            self.draws_avail_emb,
        )
        col_idx, col_off, pad_mask = _build_unified_embedding_buffers(dummy_embs, specs)
        self.register_buffer("_col_idx", col_idx, persistent=False)
        self.register_buffer("_col_off", col_off, persistent=False)
        self.register_buffer("_pad_mask", pad_mask, persistent=False)

    def forward(
        self,
        global_features: Tensor,
        history_lengths: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        embs = (
            embeddings.exchange_dir,
            self.stage_emb,
            self.turn_kind_emb,
            embeddings.tile,
            self.response_kind_emb,
            embeddings.seat,
            embeddings.bool_code,
            self.exchange_status_emb,
            self.hist_avail_emb,
            self.draws_avail_emb,
        )
        e_all = _unified_embedding(
            global_features, embs, self._col_idx, self._col_off, self._pad_mask
        )
        dtype = e_all.dtype
        ex_given_e = e_all[:, 11 : 11 + MAX_ACTION_TILES].sum(dim=-2)
        ex_recv_e = e_all[:, 11 + MAX_ACTION_TILES :].sum(dim=-2)
        counts = global_features[:, _GLOBAL_SCALAR_COLS].to(
            dtype=dtype
        ) * self._scalar_inv.to(dtype=dtype)
        hist_len_scaled = (
            torch.log1p(history_lengths.float()) * (1.0 / _HISTORY_LEN_LOG_NORM)
        ).to(dtype=dtype).unsqueeze(-1)

        features = torch.cat(
            (
                e_all[:, :9].flatten(-2),
                ex_given_e,
                ex_recv_e,
                e_all[:, 9:11].flatten(-2),
                counts,
                hist_len_scaled,
            ),
            dim=-1,
        )
        return self.proj(features).unsqueeze(1)  # [B, 1, d_model]


class _HistoryTokenEncoder(nn.Module):
    _col_idx: Tensor
    _col_off: Tensor
    _pad_mask: Tensor

    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.kind_emb = _embedding("history_event_kind", d_sem)
        self.win_method_emb = _embedding("win_method", d_sem)
        self.win_fan_emb = _embedding("fan", d_sem)
        # 10 scalar fields + 2 exchange multiset sums + 4 per-seat missing suits = 16 * d_sem
        in_dim = 16 * d_sem
        self.proj = nn.Linear(in_dim, d_model)
        # Embeddings order:
        # 0=kind, 1=seat, 2=tile, 3=bool, 4=meld_kind, 5=win_method, 6=win_fan, 7=ex_dir, 8=suit
        specs = [
            (HISTORY_FIELDS["kind"], 0),
            (HISTORY_FIELDS["actor_seat"], 1),
            (HISTORY_FIELDS["target_seat"], 1),
            (HISTORY_FIELDS["tile"], 2),
            (HISTORY_FIELDS["is_replacement_draw"], 3),
            (HISTORY_FIELDS["after_kong"], 3),
            (HISTORY_FIELDS["meld_kind"], 4),
            (HISTORY_FIELDS["win_method"], 5),
            (HISTORY_FIELDS["win_fan"], 6),
            (HISTORY_FIELDS["exchange_direction"], 7),
            *(
                (HISTORY_FIELDS[f"missing_suit_seat_{i}"], 8)
                for i in range(PLAYER_TOKEN_COUNT)
            ),
            *(
                (HISTORY_FIELDS[f"exchange_given_{i}"], 2)
                for i in range(MAX_ACTION_TILES)
            ),
            *(
                (HISTORY_FIELDS[f"exchange_received_{i}"], 2)
                for i in range(MAX_ACTION_TILES)
            ),
        ]
        dummy_embs = (
            self.kind_emb,
            _embedding("relative_seat", 1),
            _embedding("tile", 1),
            _embedding("bool", 1),
            _embedding("meld_kind", 1),
            self.win_method_emb,
            self.win_fan_emb,
            _embedding("exchange_direction", 1),
            _embedding("suit", 1),
        )
        col_idx, col_off, pad_mask = _build_unified_embedding_buffers(dummy_embs, specs)
        self.register_buffer("_col_idx", col_idx, persistent=False)
        self.register_buffer("_col_off", col_off, persistent=False)
        self.register_buffer("_pad_mask", pad_mask, persistent=False)

    def forward(
        self,
        history: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        embs = (
            self.kind_emb,
            embeddings.seat,
            embeddings.tile,
            embeddings.bool_code,
            embeddings.meld_kind,
            self.win_method_emb,
            self.win_fan_emb,
            embeddings.exchange_dir,
            embeddings.suit,
        )
        e_all = _unified_embedding(
            history, embs, self._col_idx, self._col_off, self._pad_mask
        )
        ex_given_e = e_all[..., 14 : 14 + MAX_ACTION_TILES, :].sum(dim=-2, keepdim=True)
        ex_recv_e = e_all[..., 14 + MAX_ACTION_TILES :, :].sum(dim=-2, keepdim=True)
        features = torch.cat(
            (e_all[..., :10, :], ex_given_e, ex_recv_e, e_all[..., 10:14, :]), dim=-2
        ).flatten(-2)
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

    def forward(
        self, inputs: DecisionInputsV2, *, pooled_only: bool = False
    ) -> EncodedState:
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

        if pooled_only and self.layers:
            for layer in self.layers[:-1]:
                tokens = layer(tokens, token_mask)
            pooled = self.final_norm(
                self.layers[-1](tokens, token_mask, pooled_only=True)
            )
            return EncodedState(
                tokens=pooled,
                token_mask=static_mask[:, :1],
                pooled=pooled[:, 0, :],
            )

        for layer in self.layers:
            tokens = layer(tokens, token_mask)
        tokens = self.final_norm(tokens)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return EncodedState(
            tokens=tokens, token_mask=token_mask, pooled=tokens[:, 0, :]
        )

    def forward_packed(
        self, inputs: PackedDecisionInputsV2, *, pooled_only: bool = False
    ) -> tuple[Tensor, Tensor]:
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
        static_flat = torch.cat((global_tok, player_tok, tile_tok), dim=1).reshape(
            -1, self.config.d_model
        )

        # Keep empty history in the graph so all parameters get AdamW slots.
        history = self.history_encoder(inputs.history, self.embeddings)
        temporal = self.history_temporal.forward_packed(
            inputs.history_pos,
            inputs.history_recency,
            inputs.max_history_len,
            dtype=history.dtype,
        )
        history = history + type_weights[_TOKEN_TYPE_HISTORY] + temporal
        tokens = _PackTokens.apply(
            static_flat, history, inputs.static_indices, inputs.history_indices
        )

        cu_t = inputs.cu_seqlens_t
        max_t = inputs.max_seqlen_t
        if pooled_only and self.layers:
            for layer in self.layers[:-1]:
                tokens = layer.forward_packed(tokens, cu_t, max_t)
            pooled = self.final_norm(
                self.layers[-1].forward_packed(
                    tokens,
                    cu_t,
                    max_t,
                    pooled_only=True,
                    cu_seqlens_pooled=inputs.cu_seqlens_pooled,
                )
            )
            return pooled, pooled

        for layer in self.layers:
            tokens = layer.forward_packed(tokens, cu_t, max_t)
        tokens = self.final_norm(tokens)
        return tokens, tokens.index_select(0, cu_t[:-1])


class CandidateCrossAttentionDecoder(nn.Module):
    """Order- and position-independent Candidate Cross-Attention scorer.

    Shares ``tile`` and ``suit`` embeddings from :class:`SharedDomainEmbeddings`.
    Exchange tile parameters use order-invariant DeepSets multiset aggregation
    over valid tile slots (``tile_id < 27``).
    """

    _col_idx: Tensor
    _col_off: Tensor
    _pad_mask: Tensor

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
        # Embeddings order: 0=action_kind, 1=tile_count, 2=suit, 3=tile
        specs = [
            (CANDIDATE_FIELDS["kind"], 0),
            (CANDIDATE_FIELDS["tile_count"], 1),
            (CANDIDATE_FIELDS["suit"], 2),
            *(
                (CANDIDATE_FIELDS[f"tile_{i}"], 3)
                for i in range(MAX_ACTION_TILES)
            ),
        ]
        dummy_embs = (
            self.action_kind_emb,
            self.tile_count_emb,
            _embedding("suit", 1),
            _embedding("tile", 1),
        )
        col_idx, col_off, pad_mask = _build_unified_embedding_buffers(dummy_embs, specs)
        self.register_buffer("_col_idx", col_idx, persistent=False)
        self.register_buffer("_col_off", col_off, persistent=False)
        self.register_buffer("_pad_mask", pad_mask, persistent=False)
        _init_transformer_module(
            self, residual_scale=1.0 / math.sqrt(2 * config.decoder_layers)
        )

    def _encode_candidate_features(
        self, candidates: Tensor, embeddings: SharedDomainEmbeddings
    ) -> Tensor:
        embs = (
            self.action_kind_emb,
            self.tile_count_emb,
            embeddings.suit,
            embeddings.tile,
        )
        e_all = _unified_embedding(
            candidates, embs, self._col_idx, self._col_off, self._pad_mask
        )
        tile_ids = candidates[..., _CAND_TILE_COLS]
        real_tile_mask = (tile_ids < TILE_TOKEN_COUNT).unsqueeze(-1)
        tile_phi = F.silu(self.tile_param_phi(e_all[..., 3:, :]))
        tile_multiset = (tile_phi * real_tile_mask.to(dtype=tile_phi.dtype)).sum(dim=-2)
        features = torch.cat(
            (e_all[..., 0, :], tile_multiset, e_all[..., 1, :], e_all[..., 2, :]),
            dim=-1,
        )
        return self.candidate_proj(features)

    def encode_candidates(
        self,
        candidates: Tensor,
        candidate_mask: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        queries = self._encode_candidate_features(candidates, embeddings)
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

    def forward_packed(
        self,
        candidates: Tensor,
        memory: Tensor,
        *,
        cu_seqlens_c: Tensor,
        cu_seqlens_t: Tensor,
        max_seqlen_c: int,
        max_seqlen_t: int,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        queries = self._encode_candidate_features(candidates, embeddings)
        for layer in self.layers:
            queries = layer.forward_packed(
                queries,
                memory,
                cu_seqlens_c=cu_seqlens_c,
                cu_seqlens_t=cu_seqlens_t,
                max_seqlen_c=max_seqlen_c,
                max_seqlen_t=max_seqlen_t,
            )
        queries = self.final_norm(queries)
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
        self,
        inputs: DecisionInputsV2 | PackedDecisionInputsV2,
        *,
        validate: bool = True,
    ) -> Tensor:
        if isinstance(inputs, PackedDecisionInputsV2):
            _, pooled = self.state_encoder.forward_packed(inputs, pooled_only=True)
            return self.value_head(pooled)
        validate_decision_inputs_v2(inputs, check_values=validate)
        encoded = self.state_encoder(inputs, pooled_only=True)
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
        self,
        inputs: DecisionInputsV2 | PackedDecisionInputsV2,
        *,
        validate: bool = True,
    ) -> Tensor:
        """Return one logit per candidate position ``[B, C]``."""

        if isinstance(inputs, PackedDecisionInputsV2):
            assert (
                inputs.candidates is not None
                and inputs.cu_seqlens_c is not None
                and inputs.candidate_slot_indices is not None
            )
            memory, _ = self.state_encoder.forward_packed(inputs, pooled_only=False)
            flat_logits = self.candidate_decoder.forward_packed(
                inputs.candidates,
                memory,
                cu_seqlens_c=inputs.cu_seqlens_c,
                cu_seqlens_t=inputs.cu_seqlens_t,
                max_seqlen_c=inputs.max_seqlen_c,
                max_seqlen_t=inputs.max_seqlen_t,
                embeddings=self.state_encoder.embeddings,
            )
            batch_size = inputs.batch_size
            slots = batch_size * inputs.max_seqlen_c
            # Reserve one trailing sink slot so padded tail candidates in static
            # packed CUDA graphs can scatter without touching real logits.
            out = torch.zeros(
                (slots + 1,),
                device=flat_logits.device,
                dtype=flat_logits.dtype,
            )
            return out.index_copy(
                0, inputs.candidate_slot_indices, flat_logits
            )[:slots].view(batch_size, inputs.max_seqlen_c)
        encoded = self.encode_state(inputs, validate=validate)
        return self.score_encoded(encoded, inputs.candidates, inputs.candidate_mask)

    def forward(
        self,
        inputs: DecisionInputsV2 | PackedDecisionInputsV2,
        *,
        validate: bool = True,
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
