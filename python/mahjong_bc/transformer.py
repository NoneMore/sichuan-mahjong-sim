"""Encode player-visible state, then score each legal candidate independently."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, fields
from itertools import pairwise
from typing import NamedTuple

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
    if step <= 0 or any(b - a != step for a, b in pairwise(cols)):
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
_PLAYER_SCALAR_COLS = (
    PLAYER_FIELDS["concealed_count"],
    PLAYER_FIELDS["meld_count"],
    PLAYER_FIELDS["kong_count"],
    PLAYER_FIELDS["discard_count"],
)
_PLAYER_MELD_KIND_COLS = _cols_slice(
    [PLAYER_FIELDS[f"meld_{i}_kind"] for i in range(MELD_SLOT_COUNT)]
)
_GLOBAL_SCALAR_COLS = _cols_slice(
    [
        GLOBAL_FIELDS["wall_count"],
        GLOBAL_FIELDS["active_player_count"],
        GLOBAL_FIELDS["total_discard_records"],
    ]
)
_CAND_TILE_COLS = _cols_slice(
    [CANDIDATE_FIELDS[f"tile_{i}"] for i in range(MAX_ACTION_TILES)]
)
_HAS_F_RMS_NORM = hasattr(F, "rms_norm")
_MELD_KIND_PADDING = VOCABS["meld_kind"].padding
STATIC_TOKEN_COUNT = 1 + PLAYER_TOKEN_COUNT + TILE_TOKEN_COUNT


def can_use_packed_attention(
    device: torch.device, config: TransformerConfig, dtype: torch.dtype
) -> bool:
    """Check CUTLASS support before selecting a layout, never during capture."""
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or torch.are_deterministic_algorithms_enabled()
        or not torch.backends.cuda.mem_efficient_sdp_enabled()
    ):
        return False
    # A dense SDPA capability check doesn't cover the private varlen ABI or
    # backward dispatch. Exercise both once at runtime construction, without RNG.
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autocast("cuda", enabled=False),
    ):
        qkv = torch.zeros(
            (1, 3, 3, config.heads, config.head_dim),
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        cu = torch.tensor([0, 1, 3], device=device, dtype=torch.int32)
        try:
            layout = _PackedAttention(cu, cu, 2, 2)
            _VarlenEfficientAttention.apply(*qkv.detach().unbind(2), layout)
            out = _VarlenEfficientAttention.apply(*qkv.unbind(2), layout)
            torch.autograd.grad(out.sum(), qkv)
        except torch.cuda.OutOfMemoryError:
            raise
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False
    return True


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
    static_indices: Tensor  # int64[B * 32]
    history_indices: Tensor  # int64[total_h]
    cu_seqlens_pooled: Tensor  # int32[B + 1], [0, 1, ..., B]
    candidates: Tensor  # uint8[total_c, 6], empty during Critic warmup
    cu_seqlens_c: Tensor  # int32[B + 1]
    max_seqlen_c: int
    candidate_mask: Tensor  # bool[B, C_max]
    candidate_slot_indices: Tensor  # int64[total_c]

    @property
    def max_seqlen_t(self) -> int:
        return STATIC_TOKEN_COUNT + self.max_history_len

    def to(
        self, device: torch.device, *, non_blocking: bool = False
    ) -> PackedDecisionInputsV2:
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                value = value.to(device, non_blocking=non_blocking)
            values[field.name] = value
        return PackedDecisionInputsV2(**values)

    @property
    def batch_size(self) -> int:
        return int(self.tiles.shape[0])

    @property
    def mask(self) -> Tensor:
        return self.candidate_mask


class _PackedAttention(NamedTuple):
    cu_q: Tensor
    cu_k: Tensor
    max_q: int
    max_k: int


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "mahjong_bc::varlen_efficient_attention_fwd", mutates_args=()
    )
    def _varlen_efficient_attention_fwd(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_q: Tensor,
        cu_k: Tensor,
        max_q: int,
        max_k: int,
        compute_log_sumexp: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out, logsumexp, seed, offset, _, _ = (
            torch.ops.aten._efficient_attention_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, 0.0, 0, compute_log_sumexp
            )
        )
        return out, logsumexp, seed, offset

    @_varlen_efficient_attention_fwd.register_fake
    def _varlen_efficient_attention_fwd_fake(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_q: Tensor,
        cu_k: Tensor,
        max_q: int,
        max_k: int,
        compute_log_sumexp: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out, logsumexp, seed, offset, _, _ = (
            torch.ops.aten._efficient_attention_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, 0.0, 0, compute_log_sumexp
            )
        )
        return out, logsumexp, seed, offset

    @torch.library.custom_op(
        "mahjong_bc::varlen_efficient_attention_bwd", mutates_args=()
    )
    def _varlen_efficient_attention_bwd(
        grad_out: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        cu_q: Tensor,
        cu_k: Tensor,
        max_q: int,
        max_k: int,
        logsumexp: Tensor,
        seed: Tensor,
        offset: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad_out.contiguous(),
            q,
            k,
            v,
            None,
            out,
            cu_q,
            cu_k,
            max_q,
            max_k,
            logsumexp,
            0.0,
            seed,
            offset,
            0,
            False,
        )
        return dq, dk, dv

    @_varlen_efficient_attention_bwd.register_fake
    def _varlen_efficient_attention_bwd_fake(
        grad_out: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        cu_q: Tensor,
        cu_k: Tensor,
        max_q: int,
        max_k: int,
        logsumexp: Tensor,
        seed: Tensor,
        offset: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _varlen_setup_context(ctx, inputs, output) -> None:
        q, k, v, cu_q, cu_k, max_q, max_k, _ = inputs
        out, logsumexp, seed, offset = output
        ctx.save_for_backward(q, k, v, out, cu_q, cu_k, logsumexp, seed, offset)
        ctx.max_q = max_q
        ctx.max_k = max_k

    def _varlen_backward(ctx, grad_out: Tensor, _g_lse, _g_seed, _g_offset):
        q, k, v, out, cu_q, cu_k, logsumexp, seed, offset = ctx.saved_tensors
        dq, dk, dv = _varlen_efficient_attention_bwd(
            grad_out,
            q,
            k,
            v,
            out,
            cu_q,
            cu_k,
            ctx.max_q,
            ctx.max_k,
            logsumexp,
            seed,
            offset,
        )
        return dq, dk, dv, None, None, None, None, None

    _varlen_efficient_attention_fwd.register_autograd(
        _varlen_backward, setup_context=_varlen_setup_context
    )

    @torch.library.custom_op("mahjong_bc::pack_tokens_fwd", mutates_args=())
    def _pack_tokens_fwd(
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
        out.index_copy_(0, history_indices, history_flat)
        return out

    @_pack_tokens_fwd.register_fake
    def _pack_tokens_fwd_fake(
        static_flat: Tensor,
        history_flat: Tensor,
        static_indices: Tensor,
        history_indices: Tensor,
    ) -> Tensor:
        return torch.empty(
            (static_flat.shape[0] + history_flat.shape[0], static_flat.shape[1]),
            device=static_flat.device,
            dtype=static_flat.dtype,
        )

    def _pack_tokens_setup_context(ctx, inputs, output) -> None:
        _, _, static_indices, history_indices = inputs
        ctx.save_for_backward(static_indices, history_indices)

    def _pack_tokens_backward(ctx, grad_out: Tensor):
        static_indices, history_indices = ctx.saved_tensors
        return (
            grad_out.index_select(0, static_indices),
            grad_out.index_select(0, history_indices),
            None,
            None,
        )

    _pack_tokens_fwd.register_autograd(
        _pack_tokens_backward, setup_context=_pack_tokens_setup_context
    )

    class _VarlenEfficientAttention:
        """Differentiable CUTLASS varlen attention for dropout-free PPO."""

        @staticmethod
        def apply(
            q: Tensor, k: Tensor, v: Tensor, layout: _PackedAttention
        ) -> Tensor:
            need_grad = torch.is_grad_enabled() and (
                q.requires_grad or k.requires_grad or v.requires_grad
            )
            return _varlen_efficient_attention_fwd(
                q,
                k,
                v,
                layout.cu_q,
                layout.cu_k,
                layout.max_q,
                layout.max_k,
                need_grad,
            )[0]

    class _PackTokens:
        """Interleave disjoint static and history tokens with zero-atomic coalesced backward."""

        @staticmethod
        def apply(
            static_flat: Tensor,
            history_flat: Tensor,
            static_indices: Tensor,
            history_indices: Tensor,
        ) -> Tensor:
            return _pack_tokens_fwd(
                static_flat, history_flat, static_indices, history_indices
            )

else:

    class _VarlenEfficientAttention(torch.autograd.Function):
        """Differentiable CUTLASS varlen attention for dropout-free PPO."""

        @staticmethod
        def forward(
            ctx, q: Tensor, k: Tensor, v: Tensor, layout: _PackedAttention
        ) -> Tensor:
            need_grad = any(ctx.needs_input_grad[:3])
            out, logsumexp, seed, offset, _, _ = (
                torch.ops.aten._efficient_attention_forward(
                    q, k, v, None, *layout, 0.0, 0, need_grad
                )
            )
            if need_grad:
                ctx.save_for_backward(q, k, v, out, logsumexp, seed, offset)
                ctx.layout = layout
            return out

        @staticmethod
        def backward(ctx, grad_out: Tensor):
            q, k, v, out, logsumexp, seed, offset = ctx.saved_tensors
            dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
                grad_out.contiguous(),
                q,
                k,
                v,
                None,
                out,
                *ctx.layout,
                logsumexp,
                0.0,
                seed,
                offset,
                0,
                False,
            )
            return dq, dk, dv, None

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
            out.index_copy_(0, history_indices, history_flat)
            ctx.save_for_backward(static_indices, history_indices)
            return out

        @staticmethod
        def backward(ctx, grad_out: Tensor):
            static_indices, history_indices = ctx.saved_tensors
            return (
                grad_out.index_select(0, static_indices),
                grad_out.index_select(0, history_indices),
                None,
                None,
            )


def _embedding(name: str, dim: int) -> nn.Embedding:
    vocab = VOCABS[name]
    return nn.Embedding(vocab.size, dim, padding_idx=vocab.padding)


class _EmbeddingLookup(nn.Module):
    """Fuse column lookups without registering aliases of checkpoint parameters."""

    def __init__(self, *groups: tuple[str | nn.Embedding, list[int]]) -> None:
        super().__init__()
        columns, mappings, padding = [], [], []
        # Repeated fields can share a table without changing feature order.
        # Map each uint8 code independently: an out-of-vocabulary id must not
        # silently select a row in the next concatenated embedding table.
        by_table = {}
        for source, cols in groups:
            if source not in by_table:
                if isinstance(source, str):
                    vocab = VOCABS[source]
                    size, pad = vocab.size, vocab.padding
                else:
                    size, pad = source.num_embeddings, source.padding_idx
                ids = torch.full((256,), -1, dtype=torch.int32)
                ids[:size] = torch.arange(size, dtype=torch.int32) + len(padding)
                by_table[source] = ids
                padding.extend(i == pad for i in range(size))
            columns.extend(cols)
            mappings.extend([by_table[source]] * len(cols))
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.register_buffer("ids", torch.stack(mappings, dim=1), persistent=False)
        self.register_buffer(
            "padding", torch.tensor(padding)[:, None], persistent=False
        )

    def forward(self, raw: Tensor, *tables: nn.Embedding) -> Tensor:
        weights = torch.cat([table.weight for table in tables])
        if weights.requires_grad:
            # As in nn.Embedding, padding rows retain their values but get no gradient.
            weights = torch.where(self.padding, weights.detach(), weights)
        codes = raw.index_select(-1, self.columns).long()
        ids = self.ids.gather(0, codes.view(-1, codes.shape[-1])).view_as(codes)
        return F.embedding(ids, weights)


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
        key_mask: Tensor | _PackedAttention | None = None,
    ) -> Tensor:
        # Fuse projections without changing checkpoint parameter names. Both
        # layouts use [..., sequence, heads, head_dim] until the attention call.
        head = (self.heads, self.head_dim)
        if query is context:
            weight = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            )
            q, k, v = F.linear(query, weight).unflatten(-1, (3, *head)).unbind(-3)
        else:
            q = self.q_proj(query).unflatten(-1, head)
            weight = torch.cat((self.k_proj.weight, self.v_proj.weight))
            k, v = F.linear(context, weight).unflatten(-1, (2, *head)).unbind(-3)

        if isinstance(key_mask, _PackedAttention):
            if self.training and self.dropout:
                raise ValueError("packed attention requires dropout-free PPO")
            out = _VarlenEfficientAttention.apply(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), key_mask
            ).squeeze(0)
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None if key_mask is None else key_mask[:, None, None, :],
                dropout_p=self.dropout if self.training else 0.0,
            ).transpose(1, 2)
        return self.out_proj(out.flatten(-2))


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
        self,
        x: Tensor,
        token_mask: Tensor | _PackedAttention,
        *,
        pooled_only: bool = False,
    ) -> Tensor:
        memory = self.norm1(x)
        query = memory
        if pooled_only:
            # Only the last Critic query is reduced; all keys and values remain visible.
            if isinstance(token_mask, _PackedAttention):
                first = token_mask.cu_k[:-1]
                x = x.index_select(0, first)
                query = memory.index_select(0, first)
            else:
                x, query = x[:, :1], memory[:, :1]
        x = x + self.dropout(self.self_attn(query, memory, key_mask=token_mask))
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
        self, candidates: Tensor, memory: Tensor, memory_mask: Tensor | _PackedAttention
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
    """Compute sinusoidal positional vectors for integer positions."""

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
    recency offset (distance from latest valid event). Both count only valid
    events in the stored window, regardless of padding or truncation.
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

    def forward_packed(
        self, pos: Tensor, recency: Tensor, length: int, *, dtype: torch.dtype
    ) -> Tensor:
        if torch.compiler.is_compiling():
            # Compiled callers fall back to eager when length exceeds the cached table.
            pos_t = self._sin_pos_table.to(dtype=dtype)
            rec_t = self._sin_rec_table.to(dtype=dtype)
        else:
            if not length:
                return self.proj(
                    torch.empty(
                        (*pos.shape, self.d_model), device=pos.device, dtype=dtype
                    )
                )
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
        h_len = history_mask.shape[1]
        valid_int = history_mask.int()
        pos = (valid_int.cumsum(dim=1) - 1).clamp_(min=0)
        total = valid_int.sum(dim=1, keepdim=True)
        recency = (total - 1 - pos).clamp_(min=0)
        return self.forward_packed(pos, recency, h_len, dtype=dtype)


class _TileTokenEncoder(nn.Module):
    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.rank_emb = nn.Embedding(RANK_COUNT, d_sem)
        self.exchange_count_emb = _embedding("exchange_tile_count", d_sem)
        self.seat_meld_proj = nn.Linear(2 * d_sem, d_sem)
        # tile + suit + rank + seat_melds_agg + 3 bools + 2 exchange counts + 15 scaled counts
        in_dim = 9 * d_sem + _TILE_COUNT_WIDTH
        self.proj = nn.Linear(in_dim, d_model)
        self.lookup = _EmbeddingLookup(
            ("tile", [TILE_FIELDS["tile_id"]]),
            ("suit", [TILE_FIELDS["suit"]]),
            (self.rank_emb, [TILE_FIELDS["rank"]]),
            (
                "bool",
                [
                    TILE_FIELDS["is_drawn_tile"],
                    TILE_FIELDS["is_response_tile"],
                    TILE_FIELDS["is_own_missing_suit"],
                ],
            ),
            (
                self.exchange_count_emb,
                [
                    TILE_FIELDS["own_exchange_given_count"],
                    TILE_FIELDS["own_exchange_received_count"],
                ],
            ),
            (
                "meld_kind",
                [TILE_FIELDS[f"meld_kind_seat_{i}"] for i in range(PLAYER_TOKEN_COUNT)],
            ),
        )

    def forward(self, tiles: Tensor, embeddings: SharedDomainEmbeddings) -> Tensor:
        e_all = self.lookup(
            tiles,
            embeddings.tile,
            embeddings.suit,
            self.rank_emb,
            embeddings.bool_code,
            self.exchange_count_emb,
            embeddings.meld_kind,
        )
        dtype = e_all.dtype
        counts = tiles[..., _TILE_COUNT_COLS].to(dtype=dtype) * (
            1.0 / float(MAX_TILE_COPIES)
        )

        meld_e = e_all[..., 8:, :]
        seat_e = embeddings.seat.weight[:PLAYER_TOKEN_COUNT].expand_as(meld_e)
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
        self.lookup = _EmbeddingLookup(
            ("relative_seat", [PLAYER_FIELDS["relative_seat"]]),
            ("suit", [PLAYER_FIELDS["missing_suit"]]),
            (
                "bool",
                [
                    PLAYER_FIELDS["has_won"],
                    PLAYER_FIELDS["pass_locked"],
                    PLAYER_FIELDS["is_response_source"],
                ],
            ),
            (
                "meld_kind",
                [PLAYER_FIELDS[f"meld_{i}_kind"] for i in range(MELD_SLOT_COUNT)],
            ),
            ("tile", [PLAYER_FIELDS[f"meld_{i}_tile"] for i in range(MELD_SLOT_COUNT)]),
            (
                "relative_seat",
                [PLAYER_FIELDS[f"meld_{i}_source"] for i in range(MELD_SLOT_COUNT)],
            ),
        )

    def forward(
        self,
        players: Tensor,
        player_scores: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        e_all = self.lookup(
            players,
            embeddings.seat,
            embeddings.suit,
            embeddings.bool_code,
            embeddings.meld_kind,
            embeddings.tile,
        )
        dtype = e_all.dtype

        # Order-invariant aggregation over occupied meld slots (padding slots masked out).
        m_kinds = players[..., _PLAYER_MELD_KIND_COLS]
        occupied = (m_kinds != _MELD_KIND_PADDING).unsqueeze(-1)
        player, kinds, tiles, sources = e_all.split(
            (5, MELD_SLOT_COUNT, MELD_SLOT_COUNT, MELD_SLOT_COUNT), dim=-2
        )
        slot_in = torch.cat((kinds, tiles, sources), dim=-1)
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
            (player.flatten(-2), meld_agg, counts, score_scaled), dim=-1
        )
        return self.proj(features)


class _GlobalTokenEncoder(nn.Module):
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
        self.lookup = _EmbeddingLookup(
            ("exchange_direction", [GLOBAL_FIELDS["exchange_direction"]]),
            (self.stage_emb, [GLOBAL_FIELDS["stage"]]),
            (self.turn_kind_emb, [GLOBAL_FIELDS["turn_kind"]]),
            ("tile", [GLOBAL_FIELDS["drawn_tile"]]),
            (self.response_kind_emb, [GLOBAL_FIELDS["response_kind"]]),
            ("tile", [GLOBAL_FIELDS["response_tile"]]),
            ("relative_seat", [GLOBAL_FIELDS["response_source"]]),
            ("bool", [GLOBAL_FIELDS["own_pass_locked"]]),
            (self.exchange_status_emb, [GLOBAL_FIELDS["own_exchange_status"]]),
            (self.hist_avail_emb, [GLOBAL_FIELDS["history_availability"]]),
            (self.draws_avail_emb, [GLOBAL_FIELDS["own_draws_availability"]]),
            (
                "tile",
                [
                    GLOBAL_FIELDS[f"own_exchange_{direction}_{i}"]
                    for direction in ("given", "received")
                    for i in range(MAX_ACTION_TILES)
                ],
            ),
        )

    def forward(
        self,
        global_features: Tensor,
        history_lengths: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        e_all = self.lookup(
            global_features,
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
        dtype = e_all.dtype
        exchange = e_all[:, 11:].unflatten(1, (2, MAX_ACTION_TILES)).sum(2)
        counts = global_features[:, _GLOBAL_SCALAR_COLS].to(
            dtype=dtype
        ) * self._scalar_inv.to(dtype=dtype)
        hist_len_scaled = (
            (torch.log1p(history_lengths.float()) * (1.0 / _HISTORY_LEN_LOG_NORM))
            .to(dtype=dtype)
            .unsqueeze(-1)
        )

        features = torch.cat(
            (
                e_all[:, :9].flatten(-2),
                exchange.flatten(-2),
                e_all[:, 9:11].flatten(-2),
                counts,
                hist_len_scaled,
            ),
            dim=-1,
        )
        return self.proj(features).unsqueeze(1)  # [B, 1, d_model]


class _HistoryTokenEncoder(nn.Module):
    def __init__(self, d_sem: int, d_model: int) -> None:
        super().__init__()
        self.kind_emb = _embedding("history_event_kind", d_sem)
        self.win_method_emb = _embedding("win_method", d_sem)
        self.win_fan_emb = _embedding("fan", d_sem)
        # 10 scalar fields + 2 exchange multiset sums + 4 per-seat missing suits = 16 * d_sem
        in_dim = 16 * d_sem
        self.proj = nn.Linear(in_dim, d_model)
        self.lookup = _EmbeddingLookup(
            (self.kind_emb, [HISTORY_FIELDS["kind"]]),
            (
                "relative_seat",
                [HISTORY_FIELDS["actor_seat"], HISTORY_FIELDS["target_seat"]],
            ),
            ("tile", [HISTORY_FIELDS["tile"]]),
            (
                "bool",
                [HISTORY_FIELDS["is_replacement_draw"], HISTORY_FIELDS["after_kong"]],
            ),
            ("meld_kind", [HISTORY_FIELDS["meld_kind"]]),
            (self.win_method_emb, [HISTORY_FIELDS["win_method"]]),
            (self.win_fan_emb, [HISTORY_FIELDS["win_fan"]]),
            ("exchange_direction", [HISTORY_FIELDS["exchange_direction"]]),
            (
                "tile",
                [
                    HISTORY_FIELDS[f"exchange_{direction}_{i}"]
                    for direction in ("given", "received")
                    for i in range(MAX_ACTION_TILES)
                ],
            ),
            (
                "suit",
                [
                    HISTORY_FIELDS[f"missing_suit_seat_{i}"]
                    for i in range(PLAYER_TOKEN_COUNT)
                ],
            ),
        )

    def forward(
        self,
        history: Tensor,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        e_all = self.lookup(
            history,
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
        events, exchange, missing = e_all.split(
            (10, 2 * MAX_ACTION_TILES, PLAYER_TOKEN_COUNT), dim=-2
        )
        exchange = exchange.unflatten(-2, (2, MAX_ACTION_TILES)).sum(-2)
        features = torch.cat((events, exchange, missing), dim=-2).flatten(-2)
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

    def _embed(
        self, inputs: DecisionInputsV2 | PackedDecisionInputsV2
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
        if isinstance(inputs, PackedDecisionInputsV2):
            temporal = self.history_temporal.forward_packed(
                inputs.history_pos,
                inputs.history_recency,
                inputs.max_history_len,
                dtype=history.dtype,
            )
        else:
            temporal = self.history_temporal(inputs.history_mask, dtype=history.dtype)
        history = history + type_weights[_TOKEN_TYPE_HISTORY] + temporal
        return global_tok, player_tok, tile_tok, history

    def forward(
        self, inputs: DecisionInputsV2, *, pooled_only: bool = False
    ) -> EncodedState:
        tokens = torch.cat(self._embed(inputs), dim=1)
        static_mask = inputs.history_mask.new_ones(
            (inputs.batch_size, STATIC_TOKEN_COUNT)
        )
        token_mask = torch.cat((static_mask, inputs.history_mask), dim=1)
        for layer in self.layers:
            tokens = layer(
                tokens, token_mask, pooled_only=pooled_only and layer is self.layers[-1]
            )
        tokens = self.final_norm(tokens)
        if pooled_only:
            token_mask = token_mask[:, :1]
        else:
            # Padded positions are never attention keys. Clear them once at the output.
            tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return EncodedState(tokens=tokens, token_mask=token_mask, pooled=tokens[:, 0])

    def forward_packed(
        self, inputs: PackedDecisionInputsV2, *, pooled_only: bool = False
    ) -> Tensor:
        global_tok, players, tiles, history = self._embed(inputs)
        static = torch.cat((global_tok, players, tiles), dim=1).flatten(0, 1)
        tokens = _PackTokens.apply(
            static, history, inputs.static_indices, inputs.history_indices
        )
        cu, width = inputs.cu_seqlens_t, inputs.max_seqlen_t
        layout = _PackedAttention(cu, cu, width, width)
        for layer in self.layers:
            pool = pooled_only and layer is self.layers[-1]
            if pool:
                layout = _PackedAttention(inputs.cu_seqlens_pooled, cu, 1, width)
            tokens = layer(tokens, layout, pooled_only=pool)
        return self.final_norm(tokens)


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
        self.lookup = _EmbeddingLookup(
            (self.action_kind_emb, [CANDIDATE_FIELDS["kind"]]),
            (self.tile_count_emb, [CANDIDATE_FIELDS["tile_count"]]),
            ("suit", [CANDIDATE_FIELDS["suit"]]),
            ("tile", [CANDIDATE_FIELDS[f"tile_{i}"] for i in range(MAX_ACTION_TILES)]),
        )
        _init_transformer_module(
            self, residual_scale=1.0 / math.sqrt(2 * config.decoder_layers)
        )

    def _encode_candidate_features(
        self, candidates: Tensor, embeddings: SharedDomainEmbeddings
    ) -> Tensor:
        e_all = self.lookup(
            candidates,
            self.action_kind_emb,
            self.tile_count_emb,
            embeddings.suit,
            embeddings.tile,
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

    def forward(
        self,
        candidates: Tensor,
        candidate_mask: Tensor | None,
        memory: Tensor,
        memory_mask: Tensor | _PackedAttention,
        embeddings: SharedDomainEmbeddings,
    ) -> Tensor:
        queries = self._encode_candidate_features(candidates, embeddings)
        for layer in self.layers:
            queries = layer(queries, memory, memory_mask)
        queries = self.final_norm(queries)
        if candidate_mask is not None:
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
        self,
        inputs: DecisionInputsV2 | PackedDecisionInputsV2,
        *,
        validate: bool = True,
    ) -> Tensor:
        if isinstance(inputs, PackedDecisionInputsV2):
            return self.value_head(
                self.state_encoder.forward_packed(inputs, pooled_only=True)
            )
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
            encoded_state.tokens,
            encoded_state.token_mask,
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
            memory = self.state_encoder.forward_packed(inputs)
            layout = _PackedAttention(
                inputs.cu_seqlens_c,
                inputs.cu_seqlens_t,
                inputs.max_seqlen_c,
                inputs.max_seqlen_t,
            )
            flat_logits = self.candidate_decoder(
                inputs.candidates, None, memory, layout, self.state_encoder.embeddings
            )
            batch_size = inputs.tiles.shape[0]
            max_c = inputs.candidate_mask.shape[1]
            slots = batch_size * max_c
            # Graph tails get distinct scratch slots, never duplicate writes.
            out = torch.zeros(
                (slots + flat_logits.numel(),),
                device=flat_logits.device,
                dtype=flat_logits.dtype,
            )
            return out.index_copy_(0, inputs.candidate_slot_indices, flat_logits)[
                :slots
            ].view(batch_size, max_c)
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
