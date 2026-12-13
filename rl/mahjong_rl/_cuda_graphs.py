"""Bucketed CUDA Graph rollout (packed varlen & padded) for native Encoding v2 decisions."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.encoding_v2 import (
    CANDIDATE_FEATURE_WIDTH,
    CANDIDATE_PADDING_ROW,
    HISTORY_FEATURE_WIDTH,
    HISTORY_PADDING_ROW,
    DecisionInputsV2,
)
from mahjong_bc.policy import _masked_log_softmax
from mahjong_bc.transformer import (
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    PackedDecisionInputsV2,
    can_use_packed_attention,
)
from torch import Tensor, nn

from .encoding import V2Adapter, native_v2_decisions
from .model import amp_context

if TYPE_CHECKING:
    from .profiling import IterationProfile

_BATCH_BUCKETS = (4, 8, 16, 32, 64, 128, 256)
_HISTORY_BUCKETS = (0, 32, 64, 96, 128, 160, 192, 256)
_CANDIDATE_BUCKETS = (16, 40, 88)

_PACKED_H_TOT_BUCKETS = (
    0,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
)
_PACKED_C_TOT_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
_MAX_PACKED_HISTORY = 256
_MAX_PACKED_CANDIDATES = 88

_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)
_STATIC_ARANGE_32 = np.arange(32, dtype=np.int32)


def _pick_bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    return next((cap for cap in buckets if value <= cap), None)


class _Staging:
    """Pinned inputs and readback for one in-flight padded batch of a fixed shape."""

    def __init__(self, sample: mahjong_eval.DecisionV2, b: int, h: int, c: int) -> None:
        def zeros(*shape: int, dtype: torch.dtype = torch.uint8) -> Tensor:
            return torch.zeros(shape, dtype=dtype, pin_memory=True)

        self.inputs = DecisionInputsV2(
            tiles=zeros(b, *sample.tiles.shape),
            players=zeros(b, *sample.players.shape),
            player_scores=zeros(b, *sample.player_scores.shape, dtype=torch.int32),
            global_features=zeros(b, *sample.global_features.shape),
            history_lengths=zeros(b, dtype=torch.int32),
            history=zeros(b, h, HISTORY_FEATURE_WIDTH),
            history_mask=zeros(b, h, dtype=torch.bool),
            candidates=zeros(b, c, CANDIDATE_FEATURE_WIDTH),
            candidate_mask=zeros(b, c, dtype=torch.bool),
        )
        # Even unused rows need one legal slot for masked log-softmax.
        self.inputs.candidate_mask[:, 0] = True
        self.indices = zeros(b, dtype=torch.int64)
        # Keep (b, 2) layout so slicing [:rows] stays contiguous for async D2H.
        self.behavior = zeros(b, 2, dtype=torch.float32)
        self.flags = zeros(2, dtype=torch.bool)
        self.done = torch.cuda.Event()

    def pack(
        self, decisions: Sequence[mahjong_eval.DecisionV2], histories: list[np.ndarray]
    ) -> None:
        inputs = self.inputs
        b = len(decisions)
        tiles = inputs.tiles.numpy()
        players = inputs.players.numpy()
        scores = inputs.player_scores.numpy()
        global_features = inputs.global_features.numpy()
        lengths = inputs.history_lengths.numpy()
        history = inputs.history.numpy()
        history_mask = inputs.history_mask.numpy()
        candidates = inputs.candidates.numpy()
        candidate_mask = inputs.candidate_mask.numpy()
        history[:b] = _HISTORY_PAD_NP
        history_mask[:b] = False
        candidates[:b] = _CANDIDATE_PAD_NP
        candidate_mask[:b] = False
        for i, (decision, events) in enumerate(zip(decisions, histories, strict=True)):
            tiles[i] = decision.tiles
            players[i] = decision.players
            scores[i] = decision.player_scores
            global_features[i] = decision.global_features
            lengths[i] = decision.history_len
            history[i, : len(events)] = events
            history_mask[i, : len(events)] = True
            n = decision.candidate_count
            candidates[i, :n] = decision.candidates
            candidate_mask[i, :n] = True

    def copy_to(self, dst: DecisionInputsV2, b: int) -> None:
        for field in fields(self.inputs):
            getattr(dst, field.name)[:b].copy_(
                getattr(self.inputs, field.name)[:b], non_blocking=True
            )


class _PackedStaging:
    """Pinned inputs and readback for one in-flight packed varlen batch."""

    def __init__(
        self,
        sample: mahjong_eval.DecisionV2,
        b_cap: int,
        h_tot_cap: int,
        c_tot_cap: int,
    ) -> None:
        def zeros(*shape: int, dtype: torch.dtype = torch.uint8) -> Tensor:
            return torch.zeros(shape, dtype=dtype, pin_memory=True)

        self.b_cap = b_cap
        self.h_tot_cap = h_tot_cap
        self.c_tot_cap = c_tot_cap
        self.max_h = min(_MAX_PACKED_HISTORY, h_tot_cap)
        self.max_c = min(_MAX_PACKED_CANDIDATES, c_tot_cap)

        cu_pooled = torch.arange(b_cap + 1, dtype=torch.int32).pin_memory()
        self.inputs = PackedDecisionInputsV2(
            tiles=zeros(b_cap, *sample.tiles.shape),
            players=zeros(b_cap, *sample.players.shape),
            player_scores=zeros(b_cap, *sample.player_scores.shape, dtype=torch.int32),
            global_features=zeros(b_cap, *sample.global_features.shape),
            history_lengths=zeros(b_cap, dtype=torch.int32),
            history=zeros(h_tot_cap, HISTORY_FEATURE_WIDTH),
            history_pos=zeros(h_tot_cap, dtype=torch.int32),
            history_recency=zeros(h_tot_cap, dtype=torch.int32),
            max_history_len=self.max_h,
            cu_seqlens_t=zeros(b_cap + 1, dtype=torch.int32),
            max_seqlen_t=32 + self.max_h,
            static_indices=zeros(b_cap * 32, dtype=torch.int64),
            history_indices=zeros(h_tot_cap, dtype=torch.int64),
            cu_seqlens_pooled=cu_pooled,
            candidates=zeros(c_tot_cap, CANDIDATE_FEATURE_WIDTH),
            cu_seqlens_c=zeros(b_cap + 1, dtype=torch.int32),
            max_seqlen_c=self.max_c,
            candidate_mask=zeros(b_cap, self.max_c, dtype=torch.bool),
            candidate_slot_indices=zeros(c_tot_cap, dtype=torch.int64),
        )
        # Initialize unused rows with valid padding rows so unused tail rows stay finite.
        if h_tot_cap > 0:
            self.inputs.history.numpy()[:] = _HISTORY_PAD_NP
        self.inputs.candidates.numpy()[:] = _CANDIDATE_PAD_NP
        self.indices = zeros(b_cap, dtype=torch.int64)
        self.behavior = zeros(b_cap, 2, dtype=torch.float32)
        self.flags = zeros(2, dtype=torch.bool)
        self.done = torch.cuda.Event()

    def pack(
        self, decisions: Sequence[mahjong_eval.DecisionV2], histories: list[np.ndarray]
    ) -> None:
        inp = self.inputs
        b = len(decisions)
        b_cap = self.b_cap
        h_tot_cap = self.h_tot_cap
        c_tot_cap = self.c_tot_cap
        max_c = self.max_c

        tiles = inp.tiles.numpy()
        players = inp.players.numpy()
        scores = inp.player_scores.numpy()
        global_features = inp.global_features.numpy()
        lengths = inp.history_lengths.numpy()
        history = inp.history.numpy()
        h_pos = inp.history_pos.numpy()
        h_rec = inp.history_recency.numpy()
        cu_t = inp.cu_seqlens_t.numpy()
        s_idx = inp.static_indices.numpy()
        h_idx = inp.history_indices.numpy()
        assert inp.candidates is not None
        assert inp.cu_seqlens_c is not None
        assert inp.candidate_mask is not None
        assert inp.candidate_slot_indices is not None
        candidates = inp.candidates.numpy()
        cu_c = inp.cu_seqlens_c.numpy()
        cand_mask = inp.candidate_mask.numpy()
        c_slot = inp.candidate_slot_indices.numpy()

        h_counts = np.zeros(b_cap, dtype=np.int32)
        c_counts = np.ones(b_cap, dtype=np.int32)
        h_off = 0
        c_off = 0
        cand_mask[:] = False
        for i, (decision, events) in enumerate(zip(decisions, histories, strict=True)):
            tiles[i] = decision.tiles
            players[i] = decision.players
            scores[i] = decision.player_scores
            global_features[i] = decision.global_features
            lengths[i] = decision.history_len
            hn = len(events)
            h_counts[i] = hn
            if hn:
                history[h_off : h_off + hn] = events
                h_off += hn
            cn = decision.candidate_count
            c_counts[i] = cn
            candidates[c_off : c_off + cn] = decision.candidates
            cand_mask[i, :cn] = True
            c_off += cn

        # Unused batch rows b..b_cap-1 get 1 dummy candidate at slot 0.
        if b < b_cap:
            n_unused = b_cap - b
            candidates[c_off : c_off + n_unused] = _CANDIDATE_PAD_NP
            cand_mask[b:, 0] = True
            c_off += n_unused

        cu_h = np.empty(b_cap + 1, dtype=np.int32)
        cu_h[0] = 0
        np.cumsum(h_counts, out=cu_h[1:])
        cu_t[:] = cu_h + np.arange(b_cap + 1, dtype=np.int32) * 32
        s_idx[:] = (cu_t[:-1, None] + _STATIC_ARANGE_32).reshape(-1)

        if h_tot_cap > 0:
            if h_off > 0:
                h_row_ids = np.repeat(np.arange(b_cap, dtype=np.int32), h_counts)
                pos_valid = np.arange(h_off, dtype=np.int32) - cu_h[h_row_ids]
                h_pos[:h_off] = pos_valid
                h_rec[:h_off] = (h_counts[h_row_ids] - 1) - pos_valid
                h_idx[:h_off] = (cu_t[h_row_ids] + 32 + pos_valid).astype(np.int64)
            if h_off < h_tot_cap:
                h_pos[h_off:] = 0
                h_rec[h_off:] = 0
                tail_start = int(cu_t[b_cap])
                h_idx[h_off:] = np.arange(
                    tail_start, tail_start + (h_tot_cap - h_off), dtype=np.int64
                )

        cu_c[0] = 0
        np.cumsum(c_counts, out=cu_c[1:])
        c_row_ids = np.repeat(np.arange(b_cap, dtype=np.int32), c_counts)
        c_pos_valid = np.arange(c_off, dtype=np.int32) - cu_c[c_row_ids]
        c_slot[:c_off] = c_row_ids.astype(np.int64) * max_c + c_pos_valid
        if c_off < c_tot_cap:
            # Unused tail candidates scatter into the extra sink slot b_cap * max_c.
            c_slot[c_off:] = b_cap * max_c

    def copy_to(self, dst: PackedDecisionInputsV2, b: int) -> None:
        src = self.inputs
        dst.tiles[:b].copy_(src.tiles[:b], non_blocking=True)
        dst.players[:b].copy_(src.players[:b], non_blocking=True)
        dst.player_scores[:b].copy_(src.player_scores[:b], non_blocking=True)
        dst.global_features[:b].copy_(src.global_features[:b], non_blocking=True)
        dst.history_lengths[:b].copy_(src.history_lengths[:b], non_blocking=True)
        if self.h_tot_cap > 0:
            dst.history.copy_(src.history, non_blocking=True)
            dst.history_pos.copy_(src.history_pos, non_blocking=True)
            dst.history_recency.copy_(src.history_recency, non_blocking=True)
            dst.history_indices.copy_(src.history_indices, non_blocking=True)
        dst.cu_seqlens_t.copy_(src.cu_seqlens_t, non_blocking=True)
        dst.static_indices.copy_(src.static_indices, non_blocking=True)
        assert (
            dst.candidates is not None
            and src.candidates is not None
            and dst.cu_seqlens_c is not None
            and src.cu_seqlens_c is not None
            and dst.candidate_mask is not None
            and src.candidate_mask is not None
            and dst.candidate_slot_indices is not None
            and src.candidate_slot_indices is not None
        )
        dst.candidates.copy_(src.candidates, non_blocking=True)
        dst.cu_seqlens_c.copy_(src.cu_seqlens_c, non_blocking=True)
        dst.candidate_mask.copy_(src.candidate_mask, non_blocking=True)
        dst.candidate_slot_indices.copy_(src.candidate_slot_indices, non_blocking=True)


def _to_device_packed(
    inputs: PackedDecisionInputsV2, device: torch.device
) -> PackedDecisionInputsV2:
    def mv(t: Tensor | None) -> Tensor | None:
        return None if t is None else t.to(device, non_blocking=True)

    return PackedDecisionInputsV2(
        tiles=inputs.tiles.to(device, non_blocking=True),
        players=inputs.players.to(device, non_blocking=True),
        player_scores=inputs.player_scores.to(device, non_blocking=True),
        global_features=inputs.global_features.to(device, non_blocking=True),
        history_lengths=inputs.history_lengths.to(device, non_blocking=True),
        history=inputs.history.to(device, non_blocking=True),
        history_pos=inputs.history_pos.to(device, non_blocking=True),
        history_recency=inputs.history_recency.to(device, non_blocking=True),
        max_history_len=inputs.max_history_len,
        cu_seqlens_t=inputs.cu_seqlens_t.to(device, non_blocking=True),
        max_seqlen_t=inputs.max_seqlen_t,
        static_indices=inputs.static_indices.to(device, non_blocking=True),
        history_indices=inputs.history_indices.to(device, non_blocking=True),
        cu_seqlens_pooled=inputs.cu_seqlens_pooled.to(device, non_blocking=True),
        candidates=mv(inputs.candidates),
        cu_seqlens_c=mv(inputs.cu_seqlens_c),
        max_seqlen_c=inputs.max_seqlen_c,
        candidate_mask=mv(inputs.candidate_mask),
        candidate_slot_indices=mv(inputs.candidate_slot_indices),
    )


def _validate(flags: list[bool]) -> None:
    if not flags[0]:
        raise ValueError("legal log probabilities must be finite")
    if len(flags) > 1 and not flags[1]:
        raise ValueError("Critic values must be finite")


@dataclass
class PendingSample:
    staging: _Staging | _PackedStaging
    available: list[_Staging | _PackedStaging]
    rows: int
    learner: bool
    pipelined: bool

    def finish(self) -> tuple[list[int], list[list[float]] | None]:
        slot = self.staging
        slot.done.synchronize()
        try:
            if self.pipelined:
                _validate(slot.flags[: 2 if self.learner else 1].tolist())
            pair = slot.behavior[: self.rows].T.tolist() if self.learner else None
            return slot.indices[: self.rows].tolist(), pair
        finally:
            # Completion order need not be the reverse of submission order.
            self.available.append(slot)


@dataclass
class _Bucket:
    graph: torch.cuda.CUDAGraph
    inputs: DecisionInputsV2 | PackedDecisionInputsV2
    logs: Tensor
    safe_probs: Tensor
    values: Tensor | None
    finite: Tensor
    available: list[_Staging | _PackedStaging]


class CUDAGraphV2Runner:
    """Capture a policy and, for the learner, its independent Critic together."""

    def __init__(
        self,
        actor: nn.Module,
        *,
        critic: nn.Module | None = None,
        amp: bool,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("CUDAGraphV2Runner requires a CUDA device")
        self.actor = actor
        self.critic = critic
        self.amp = amp
        self.device = device
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[tuple[bool, int, int, int], _Bucket] = {}
        self._loaded: list[Tensor] | None = None
        self._params = list(actor.parameters())
        self._supports_packed = (
            can_use_packed_attention(device)
            and isinstance(actor, MahjongTransformerPolicy)
            and (critic is None or isinstance(critic, MahjongValueNetwork))
        )

    def _forward(
        self, inputs: DecisionInputsV2 | PackedDecisionInputsV2
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        with amp_context(self.device, self.amp):
            logits = self.actor(inputs, validate=False)
            values = (
                self.critic(inputs, validate=False).float()
                if self.critic is not None
                else None
            )
        logs = _masked_log_softmax(logits.float(), inputs.mask)
        valid = (torch.isfinite(logs) | ~inputs.mask).all(dim=1)
        # Pipelined sampling runs before the host sees the flags. Never pass
        # invalid probabilities to multinomial (a CUDA device-side assertion).
        safe_probs = torch.where(valid[:, None], logs.exp(), inputs.mask.float())
        finite = (
            valid[None, :]
            if values is None
            else torch.stack((valid, torch.isfinite(values)))
        )
        return logs, safe_probs, values, finite

    def _capture(self, inputs: DecisionInputsV2 | PackedDecisionInputsV2) -> _Bucket:
        static = (
            _to_device_packed(inputs, self.device)
            if isinstance(inputs, PackedDecisionInputsV2)
            else inputs.to(self.device, non_blocking=True)
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=stream):
            outputs = self._forward(static)
        return _Bucket(graph, static, *outputs, [])

    @torch.no_grad()
    def submit(
        self,
        decisions: Sequence[object],
        adapter: V2Adapter,
        generator: torch.Generator,
        *,
        pipelined: bool,
        params: list[Tensor] | None = None,
        profiler: IterationProfile | None = None,
    ) -> PendingSample | None:
        # Only native decisions can skip the adapter's input validation.
        if not native_v2_decisions(decisions):
            return None
        section = profiler.rollout_section if profiler is not None else nullcontext
        with section("learner_pad"):
            histories = [adapter.window(d.history) for d in decisions]
            b = len(decisions)
            h_max = max(map(len, histories))
            c_max = max(d.candidate_count for d in decisions)
            use_packed = (
                self._supports_packed
                and adapter.history_batch_capacity is None
                and adapter.candidate_batch_capacity is None
                and h_max <= _MAX_PACKED_HISTORY
                and c_max <= _MAX_PACKED_CANDIDATES
            )
            batch_cap = _pick_bucket(b, _BATCH_BUCKETS)
            if batch_cap is None:
                return None
            if use_packed:
                h_tot = sum(map(len, histories))
                c_tot = sum(d.candidate_count for d in decisions)
                h_tot_cap = _pick_bucket(h_tot, _PACKED_H_TOT_BUCKETS)
                c_tot_cap = _pick_bucket(c_tot + (batch_cap - b), _PACKED_C_TOT_BUCKETS)
                if h_tot_cap is None or c_tot_cap is None:
                    return None
                key = (True, batch_cap, h_tot_cap, c_tot_cap)
                bucket = self._buckets.get(key)
                slot: _Staging | _PackedStaging = (
                    bucket.available.pop()
                    if bucket is not None and bucket.available
                    else _PackedStaging(decisions[0], batch_cap, h_tot_cap, c_tot_cap)
                )
                slot.pack(decisions, histories)
                if profiler is not None:
                    profiler.rollout_valid_candidates += c_tot
                    profiler.rollout_padded_candidates += c_tot_cap
                    profiler.rollout_valid_history_events += h_tot
                    profiler.rollout_padded_history_events += h_tot_cap
                c = c_max
            else:
                h = max(adapter.history_batch_capacity or 0, h_max)
                c = max(adapter.candidate_batch_capacity or 0, c_max)
                history_cap = _pick_bucket(h, _HISTORY_BUCKETS)
                candidate_cap = _pick_bucket(c, _CANDIDATE_BUCKETS)
                if history_cap is None or candidate_cap is None:
                    return None
                key = (False, batch_cap, history_cap, candidate_cap)
                bucket = self._buckets.get(key)
                slot = (
                    bucket.available.pop()
                    if bucket is not None and bucket.available
                    else _Staging(decisions[0], batch_cap, history_cap, candidate_cap)
                )
                slot.pack(decisions, histories)
                if profiler is not None:
                    profiler.rollout_valid_candidates += sum(
                        d.candidate_count for d in decisions
                    )
                    profiler.rollout_padded_candidates += batch_cap * candidate_cap
                    profiler.rollout_valid_history_events += sum(map(len, histories))
                    profiler.rollout_padded_history_events += batch_cap * history_cap

        with section("learner_transfer"):
            if bucket is None and (
                (profiler is not None and profiler.trace is not None)
                or torch.autograd._profiler_enabled()
            ):
                # Avoid capturing a new CUDA graph on a secondary stream while
                # CUPTI tracing is active; fall back to eager for this batch.
                return None
            if params is not None and self._loaded is not params:
                torch._foreach_copy_(self._params, params)
                self._loaded = params
            if bucket is not None:
                slot.copy_to(bucket.inputs, b)
        with section("learner_actor"):
            if bucket is None:
                bucket = self._capture(slot.inputs)
                self._buckets[key] = bucket
            bucket.graph.replay()

        # Consume the shared graph outputs on the same stream before another
        # replay. Sample the logical width, not the bucket, to preserve RNG use.
        with section("learner_sample"):
            flags = bucket.finite[:, :b].all(dim=1)
            if pipelined:
                slot.flags[: len(flags)].copy_(flags, non_blocking=True)
            else:
                _validate(flags.tolist())
            indices = torch.multinomial(
                bucket.safe_probs[:b, :c], 1, generator=generator
            )
        with section("learner_readback"):
            slot.indices[:b].copy_(indices.squeeze(1), non_blocking=True)
            if bucket.values is not None:
                selected = bucket.logs[:b].gather(1, indices).squeeze(1)
                slot.behavior[:b].copy_(
                    torch.stack((selected, bucket.values[:b]), dim=1), non_blocking=True
                )
            slot.done.record(torch.cuda.current_stream(self.device))
        return PendingSample(
            slot, bucket.available, b, bucket.values is not None, pipelined
        )
