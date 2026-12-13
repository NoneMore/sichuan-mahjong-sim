"""Bucketed CUDA Graph rollout (packed varlen & padded) for native Encoding v2 decisions."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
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
    STATIC_TOKEN_COUNT,
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    PackedDecisionInputsV2,
    can_use_packed_attention,
)
from torch import Tensor, nn

from .encoding import (
    V2Adapter,
    native_v2_decisions,
    packed_candidate_layout,
    packed_history_layout,
)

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

_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)


def _pick_bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    return next((cap for cap in buckets if value <= cap), None)


class _Staging:
    """Pinned inputs and readback for one in-flight batch of a fixed shape."""

    def __init__(
        self, sample: mahjong_eval.DecisionV2, b: int, h: int, c: int, *, packed: bool
    ) -> None:
        def zeros(*shape: int, dtype: torch.dtype = torch.uint8) -> Tensor:
            return torch.zeros(shape, dtype=dtype, pin_memory=True)

        static = {
            "tiles": zeros(b, *sample.tiles.shape),
            "players": zeros(b, *sample.players.shape),
            "player_scores": zeros(b, *sample.player_scores.shape, dtype=torch.int32),
            "global_features": zeros(b, *sample.global_features.shape),
            "history_lengths": zeros(b, dtype=torch.int32),
        }
        self.inputs: DecisionInputsV2 | PackedDecisionInputsV2
        if packed:
            width = min(_CANDIDATE_BUCKETS[-1], c)
            self.inputs = PackedDecisionInputsV2(
                **static,
                history=zeros(h, HISTORY_FEATURE_WIDTH),
                history_pos=zeros(h, dtype=torch.int32),
                history_recency=zeros(h, dtype=torch.int32),
                max_history_len=min(_HISTORY_BUCKETS[-1], h),
                cu_seqlens_t=zeros(b + 1, dtype=torch.int32),
                static_indices=zeros(b * STATIC_TOKEN_COUNT, dtype=torch.int64),
                history_indices=zeros(h, dtype=torch.int64),
                cu_seqlens_pooled=torch.arange(
                    b + 1, dtype=torch.int32, pin_memory=True
                ),
                candidates=zeros(c, CANDIDATE_FEATURE_WIDTH),
                cu_seqlens_c=zeros(b + 1, dtype=torch.int32),
                max_seqlen_c=width,
                candidate_mask=zeros(b, width, dtype=torch.bool),
                candidate_slot_indices=zeros(c, dtype=torch.int64),
            )
        else:
            self.inputs = DecisionInputsV2(
                **static,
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
        candidates = inputs.candidates.numpy()
        mask = inputs.candidate_mask.numpy()
        if isinstance(inputs, PackedDecisionInputsV2):
            # Unused batch rows still need a Global query and one legal candidate.
            h_counts = np.zeros(inputs.batch_size, dtype=np.int32)
            c_counts = np.ones(inputs.batch_size, dtype=np.int32)
            h_off = c_off = 0
        else:
            history_mask = inputs.history_mask.numpy()
            history[:b] = _HISTORY_PAD_NP
            history_mask[:b] = False
            candidates[:b] = _CANDIDATE_PAD_NP
            mask[:b] = False
        for i, (decision, events) in enumerate(zip(decisions, histories, strict=True)):
            tiles[i] = decision.tiles
            players[i] = decision.players
            scores[i] = decision.player_scores
            global_features[i] = decision.global_features
            lengths[i] = decision.history_len
            h, c = len(events), decision.candidate_count
            if isinstance(inputs, PackedDecisionInputsV2):
                h_counts[i], c_counts[i] = h, c
                history[h_off : h_off + h] = events
                candidates[c_off : c_off + c] = decision.candidates
                h_off += h
                c_off += c
            else:
                history[i, :h] = events
                history_mask[i, :h] = True
                candidates[i, :c] = decision.candidates
                mask[i, :c] = True

        if isinstance(inputs, PackedDecisionInputsV2):
            cu_t, _, pos, recency, static, h_idx = packed_history_layout(h_counts)
            inputs.cu_seqlens_t.numpy()[:] = cu_t
            inputs.static_indices.numpy()[:] = static
            inputs.history_pos.numpy()[:h_off] = pos
            inputs.history_recency.numpy()[:h_off] = recency
            inputs.history_indices.numpy()[:h_off] = h_idx
            # Tail tokens are outside all attention spans; keep their writes
            # disjoint from real tokens. Clear stale features on bucket reuse.
            tiles[b:] = 0
            players[b:] = 0
            scores[b:] = 0
            global_features[b:] = 0
            lengths[b:] = 0
            history[h_off:] = _HISTORY_PAD_NP
            inputs.history_pos.numpy()[h_off:] = 0
            inputs.history_recency.numpy()[h_off:] = 0
            inputs.history_indices.numpy()[h_off:] = np.arange(
                cu_t[-1], len(static) + len(history)
            )
            candidates[c_off:] = _CANDIDATE_PAD_NP
            cu_c, _, _, slots, valid = packed_candidate_layout(
                c_counts, inputs.max_seqlen_c
            )
            mask[:] = valid
            inputs.cu_seqlens_c.numpy()[:] = cu_c
            inputs.candidate_slot_indices.numpy()[: len(slots)] = slots
            tail = inputs.candidate_slot_indices.numpy()[len(slots) :]
            tail[:] = np.arange(mask.size, mask.size + len(tail))

    def copy_to(self, dst: DecisionInputsV2 | PackedDecisionInputsV2, b: int) -> None:
        for field in fields(self.inputs):
            src = getattr(self.inputs, field.name)
            if not isinstance(src, Tensor) or field.name == "cu_seqlens_pooled":
                continue
            target = getattr(dst, field.name)
            if isinstance(self.inputs, DecisionInputsV2):
                target, src = target[:b], src[:b]
            target.copy_(src, non_blocking=True)


def _validate(flags: list[bool]) -> None:
    if not flags[0]:
        raise ValueError("legal log probabilities must be finite")
    if len(flags) > 1 and not flags[1]:
        raise ValueError("Critic values must be finite")


@dataclass
class PendingSample:
    staging: _Staging
    available: list[_Staging]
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
    available: list[_Staging]


class CUDAGraphV2Runner:
    """Capture a policy and, for the learner, its independent Critic together."""

    def __init__(
        self,
        actor: nn.Module,
        *,
        critic: nn.Module | None = None,
        amp: bool,
        device: torch.device,
        packed_attention: bool = True,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("CUDAGraphV2Runner requires a CUDA device")
        self.device = device
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[tuple[bool, int, int, int], _Bucket] = {}
        self._loaded: list[Tensor] | None = None
        self._source = None
        if amp:
            # Learner weights change only between rollouts. Capture against
            # stable FP16 storage instead of recasting FP32 on every replay.
            self._source = list(actor.parameters())
            actor = deepcopy(actor).eval().requires_grad_(False).half()
            if critic is not None:
                self._source.extend(critic.parameters())
                critic = deepcopy(critic).eval().requires_grad_(False).half()
        self.actor = actor
        self.critic = critic
        self._params = list(actor.parameters())
        if critic is not None:
            self._params.extend(critic.parameters())
        self._supports_packed = (
            packed_attention
            and isinstance(actor, MahjongTransformerPolicy)
            and (critic is None or isinstance(critic, MahjongValueNetwork))
            and can_use_packed_attention(device, actor.config, self._params[0].dtype)
        )

    @torch.no_grad()
    def refresh_learner(self) -> None:
        if self._source is not None:
            torch._foreach_copy_(self._params, self._source)

    def _forward(
        self, inputs: DecisionInputsV2 | PackedDecisionInputsV2
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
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
        static = inputs.to(self.device, non_blocking=True)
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
            batch_cap = _pick_bucket(b, _BATCH_BUCKETS)
            if batch_cap is None:
                return None
            h = max(adapter.history_batch_capacity or 0, max(map(len, histories)))
            c = max(
                adapter.candidate_batch_capacity or 0,
                max(d.candidate_count for d in decisions),
            )
            if h > _HISTORY_BUCKETS[-1] or c > _CANDIDATE_BUCKETS[-1]:
                return None
            packed = (
                self._supports_packed
                and adapter.history_batch_capacity is None
                and adapter.candidate_batch_capacity is None
            )
            total_h = sum(map(len, histories))
            total_c = sum(d.candidate_count for d in decisions)
            if packed:
                history_cap = _pick_bucket(total_h, _PACKED_H_TOT_BUCKETS)
                candidate_cap = _pick_bucket(
                    total_c + batch_cap - b, _PACKED_C_TOT_BUCKETS
                )
            else:
                history_cap = _pick_bucket(h, _HISTORY_BUCKETS)
                candidate_cap = _pick_bucket(c, _CANDIDATE_BUCKETS)
            if history_cap is None or candidate_cap is None:
                return None
            key = (packed, batch_cap, history_cap, candidate_cap)
            bucket = self._buckets.get(key)
            if bucket is None and (
                (profiler is not None and profiler.trace is not None)
                or torch.autograd._profiler_enabled()
            ):
                # CUPTI cannot safely capture a new graph mid-trace. Let eager
                # handle both the batch and its profiling counters instead.
                return None
            slot = (
                bucket.available.pop()
                if bucket is not None and bucket.available
                else _Staging(
                    decisions[0], batch_cap, history_cap, candidate_cap, packed=packed
                )
            )
            slot.pack(decisions, histories)
            if profiler is not None:
                multiplier = 1 if packed else batch_cap
                profiler.rollout_valid_candidates += total_c
                profiler.rollout_padded_candidates += multiplier * candidate_cap
                profiler.rollout_valid_history_events += total_h
                profiler.rollout_padded_history_events += multiplier * history_cap

        with section("learner_transfer"):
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
