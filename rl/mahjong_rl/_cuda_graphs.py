"""Bucketed CUDA Graph rollout for native Encoding v2 decisions."""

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
from torch import Tensor, nn

from .encoding import V2Adapter, native_v2_decisions
from .model import amp_context

if TYPE_CHECKING:
    from .profiling import IterationProfile

_BATCH_BUCKETS = (4, 8, 16, 32, 64, 128, 256)
_HISTORY_BUCKETS = (0, 32, 64, 96, 128, 160, 192, 256)
_CANDIDATE_BUCKETS = (16, 40, 88)


def _pick_bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    return next((cap for cap in buckets if value <= cap), None)


class _Staging:
    """Pinned inputs and readback for one in-flight batch of a fixed shape."""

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
        self.behavior = zeros(2, b, dtype=torch.float32)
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
        history[:b] = HISTORY_PADDING_ROW
        history_mask[:b] = False
        candidates[:b] = CANDIDATE_PADDING_ROW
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
            pair = slot.behavior[:, : self.rows].tolist() if self.learner else None
            return slot.indices[: self.rows].tolist(), pair
        finally:
            # Completion order need not be the reverse of submission order.
            self.available.append(slot)


@dataclass
class _Bucket:
    graph: torch.cuda.CUDAGraph
    inputs: DecisionInputsV2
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
    ) -> None:
        if device.type != "cuda":
            raise ValueError("CUDAGraphV2Runner requires a CUDA device")
        self.actor = actor
        self.critic = critic
        self.amp = amp
        self.device = device
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[tuple[int, int, int], _Bucket] = {}
        self._loaded: list[Tensor] | None = None
        self._params = list(actor.parameters())

    def _forward(
        self, inputs: DecisionInputsV2
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        with amp_context(self.device, self.amp):
            logits = self.actor(inputs, validate=False)
            values = (
                self.critic(inputs, validate=False).float()
                if self.critic is not None else None
            )
        logs = _masked_log_softmax(logits.float(), inputs.mask)
        valid = (torch.isfinite(logs) | ~inputs.mask).all(dim=1)
        # Pipelined sampling runs before the host sees the flags. Never pass
        # invalid probabilities to multinomial (a CUDA device-side assertion).
        safe_probs = torch.where(valid[:, None], logs.exp(), inputs.mask.float())
        finite = (
            valid[None, :]
            if values is None else torch.stack((valid, torch.isfinite(values)))
        )
        return logs, safe_probs, values, finite

    def _capture(self, inputs: DecisionInputsV2) -> _Bucket:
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
            h = max(adapter.history_batch_capacity or 0, max(map(len, histories)))
            c = max(
                adapter.candidate_batch_capacity or 0,
                max(d.candidate_count for d in decisions),
            )
            batch_cap = _pick_bucket(b, _BATCH_BUCKETS)
            history_cap = _pick_bucket(h, _HISTORY_BUCKETS)
            candidate_cap = _pick_bucket(c, _CANDIDATE_BUCKETS)
            if batch_cap is None or history_cap is None or candidate_cap is None:
                return None
            key = (batch_cap, history_cap, candidate_cap)
            bucket = self._buckets.get(key)
            slot = (
                bucket.available.pop()
                if bucket is not None and bucket.available
                else _Staging(decisions[0], *key)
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
            if params is not None and self._loaded is not params:
                torch._foreach_copy_(self._params, params)
                self._loaded = params
            if bucket is not None:
                for field in fields(slot.inputs):
                    dst = getattr(bucket.inputs, field.name)
                    src = getattr(slot.inputs, field.name)
                    dst[:b].copy_(src[:b], non_blocking=True)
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
                slot.behavior[:, :b].copy_(
                    torch.stack((selected, bucket.values[:b])), non_blocking=True
                )
            slot.done.record(torch.cuda.current_stream(self.device))
        return PendingSample(
            slot, bucket.available, b, bucket.values is not None, pipelined
        )
