"""Bucketed static-shape CUDA Graph inference runners for Encoding v2 models.

MahjongTransformerPolicy and MahjongValueNetwork are padding-invariant in
history/candidate dimensions and strictly independent across batch rows.
Padding dynamic rollout batches to a small set of cached static shapes lets
CUDA Graphs eliminate per-forward Python and kernel-launch overhead on small
and medium rollout batches while sharing a single CUDA Graph memory pool.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mahjong_bc.encoding_v2 import DecisionInputsV2
from torch import Tensor, nn

from .model import amp_context

_BATCH_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
_HISTORY_BUCKETS: tuple[int, ...] = (0, 32, 64, 96, 128, 160, 192, 256)
_CANDIDATE_BUCKETS: tuple[int, ...] = (16, 40, 88)


def _pick_bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    for cap in buckets:
        if value <= cap:
            return cap
    return None


@dataclass
class _CapturedBucket:
    graph: torch.cuda.CUDAGraph
    inputs: DecisionInputsV2
    output: Tensor


class CUDAGraphV2Runner:
    """Lazy static-shape CUDA Graph cache for a v2 Transformer actor or critic."""

    def __init__(
        self,
        model: nn.Module,
        *,
        is_critic: bool,
        amp: bool,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("CUDAGraphV2Runner requires a CUDA device")
        self.model = model
        self.is_critic = is_critic
        self.amp = amp
        self.device = device
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[tuple[int, int, int], _CapturedBucket] = {}

    def _copy_into(self, dst: DecisionInputsV2, inputs: DecisionInputsV2) -> None:
        # Rows are independent. Only masks need clearing when reusing a larger
        # bucket: all stored token IDs are in range, even in unused slots.
        b, h, c = inputs.batch_size, inputs.history_capacity, inputs.candidate_count
        dst.tiles[:b].copy_(inputs.tiles)
        dst.players[:b].copy_(inputs.players)
        dst.player_scores[:b].copy_(inputs.player_scores)
        dst.global_features[:b].copy_(inputs.global_features)
        dst.history_lengths[:b].copy_(inputs.history_lengths)
        dst.history[:b, :h].copy_(inputs.history)
        dst.history_mask[:b, :h].copy_(inputs.history_mask)
        dst.history_mask[:b, h:].zero_()
        if not self.is_critic:
            dst.candidates[:b, :c].copy_(inputs.candidates)
            dst.candidate_mask[:b, :c].copy_(inputs.candidate_mask)
            dst.candidate_mask[:b, c:].zero_()

    def _forward(self, inputs: DecisionInputsV2) -> Tensor:
        with amp_context(self.device, self.amp):
            return self.model(inputs, validate=False).float()

    def _capture(
        self, key: tuple[int, int, int], inputs: DecisionInputsV2
    ) -> _CapturedBucket:
        b, h, c = key
        static = DecisionInputsV2(
            tiles=inputs.tiles.new_zeros((b, *inputs.tiles.shape[1:])),
            players=inputs.players.new_zeros((b, *inputs.players.shape[1:])),
            player_scores=inputs.player_scores.new_zeros(
                (b, *inputs.player_scores.shape[1:])
            ),
            global_features=inputs.global_features.new_zeros(
                (b, inputs.global_features.shape[1])
            ),
            history_lengths=inputs.history_lengths.new_zeros(b),
            history=inputs.history.new_zeros((b, h, inputs.history.shape[2])),
            history_mask=inputs.history_mask.new_zeros((b, h)),
            candidates=inputs.candidates.new_zeros((b, c, inputs.candidates.shape[2])),
            candidate_mask=inputs.candidate_mask.new_zeros((b, c)),
        )
        self._copy_into(static, inputs)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            output = self._forward(static)
        bucket = _CapturedBucket(graph, static, output)
        self._buckets[key] = bucket
        return bucket

    @torch.no_grad()
    def __call__(self, inputs: DecisionInputsV2) -> Tensor:
        b = inputs.batch_size
        h = inputs.history_capacity
        c = 1 if self.is_critic else inputs.candidate_count
        b_cap = _pick_bucket(b, _BATCH_BUCKETS)
        h_cap = _pick_bucket(h, _HISTORY_BUCKETS)
        c_cap = 1 if self.is_critic else _pick_bucket(c, _CANDIDATE_BUCKETS)
        if b_cap is None or h_cap is None or c_cap is None:
            return self._forward(inputs)

        key = (b_cap, h_cap, c_cap)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._capture(key, inputs)
        else:
            self._copy_into(bucket.inputs, inputs)
        bucket.graph.replay()
        # Another replay in the shared pool can overwrite the captured output.
        if self.is_critic:
            return bucket.output[:b].clone()
        return bucket.output[:b, :c].clone()
