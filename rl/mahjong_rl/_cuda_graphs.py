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
from mahjong_bc.encoding_v2 import (
    CANDIDATE_FEATURE_WIDTH,
    CANDIDATE_PADDING_ROW,
    GLOBAL_FEATURE_WIDTH,
    HISTORY_FEATURE_WIDTH,
    HISTORY_PADDING_ROW,
    PLAYER_FEATURE_WIDTH,
    PLAYER_TOKEN_COUNT,
    TILE_FEATURE_WIDTH,
    TILE_TOKEN_COUNT,
    DecisionInputsV2,
)
from torch import Tensor, nn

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
    history_pad: Tensor
    candidate_pad: Tensor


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
        self._history_pad = torch.tensor(
            HISTORY_PADDING_ROW, dtype=torch.uint8, device=device
        )
        self._candidate_pad = torch.tensor(
            CANDIDATE_PADDING_ROW, dtype=torch.uint8, device=device
        )

    def _allocate_static_inputs(
        self, b_cap: int, h_cap: int, c_cap: int
    ) -> DecisionInputsV2:
        dev = self.device
        tiles = torch.zeros(
            (b_cap, TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH), dtype=torch.uint8, device=dev
        )
        players = torch.zeros(
            (b_cap, PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH),
            dtype=torch.uint8,
            device=dev,
        )
        player_scores = torch.zeros(
            (b_cap, PLAYER_TOKEN_COUNT), dtype=torch.int32, device=dev
        )
        global_features = torch.zeros(
            (b_cap, GLOBAL_FEATURE_WIDTH), dtype=torch.uint8, device=dev
        )
        history_lengths = torch.zeros((b_cap,), dtype=torch.int32, device=dev)
        history = (
            self._history_pad.view(1, 1, HISTORY_FEATURE_WIDTH)
            .expand(b_cap, h_cap, HISTORY_FEATURE_WIDTH)
            .clone()
        )
        history_mask = torch.zeros((b_cap, h_cap), dtype=torch.bool, device=dev)
        candidates = (
            self._candidate_pad.view(1, 1, CANDIDATE_FEATURE_WIDTH)
            .expand(b_cap, c_cap, CANDIDATE_FEATURE_WIDTH)
            .clone()
        )
        candidate_mask = torch.zeros((b_cap, c_cap), dtype=torch.bool, device=dev)
        candidate_mask[:, 0] = True
        return DecisionInputsV2(
            tiles=tiles,
            players=players,
            player_scores=player_scores,
            global_features=global_features,
            history_lengths=history_lengths,
            history=history,
            history_mask=history_mask,
            candidates=candidates,
            candidate_mask=candidate_mask,
        )

    def _copy_into(self, bucket: _CapturedBucket, inputs: DecisionInputsV2) -> None:
        dst = bucket.inputs
        b = inputs.batch_size
        h = inputs.history_capacity
        c = inputs.candidate_count
        b_cap = dst.batch_size
        h_cap = dst.history_capacity
        c_cap = dst.candidate_count

        dst.tiles[:b].copy_(inputs.tiles)
        dst.players[:b].copy_(inputs.players)
        dst.player_scores[:b].copy_(inputs.player_scores)
        dst.global_features[:b].copy_(inputs.global_features)
        dst.history_lengths[:b].copy_(inputs.history_lengths)
        if b < b_cap:
            dst.tiles[b:].copy_(inputs.tiles[:1])
            dst.players[b:].copy_(inputs.players[:1])
            dst.player_scores[b:].copy_(inputs.player_scores[:1])
            dst.global_features[b:].copy_(inputs.global_features[:1])
            dst.history_lengths[b:].copy_(inputs.history_lengths[:1])

        if h_cap > 0:
            if h > 0:
                dst.history[:b, :h].copy_(inputs.history)
                dst.history_mask[:b, :h].copy_(inputs.history_mask)
            if h < h_cap:
                dst.history[:b, h:].copy_(bucket.history_pad)
                dst.history_mask[:b, h:].zero_()
            if b < b_cap:
                dst.history[b:].copy_(bucket.history_pad)
                dst.history_mask[b:].zero_()

        if not self.is_critic:
            dst.candidates[:b, :c].copy_(inputs.candidates)
            dst.candidate_mask[:b, :c].copy_(inputs.candidate_mask)
            if c < c_cap:
                dst.candidates[:b, c:].copy_(bucket.candidate_pad)
                dst.candidate_mask[:b, c:].zero_()
            if b < b_cap:
                dst.candidates[b:].copy_(bucket.candidate_pad)
                dst.candidate_mask[b:].zero_()
                dst.candidate_mask[b:, 0] = True

    def _capture(self, key: tuple[int, int, int], inputs: DecisionInputsV2) -> _CapturedBucket:
        b_cap, h_cap, c_cap = key
        static_inputs = self._allocate_static_inputs(b_cap, h_cap, c_cap)
        bucket = _CapturedBucket(
            graph=torch.cuda.CUDAGraph(),
            inputs=static_inputs,
            output=torch.empty(0, device=self.device),
            history_pad=self._history_pad.view(1, 1, HISTORY_FEATURE_WIDTH),
            candidate_pad=self._candidate_pad.view(1, 1, CANDIDATE_FEATURE_WIDTH),
        )
        self._copy_into(bucket, inputs)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                for _ in range(2):
                    _ = self.model(static_inputs, validate=False)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        with torch.cuda.graph(bucket.graph, pool=self._pool), torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                raw = self.model(static_inputs, validate=False)
            bucket.output = raw.float()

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
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                return self.model(inputs, validate=False).float()

        key = (b_cap, h_cap, c_cap)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._capture(key, inputs)
        else:
            self._copy_into(bucket, inputs)
        bucket.graph.replay()
        if self.is_critic:
            return bucket.output[:b].clone()
        return bucket.output[:b, :c].clone()
