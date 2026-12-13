"""Bucketed static-shape CUDA Graph inference runners for Encoding v2 models.

MahjongTransformerPolicy and MahjongValueNetwork are padding-invariant in
history/candidate dimensions and strictly independent across batch rows.
Padding dynamic rollout batches to a small set of cached static shapes lets
CUDA Graphs eliminate per-forward Python and kernel-launch overhead on small
and medium rollout batches while sharing a single CUDA Graph memory pool.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.encoding_v2 import (
    CANDIDATE_PADDING_ROW,
    HISTORY_PADDING_ROW,
    DecisionInputsV2,
)
from mahjong_bc.policy import _masked_log_softmax
from torch import Tensor, nn

from .model import amp_context

_BATCH_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
_HISTORY_BUCKETS: tuple[int, ...] = (0, 32, 64, 96, 128, 160, 192, 256)
_CANDIDATE_BUCKETS: tuple[int, ...] = (16, 40, 88)

_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)


def _pick_bucket(value: int, buckets: tuple[int, ...]) -> int | None:
    for cap in buckets:
        if value <= cap:
            return cap
    return None


def _all_native_v2(decisions: Sequence[object]) -> bool:
    return bool(decisions) and all(type(d) is mahjong_eval.DecisionV2 for d in decisions)


def _allocate_static_inputs(
    sample: DecisionInputsV2 | mahjong_eval.DecisionV2,
    key: tuple[int, int, int],
    device: torch.device,
) -> DecisionInputsV2:
    b, h, c = key
    if isinstance(sample, DecisionInputsV2):
        static = DecisionInputsV2(
            tiles=sample.tiles.new_zeros((b, *sample.tiles.shape[1:])),
            players=sample.players.new_zeros((b, *sample.players.shape[1:])),
            player_scores=sample.player_scores.new_zeros(
                (b, *sample.player_scores.shape[1:])
            ),
            global_features=sample.global_features.new_zeros(
                (b, sample.global_features.shape[1])
            ),
            history_lengths=sample.history_lengths.new_zeros(b),
            history=sample.history.new_zeros((b, h, sample.history.shape[2])),
            history_mask=sample.history_mask.new_zeros((b, h)),
            candidates=sample.candidates.new_zeros((b, c, sample.candidates.shape[2])),
            candidate_mask=sample.candidate_mask.new_zeros((b, c)),
        )
    else:
        static = DecisionInputsV2(
            tiles=torch.zeros(
                (b, *sample.tiles.shape),
                dtype=torch.from_numpy(sample.tiles).dtype,
                device=device,
            ),
            players=torch.zeros(
                (b, *sample.players.shape),
                dtype=torch.from_numpy(sample.players).dtype,
                device=device,
            ),
            player_scores=torch.zeros(
                (b, *sample.player_scores.shape),
                dtype=torch.from_numpy(sample.player_scores).dtype,
                device=device,
            ),
            global_features=torch.zeros(
                (b, *sample.global_features.shape),
                dtype=torch.from_numpy(sample.global_features).dtype,
                device=device,
            ),
            history_lengths=torch.zeros((b,), dtype=torch.int32, device=device),
            history=torch.zeros(
                (b, h, sample.history.shape[1]), dtype=torch.uint8, device=device
            ),
            history_mask=torch.zeros((b, h), dtype=torch.bool, device=device),
            candidates=torch.zeros(
                (b, c, sample.candidates.shape[1]), dtype=torch.uint8, device=device
            ),
            candidate_mask=torch.zeros((b, c), dtype=torch.bool, device=device),
        )
    # Keep slot 0 legal on unused padded rows so masked log-softmax never sees
    # an all-False row inside a captured graph.
    if c > 0:
        static.candidate_mask[:, 0] = True
    return static


def _copy_device_inputs(
    dst: DecisionInputsV2, inputs: DecisionInputsV2, *, include_candidates: bool
) -> None:
    b, h, c = inputs.batch_size, inputs.history_capacity, inputs.candidate_count
    dst.tiles[:b].copy_(inputs.tiles)
    dst.players[:b].copy_(inputs.players)
    dst.player_scores[:b].copy_(inputs.player_scores)
    dst.global_features[:b].copy_(inputs.global_features)
    dst.history_lengths[:b].copy_(inputs.history_lengths)
    if h:
        dst.history[:b, :h].copy_(inputs.history)
        dst.history_mask[:b, :h].copy_(inputs.history_mask)
    if h < dst.history_capacity:
        dst.history_mask[:b, h:].zero_()
    if include_candidates:
        dst.candidates[:b, :c].copy_(inputs.candidates)
        dst.candidate_mask[:b, :c].copy_(inputs.candidate_mask)
        if c < dst.candidate_count:
            dst.candidate_mask[:b, c:].zero_()


class PinnedV2Staging:
    """Reusable pinned CPU staging buffers for async native DecisionV2 H2D transfers."""

    def __init__(self) -> None:
        self._cap_b = 0
        self._cap_h = 0
        self._cap_c = 0
        self.tiles: Tensor | None = None
        self.players: Tensor | None = None
        self.player_scores: Tensor | None = None
        self.global_features: Tensor | None = None
        self.history_lengths: Tensor | None = None
        self.history: Tensor | None = None
        self.history_mask: Tensor | None = None
        self.candidates: Tensor | None = None
        self.candidate_mask: Tensor | None = None
        self.ok_out: Tensor = torch.empty((2,), dtype=torch.bool, pin_memory=True)
        self.idx_out: Tensor | None = None
        self.pair_out: Tensor | None = None

    def _ensure_capacity(
        self, sample: mahjong_eval.DecisionV2, b: int, h: int, c: int
    ) -> None:
        need_b = max(self._cap_b, b)
        need_h = max(self._cap_h, h)
        need_c = max(self._cap_c, c)
        if (
            self.tiles is not None
            and need_b == self._cap_b
            and need_h == self._cap_h
            and need_c == self._cap_c
        ):
            return
        self._cap_b, self._cap_h, self._cap_c = need_b, need_h, need_c
        self.tiles = torch.empty(
            (need_b, *sample.tiles.shape),
            dtype=torch.from_numpy(sample.tiles).dtype,
            pin_memory=True,
        )
        self.players = torch.empty(
            (need_b, *sample.players.shape),
            dtype=torch.from_numpy(sample.players).dtype,
            pin_memory=True,
        )
        self.player_scores = torch.empty(
            (need_b, *sample.player_scores.shape),
            dtype=torch.from_numpy(sample.player_scores).dtype,
            pin_memory=True,
        )
        self.global_features = torch.empty(
            (need_b, *sample.global_features.shape),
            dtype=torch.from_numpy(sample.global_features).dtype,
            pin_memory=True,
        )
        self.history_lengths = torch.empty(
            (need_b,), dtype=torch.int32, pin_memory=True
        )
        self.history = torch.empty(
            (need_b, need_h, sample.history.shape[1]),
            dtype=torch.uint8,
            pin_memory=True,
        )
        self.history_mask = torch.empty(
            (need_b, need_h), dtype=torch.bool, pin_memory=True
        )
        self.candidates = torch.empty(
            (need_b, need_c, sample.candidates.shape[1]),
            dtype=torch.uint8,
            pin_memory=True,
        )
        self.candidate_mask = torch.empty(
            (need_b, need_c), dtype=torch.bool, pin_memory=True
        )
        self.idx_out = torch.empty((need_b,), dtype=torch.int64, pin_memory=True)
        self.pair_out = torch.empty((2, need_b), dtype=torch.float32, pin_memory=True)

    def pack_into_gpu(
        self,
        decisions: Sequence[mahjong_eval.DecisionV2],
        dst: DecisionInputsV2,
        h_cap: int,
        c_cap: int,
        *,
        max_history_len: int | None = None,
    ) -> tuple[int, int, int, int]:
        """Pack native decisions into pinned buffers and queue async H2D copies.

        Returns ``(max_h, max_c, valid_history_events, valid_candidates)``.
        """
        b = len(decisions)
        self._ensure_capacity(decisions[0], b, h_cap, c_cap)
        assert self.tiles is not None
        assert self.players is not None
        assert self.player_scores is not None
        assert self.global_features is not None
        assert self.history_lengths is not None
        assert self.history is not None
        assert self.history_mask is not None
        assert self.candidates is not None
        assert self.candidate_mask is not None

        t_np = self.tiles.numpy()[:b]
        p_np = self.players.numpy()[:b]
        ps_np = self.player_scores.numpy()[:b]
        g_np = self.global_features.numpy()[:b]
        hl_np = self.history_lengths.numpy()[:b]
        c_np = self.candidates.numpy()[:b, :c_cap]
        cm_np = self.candidate_mask.numpy()[:b, :c_cap]
        c_np[:] = _CANDIDATE_PAD_NP
        cm_np[:] = False

        if h_cap:
            h_np = self.history.numpy()[:b, :h_cap]
            hm_np = self.history_mask.numpy()[:b, :h_cap]
            h_np[:] = _HISTORY_PAD_NP
            hm_np[:] = False
        else:
            h_np = hm_np = None

        max_h = 0
        max_c = 0
        valid_h = 0
        valid_c = 0
        for i, decision in enumerate(decisions):
            t_np[i] = decision.tiles
            p_np[i] = decision.players
            ps_np[i] = decision.player_scores
            g_np[i] = decision.global_features
            hl_np[i] = decision.history_len
            dh = decision.history
            if max_history_len is not None and len(dh) > max_history_len:
                dh = dh[len(dh) - max_history_len :]
            nh = len(dh)
            if nh:
                assert h_np is not None and hm_np is not None
                h_np[i, :nh] = dh
                hm_np[i, :nh] = True
                valid_h += nh
                if nh > max_h:
                    max_h = nh
            dc = decision.candidates
            nc = len(dc)
            c_np[i, :nc] = dc
            cm_np[i, :nc] = True
            valid_c += nc
            if nc > max_c:
                max_c = nc

        dst.tiles[:b].copy_(self.tiles[:b], non_blocking=True)
        dst.players[:b].copy_(self.players[:b], non_blocking=True)
        dst.player_scores[:b].copy_(self.player_scores[:b], non_blocking=True)
        dst.global_features[:b].copy_(self.global_features[:b], non_blocking=True)
        dst.history_lengths[:b].copy_(self.history_lengths[:b], non_blocking=True)
        if h_cap:
            dst.history[:b, :h_cap].copy_(self.history[:b, :h_cap], non_blocking=True)
            dst.history_mask[:b, :h_cap].copy_(
                self.history_mask[:b, :h_cap], non_blocking=True
            )
        dst.candidates[:b, :c_cap].copy_(
            self.candidates[:b, :c_cap], non_blocking=True
        )
        dst.candidate_mask[:b, :c_cap].copy_(
            self.candidate_mask[:b, :c_cap], non_blocking=True
        )
        return max_h, max_c, valid_h, valid_c


class PinnedStagingPool:
    """Rent separate pinned staging buffers for concurrent in-flight pipelined batches."""

    def __init__(self) -> None:
        self._buffers: list[PinnedV2Staging] = []
        self._in_use = 0

    def acquire(self) -> PinnedV2Staging:
        if self._in_use == len(self._buffers):
            self._buffers.append(PinnedV2Staging())
        staging = self._buffers[self._in_use]
        self._in_use += 1
        return staging

    def release(self) -> None:
        self._in_use = max(0, self._in_use - 1)


def _measure_native_bounds(
    decisions: Sequence[mahjong_eval.DecisionV2],
    *,
    max_history_len: int | None,
    history_batch_capacity: int | None,
    candidate_batch_capacity: int | None,
) -> tuple[int, int]:
    max_h = 0
    max_c = 0
    for decision in decisions:
        nh = len(decision.history)
        if max_history_len is not None and nh > max_history_len:
            nh = max_history_len
        if nh > max_h:
            max_h = nh
        nc = decision.candidate_count
        if nc > max_c:
            max_c = nc
    return max(history_batch_capacity or 0, max_h), max(
        candidate_batch_capacity or 0, max_c
    )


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
        _copy_device_inputs(dst, inputs, include_candidates=not self.is_critic)

    def _forward(self, inputs: DecisionInputsV2) -> Tensor:
        with amp_context(self.device, self.amp):
            return self.model(inputs, validate=False).float()

    def _capture(
        self, key: tuple[int, int, int], inputs: DecisionInputsV2
    ) -> _CapturedBucket:
        static = _allocate_static_inputs(inputs, key, self.device)
        self._copy_into(static, inputs)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=stream):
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


@dataclass
class _CapturedJointBucket:
    graph: torch.cuda.CUDAGraph
    inputs: DecisionInputsV2
    logs: Tensor
    safe_probs: Tensor
    values: Tensor
    ok_logs_row: Tensor
    ok_vals_row: Tensor


@dataclass(frozen=True, slots=True)
class LearnerGraphOutput:
    logs: Tensor
    safe_probs: Tensor
    values: Tensor
    ok_logs: Tensor
    ok_vals: Tensor
    valid_candidates: int
    padded_candidates: int
    valid_history_events: int
    padded_history_events: int


class JointLearnerV2GraphRunner:
    """Single bucketed CUDA Graph running Learner Actor, Critic, and masked log-softmax."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        *,
        amp: bool,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("JointLearnerV2GraphRunner requires a CUDA device")
        self.actor = actor
        self.critic = critic
        self.amp = amp
        self.device = device
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[tuple[int, int, int], _CapturedJointBucket] = {}

    def _forward(
        self, static: DecisionInputsV2
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        with amp_context(self.device, self.amp):
            logits = self.actor(static, validate=False)
            values = self.critic(static, validate=False)
        logs = _masked_log_softmax(logits.float(), static.candidate_mask)
        values_f = values.float()
        probs = logs.exp()
        ok_logs_row = (torch.isfinite(logs) | ~static.candidate_mask).all(dim=1)
        ok_vals_row = torch.isfinite(values_f)
        safe_probs = torch.where(
            ok_logs_row[:, None], probs, static.candidate_mask.to(probs.dtype)
        )
        return logs, safe_probs, values_f, ok_logs_row, ok_vals_row

    def _capture(
        self,
        key: tuple[int, int, int],
        sample: DecisionInputsV2 | mahjong_eval.DecisionV2,
        populate,
    ) -> _CapturedJointBucket:
        static = _allocate_static_inputs(sample, key, self.device)
        populate(static)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=stream):
            logs, safe_probs, values, ok_logs_row, ok_vals_row = self._forward(static)
        bucket = _CapturedJointBucket(
            graph, static, logs, safe_probs, values, ok_logs_row, ok_vals_row
        )
        self._buckets[key] = bucket
        return bucket

    @torch.no_grad()
    def run_native(
        self,
        decisions: Sequence[mahjong_eval.DecisionV2],
        staging: PinnedV2Staging,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> LearnerGraphOutput | None:
        b = len(decisions)
        h_bound, c_bound = _measure_native_bounds(
            decisions,
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )
        b_cap = _pick_bucket(b, _BATCH_BUCKETS)
        h_cap = _pick_bucket(h_bound, _HISTORY_BUCKETS)
        c_cap = _pick_bucket(c_bound, _CANDIDATE_BUCKETS)
        if b_cap is None or h_cap is None or c_cap is None:
            return None

        key = (b_cap, h_cap, c_cap)
        counts = [0, 0, 0, 0]

        def populate(static: DecisionInputsV2) -> None:
            counts[:] = list(
                staging.pack_into_gpu(
                    decisions,
                    static,
                    h_cap,
                    c_cap,
                    max_history_len=max_history_len,
                )
            )

        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._capture(key, decisions[0], populate)
        else:
            populate(bucket.inputs)
        bucket.graph.replay()
        max_h, max_c, valid_h, valid_c = counts
        padded_h = b * max(history_batch_capacity or 0, max_h)
        padded_c = b * max(candidate_batch_capacity or 0, max_c)
        return LearnerGraphOutput(
            logs=bucket.logs[:b, :c_bound],
            safe_probs=bucket.safe_probs[:b, :c_bound],
            values=bucket.values[:b],
            ok_logs=bucket.ok_logs_row[:b].all(),
            ok_vals=bucket.ok_vals_row[:b].all(),
            valid_candidates=valid_c,
            padded_candidates=padded_c,
            valid_history_events=valid_h,
            padded_history_events=padded_h,
        )

    @torch.no_grad()
    def run_inputs(self, inputs: DecisionInputsV2) -> LearnerGraphOutput | None:
        b = inputs.batch_size
        h = inputs.history_capacity
        c = inputs.candidate_count
        b_cap = _pick_bucket(b, _BATCH_BUCKETS)
        h_cap = _pick_bucket(h, _HISTORY_BUCKETS)
        c_cap = _pick_bucket(c, _CANDIDATE_BUCKETS)
        if b_cap is None or h_cap is None or c_cap is None:
            return None
        key = (b_cap, h_cap, c_cap)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._capture(
                key,
                inputs,
                lambda static: _copy_device_inputs(
                    static, inputs, include_candidates=True
                ),
            )
        else:
            _copy_device_inputs(bucket.inputs, inputs, include_candidates=True)
        bucket.graph.replay()
        return LearnerGraphOutput(
            logs=bucket.logs[:b, :c],
            safe_probs=bucket.safe_probs[:b, :c],
            values=bucket.values[:b],
            ok_logs=bucket.ok_logs_row[:b].all(),
            ok_vals=bucket.ok_vals_row[:b].all(),
            valid_candidates=0,
            padded_candidates=0,
            valid_history_events=0,
            padded_history_events=0,
        )


@dataclass
class _CapturedPolicyBucket:
    graph: torch.cuda.CUDAGraph
    inputs: DecisionInputsV2
    safe_probs: Tensor
    ok_logs_row: Tensor


@dataclass(frozen=True, slots=True)
class PolicyGraphOutput:
    safe_probs: Tensor
    ok_logs: Tensor


class PolicyV2GraphRunner:
    """Bucketed CUDA Graph for opponent policy sampling (masked log-softmax + finiteness)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        amp: bool,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("PolicyV2GraphRunner requires a CUDA device")
        self.model = model
        self.amp = amp
        self.device = device
        self._pool = torch.cuda.graph_pool_handle()
        self._buckets: dict[tuple[int, int, int], _CapturedPolicyBucket] = {}

    def _forward(self, static: DecisionInputsV2) -> tuple[Tensor, Tensor]:
        with amp_context(self.device, self.amp):
            logits = self.model(static, validate=False)
        logs = _masked_log_softmax(logits.float(), static.candidate_mask)
        probs = logs.exp()
        ok_logs_row = (torch.isfinite(logs) | ~static.candidate_mask).all(dim=1)
        safe_probs = torch.where(
            ok_logs_row[:, None], probs, static.candidate_mask.to(probs.dtype)
        )
        return safe_probs, ok_logs_row

    def _capture(
        self,
        key: tuple[int, int, int],
        sample: DecisionInputsV2 | mahjong_eval.DecisionV2,
        populate,
    ) -> _CapturedPolicyBucket:
        static = _allocate_static_inputs(sample, key, self.device)
        populate(static)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=stream):
            safe_probs, ok_logs_row = self._forward(static)
        bucket = _CapturedPolicyBucket(graph, static, safe_probs, ok_logs_row)
        self._buckets[key] = bucket
        return bucket

    @torch.no_grad()
    def run_native(
        self,
        decisions: Sequence[mahjong_eval.DecisionV2],
        staging: PinnedV2Staging,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> PolicyGraphOutput | None:
        b = len(decisions)
        h_bound, c_bound = _measure_native_bounds(
            decisions,
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )
        b_cap = _pick_bucket(b, _BATCH_BUCKETS)
        h_cap = _pick_bucket(h_bound, _HISTORY_BUCKETS)
        c_cap = _pick_bucket(c_bound, _CANDIDATE_BUCKETS)
        if b_cap is None or h_cap is None or c_cap is None:
            return None

        key = (b_cap, h_cap, c_cap)

        def populate(static: DecisionInputsV2) -> None:
            staging.pack_into_gpu(
                decisions,
                static,
                h_cap,
                c_cap,
                max_history_len=max_history_len,
            )

        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._capture(key, decisions[0], populate)
        else:
            populate(bucket.inputs)
        bucket.graph.replay()
        return PolicyGraphOutput(
            safe_probs=bucket.safe_probs[:b, :c_bound],
            ok_logs=bucket.ok_logs_row[:b].all(),
        )

    @torch.no_grad()
    def run_inputs(self, inputs: DecisionInputsV2) -> PolicyGraphOutput | None:
        b = inputs.batch_size
        h = inputs.history_capacity
        c = inputs.candidate_count
        b_cap = _pick_bucket(b, _BATCH_BUCKETS)
        h_cap = _pick_bucket(h, _HISTORY_BUCKETS)
        c_cap = _pick_bucket(c, _CANDIDATE_BUCKETS)
        if b_cap is None or h_cap is None or c_cap is None:
            return None
        key = (b_cap, h_cap, c_cap)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._capture(
                key,
                inputs,
                lambda static: _copy_device_inputs(
                    static, inputs, include_candidates=True
                ),
            )
        else:
            _copy_device_inputs(bucket.inputs, inputs, include_candidates=True)
        bucket.graph.replay()
        return PolicyGraphOutput(
            safe_probs=bucket.safe_probs[:b, :c],
            ok_logs=bucket.ok_logs_row[:b].all(),
        )
