"""Invocation-local staging, inference graphs and historical policy slots."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mahjong_bc.constants import CANDIDATE_WIDTH, STATE_WIDTH
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import (
    CandidatePolicy,
    _masked_log_softmax,
    _suit_rank_features,
    _SuitRankEncoder,
)
from mahjong_eval.execution import DecisionRequest
from torch import Tensor

from .model import Critic

if TYPE_CHECKING:
    from mahjong_eval import Decision

    from .planning import PlannedGame, Snapshot
    from .profiling import IterationProfile

_LEARNER_ROWS = (8, 16, 32, 64)
_HISTORY_ROWS = (1, 2, 4, 8, 16)
_COLUMNS = (16, 32, 64, 128)
_HISTORY_GRAPH_CAP = 8


def _allocate(rows: int, columns: int, **options) -> DecisionInputs:
    return DecisionInputs(
        torch.empty((rows, STATE_WIDTH), dtype=torch.float32, **options),
        torch.empty((rows, columns, CANDIDATE_WIDTH), dtype=torch.float32, **options),
        torch.empty((rows, columns), dtype=torch.bool, **options),
    )


class _HostPadder:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._rows = self._columns = 0

    def pad(
        self,
        decisions: list[Decision],
        counts: list[int],
        shape: tuple[int, int],
    ) -> DecisionInputs:
        rows, columns = shape
        if rows > self._rows or columns > self._columns:
            self._rows = max(self._rows, rows, 8)
            self._columns = max(self._columns, columns, 16)
            self._storage = _allocate(
                self._rows,
                self._columns,
                device="cpu",
                pin_memory=self.device.type == "cuda",
            )
            self._states = self._storage.states.numpy()
            self._candidates = self._storage.candidates.numpy().reshape(
                -1, CANDIDATE_WIDTH
            )
            self._mask = self._storage.mask.numpy().reshape(-1)

        # Keep the active layout contiguous at the true batch width. Using a
        # strided view of the capacity would change the eager transfer/GEMM layout.
        features = self._candidates[: rows * columns].reshape(rows, columns, -1)
        mask = self._mask[: rows * columns].reshape(rows, columns)
        for row, (decision, count) in enumerate(zip(decisions, counts, strict=True)):
            state, candidates = decision.state, decision.candidate_features
            if state.shape != (STATE_WIDTH,) or candidates.shape != (
                count,
                CANDIDATE_WIDTH,
            ):
                raise ValueError("invalid rollout state or candidate shape")
            np.copyto(self._states[row], state, casting="no")
            np.copyto(features[row, :count], candidates, casting="no")
            features[row, count:] = 0
            mask[row, :count] = True
            mask[row, count:] = False
        if len(counts) < rows:
            # Dummy rows need one legal candidate for log-softmax. They never
            # participate in finiteness checks, sampling or readback.
            self._states[len(counts) : rows] = 0
            features[len(counts) :] = 0
            mask[len(counts) :] = False
            mask[len(counts) :, 0] = True
        storage = self._storage
        return DecisionInputs(
            storage.states[:rows],
            storage.candidates.view(-1, CANDIDATE_WIDTH)[: rows * columns].view(
                rows, columns, -1
            ),
            storage.mask.view(-1)[: rows * columns].view(rows, columns),
        )


@dataclass(frozen=True, slots=True)
class _Scores:
    logs: Tensor
    probs: Tensor
    values: Tensor | None
    finite: Tensor


class _GraphPool:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.handle = torch.cuda.graph_pool_handle()


class _HistoryReadback:
    """Fixed Graph result layout; only multinomial writes indices, outside capture."""

    def __init__(self, rows: int, device: torch.device) -> None:
        self.device = torch.empty((2, rows), dtype=torch.int64, device=device)
        self.host = torch.empty(
            (2, rows), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.indices = self.device[0].unsqueeze(1)
        self.finite = self.device[1:]

    def sample(self, probs: Tensor, rows: int, generator: torch.Generator) -> list[int]:
        torch.multinomial(probs, 1, generator=generator, out=self.indices[:rows])
        # The blocking copy is also the fence before the next batch can write
        # into the shared pinned input padder. Only real rows are validated.
        self.host.copy_(self.device)
        indices, finite = self.host[:, :rows].tolist()
        if not all(finite):
            raise ValueError("valid candidate logits must be finite")
        return indices


class _Bucket:
    def __init__(
        self, network: _Network, shape: tuple[int, int], pool: _GraphPool
    ) -> None:
        self.shape = shape
        rows, columns = shape
        # Only intermediates use the shared graph pool. Independent bucket I/O
        # lives outside it, so arbitrary replay order cannot clobber live data.
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            torch.cuda.device(pool.device),
        ):
            self.inputs = _allocate(rows, columns, device=pool.device)
            self.inputs.states.zero_()
            self.inputs.candidates.zero_()
            self.inputs.mask.zero_()
            self.inputs.mask[:, 0] = True
            logs = torch.empty((rows, columns), dtype=torch.float32, device=pool.device)
            self.history_result = (
                _HistoryReadback(rows, pool.device) if network.critic is None else None
            )
            self.scores = _Scores(
                logs,
                torch.empty_like(logs),
                None if network.critic is None else logs.new_empty(rows),
                torch.empty((3, rows), dtype=torch.bool, device=pool.device)
                if self.history_result is None
                else self.history_result.finite,
            )
            stream = torch.cuda.current_stream()
            pool.stream.wait_stream(stream)
            with torch.cuda.stream(pool.stream):
                # Initialize library workspaces before capturing the forward.
                network.eager(self.inputs)
                self.graph = torch.cuda.CUDAGraph()
                # Use the already selected stream and warmed allocator. The
                # public graph context also flushes the CUDA and pinned caches
                # on each entry, which is unnecessary for these small buckets.
                self.graph.capture_begin(pool.handle)
                try:
                    self._record(network)
                finally:
                    self.graph.capture_end()
            stream.wait_stream(pool.stream)

    def _record(self, network: _Network) -> None:
        scores = network.eager(self.inputs)
        self.scores.logs.copy_(scores.logs)
        self.scores.probs.copy_(scores.probs)
        self.scores.finite.copy_(scores.finite)
        if self.scores.values is not None:
            self.scores.values.copy_(scores.values)

    def stage(self, host: DecisionInputs) -> None:
        inputs = self.inputs
        inputs.states.copy_(host.states, non_blocking=True)
        inputs.candidates.copy_(host.candidates, non_blocking=True)
        inputs.mask.copy_(host.mask, non_blocking=True)

    def sample_history(
        self, rows: int, columns: int, generator: torch.Generator
    ) -> list[int]:
        assert self.history_result is not None
        self.graph.replay()
        return self.history_result.sample(
            self.scores.probs[:rows, :columns], rows, generator
        )

    def replay(self, rows: int, columns: int) -> _Scores:
        self.graph.replay()
        scores = self.scores
        return _Scores(
            scores.logs[:rows, :columns],
            scores.probs[:rows, :columns],
            None if scores.values is None else scores.values[:rows],
            scores.finite[:, :rows],
        )


def _finite_valid_rows(values: Tensor, mask: Tensor) -> Tensor:
    return (torch.isfinite(values) | ~mask).all(dim=1)


def _prepare_scores(
    logits: Tensor, logs: Tensor, values: Tensor | None, mask: Tensor
) -> _Scores:
    # Prepare the sampling distribution, but do not consume RNG in capture.
    # Invalid rows get a safe distribution and are reported after readback.
    # Keep the flags per row so a dummy row can never invalidate a real one.
    logits_ok = _finite_valid_rows(logits, mask)
    if values is None:
        finite = logits_ok.unsqueeze(0)
        sample_ok = logits_ok
    else:
        logs_ok = _finite_valid_rows(logs, mask)
        finite = torch.stack((logits_ok, logs_ok, torch.isfinite(values)))
        sample_ok = logits_ok & logs_ok
    probs = torch.where(sample_ok.unsqueeze(1), logs.exp(), mask.to(logs.dtype))
    return _Scores(logs, probs, values, finite)


class _Network:
    def __init__(
        self,
        actor: CandidatePolicy,
        critic: Critic | None,
        graphs: _GraphPool | None,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.graphs = graphs
        self.row_grid = _LEARNER_ROWS if critic is not None else _HISTORY_ROWS
        self.buckets: dict[tuple[int, int], _Bucket] = {}
        self._split = isinstance(actor.state_encoder, _SuitRankEncoder)

    def eager(self, inputs: DecisionInputs, section=nullcontext) -> _Scores:
        with section("learner_actor"):
            features = _suit_rank_features(inputs.states) if self._split else None
            encoder = self.actor.state_encoder
            if features is None:
                encoded = encoder(inputs.states)
            else:
                encoded = encoder._encode_features(*features)
            logits = self.actor._score_encoded(encoded, inputs.candidates, inputs.mask)
            logs = _masked_log_softmax(logits, inputs.mask)
        values = None
        if self.critic is not None:
            with section("learner_critic"):
                values = self.critic._values(inputs.states, features)
        with section("learner_sample"):
            return _prepare_scores(logits, logs, values, inputs.mask)

    def _capture(self, shape: tuple[int, int]) -> _Bucket:
        bucket = self.buckets.get(shape)
        if bucket is None:
            assert self.graphs is not None
            bucket = self.buckets[shape] = _Bucket(self, shape, self.graphs)
        return bucket

    def bucket(self, rows: int, columns: int) -> _Bucket | None:
        if self.graphs is None:
            return None
        bucket_rows = next((size for size in self.row_grid if rows <= size), None)
        bucket_columns = next((size for size in _COLUMNS if columns <= size), None)
        if bucket_rows is None or bucket_columns is None:
            return None
        return self._capture((bucket_rows, bucket_columns))

    def ensure_captured(self) -> None:
        if self.graphs is not None:
            for rows in self.row_grid:
                for columns in _COLUMNS:
                    self._capture((rows, columns))

    def stage(
        self,
        padder: _HostPadder,
        requests: Sequence[DecisionRequest],
        profiler: IterationProfile | None = None,
        section=nullcontext,
    ) -> tuple[DecisionInputs, _Bucket | None, int, int]:
        decisions = [request.decision for request in requests]
        counts = [decision.candidate_count for decision in decisions]
        if not counts or min(counts) < 1:
            raise ValueError("each rollout batch must contain non-empty decisions")
        rows, columns = len(counts), max(counts)
        bucket = self.bucket(rows, columns)
        with section("learner_pad"):
            host = padder.pad(
                decisions, counts, (rows, columns) if bucket is None else bucket.shape
            )
        if profiler is not None:
            profiler.rollout_valid_candidates += sum(counts)
            profiler.rollout_padded_candidates += host.mask.numel()
        with section("learner_transfer"):
            if bucket is None:
                inputs = host.to(padder.device, non_blocking=True)
            else:
                bucket.stage(host)
                inputs = bucket.inputs
        return inputs, bucket, rows, columns

    def score(
        self,
        padder: _HostPadder,
        requests: Sequence[DecisionRequest],
        profiler: IterationProfile | None = None,
    ) -> _Scores:
        section = profiler.rollout_section if profiler is not None else nullcontext
        inputs, bucket, rows, columns = self.stage(padder, requests, profiler, section)
        if bucket is None:
            return self.eager(inputs, section)
        with section("learner_actor"):
            # One replay includes both Actor and Critic; attribute it once.
            return bucket.replay(rows, columns)


class _HistorySelector:
    def __init__(
        self, network: _Network, padder: _HostPadder, generator: torch.Generator
    ) -> None:
        self.network = network
        self.padder = padder
        self.generator = generator

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        inputs, bucket, rows, columns = self.network.stage(self.padder, requests)
        if bucket is not None:
            return bucket.sample_history(rows, columns, self.generator)
        scores = self.network.eager(inputs)
        indices = torch.multinomial(scores.probs, 1, generator=self.generator).flatten()
        # The blocking readback also makes the shared pinned padder reusable.
        *choices, valid = torch.cat((indices, scores.finite.all(dim=1))).tolist()
        if not valid:
            raise ValueError("valid candidate logits must be finite")
        return choices


class RolloutRuntime:
    """Own rollout buffers and validated snapshot weights for one invocation."""

    def __init__(
        self,
        actor: CandidatePolicy,
        critic: Critic,
        device: torch.device,
        generator: torch.Generator,
        history_capacity: int,
    ) -> None:
        self.padder = _HostPadder(device)
        self.generator = generator
        self._device = device
        self._capacity = history_capacity
        graphs = _GraphPool(device) if device.type == "cuda" else None
        self._history_graphs = (
            graphs if history_capacity <= _HISTORY_GRAPH_CAP else None
        )
        self.learner = _Network(actor, critic, graphs)
        self.history: dict[Snapshot, _HistorySelector] = {}

    def adopt(self, snapshot: Snapshot, source: CandidatePolicy) -> None:
        if len(self.history) == self._capacity:
            # The same parameter storages back every captured bucket in this slot.
            oldest = next(iter(self.history))
            selector = self.history.pop(oldest)
            actor = selector.network.actor
            pointers = tuple(p.data_ptr() for p in actor.parameters())
            actor.load_state_dict(source.state_dict(), assign=False)
            assert pointers == tuple(p.data_ptr() for p in actor.parameters())
        else:
            actor = deepcopy(source).to(self._device).eval().requires_grad_(False)
            selector = _HistorySelector(
                _Network(actor, None, self._history_graphs), self.padder, self.generator
            )
        self.history[snapshot] = selector

    def history_selectors(
        self, plan: Sequence[PlannedGame]
    ) -> dict[str, _HistorySelector]:
        needed = {item.opponent for item in plan if item.opponent is not None}
        return {
            snapshot.policy_id: slot
            for snapshot, slot in self.history.items()
            if snapshot in needed
        }

    def ensure_captured(self) -> None:
        self.learner.ensure_captured()
        for selector in self.history.values():
            selector.network.ensure_captured()

    @torch.no_grad()
    def sample_learner(
        self, requests: Sequence[DecisionRequest], profiler: IterationProfile | None
    ) -> tuple[list[int], list[float], list[float]]:
        section = profiler.rollout_section if profiler is not None else nullcontext
        scores = self.learner.score(self.padder, requests, profiler)
        values = scores.values
        assert values is not None
        rows = len(requests)
        with section("learner_sample"):
            indices = torch.multinomial(scores.probs, 1, generator=self.generator)
            selected = scores.logs.gather(1, indices).squeeze(1)
        with section("learner_readback"):
            flags = scores.finite.all(dim=1)
            if (
                scores.logs.shape[1] <= 2**24
            ):  # Every candidate index fits exactly in float32.
                packed = torch.cat(
                    (indices.flatten(), selected, values, flags)
                ).tolist()
                indices_host = [int(index) for index in packed[:rows]]
                packed = packed[rows:]
            else:
                indices_host = indices.flatten().tolist()
                packed = torch.cat((selected, values, flags)).tolist()
            *numbers, actor_ok, log_probs_ok, critic_ok = packed
        if not actor_ok:
            raise ValueError("valid candidate logits must be finite")
        if not log_probs_ok:
            raise ValueError("legal log probabilities must be finite")
        if not critic_ok:
            raise ValueError("Critic values must be finite")
        return indices_host, numbers[:rows], numbers[rows:]
