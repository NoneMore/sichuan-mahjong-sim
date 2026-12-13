"""Historical and frozen opponent pool for v1, v2, and mixed RL rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mahjong_bc.constants import ENCODING_V2_VERSION
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.policy import PolicyModel
from mahjong_eval.execution import DecisionRequest

from ._cuda_graphs import (
    PinnedStagingPool,
    PinnedV2Staging,
    PolicyGraphOutput,
    PolicyV2GraphRunner,
    _all_native_v2,
)
from .encoding import adapter_for_encoding
from .model import FiniteChecks, frozen, legal_log_probs

if TYPE_CHECKING:
    from .planning import FrozenOpponent, PlannedGame, Snapshot


class _SnapshotGraph:
    """Share one set of graph addresses across compatible rotating snapshots."""

    def __init__(self, actor: PolicyModel, device: torch.device, amp: bool) -> None:
        template = frozen(actor)
        self.dtype = torch.float16 if amp else torch.float32
        if amp:
            template = template.half()
        # Weights are already in the target execution dtype so captured graphs
        # skip per-replay FP32->FP16 weight casts.
        self.runner = PolicyV2GraphRunner(template, amp=False, device=device)
        self.params = list(template.parameters())
        self.loaded: list[torch.Tensor] | None = None

    def _load(self, params: list[torch.Tensor]) -> None:
        if self.loaded is not params:
            torch._foreach_copy_(self.params, params)
            self.loaded = params

    def run_native(
        self,
        params: list[torch.Tensor],
        decisions: Sequence,
        staging: PinnedV2Staging,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> PolicyGraphOutput | None:
        self._load(params)
        return self.runner.run_native(
            decisions,
            staging,
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )

    def run_inputs(
        self, params: list[torch.Tensor], inputs: DecisionInputsV2
    ) -> PolicyGraphOutput | None:
        self._load(params)
        return self.runner.run_inputs(inputs)


class _BoundSnapshotGraph:
    def __init__(
        self, shared: _SnapshotGraph, params: list[torch.Tensor]
    ) -> None:
        self.shared = shared
        self.params = params

    def run_native(
        self,
        decisions: Sequence,
        staging: PinnedV2Staging,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> PolicyGraphOutput | None:
        return self.shared.run_native(
            self.params,
            decisions,
            staging,
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )

    def run_inputs(self, inputs: DecisionInputsV2) -> PolicyGraphOutput | None:
        return self.shared.run_inputs(self.params, inputs)


class _HistorySelector:
    def __init__(
        self,
        actor: PolicyModel,
        device: torch.device,
        generator: torch.Generator,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
        amp: bool = False,
        graph_runner: PolicyV2GraphRunner | _BoundSnapshotGraph | None = None,
        graph_params: list[torch.Tensor] | None = None,
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        self.amp = amp
        self._graph_runner = graph_runner
        self._graph_params = graph_params
        self._staging_pool = PinnedStagingPool() if graph_runner is not None else None
        v2 = actor.encoding_version == ENCODING_V2_VERSION
        self.adapter = adapter_for_encoding(
            actor.encoding_version,
            max_history_len=max_history_len if v2 else None,
            history_batch_capacity=history_batch_capacity if v2 else None,
            candidate_batch_capacity=candidate_batch_capacity,
        )

    @property
    def encoding_version(self) -> int:
        return self.adapter.encoding_version

    def _run_graph(
        self, requests: Sequence[DecisionRequest], staging: PinnedV2Staging
    ) -> PolicyGraphOutput | None:
        assert self._graph_runner is not None
        decisions = [request.decision for request in requests]
        if _all_native_v2(decisions):
            return self._graph_runner.run_native(
                decisions,
                staging,
                max_history_len=self.adapter.max_history_len,
                history_batch_capacity=self.adapter.history_batch_capacity,
                candidate_batch_capacity=self.adapter.candidate_batch_capacity,
            )
        inputs = self.adapter.pad_decisions(decisions).to(self.device)
        assert isinstance(inputs, DecisionInputsV2)
        return self._graph_runner.run_inputs(inputs)

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        if self._graph_runner is not None and self._staging_pool is not None:
            staging = self._staging_pool.acquire()
            try:
                out = self._run_graph(requests, staging)
                if out is not None:
                    b = len(requests)
                    if not bool(out.ok_logs):
                        raise ValueError("legal log probabilities must be finite")
                    indices = torch.multinomial(
                        out.safe_probs, 1, generator=self.generator
                    ).squeeze(1)
                    if staging.idx_out is not None:
                        staging.idx_out[:b].copy_(indices, non_blocking=True)
                        torch.cuda.current_stream(self.device).synchronize()
                        return staging.idx_out[:b].tolist()
                    return indices.tolist()
            finally:
                self._staging_pool.release()

        inputs = self.adapter.pad_decisions(
            [request.decision for request in requests]
        ).to(self.device)
        checks = FiniteChecks()
        logs = legal_log_probs(
            self.actor,
            inputs,
            checks=checks,
            validate=False,
            amp=self.amp,
        )
        return checks.sample(logs, self.generator).tolist()

    @torch.no_grad()
    def submit_select(self, requests: Sequence[DecisionRequest]) -> object:
        """Queue asynchronous CUDA Graph sampling + pinned D2H readback."""
        if self._graph_runner is None or self._staging_pool is None:
            return ("ready", self.select(requests))
        staging = self._staging_pool.acquire()
        try:
            out = self._run_graph(requests, staging)
            if out is None:
                self._staging_pool.release()
                return ("ready", self.select(requests))
            b = len(requests)
            indices = torch.multinomial(
                out.safe_probs, 1, generator=self.generator
            ).squeeze(1)
            if staging.idx_out is None:
                staging.idx_out = torch.empty((b,), dtype=torch.int64, pin_memory=True)
            staging.ok_out[0].copy_(out.ok_logs, non_blocking=True)
            staging.idx_out[:b].copy_(indices, non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            return ("pending", staging, event, b)
        except BaseException:
            self._staging_pool.release()
            raise

    @torch.no_grad()
    def finish_select(self, handle: object) -> list[int]:
        kind = handle[0]  # type: ignore[index]
        if kind == "ready":
            return handle[1]  # type: ignore[index]
        _, staging, event, b = handle  # type: ignore[misc]
        try:
            event.synchronize()
            if not bool(staging.ok_out[0].item()):
                raise ValueError("legal log probabilities must be finite")
            return staging.idx_out[:b].tolist()
        finally:
            assert self._staging_pool is not None
            self._staging_pool.release()


class RolloutRuntime:
    """Own validated historical and frozen opponents (v1 and/or v2) for RL rollouts."""

    def __init__(
        self,
        actor: PolicyModel,
        device: torch.device,
        generator: torch.Generator,
        history_capacity: int,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
        amp: bool = False,
        cuda_graphs: bool = False,
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        self._capacity = history_capacity
        self._max_history_len = max_history_len
        self._history_batch_capacity = history_batch_capacity
        self._candidate_batch_capacity = candidate_batch_capacity
        self._amp = amp
        self._snapshot_graph = (
            _SnapshotGraph(actor, device, amp) if cuda_graphs else None
        )
        self.history: dict[Snapshot, _HistorySelector] = {}
        self.frozen: dict[FrozenOpponent, _HistorySelector] = {}

    def _make_selector(
        self,
        source: PolicyModel,
        *,
        max_history_len: int | None,
        use_shared_graph: bool,
    ) -> _HistorySelector:
        if source is self.actor:
            actor = frozen(source)
        else:
            actor = source.to(self.device).eval().requires_grad_(False)
        graph_runner: PolicyV2GraphRunner | _BoundSnapshotGraph | None = None
        graph_params: list[torch.Tensor] | None = None
        if self._snapshot_graph is not None:
            if use_shared_graph:
                dtype = self._snapshot_graph.dtype
                graph_params = [
                    p.detach().to(device=self.device, dtype=dtype, copy=True)
                    for p in actor.parameters()
                ]
                graph_runner = _BoundSnapshotGraph(self._snapshot_graph, graph_params)
            elif actor.encoding_version == ENCODING_V2_VERSION:
                graph_model = frozen(actor).half() if self._amp else actor
                graph_runner = PolicyV2GraphRunner(
                    graph_model, amp=False, device=self.device
                )
        return _HistorySelector(
            actor,
            self.device,
            self.generator,
            max_history_len=max_history_len,
            history_batch_capacity=self._history_batch_capacity,
            candidate_batch_capacity=self._candidate_batch_capacity,
            amp=self._amp,
            graph_runner=graph_runner,
            graph_params=graph_params,
        )

    def adopt(self, snapshot: Snapshot, source: PolicyModel) -> None:
        """Only learner snapshots rotate; all share its architecture and window."""
        if len(self.history) == self._capacity:
            selector = self.history.pop(next(iter(self.history)))
            selector.actor.load_state_dict(source.state_dict())
            if self._snapshot_graph is not None:
                if selector._graph_params is not None:
                    for dst, src in zip(
                        selector._graph_params, source.parameters(), strict=True
                    ):
                        dst.copy_(src.detach())
                # The slot keeps its parameter identities but has new weights.
                self._snapshot_graph.loaded = None
        else:
            selector = self._make_selector(
                source,
                max_history_len=self._max_history_len,
                use_shared_graph=True,
            )
        self.history[snapshot] = selector

    def adopt_frozen(
        self,
        opponent: FrozenOpponent,
        source: PolicyModel,
        *,
        max_history_len: int | None = None,
    ) -> None:
        """Install an external frozen opponent (v1 or v2) that never rotates out."""
        self.frozen[opponent] = self._make_selector(
            source, max_history_len=max_history_len, use_shared_graph=False
        )

    def history_selectors(
        self, plan: Sequence[PlannedGame]
    ) -> dict[str, _HistorySelector]:
        needed = {item.opponent for item in plan if item.opponent is not None}
        selectors = {
            snapshot.policy_id: slot
            for snapshot, slot in self.history.items()
            if snapshot in needed
        }
        for opponent, slot in self.frozen.items():
            if opponent in needed:
                selectors[opponent.policy_id] = slot
        return selectors
