"""Historical and frozen opponent pool for v1, v2, and mixed RL rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mahjong_bc.constants import ENCODING_V2_VERSION
from mahjong_bc.policy import PolicyModel
from mahjong_eval.execution import DecisionRequest

from ._cuda_graphs import CUDAGraphV2Runner, PendingSample
from .encoding import adapter_for_encoding
from .model import FiniteChecks, frozen, legal_log_probs
from .planning import select_eviction_index

if TYPE_CHECKING:
    from .planning import FrozenOpponent, PlannedGame, Snapshot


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
        graph_runner: CUDAGraphV2Runner | None = None,
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        self.amp = amp
        self._graph_runner = graph_runner
        self._graph_params: list[torch.Tensor] | None = None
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

    def bind_snapshot(self) -> None:
        if self._graph_runner is not None:
            # A fresh list invalidates the template's identity cache on rotation.
            # Keep the original actor for eager batches outside graph bounds.
            self._graph_params = [
                p.half() if self.amp else p for p in self.actor.parameters()
            ]

    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        return self.finish_select(self.submit_select(requests, pipelined=False))

    @torch.no_grad()
    def submit_select(
        self, requests: Sequence[DecisionRequest], *, pipelined: bool = True
    ) -> list[int] | PendingSample:
        decisions = [request.decision for request in requests]
        if self._graph_runner is not None:
            pending = self._graph_runner.submit(
                decisions,
                self.adapter,
                self.generator,
                params=self._graph_params,
                return_log_probs=False,
                pipelined=pipelined,
            )
            if pending is not None:
                return pending

        inputs = self.adapter.pad_decisions(decisions).to(self.device)
        checks = FiniteChecks()
        logs = legal_log_probs(
            self.actor, inputs, checks=checks, validate=False, amp=self.amp
        )
        return checks.sample(logs, self.generator).tolist()

    def finish_select(self, handle: list[int] | PendingSample) -> list[int]:
        return handle.finish()[0] if isinstance(handle, PendingSample) else handle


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
        packed_attention: bool = True,
        history_retention: str = "fifo",
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        self._capacity = history_capacity
        self._history_retention = history_retention
        self._max_history_len = max_history_len
        self._history_batch_capacity = history_batch_capacity
        self._candidate_batch_capacity = candidate_batch_capacity
        self._amp = amp
        self._packed_attention = packed_attention
        self._snapshot_graph = (
            self._opponent_graph(frozen(actor)) if cuda_graphs else None
        )
        self.history: dict[Snapshot, _HistorySelector] = {}
        self.frozen: dict[FrozenOpponent, _HistorySelector] = {}

    def _opponent_graph(self, actor: PolicyModel) -> CUDAGraphV2Runner:
        # The inference template does not recast weights on every replay.
        if self._amp:
            actor.half()
        return CUDAGraphV2Runner(
            actor, amp=False, device=self.device, packed_attention=self._packed_attention
        )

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
        graph_runner = self._snapshot_graph if use_shared_graph else None
        if (
            self._snapshot_graph is not None
            and not use_shared_graph
            and actor.encoding_version == ENCODING_V2_VERSION
        ):
            graph_runner = self._opponent_graph(frozen(actor) if self._amp else actor)
        return _HistorySelector(
            actor,
            self.device,
            self.generator,
            max_history_len=max_history_len,
            history_batch_capacity=self._history_batch_capacity,
            candidate_batch_capacity=self._candidate_batch_capacity,
            amp=self._amp,
            graph_runner=graph_runner,
        )

    def adopt(self, snapshot: Snapshot, source: PolicyModel) -> None:
        """Only learner snapshots rotate; all share its architecture and window."""
        if len(self.history) == self._capacity:
            active = tuple(self.history)
            evict_index = select_eviction_index(
                [entry.publication_index for entry in active],
                snapshot.publication_index,
                self._capacity,
                self._history_retention,
            )
            victim = next(
                entry for entry in active if entry.publication_index == evict_index
            )
            selector = self.history.pop(victim)
            selector.actor.load_state_dict(source.state_dict())
        else:
            selector = self._make_selector(
                source,
                max_history_len=self._max_history_len,
                use_shared_graph=True,
            )
        selector.bind_snapshot()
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
