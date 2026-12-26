"""Historical and frozen opponent pool for v1, v2, and mixed RL rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mahjong_bc.constants import ENCODING_V2_VERSION
from mahjong_bc.policy import PolicyModel
from mahjong_eval.execution import DecisionRequest
from mahjong_infer import (
    CUDAGraphV2Engine,
    InferenceConfig,
    PendingSelection,
    PolicyInferenceEngine,
)

from .model import frozen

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
        cuda_graphs: bool = False,
        packed_attention: bool = True,
        shared_graph: CUDAGraphV2Engine | None = None,
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        v2 = actor.encoding_version == ENCODING_V2_VERSION
        config = InferenceConfig(
            device=str(device),
            amp=amp,
            cuda_graphs=cuda_graphs or shared_graph is not None,
            packed_attention=packed_attention,
            max_history_len=max_history_len if v2 else None,
            history_batch_capacity=history_batch_capacity if v2 else None,
            candidate_batch_capacity=candidate_batch_capacity,
        )
        self.engine = PolicyInferenceEngine(
            actor,
            config,
            encoding_version=actor.encoding_version,
            graph_engine=shared_graph,
            shared_graph_params=shared_graph is not None,
        )

    @property
    def encoding_version(self) -> int:
        return self.engine.encoding_version

    def bind_snapshot(self) -> None:
        self.engine.bind_params()

    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        return self.finish_select(self.submit_select(requests, pipelined=False))

    @torch.no_grad()
    def submit_select(
        self, requests: Sequence[DecisionRequest], *, pipelined: bool = True
    ) -> PendingSelection:
        return self.engine.submit(
            (request.decision for request in requests),
            mode="sample",
            generator=self.generator,
            pipelined=pipelined,
            return_log_probs=False,
        )

    def finish_select(self, handle: PendingSelection) -> list[int]:
        return self.engine.finish(handle).indices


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
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        self._capacity = history_capacity
        self._max_history_len = max_history_len
        self._history_batch_capacity = history_batch_capacity
        self._candidate_batch_capacity = candidate_batch_capacity
        self._amp = amp
        self._cuda_graphs = cuda_graphs
        self._packed_attention = packed_attention
        self._snapshot_graph = (
            CUDAGraphV2Engine.shared_template(
                actor,
                amp=amp,
                device=device,
                packed_attention=packed_attention,
            )
            if cuda_graphs and actor.encoding_version == ENCODING_V2_VERSION
            else None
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
        shared = self._snapshot_graph if use_shared_graph else None
        own_graph = (
            self._cuda_graphs
            and not use_shared_graph
            and actor.encoding_version == ENCODING_V2_VERSION
        )
        return _HistorySelector(
            actor,
            self.device,
            self.generator,
            max_history_len=max_history_len,
            history_batch_capacity=self._history_batch_capacity,
            candidate_batch_capacity=self._candidate_batch_capacity,
            amp=self._amp,
            cuda_graphs=own_graph,
            packed_attention=self._packed_attention,
            shared_graph=shared,
        )

    def adopt(self, snapshot: Snapshot, source: PolicyModel) -> None:
        """Only learner snapshots rotate; all share its architecture and window."""
        if len(self.history) == self._capacity:
            selector = self.history.pop(next(iter(self.history)))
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
