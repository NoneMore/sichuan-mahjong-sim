"""Historical and frozen opponent pool for v1, v2, and mixed RL rollouts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

import torch
from mahjong_bc.constants import ENCODING_V2_VERSION
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.policy import PolicyModel
from mahjong_eval.execution import DecisionRequest

from ._cuda_graphs import CUDAGraphV2Runner
from .encoding import adapter_for_encoding
from .model import FiniteChecks, frozen, legal_log_probs

if TYPE_CHECKING:
    from .planning import FrozenOpponent, PlannedGame, Snapshot


class _SnapshotGraph:
    """Share one set of graph addresses across compatible rotating snapshots."""

    def __init__(self, actor: PolicyModel, device: torch.device, amp: bool) -> None:
        template = frozen(actor)
        self.runner = CUDAGraphV2Runner(
            template, is_critic=False, amp=amp, device=device
        )
        self.params = list(template.parameters())
        self.loaded: list[torch.Tensor] | None = None

    def __call__(
        self, params: list[torch.Tensor], inputs: DecisionInputsV2
    ) -> torch.Tensor:
        if self.loaded is not params:
            torch._foreach_copy_(self.params, params)
            self.loaded = params
        return self.runner(inputs)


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
        runner_fn: Callable[[DecisionInputsV2], torch.Tensor] | None = None,
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator
        self.amp = amp
        self._runner_fn = runner_fn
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

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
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
            runner=self._runner_fn,
        )
        return checks.sample(logs, self.generator).tolist()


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
        runner_fn = None
        if self._snapshot_graph is not None:
            if use_shared_graph:
                runner_fn = partial(self._snapshot_graph, list(actor.parameters()))
            elif actor.encoding_version == ENCODING_V2_VERSION:
                runner_fn = CUDAGraphV2Runner(
                    actor, is_critic=False, amp=self._amp, device=self.device
                )
        return _HistorySelector(
            actor,
            self.device,
            self.generator,
            max_history_len=max_history_len,
            history_batch_capacity=self._history_batch_capacity,
            candidate_batch_capacity=self._candidate_batch_capacity,
            amp=self._amp,
            runner_fn=runner_fn,
        )

    def adopt(self, snapshot: Snapshot, source: PolicyModel) -> None:
        """Only learner snapshots rotate; all share its architecture and window."""
        if len(self.history) == self._capacity:
            selector = self.history.pop(next(iter(self.history)))
            selector.actor.load_state_dict(source.state_dict())
            if self._snapshot_graph is not None:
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
