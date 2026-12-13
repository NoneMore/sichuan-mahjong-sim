"""Historical and frozen opponent pool for v1, v2, and mixed RL rollouts."""

from __future__ import annotations

from collections.abc import Sequence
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
        runner_fn=None,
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
        if self.device.type == "cuda":
            valid_flag = checks.all_finite_tensor()
            safe_probs = torch.where(
                valid_flag, logs.exp(), inputs.mask.to(logs.dtype)
            )
            indices = torch.multinomial(safe_probs, 1, generator=self.generator).squeeze(1)
            packed = torch.cat((indices, valid_flag.to(indices.dtype).unsqueeze(0))).tolist()
            if packed[-1] != 1:
                checks.validate()
            return packed[:-1]
        checks.validate()
        indices = torch.multinomial(logs.exp(), 1, generator=self.generator).squeeze(1)
        return indices.tolist()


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
        self._cuda_graphs = (
            cuda_graphs
            and device.type == "cuda"
            and actor.encoding_version == ENCODING_V2_VERSION
        )
        self._shared_graph_model: PolicyModel | None = None
        self._shared_graph_params: list[torch.Tensor] = []
        self._shared_graph_runner: CUDAGraphV2Runner | None = None
        self._loaded_snapshot_actor: PolicyModel | None = None
        if self._cuda_graphs:
            self._shared_graph_model = frozen(actor)
            self._shared_graph_params = list(self._shared_graph_model.parameters())
            self._shared_graph_runner = CUDAGraphV2Runner(
                self._shared_graph_model,
                is_critic=False,
                amp=amp,
                device=device,
            )
        self.history: dict[Snapshot, _HistorySelector] = {}
        self.frozen: dict[FrozenOpponent, _HistorySelector] = {}

    def _make_shared_runner(self, actor: PolicyModel):
        if self._shared_graph_runner is None:
            return None
        src_params = list(actor.parameters())

        def run(inputs: DecisionInputsV2) -> torch.Tensor:
            assert self._shared_graph_runner is not None
            if self._loaded_snapshot_actor is not actor:
                torch._foreach_copy_(self._shared_graph_params, src_params)
                self._loaded_snapshot_actor = actor
            return self._shared_graph_runner(inputs)

        return run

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
        if use_shared_graph:
            runner_fn = self._make_shared_runner(actor)
        elif (
            self._cuda_graphs
            and actor.encoding_version == ENCODING_V2_VERSION
        ):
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
            if self._loaded_snapshot_actor is selector.actor:
                self._loaded_snapshot_actor = None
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
