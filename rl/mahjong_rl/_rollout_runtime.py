"""Architecture-agnostic rollout inference and historical opponent pool."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from mahjong_bc.data import pad_decision_inputs
from mahjong_bc.policy import CandidatePolicy
from mahjong_eval.execution import DecisionRequest

from .model import Critic, frozen, legal_log_probs

if TYPE_CHECKING:
    from .planning import PlannedGame, Snapshot
    from .profiling import IterationProfile


class _HistorySelector:
    def __init__(
        self,
        actor: CandidatePolicy,
        device: torch.device,
        generator: torch.Generator,
    ) -> None:
        self.actor = actor
        self.device = device
        self.generator = generator

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        inputs = pad_decision_inputs([request.decision for request in requests]).to(
            self.device
        )
        logs = legal_log_probs(self.actor, inputs)
        indices = torch.multinomial(logs.exp(), 1, generator=self.generator).squeeze(1)
        return indices.tolist()


class RolloutRuntime:
    """Own live learner/critic references and validated historical opponents."""

    def __init__(
        self,
        actor: CandidatePolicy,
        critic: Critic,
        device: torch.device,
        generator: torch.Generator,
        history_capacity: int,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.device = device
        self.generator = generator
        self._capacity = history_capacity
        self.history: dict[Snapshot, _HistorySelector] = {}

    def adopt(self, snapshot: Snapshot, source: CandidatePolicy) -> None:
        """Take ownership of a verified model, or snapshot the live learner."""
        if len(self.history) == self._capacity:
            selector = self.history.pop(next(iter(self.history)))
            selector.actor.load_state_dict(source.state_dict(), assign=False)
        else:
            actor = (
                frozen(source)
                if source is self.actor
                else source.to(self.device).eval().requires_grad_(False)
            )
            selector = _HistorySelector(actor, self.device, self.generator)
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

    @torch.no_grad()
    def sample_learner(
        self, requests: Sequence[DecisionRequest], profiler: IterationProfile | None
    ) -> tuple[list[int], list[float], list[float]]:
        section = profiler.rollout_section if profiler is not None else nullcontext
        with section("learner_pad"):
            inputs = pad_decision_inputs([request.decision for request in requests])
        if profiler is not None:
            profiler.rollout_valid_candidates += sum(
                request.decision.candidate_count for request in requests
            )
            profiler.rollout_padded_candidates += inputs.mask.numel()
        with section("learner_transfer"):
            inputs = inputs.to(self.device)
        with section("learner_actor"):
            logs = legal_log_probs(self.actor, inputs)
        with section("learner_sample"):
            indices = torch.multinomial(logs.exp(), 1, generator=self.generator)
            selected = logs.gather(1, indices).squeeze(1)
        with section("learner_critic"):
            values = self.critic(inputs.states)
        with section("learner_readback"):
            return indices.squeeze(1).tolist(), selected.tolist(), values.tolist()
