"""Collect eligible learner rows and complete-game settlement through mahjong-eval."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.constants import (
    ACTION_KIND_NAMES,
    ACTION_KIND_WIDTH,
    CANDIDATE_WIDTH,
    STAGE_NAMES,
    STATE_WIDTH,
)
from mahjong_bc.data import derive_target_kind, pad_decision_inputs
from mahjong_bc.policy import CandidatePolicy
from mahjong_eval.execution import (
    AcceptedDecision,
    Choice,
    DecisionRequest,
    ExecutionDiagnostics,
    GameResult,
    NativeTeacher,
    Selector,
    execute_games,
)
from torch.profiler import record_function

from .config import MODES, TrainConfig
from .model import Critic, legal_log_probs
from .planning import LEARNER, SEATS, TEACHER, PlannedGame

if TYPE_CHECKING:
    from ._rollout_runtime import RolloutRuntime
    from .profiling import IterationProfile

HU = ACTION_KIND_NAMES.index("hu")
SCORE_SCALE = 16


def decision_key(request: DecisionRequest) -> tuple[str, int, int]:
    return request.game_id, request.seat, request.decision.decision_id


@dataclass(frozen=True, slots=True)
class Behavior:
    key: tuple[str, int, int]
    version: int
    index: int
    log_prob: float
    value: float


class LearnerSelector:
    def __init__(
        self,
        actor: CandidatePolicy,
        critic: Critic,
        device: torch.device,
        generator: torch.Generator,
        version: int,
        *,
        profiler: IterationProfile | None = None,
        runtime: RolloutRuntime | None = None,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.device = device
        self.generator = generator
        self.version = version
        self.profiler = profiler
        self._runtime = runtime

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[Choice]:
        if self._runtime is None:
            indices, logs, values = self._select_standalone(requests)
        else:
            indices, logs, values = self._runtime.sample_learner(
                requests, self.profiler
            )
        version = self.version
        return [
            Choice(
                index,
                Behavior(
                    (
                        request.game_id,
                        request.decision.actor_seat,
                        request.decision.decision_id,
                    ),
                    version,
                    index,
                    log_prob,
                    value,
                ),
            )
            for request, index, log_prob, value in zip(
                requests, indices, logs, values, strict=True
            )
        ]

    def _select_standalone(
        self, requests: Sequence[DecisionRequest]
    ) -> tuple[list[int], list[float], list[float]]:
        # Direct callers retain validation of array-like inputs and model outputs.
        profiler = self.profiler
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


@dataclass(frozen=True, slots=True)
class Step:
    state: np.ndarray
    candidate_features: np.ndarray
    stage: int
    behavior: Behavior


@dataclass(frozen=True, slots=True)
class Trajectory:
    steps: tuple[Step, ...]
    terminal_reward: float


@dataclass(frozen=True, slots=True)
class Rollout:
    version: int
    trajectories: tuple[Trajectory, ...]
    diagnostics: dict
    games: list[dict]


class Collector:
    def __init__(
        self,
        version: int,
        phase: str,
        *,
        forced_from_terminal: bool = False,
        trusted_native: bool = False,
    ) -> None:
        self.version = version
        self.phase = phase
        self._forced_from_terminal = forced_from_terminal
        self._native_decision_type = mahjong_eval.Decision if trusted_native else None
        self.steps: dict[tuple[str, int], list[Step]] = {}
        self._trusted_steps: list[Step] = []
        self._trusted_eligible_stages = [0] * len(STAGE_NAMES)
        self.stages = {
            category: dict.fromkeys(STAGE_NAMES, 0)
            for category in ("eligible", "forced")
        }
        self.action_kinds = {
            category: dict.fromkeys(ACTION_KIND_NAMES, 0)
            for category in ("eligible", "forced")
        }
        self.hu_opportunities = 0
        self.hu_declines = 0

    def accept(self, event: AcceptedDecision) -> None:
        request = event.request
        if request.policy_id != LEARNER:
            return
        index = event.index
        if event.forced:
            if self._forced_from_terminal:
                raise ValueError(
                    "unexpected forced decision when aggregating forced stats from terminal"
                )
            decision = request.decision
            features = decision.candidate_features
            stage = decision.stage
            if features.shape != (
                decision.candidate_count,
                CANDIDATE_WIDTH,
            ) or not 0 <= stage < len(STAGE_NAMES):
                raise ValueError("learner decision candidate shape or stage is invalid")
            kind = derive_target_kind(features, index)
            self.stages["forced"][STAGE_NAMES[stage]] += 1
            self.action_kinds["forced"][ACTION_KIND_NAMES[kind]] += 1
            return

        decision = request.decision
        old = event.metadata
        seat = decision.actor_seat
        if (
            type(old) is not Behavior
            or old.key != (request.game_id, seat, decision.decision_id)
            or old.version != self.version
            or old.index != index
            or not math.isfinite(old.log_prob)
            or not math.isfinite(old.value)
            or old.log_prob > 0.0
        ):
            raise ValueError("learner metadata is invalid, misaligned or stale")

        if (
            self._native_decision_type is not None
            and type(decision) is self._native_decision_type
        ):
            # Native Decision arrays are independently owned (OWNDATA, base is None),
            # finite Encoding v1 float32 buffers whose handle drops them after commit.
            state = decision.state
            features = decision.candidate_features
            state.setflags(write=False)
            features.setflags(write=False)
            stage = decision.stage
            step = Step(state, features, stage, old)
            key = (request.game_id, seat)
            bucket = self.steps.get(key)
            if bucket is None:
                self.steps[key] = [step]
            else:
                bucket.append(step)
            self._trusted_eligible_stages[stage] += 1
            self._trusted_steps.append(step)
            return

        features = decision.candidate_features
        stage = decision.stage
        if features.shape != (
            decision.candidate_count,
            CANDIDATE_WIDTH,
        ) or not 0 <= stage < len(STAGE_NAMES):
            raise ValueError("learner decision candidate shape or stage is invalid")
        kind = derive_target_kind(features, index)
        state = decision.state
        if (
            state.shape != (STATE_WIDTH,)
            or state.dtype != np.float32
            or features.dtype != np.float32
        ):
            raise ValueError(
                "eligible learner features must match Encoding v1 shape and dtype"
            )
        if not np.isfinite(state).all() or not np.isfinite(features).all():
            raise ValueError("eligible learner features must be finite")
        state, features = state.copy(), features.copy()
        state.setflags(write=False)
        features.setflags(write=False)
        self.stages["eligible"][STAGE_NAMES[stage]] += 1
        self.action_kinds["eligible"][ACTION_KIND_NAMES[kind]] += 1
        key = (request.game_id, seat)
        bucket = self.steps.get(key)
        if bucket is None:
            self.steps[key] = [Step(state, features, stage, old)]
        else:
            bucket.append(Step(state, features, stage, old))
        if 1.0 in features[:, HU].tolist():
            self.hu_opportunities += 1
            self.hu_declines += kind != HU

    def _flush_trusted_stats(self) -> None:
        trusted = self._trusted_steps
        if not trusted:
            return
        for name, count in zip(
            STAGE_NAMES, self._trusted_eligible_stages, strict=True
        ):
            self.stages["eligible"][name] += count
        self._trusted_eligible_stages = [0] * len(STAGE_NAMES)

        total = len(trusted)
        lengths = np.fromiter(
            (step.candidate_features.shape[0] for step in trusted),
            dtype=np.intp,
            count=total,
        )
        offsets = np.empty(total, dtype=np.intp)
        offsets[0] = 0
        if total > 1:
            np.cumsum(lengths[:-1], out=offsets[1:])
        all_kinds = np.concatenate(
            [step.candidate_features[:, :ACTION_KIND_WIDTH] for step in trusted],
            axis=0,
        )
        chosen = offsets + np.fromiter(
            (step.behavior.index for step in trusted),
            dtype=np.intp,
            count=total,
        )
        kinds = all_kinds[chosen].argmax(axis=1)
        kind_counts = np.bincount(kinds, minlength=ACTION_KIND_WIDTH).tolist()
        for name, count in zip(ACTION_KIND_NAMES, kind_counts, strict=True):
            self.action_kinds["eligible"][name] += count
        has_hu = np.logical_or.reduceat(all_kinds[:, HU] == 1.0, offsets)
        self.hu_opportunities += int(has_hu.sum())
        self.hu_declines += int((has_hu & (kinds != HU)).sum())
        self._trusted_steps.clear()

    def complete(
        self, plan: Sequence[PlannedGame], games: Sequence[GameResult]
    ) -> Rollout:
        self._flush_trusted_stats()
        # The execution kernel returns validated terminals in plan order.
        modes = {mode: {"games": 0, "eligible": 0, "forced": 0} for mode in MODES}
        trajectories = []
        records = []
        wall_exhausted = 0
        for item, game in zip(plan, games, strict=True):
            game_id = game.game_id
            counts = modes[item.mode]
            counts["games"] += 1
            eligible = tuple(
                accepted - forced
                for accepted, forced in zip(
                    game.decisions_by_seat, game.forced_by_seat, strict=True
                )
            )
            for seat in SEATS:
                if game.seat_policies[seat] == LEARNER:
                    steps = tuple(self.steps.get((game_id, seat), ()))
                    if len(steps) != eligible[seat]:
                        raise ValueError(
                            "terminal eligible count does not match learner trajectory"
                        )
                    counts["eligible"] += len(steps)
                    counts["forced"] += game.forced_by_seat[seat]
                    if self._forced_from_terminal:
                        if (
                            game.forced_stages_by_seat is None
                            or game.forced_action_kinds_by_seat is None
                        ):
                            raise ValueError(
                                "terminal game is missing aggregated forced decision stats"
                            )
                        stage_counts = game.forced_stages_by_seat[seat]
                        kind_counts = game.forced_action_kinds_by_seat[seat]
                        if (
                            len(stage_counts) != len(STAGE_NAMES)
                            or sum(stage_counts) != game.forced_by_seat[seat]
                            or len(kind_counts) != len(ACTION_KIND_NAMES)
                            or sum(kind_counts) != game.forced_by_seat[seat]
                        ):
                            raise ValueError(
                                "terminal forced decision stats do not match forced count"
                            )
                        for name, count in zip(STAGE_NAMES, stage_counts, strict=True):
                            self.stages["forced"][name] += count
                        for name, count in zip(
                            ACTION_KIND_NAMES, kind_counts, strict=True
                        ):
                            self.action_kinds["forced"][name] += count
                    if steps:
                        trajectories.append(
                            Trajectory(steps, game.scores[seat] / SCORE_SCALE)
                        )
            wall_exhausted += game.end_reason == "wall_exhausted"
            records.append(
                {
                    "iteration": self.version,
                    "phase": self.phase,
                    "collection_version": self.version,
                    "game_id": game_id,
                    "seed": f"{game.seed:016x}",
                    "mode": item.mode,
                    "seat_policies": game.seat_policies,
                    "opponent": None
                    if item.opponent is None
                    else asdict(item.opponent),
                    "scores": game.scores,
                    "end_reason": game.end_reason,
                    "non_forced_by_seat": eligible,
                    "forced_by_seat": game.forced_by_seat,
                }
            )
        if not trajectories:
            raise ValueError("complete rollout has no eligible learner decisions")
        return Rollout(
            self.version,
            tuple(trajectories),
            {
                "iteration": self.version,
                "phase": self.phase,
                "collection_version": self.version,
                "mode_counts": modes,
                "learner_stages": self.stages,
                "learner_action_kinds": self.action_kinds,
                "hu_opportunities": self.hu_opportunities,
                "hu_declines": self.hu_declines,
                "hu_decline_rate": self.hu_declines / self.hu_opportunities
                if self.hu_opportunities
                else None,
                "wall_exhausted_games": wall_exhausted,
                "wall_exhausted_rate": wall_exhausted / len(records),
            },
            records,
        )


@dataclass(frozen=True)
class _TracedSelector:
    inner: Selector
    name: str

    def select(self, requests: Sequence[DecisionRequest]) -> Sequence[int | Choice]:
        with record_function(f"rl.rollout.{self.name}"):
            return self.inner.select(requests)


def collect(
    plan: Sequence[PlannedGame],
    learner: LearnerSelector,
    history: Mapping[str, Selector],
    config: TrainConfig,
    phase: str,
    teacher_cache: mahjong_eval.TeacherCache | None,
    *,
    profiler: IterationProfile | None = None,
) -> tuple[Rollout, ExecutionDiagnostics | None]:
    collector = Collector(
        learner.version, phase, forced_from_terminal=True, trusted_native=True
    )
    selectors: dict[str, Selector] = {LEARNER: learner, **history}
    if profiler is not None and profiler.trace is not None:
        selectors = {
            policy: _TracedSelector(
                selector, "learner_select" if policy == LEARNER else "history_select"
            )
            for policy, selector in selectors.items()
        }

    section = profiler.rollout_section if profiler is not None else nullcontext
    accept_seconds = 0.0
    if profiler is None:
        on_selector_decision = collector.accept
    elif profiler.trace is not None:

        def on_selector_decision(event: AcceptedDecision) -> None:
            with section("collector_accept"):
                collector.accept(event)
    else:
        from time import perf_counter

        accept = collector.accept

        def on_selector_decision(event: AcceptedDecision) -> None:
            nonlocal accept_seconds
            start = perf_counter()
            accept(event)
            accept_seconds += perf_counter() - start

    result = execute_games(
        [item.spec for item in plan],
        policies={**selectors, TEACHER: NativeTeacher()},
        teacher_cache=teacher_cache,
        batch_size=config.batch_size,
        concurrent_games=config.concurrent_games,
        decision_limit=config.decision_limit,
        schedule=config.rollout_schedule,
        on_selector_decision=on_selector_decision,
        diagnostics=profiler is not None,
    )
    if profiler is not None and profiler.trace is None and accept_seconds:
        profiler._section_seconds["rollout.collector_accept"] = (
            profiler._section_seconds.get("rollout.collector_accept", 0.0)
            + accept_seconds
        )
    with section("collector_complete"):
        rollout = collector.complete(plan, result.games)
    return rollout, result.diagnostics
