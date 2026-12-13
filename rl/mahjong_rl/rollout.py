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
    ACTION_KIND_COUNT,
    ACTION_KIND_NAMES,
    ENCODING_VERSION,
    STAGE_NAMES,
)
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.policy import PolicyModel
from mahjong_bc.transformer import MahjongValueNetwork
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

from ._cuda_graphs import (
    CUDAGraphV2Runner,
    JointLearnerV2GraphRunner,
    PinnedStagingPool,
    _all_native_v2,
)
from .config import MODES, TrainConfig
from .encoding import (
    Behavior,
    EncodingAdapter,
    RolloutStep,
    adapter_for_encoding,
)
from .model import Critic, FiniteChecks, critic_values, legal_log_probs
from .planning import LEARNER, SEATS, TEACHER, PlannedGame

if TYPE_CHECKING:
    from .profiling import IterationProfile

HU = ACTION_KIND_NAMES.index("hu")
SCORE_SCALE = 16


def decision_key(request: DecisionRequest) -> tuple[str, int, int]:
    return request.game_id, request.seat, request.decision.decision_id


class LearnerSelector:
    def __init__(
        self,
        actor: PolicyModel,
        critic: Critic | MahjongValueNetwork,
        device: torch.device,
        generator: torch.Generator,
        version: int,
        *,
        max_history_len: int | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
        amp: bool = False,
        actor_runner: CUDAGraphV2Runner | None = None,
        critic_runner: CUDAGraphV2Runner | None = None,
        joint_runner: JointLearnerV2GraphRunner | None = None,
        profiler: IterationProfile | None = None,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.device = device
        self.generator = generator
        self.version = version
        self.amp = amp
        self.actor_runner = actor_runner
        self.critic_runner = critic_runner
        self.joint_runner = joint_runner
        self._staging_pool = PinnedStagingPool() if joint_runner is not None else None
        self.profiler = profiler
        self.adapter = adapter_for_encoding(
            actor.encoding_version,
            max_history_len=max_history_len,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )

    @property
    def encoding_version(self) -> int:
        return self.adapter.encoding_version

    def _run_joint_graph(
        self, requests: Sequence[DecisionRequest], staging
    ):
        assert self.joint_runner is not None
        profiler = self.profiler
        section = profiler.rollout_section if profiler is not None else nullcontext
        decisions = [request.decision for request in requests]
        if _all_native_v2(decisions):
            with section("learner_actor"):
                out = self.joint_runner.run_native(
                    decisions,
                    staging,
                    max_history_len=self.adapter.max_history_len,
                    history_batch_capacity=self.adapter.history_batch_capacity,
                    candidate_batch_capacity=self.adapter.candidate_batch_capacity,
                )
            if out is None:
                return None
            if profiler is not None:
                profiler.rollout_valid_candidates += out.valid_candidates
                profiler.rollout_padded_candidates += out.padded_candidates
                profiler.rollout_valid_history_events += out.valid_history_events
                profiler.rollout_padded_history_events += out.padded_history_events
            return out

        with section("learner_pad"):
            inputs = self.adapter.pad_decisions(decisions)
        if profiler is not None:
            profiler.rollout_valid_candidates += sum(
                request.decision.candidate_count for request in requests
            )
            profiler.rollout_padded_candidates += inputs.mask.numel()
            if isinstance(inputs, DecisionInputsV2):
                profiler.rollout_valid_history_events += int(
                    inputs.history_mask.sum().item()
                )
                profiler.rollout_padded_history_events += inputs.history_mask.numel()
        with section("learner_transfer"):
            inputs = inputs.to(self.device)
        assert isinstance(inputs, DecisionInputsV2)
        with section("learner_actor"):
            return self.joint_runner.run_inputs(inputs)

    @staticmethod
    def _validate_joint_flags(ok_logs: bool, ok_vals: bool) -> None:
        if not ok_logs:
            raise ValueError("legal log probabilities must be finite")
        if not ok_vals:
            raise ValueError("Critic values must be finite")

    def _build_choices(
        self,
        requests: Sequence[DecisionRequest],
        chosen: list[int],
        log_probs: list[float],
        estimates: list[float],
    ) -> list[Choice]:
        return [
            Choice(
                index, Behavior(decision_key(request), self.version, index, log_prob, value)
            )
            for request, index, log_prob, value in zip(
                requests, chosen, log_probs, estimates, strict=True
            )
        ]

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[Choice]:
        profiler = self.profiler
        section = profiler.rollout_section if profiler is not None else nullcontext
        if self.joint_runner is not None and self._staging_pool is not None:
            staging = self._staging_pool.acquire()
            try:
                out = self._run_joint_graph(requests, staging)
                if out is not None:
                    b = len(requests)
                    with section("learner_sample"):
                        flags = torch.stack((out.ok_logs, out.ok_vals))
                        if not bool(flags.all()):
                            ok_logs, ok_vals = flags.tolist()
                            self._validate_joint_flags(ok_logs, ok_vals)
                        indices = torch.multinomial(
                            out.safe_probs, 1, generator=self.generator
                        ).squeeze(1)
                        selected = out.logs.gather(1, indices[:, None]).squeeze(1)
                    with section("learner_readback"):
                        if staging.idx_out is not None and staging.pair_out is not None:
                            staging.idx_out[:b].copy_(indices, non_blocking=True)
                            staging.pair_out[:, :b].copy_(
                                torch.stack((selected, out.values)), non_blocking=True
                            )
                            torch.cuda.current_stream(self.device).synchronize()
                            chosen = staging.idx_out[:b].tolist()
                            log_probs, estimates = staging.pair_out[:, :b].tolist()
                        else:
                            chosen_cpu = indices.to("cpu", non_blocking=True)
                            log_probs, estimates = torch.stack(
                                (selected, out.values)
                            ).tolist()
                            chosen = chosen_cpu.tolist()
                    return self._build_choices(requests, chosen, log_probs, estimates)
            finally:
                self._staging_pool.release()

        with section("learner_pad"):
            inputs = self.adapter.pad_decisions([request.decision for request in requests])
        if profiler is not None:
            profiler.rollout_valid_candidates += sum(
                request.decision.candidate_count for request in requests
            )
            profiler.rollout_padded_candidates += inputs.mask.numel()
            if isinstance(inputs, DecisionInputsV2):
                profiler.rollout_valid_history_events += int(
                    inputs.history_mask.sum().item()
                )
                profiler.rollout_padded_history_events += inputs.history_mask.numel()
        with section("learner_transfer"):
            inputs = inputs.to(self.device)
        checks = FiniteChecks()
        with section("learner_actor"):
            logs = legal_log_probs(
                self.actor,
                inputs,
                checks=checks,
                validate=False,
                amp=self.amp,
                runner=self.actor_runner,
            )
        with section("learner_critic"):
            values = critic_values(
                self.critic,
                inputs,
                checks=checks,
                validate=False,
                amp=self.amp,
                runner=self.critic_runner,
            )
        with section("learner_sample"):
            indices = checks.sample(logs, self.generator)
            selected = logs.gather(1, indices[:, None]).squeeze(1)
        with section("learner_readback"):
            chosen_cpu = indices.to("cpu", non_blocking=True)
            log_probs, estimates = torch.stack((selected, values)).tolist()
            chosen = chosen_cpu.tolist()
        return self._build_choices(requests, chosen, log_probs, estimates)

    @torch.no_grad()
    def submit_select(self, requests: Sequence[DecisionRequest]) -> object:
        """Queue asynchronous CUDA Graph evaluation + pinned D2H readback for pipelining."""
        if self.joint_runner is None or self._staging_pool is None:
            return ("ready", self.select(requests))
        profiler = self.profiler
        section = profiler.rollout_section if profiler is not None else nullcontext
        staging = self._staging_pool.acquire()
        try:
            out = self._run_joint_graph(requests, staging)
            if out is None:
                self._staging_pool.release()
                return ("ready", self.select(requests))
            b = len(requests)
            with section("learner_sample"):
                indices = torch.multinomial(
                    out.safe_probs, 1, generator=self.generator
                ).squeeze(1)
                selected = out.logs.gather(1, indices[:, None]).squeeze(1)
            if staging.idx_out is None or staging.pair_out is None:
                staging.idx_out = torch.empty((b,), dtype=torch.int64, pin_memory=True)
                staging.pair_out = torch.empty(
                    (2, b), dtype=torch.float32, pin_memory=True
                )
            with section("learner_readback"):
                staging.ok_out.copy_(
                    torch.stack((out.ok_logs, out.ok_vals)), non_blocking=True
                )
                staging.idx_out[:b].copy_(indices, non_blocking=True)
                staging.pair_out[:, :b].copy_(
                    torch.stack((selected, out.values)), non_blocking=True
                )
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.device))
            return ("pending", requests, staging, event, b)
        except BaseException:
            self._staging_pool.release()
            raise

    @torch.no_grad()
    def finish_select(self, handle: object) -> list[Choice]:
        kind = handle[0]  # type: ignore[index]
        if kind == "ready":
            return handle[1]  # type: ignore[index]
        _, requests, staging, event, b = handle  # type: ignore[misc]
        profiler = self.profiler
        section = profiler.rollout_section if profiler is not None else nullcontext
        try:
            with section("learner_readback"):
                event.synchronize()
                ok_logs, ok_vals = staging.ok_out.tolist()
                self._validate_joint_flags(ok_logs, ok_vals)
                chosen = staging.idx_out[:b].tolist()
                log_probs, estimates = staging.pair_out[:, :b].tolist()
        finally:
            assert self._staging_pool is not None
            self._staging_pool.release()
        return self._build_choices(requests, chosen, log_probs, estimates)


@dataclass(frozen=True, slots=True)
class Trajectory:
    steps: tuple[RolloutStep, ...]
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
        adapter: EncodingAdapter | None = None,
        forced_from_terminal: bool = False,
        trusted_native: bool = False,
    ) -> None:
        self.version = version
        self.phase = phase
        self._forced_from_terminal = forced_from_terminal
        self._trusted_native = trusted_native
        self.adapter = adapter or adapter_for_encoding(ENCODING_VERSION)
        self.steps: dict[tuple[str, int], list[RolloutStep]] = {}
        self._forced_stages = dict.fromkeys(STAGE_NAMES, 0)
        self._forced_kinds = dict.fromkeys(ACTION_KIND_NAMES, 0)

    def accept(self, event: AcceptedDecision) -> None:
        request = event.request
        if request.policy_id != LEARNER:
            return
        decision = request.decision
        index = event.index
        if event.forced:
            if self._forced_from_terminal:
                raise ValueError("unexpected forced event when using terminal counters")
            self.adapter.validate_forced_decision(decision)
            kind = self.adapter.chosen_action_kind(decision, index)
            self._forced_stages[STAGE_NAMES[decision.stage]] += 1
            self._forced_kinds[ACTION_KIND_NAMES[kind]] += 1
            return

        old = event.metadata
        if (
            type(old) is not Behavior
            or old.key != decision_key(request)
            or old.version != self.version
            or old.index != index
            or not 0 <= index < decision.candidate_count
            or not math.isfinite(old.log_prob)
            or not math.isfinite(old.value)
            or old.log_prob > 0.0
        ):
            raise ValueError("learner metadata is invalid, misaligned or stale")

        step = self.adapter.extract_step(
            decision, old, trusted_native=self._trusted_native
        )
        self.steps.setdefault((request.game_id, request.seat), []).append(step)

    def complete(
        self, plan: Sequence[PlannedGame], games: Sequence[GameResult]
    ) -> Rollout:
        forced_stages = self._forced_stages.copy()
        forced_kinds = self._forced_kinds.copy()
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
                        for name, count in zip(
                            STAGE_NAMES, game.forced_stages_by_seat[seat], strict=True
                        ):
                            forced_stages[name] += count
                        for name, count in zip(
                            ACTION_KIND_NAMES,
                            game.forced_action_kinds_by_seat[seat],
                            strict=True,
                        ):
                            forced_kinds[name] += count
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
        steps = [step for trajectory in trajectories for step in trajectory.steps]
        stages, kinds, hu_opportunities, hu_declines = _eligible_stats(
            steps, self.adapter
        )
        return Rollout(
            self.version,
            tuple(trajectories),
            {
                "iteration": self.version,
                "phase": self.phase,
                "collection_version": self.version,
                "mode_counts": modes,
                "learner_stages": {"eligible": stages, "forced": forced_stages},
                "learner_action_kinds": {"eligible": kinds, "forced": forced_kinds},
                "hu_opportunities": hu_opportunities,
                "hu_declines": hu_declines,
                "hu_decline_rate": hu_declines / hu_opportunities if hu_opportunities else None,
                "wall_exhausted_games": wall_exhausted,
                "wall_exhausted_rate": wall_exhausted / len(records),
                "history_length_distribution": self.adapter.history_length_distribution(
                    steps
                ),
            },
            records,
        )


def _eligible_stats(
    steps: list[RolloutStep], adapter: EncodingAdapter
) -> tuple[dict[str, int], dict[str, int], int, int]:
    """Compute stage, action-kind, and Hu-decline counts over unified semantics."""
    offsets = np.empty(len(steps), dtype=np.intp)
    offsets[0] = 0
    np.cumsum([step.candidate_count for step in steps[:-1]], out=offsets[1:])
    all_kinds = adapter.action_kinds_for_steps(steps)
    chosen = offsets + np.asarray([step.behavior.index for step in steps], dtype=np.intp)
    kinds = all_kinds[chosen]
    offered_hu = np.logical_or.reduceat(all_kinds == HU, offsets)
    stage_counts = np.bincount([step.stage for step in steps], minlength=len(STAGE_NAMES))
    kind_counts = np.bincount(kinds, minlength=ACTION_KIND_COUNT)
    return (
        dict(zip(STAGE_NAMES, stage_counts.tolist(), strict=True)),
        dict(zip(ACTION_KIND_NAMES, kind_counts.tolist(), strict=True)),
        int(offered_hu.sum()),
        int((offered_hu & (kinds != HU)).sum()),
    )


@dataclass(frozen=True)
class _TracedSelector:
    inner: Selector
    name: str

    @property
    def encoding_version(self) -> int:
        return getattr(self.inner, "encoding_version", ENCODING_VERSION)

    def select(self, requests: Sequence[DecisionRequest]) -> Sequence[int | Choice]:
        with record_function(f"rl.rollout.{self.name}"):
            return self.inner.select(requests)

    def submit_select(self, requests: Sequence[DecisionRequest]) -> object:
        submit = getattr(self.inner, "submit_select", None)
        if submit is None:
            with record_function(f"rl.rollout.{self.name}"):
                return ("sync", self.inner.select(requests))
        with record_function(f"rl.rollout.{self.name}"):
            return ("async", submit(requests))

    def finish_select(self, handle: object) -> Sequence[int | Choice]:
        kind, payload = handle  # type: ignore[misc]
        if kind == "sync":
            return payload
        with record_function(f"rl.rollout.{self.name}"):
            return self.inner.finish_select(payload)  # type: ignore[attr-defined]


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
        learner.version,
        phase,
        adapter=learner.adapter,
        forced_from_terminal=True,
        trusted_native=type(learner) is LearnerSelector,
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
    on_selector_decision = collector.accept
    if profiler is not None:

        def on_selector_decision(event: AcceptedDecision) -> None:
            with section("collector_accept"):
                collector.accept(event)

    result = execute_games(
        [item.spec for item in plan],
        policies={**selectors, TEACHER: NativeTeacher()},
        teacher_cache=teacher_cache,
        batch_size=config.batch_size,
        concurrent_games=config.concurrent_games,
        decision_limit=config.decision_limit,
        on_selector_decision=on_selector_decision,
        diagnostics=profiler is not None,
    )
    with section("collector_complete"):
        rollout = collector.complete(plan, result.games)
    return rollout, result.diagnostics
