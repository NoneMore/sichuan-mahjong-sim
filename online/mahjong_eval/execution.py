"""Synchronous execution of finite, caller-assigned plans of Mahjong games."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass
from inspect import (
    isasyncgenfunction,
    isawaitable,
    iscoroutine,
    iscoroutinefunction,
    isgeneratorfunction,
)
from itertools import islice
from operator import index as integer_index
from sys import modules
from typing import TYPE_CHECKING, Any, Protocol

from ._terminal import SEAT_COUNT, U64_MAX, is_int, validate_settlement

if TYPE_CHECKING:
    from . import Decision, TeacherCache, TrainingBeliefTargets, TrainingHidden

DEFAULT_BATCH_SIZE = 64
DEFAULT_CONCURRENT_GAMES = 6
FORCED_CANDIDATE_COUNT = 1

__all__ = [
    "AcceptedDecision",
    "Choice",
    "DecisionRequest",
    "DecisionTrace",
    "ExecutionDiagnostics",
    "ExecutionError",
    "ExecutionResult",
    "GameResult",
    "GameSpec",
    "NativeTeacher",
    "PolicyDiagnostics",
    "Selector",
    "execute_games",
]


class ExecutionError(RuntimeError):
    """Invalid input or an execution failure, with game context when available."""

    def __init__(self, message: str, *, game_id: str | None = None) -> None:
        super().__init__(message)
        self.game_id = game_id


@dataclass(frozen=True, slots=True)
class GameSpec:
    """A caller-assigned game ID, deal seed, and policy IDs in seat order."""

    game_id: str
    seed: int
    seat_policies: tuple[str, str, str, str]

    def __post_init__(self) -> None:
        if not _valid_id(self.game_id):
            raise ExecutionError("game_id must be a nonempty string")
        if not is_int(self.seed) or not 0 <= self.seed <= U64_MAX:
            raise ExecutionError(f"game {self.game_id!r} seed must be an unsigned u64")
        seats = self.seat_policies
        if (
            not isinstance(seats, Sequence)
            or isinstance(seats, (str, bytes, bytearray))
            or len(seats) != SEAT_COUNT
            or any(not _valid_id(policy) for policy in seats)
        ):
            raise ExecutionError(
                f"game {self.game_id!r} seat_policies must contain four policy IDs"
            )
        object.__setattr__(self, "seat_policies", tuple(seats))


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """Policy identity and an owned, player-visible native decision snapshot."""

    game_id: str
    seed: int
    policy_id: str
    decision: Decision

    @property
    def seat(self) -> int:
        return self.decision.actor_seat


@dataclass(frozen=True, slots=True)
class Choice:
    """A local canonical candidate index and optional caller-owned metadata."""

    index: int
    metadata: object = None


class Selector(Protocol):
    """Choices correspond positionally to requests.

    Selectors may also provide submit_select(requests) and finish_select(handle).
    Multiple batches can be outstanding in one round. Each successful submission
    is finished exactly once, in order, even if the round fails.
    """

    def select(
        self, requests: Sequence[DecisionRequest], /
    ) -> Sequence[int | Choice]: ...


@dataclass(frozen=True, slots=True)
class NativeTeacher:
    """Registration for the native heuristic, queried on the originating Env."""


@dataclass(frozen=True, slots=True)
class _SynchronizedSelector:
    """Synchronize CUDA around a selector batch for accurate timing."""

    select: Callable[[Sequence[DecisionRequest]], Sequence[int]]
    synchronize: Callable[[], None]
    encoding_version: int = 1


@dataclass(frozen=True, slots=True)
class AcceptedDecision:
    """An accepted action with its pre-action request and optional metadata."""

    request: DecisionRequest
    index: int
    forced: bool
    metadata: object = None


@dataclass(frozen=True, slots=True)
class DecisionTrace:
    """Scalar facts about an accepted decision within a game."""

    decision: int
    decision_id: int
    actor_seat: int
    stage: int
    candidate_count: int
    policy_id: str
    forced: bool
    index: int


@dataclass(frozen=True, slots=True)
class GameResult:
    """Validated terminal facts and decision counts in seat order."""

    game_id: str
    seed: int
    seat_policies: tuple[str, str, str, str]
    scores: tuple[int, int, int, int]
    winners: tuple[int, ...]
    end_reason: str
    decisions_by_seat: tuple[int, int, int, int]
    forced_by_seat: tuple[int, int, int, int]
    trace: tuple[DecisionTrace, ...] | None = None
    forced_stages_by_seat: tuple[tuple[int, ...], ...] | None = None
    forced_action_kinds_by_seat: tuple[tuple[int, ...], ...] | None = None

    @property
    def decisions(self) -> int:
        return sum(self.decisions_by_seat)

    @property
    def forced_decisions(self) -> int:
        return sum(self.forced_by_seat)


@dataclass(frozen=True, slots=True)
class PolicyDiagnostics:
    accepted_by_seat: tuple[int, int, int, int]
    forced_by_seat: tuple[int, int, int, int]
    selector_rows: int
    selector_batches: int
    teacher_queries: int
    selection_seconds: float


@dataclass(frozen=True, slots=True)
class ExecutionDiagnostics:
    policies: Mapping[str, PolicyDiagnostics]
    env_resets: int
    env_steps: int
    env_reset_seconds: float
    env_step_seconds: float
    total_seconds: float


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Completed games in plan order, with optional run diagnostics."""

    games: tuple[GameResult, ...]
    diagnostics: ExecutionDiagnostics | None


@dataclass(slots=True)
class _SelectionStats:
    rows: int = 0
    batches: int = 0
    queries: int = 0
    seconds: float = 0.0


class _RunStats:
    def __init__(self, registry: Mapping[str, Selector | NativeTeacher]) -> None:
        self.selections = {policy: _SelectionStats() for policy in registry}
        self.reset_seconds = 0.0
        self.step_seconds = 0.0
        self.native_teacher_seconds = 0.0

    def finish(
        self, games: tuple[GameResult, ...], total: float
    ) -> ExecutionDiagnostics:
        accepted = {policy: [0] * SEAT_COUNT for policy in self.selections}
        forced = {policy: [0] * SEAT_COUNT for policy in self.selections}
        for game in games:
            for seat, policy in enumerate(game.seat_policies):
                accepted[policy][seat] += game.decisions_by_seat[seat]
                forced[policy][seat] += game.forced_by_seat[seat]
        return ExecutionDiagnostics(
            policies={
                policy: PolicyDiagnostics(
                    tuple(accepted[policy]),
                    tuple(forced[policy]),
                    stats.rows,
                    stats.batches,
                    stats.queries,
                    stats.seconds,
                )
                for policy, stats in self.selections.items()
            },
            env_resets=len(games),
            env_steps=sum(game.decisions for game in games),
            env_reset_seconds=self.reset_seconds,
            env_step_seconds=max(0.0, self.step_seconds - self.native_teacher_seconds),
            total_seconds=total,
        )


class _RunningGame:
    __slots__ = (
        "_request",
        "accepted",
        "count",
        "decision_id",
        "decisions",
        "env",
        "forced",
        "index",
        "metadata",
        "pending",
        "policy_id",
        "seat",
        "spec",
        "teacher_mask",
        "trace",
    )

    def __init__(
        self,
        spec: GameSpec,
        env: Any,
        pending: Decision | None,
        trace: bool,
        teacher_mask: int = 0,
    ) -> None:
        self.spec = spec
        self.env = env
        self.decisions = 0
        self.accepted = [0] * SEAT_COUNT
        self.forced = [0] * SEAT_COUNT
        self.teacher_mask = teacher_mask
        self.trace: list[DecisionTrace] | None = [] if trace else None
        self.metadata: object = None
        self._request: DecisionRequest | None = None
        if pending is None:
            self.pending: Any = None
            self.seat = -1
            self.policy_id = ""
            self.count = 0
            self.decision_id = 0
            self.index = 0
        else:
            self.set_pending(pending)

    def set_pending(self, pending: Decision) -> None:
        try:
            seat = pending.actor_seat
            count = pending.candidate_count
            decision_id = pending.decision_id
            if type(seat) is not int or not 0 <= seat < SEAT_COUNT:
                raise ValueError(f"invalid actor seat {seat!r}")
            if type(count) is not int or count < 1:
                raise ValueError(f"invalid candidate count {count!r}")
        except (AttributeError, ValueError) as exc:
            raise _game_error(self.spec, "invalid pending decision", cause=exc) from exc
        self.pending = pending
        self.seat = seat
        self.policy_id = self.spec.seat_policies[seat]
        self.count = count
        self.decision_id = decision_id
        self.index = 0
        self._request = None

    def request(self) -> DecisionRequest:
        req = self._request
        if req is None:
            req = DecisionRequest(
                self.spec.game_id, self.spec.seed, self.policy_id, self.pending
            )
            self._request = req
        return req

    def record_decision(self, forced: bool) -> None:
        self.decisions += 1
        self.accepted[self.seat] += 1
        self.forced[self.seat] += forced
        if self.trace is not None:
            self.trace.append(
                DecisionTrace(
                    self.decisions,
                    self.decision_id,
                    self.seat,
                    self.pending.stage,
                    self.count,
                    self.policy_id,
                    forced,
                    self.index,
                )
            )

    def notify(self, name: str, callback: Callable, *args: object) -> None:
        try:
            returned = callback(*args)
            if returned is not None and isawaitable(returned):
                if iscoroutine(returned):
                    returned.close()
                raise TypeError("observer must run synchronously")
        except Exception as exc:
            raise self.error(f"{name} callback failed", exc) from exc

    def finish(self, terminal: Any, *, native_env: bool) -> GameResult:
        try:
            if not native_env:
                if not is_int(terminal.seed) or terminal.seed != self.spec.seed:
                    raise ValueError(
                        f"environment terminal seed {terminal.seed!r} does not match "
                        f"planned seed {self.spec.seed}"
                    )
                decisions = terminal.decisions
                if not is_int(decisions) or decisions != self.decisions:
                    raise ValueError(
                        f"environment terminal decision count {decisions!r} does not match "
                        f"scheduler decision count {self.decisions}"
                    )
            scores = tuple(terminal.scores)
            flags = tuple(terminal.winners)
            if len(flags) != SEAT_COUNT or any(type(won) is not bool for won in flags):
                raise ValueError("environment terminal winners must be four seat flags")
            winners = tuple(seat for seat, won in enumerate(flags) if won)
            end_reason = terminal.end_reason
            winners = validate_settlement(scores, winners, end_reason)
        except (AttributeError, TypeError, ValueError) as exc:
            raise self.error("terminal result is invalid", exc) from exc
        return GameResult(
            self.spec.game_id,
            self.spec.seed,
            self.spec.seat_policies,
            scores,
            winners,
            end_reason,
            terminal.decisions_by_seat if native_env else tuple(self.accepted),
            terminal.forced_by_seat if native_env else tuple(self.forced),
            None if self.trace is None else tuple(self.trace),
            terminal.forced_stages_by_seat if native_env else None,
            terminal.forced_action_kinds_by_seat if native_env else None,
        )

    def error(self, message: str, cause: Exception | None = None) -> ExecutionError:
        if self.pending is None:
            return _game_error(self.spec, message, cause=cause)
        context = (
            f"decision {self.decision_id}, seat {self.seat}, "
            f"stage {getattr(self.pending, 'stage', '?')}, "
            f"candidates {self.count}, policy {self.policy_id!r}"
        )
        return _game_error(self.spec, message, context=context, cause=cause)


def execute_games(
    specs: Iterable[GameSpec],
    *,
    policies: Mapping[str, Selector | NativeTeacher],
    teacher_cache: TeacherCache | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    concurrent_games: int = DEFAULT_CONCURRENT_GAMES,
    decision_limit: int | None = None,
    on_decision: Callable[[AcceptedDecision], None] | None = None,
    on_selector_decision: Callable[[AcceptedDecision], None] | None = None,
    on_terminal: Callable[[GameResult], None] | None = None,
    trace: bool = False,
    diagnostics: bool = False,
    env_factory: Callable[..., Any] | None = None,
    training_observers: Mapping[
        str, Callable[[AcceptedDecision, TrainingHidden], None]
    ] | None = None,
    belief_observers: Mapping[
        str, Callable[[AcceptedDecision, TrainingBeliefTargets], None]
    ] | None = None,
) -> ExecutionResult:
    """Execute one plan synchronously using fast-forward scheduling.

    Forced and native Teacher turns run between rounds of ordinary selector
    decisions. When ``on_decision`` and ``trace`` are omitted on the native
    ``Env``, forced and native Teacher progression runs inside Rust without
    feature encoding or NumPy allocation; pass ``on_selector_decision`` to
    observe only accepted non-forced selector decisions. Training callers can
    register per-policy observers for those same decisions. They receive the
    pre-action hidden state after acceptance, separately from public requests.
    """

    plan, registry = _validate_inputs(
        specs,
        policies,
        batch_size,
        concurrent_games,
        decision_limit,
        on_decision,
        on_selector_decision,
        on_terminal,
        trace,
        diagnostics,
        env_factory,
    )
    teachers = {
        policy
        for policy, selector in registry.items()
        if isinstance(selector, NativeTeacher)
    }
    native_env = env_factory is None
    if not teachers:
        teacher_cache = None
    elif teacher_cache is None:
        teacher_cache = _disabled_cache()
    elif native_env:
        from . import TeacherCache

        if not isinstance(teacher_cache, TeacherCache):
            raise ExecutionError("teacher_cache must be a TeacherCache")
    native_fast_forward = native_env and not trace and on_decision is None
    if env_factory is None:
        from . import Env

        env_factory = Env
    if decision_limit is None:
        from . import DEFAULT_DECISION_LIMIT

        decision_limit = DEFAULT_DECISION_LIMIT

    observers = {} if training_observers is None else dict(training_observers)
    for policy, callback in observers.items():
        if policy not in registry or policy in teachers:
            raise ExecutionError(f"training observer requires a selector: {policy!r}")
        _require_synchronous(callback, "training observer")
    belief_obs = {} if belief_observers is None else dict(belief_observers)
    for policy, callback in belief_obs.items():
        if policy not in registry or policy in teachers:
            raise ExecutionError(f"belief observer requires a selector: {policy!r}")
        _require_synchronous(callback, "belief observer")
    stats = _RunStats(registry) if diagnostics else None
    started = time.perf_counter() if stats is not None else 0.0
    running: list[_RunningGame] = []
    results: dict[str, GameResult] = {}
    next_game = 0

    def check_limit(game: _RunningGame) -> None:
        if game.decisions == decision_limit:
            raise game.error(
                f"decision limit {decision_limit} reached after "
                f"{game.decisions} accepted decisions"
            )

    def finish(game: _RunningGame, outcome: Any) -> bool:
        result = game.finish(outcome, native_env=native_env)
        if native_fast_forward and stats is not None:
            for policy, queries, seconds in zip(
                game.spec.seat_policies,
                outcome.teacher_queries_by_seat,
                outcome.teacher_seconds_by_seat,
                strict=True,
            ):
                selection = stats.selections[policy]
                selection.queries += queries
                selection.seconds += seconds
                stats.native_teacher_seconds += seconds
        if on_terminal is not None:
            game.notify("terminal", on_terminal, result)
        results[result.game_id] = result
        game.env = None  # Release completed handles before refill.
        return False

    def step(game: _RunningGame) -> bool:
        forced = game.count == FORCED_CANDIDATE_COUNT
        training = observers.get(game.policy_id) if observers and not forced else None
        belief_cb = belief_obs.get(game.policy_id) if belief_obs and not forced else None
        if training is not None:
            try:
                hidden = game.env.training_hidden_view()
            except Exception as exc:
                raise game.error("training hidden snapshot failed", exc) from exc
        if belief_cb is not None:
            try:
                belief = game.env.training_belief_targets()
            except Exception as exc:
                raise game.error("training belief targets snapshot failed", exc) from exc
        begin = time.perf_counter() if stats is not None else 0.0
        try:
            if native_fast_forward:
                outcome = game.env.commit(game.decision_id, game.index)
            else:
                outcome = game.env.step(game.decision_id, game.index)
        except Exception as exc:
            raise game.error(
                f"environment step failed for candidate index {game.index}", exc
            ) from exc
        if stats is not None:
            stats.step_seconds += time.perf_counter() - begin
        if not native_fast_forward:
            game.record_decision(forced)
        observer = on_decision
        if observer is None and not forced and game.policy_id not in teachers:
            observer = on_selector_decision
        if observer is not None or training is not None or belief_cb is not None:
            event = AcceptedDecision(game.request(), game.index, forced, game.metadata)
            if training is not None:
                game.notify("training", training, event, hidden)
            if belief_cb is not None:
                game.notify("belief", belief_cb, event, belief)
            if observer is not None:
                game.notify("accepted-decision", observer, event)
        game.metadata = None
        if native_fast_forward:
            if outcome is not None:
                return finish(game, outcome)
            game.pending = game._request = None
        elif hasattr(outcome, "end_reason"):
            return finish(game, outcome)
        else:
            game.set_pending(outcome)
        return True

    def advance_python(game: _RunningGame) -> bool:
        while True:
            check_limit(game)
            if game.count != FORCED_CANDIDATE_COUNT:
                if game.policy_id not in teachers:
                    return True
                selection = (
                    stats.selections[game.policy_id] if stats is not None else None
                )
                _query_teacher(game, teacher_cache, selection)
            if not step(game):
                return False

    def advance_native(game: _RunningGame) -> bool:
        begin = time.perf_counter() if stats is not None else 0.0
        try:
            outcome = game.env.advance(
                game.teacher_mask, cache=teacher_cache, measure_teacher=stats is not None
            )
        except Exception as exc:
            raise game.error("environment advance failed", exc) from exc
        if stats is not None:
            stats.step_seconds += time.perf_counter() - begin
        if hasattr(outcome, "end_reason"):
            return finish(game, outcome)
        game.set_pending(outcome)
        return True

    advance = advance_native if native_fast_forward else advance_python
    while next_game < len(plan) or running:
        while next_game < len(plan) and len(running) < concurrent_games:
            spec = plan[next_game]
            teacher_mask = None
            if native_fast_forward:
                teacher_mask = sum(
                    1 << seat
                    for seat, policy in enumerate(spec.seat_policies)
                    if policy in teachers
                )
            seat_encodings = None
            paired = False
            if native_env:
                seat_encodings, paired = _seat_encoding_mode(spec, registry, teachers)
            game = _start_game(
                spec,
                env_factory,
                decision_limit,
                trace,
                stats,
                teacher_mask=teacher_mask,
                seat_encodings=seat_encodings,
                paired=paired,
            )
            next_game += 1
            if advance(game):
                running.append(game)

        if not running:
            break  # Refill exhausted an entirely forced/Teacher plan.
        _select_round(running, registry, batch_size, stats)
        # Commit the entire validated round and notify observers before advancing.
        running = [game for game in running if step(game)]
        running = [game for game in running if advance(game)]

    total = time.perf_counter() - started if stats is not None else 0.0
    ordered = tuple(results[spec.game_id] for spec in plan)
    return ExecutionResult(
        ordered, stats.finish(ordered, total) if stats is not None else None
    )


def _valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _validate_inputs(
    specs: Iterable[GameSpec],
    policies: Mapping[str, Selector | NativeTeacher],
    batch_size: int,
    concurrent_games: int,
    decision_limit: int | None,
    on_decision: Callable[[AcceptedDecision], None] | None,
    on_selector_decision: Callable[[AcceptedDecision], None] | None,
    on_terminal: Callable[[GameResult], None] | None,
    trace: bool,
    diagnostics: bool,
    env_factory: Callable[..., Any] | None,
) -> tuple[tuple[GameSpec, ...], dict[str, Selector | NativeTeacher]]:
    try:
        plan = tuple(specs)
    except TypeError as exc:
        raise ExecutionError("specs must be an iterable of GameSpec values") from exc
    if not plan:
        raise ExecutionError("the plan requires at least one game")
    if not isinstance(policies, Mapping):
        raise ExecutionError("policies must be a mapping from policy IDs to selectors")
    registry = dict(policies)
    for policy, selector in registry.items():
        if not _valid_id(policy):
            raise ExecutionError(f"invalid policy ID {policy!r}")
        if not isinstance(selector, NativeTeacher):
            _require_synchronous(
                getattr(selector, "select", None),
                f"policy {policy!r} select",
                allow_generator=True,
            )
    seen = set()
    for spec in plan:
        if not isinstance(spec, GameSpec):
            raise ExecutionError("every spec must be a GameSpec")
        if spec.game_id in seen:
            raise ExecutionError(f"duplicate game ID {spec.game_id!r}")
        seen.add(spec.game_id)
        for policy in spec.seat_policies:
            if policy not in registry:
                raise ExecutionError(
                    f"game {spec.game_id!r} references unregistered policy {policy!r}"
                )
    limits = {"batch_size": batch_size, "concurrent_games": concurrent_games}
    if decision_limit is not None:
        limits["decision_limit"] = decision_limit
    for name, limit in limits.items():
        if not is_int(limit) or limit < 1:
            raise ExecutionError(f"{name} must be a positive integer, got {limit!r}")
    if decision_limit is not None and decision_limit > U64_MAX:
        raise ExecutionError("decision_limit must fit in an unsigned u64")
    if on_decision is not None and on_selector_decision is not None:
        raise ExecutionError(
            "on_decision and on_selector_decision cannot both be provided"
        )
    for name, callback in (
        ("on_decision", on_decision),
        ("on_selector_decision", on_selector_decision),
        ("on_terminal", on_terminal),
        ("env_factory", env_factory),
    ):
        if callback is not None:
            _require_synchronous(callback, name)
    if type(trace) is not bool or type(diagnostics) is not bool:
        raise ExecutionError("trace and diagnostics must be booleans")
    return plan, registry


def _require_synchronous(
    callback: object, name: str, *, allow_generator: bool = False
) -> None:
    if not callable(callback):
        raise ExecutionError(f"{name} must be callable")
    for function in (callback, type(callback).__call__):
        if (
            iscoroutinefunction(function)
            or isasyncgenfunction(function)
            or (not allow_generator and isgeneratorfunction(function))
        ):
            raise ExecutionError(f"{name} must run synchronously")


def _disabled_cache() -> TeacherCache:
    from . import TeacherCache

    return TeacherCache(budget_bytes=0)


def _game_error(
    spec: GameSpec,
    message: str,
    *,
    context: str = "",
    cause: Exception | None = None,
) -> ExecutionError:
    context = f", {context}" if context else ""
    suffix = "" if cause is None else f": {type(cause).__name__}: {cause}"
    return ExecutionError(
        f"{message} (game {spec.game_id!r}, seed {spec.seed}{context}){suffix}",
        game_id=spec.game_id,
    )


def _seat_encoding_mode(
    spec: GameSpec,
    registry: Mapping[str, Selector | NativeTeacher],
    teachers: set[str],
) -> tuple[tuple[int, int, int, int] | None, bool]:
    """Resolve per-seat native encoding versions or paired v1+v2 mode for one game."""

    paired_flags = {}
    for policy in spec.seat_policies:
        if policy in teachers:
            continue
        flag = getattr(registry[policy], "paired_encoding", False)
        if type(flag) is not bool:
            raise _game_error(
                spec,
                f"policy {policy!r} declared non-boolean paired_encoding {flag!r}",
            )
        paired_flags[policy] = flag
    if any(paired_flags.values()):
        if not all(paired_flags.values()):
            raise _game_error(
                spec,
                "paired_encoding selectors cannot be mixed with non-paired selectors in one game",
            )
        return None, True

    versions = {}
    for policy in spec.seat_policies:
        if policy in teachers:
            continue
        version = getattr(registry[policy], "encoding_version", 1)
        if not is_int(version) or version not in (1, 2):
            raise _game_error(
                spec,
                f"policy {policy!r} declared unsupported encoding_version {version!r}",
            )
        versions[policy] = version
    # Teacher snapshots follow a uniform table in trace mode; mixed tables use v1.
    teacher_version = 2 if set(versions.values()) == {2} else 1
    return tuple(versions.get(p, teacher_version) for p in spec.seat_policies), False


def _start_game(
    spec: GameSpec,
    env_factory: Callable[..., Any],
    decision_limit: int,
    trace: bool,
    stats: _RunStats | None,
    *,
    teacher_mask: int | None,
    seat_encodings: tuple[int, int, int, int] | None = None,
    paired: bool = False,
) -> _RunningGame:
    try:
        if paired:
            env = env_factory(decision_limit=decision_limit, paired=True)
        elif seat_encodings is None or seat_encodings == (1, 1, 1, 1):
            env = env_factory(decision_limit=decision_limit)
        else:
            env = env_factory(
                decision_limit=decision_limit,
                seat_encoding_versions=seat_encodings,
            )
    except Exception as exc:
        raise _game_error(spec, "environment creation failed", cause=exc) from exc
    begin = time.perf_counter() if stats is not None else 0.0
    try:
        if teacher_mask is None:
            pending = env.reset(spec.seed)
        else:
            env.reset_fast(spec.seed)
            pending = None
    except Exception as exc:
        raise _game_error(spec, "environment reset failed", cause=exc) from exc
    if stats is not None:
        stats.reset_seconds += time.perf_counter() - begin
    return _RunningGame(spec, env, pending, trace, teacher_mask or 0)


@dataclass(slots=True)
class _SelectionBatch:
    games: list[_RunningGame]
    stats: _SelectionStats | None

    def call(self, fn: Callable, arg: object, sync: Callable[[], None] | None = None):
        try:
            if sync is not None:
                sync()
            begin = time.perf_counter() if self.stats is not None else 0.0
            result = fn(arg)
            if sync is not None:
                sync()
        except Exception as exc:
            first = self.games[0]
            raise first.error(
                f"selector {first.policy_id!r} failed for a batch of "
                f"{len(self.games)} decision(s)", exc
            ) from exc
        if self.stats is not None:
            self.stats.seconds += time.perf_counter() - begin
        return result

    def apply(self, values: object) -> None:
        if self.stats is not None:
            self.stats.rows += len(self.games)
            self.stats.batches += 1
        _apply_batch_choices(self.games, values, f"selector {self.games[0].policy_id!r}")


def _select_round(
    running: list[_RunningGame],
    registry: Mapping[str, Selector | NativeTeacher],
    batch_size: int,
    stats: _RunStats | None,
) -> None:
    groups: defaultdict[str, list[_RunningGame]] = defaultdict(list)
    for game in running:
        groups[game.policy_id].append(game)

    pipelines = {}
    for policy in groups:
        selector = registry[policy]
        submit = getattr(selector, "submit_select", None)
        finish = getattr(selector, "finish_select", None)
        if callable(submit) and callable(finish):
            pipelines[policy] = (submit, finish)

    pending: deque[tuple[_SelectionBatch, Callable, object]] = deque()
    try:
        for policy, group in groups.items():
            selector = registry[policy]
            assert not isinstance(selector, NativeTeacher)
            selection = stats.selections[policy] if stats is not None else None
            sync = (
                selector.synchronize
                if isinstance(selector, _SynchronizedSelector) else None
            )
            pipeline = pipelines.get(policy)
            if len(pipelines) == 1 and len(group) <= batch_size:
                pipeline = None
            for offset in range(0, len(group), batch_size):
                batch = _SelectionBatch(group[offset : offset + batch_size], selection)
                requests = tuple(game.request() for game in batch.games)
                if pipeline is not None:
                    submit, finish = pipeline
                    pending.append((batch, finish, batch.call(submit, requests)))
                else:
                    batch.apply(batch.call(selector.select, requests, sync))

        while pending:
            batch, finish, handle = pending.popleft()
            batch.apply(batch.call(finish, handle))
    finally:
        # Drain outstanding readbacks without replacing the original failure.
        for _, finish, handle in pending:
            with suppress(Exception):
                finish(handle)


def _query_teacher(
    game: _RunningGame, cache: TeacherCache | None, stats: _SelectionStats | None
) -> None:
    begin = time.perf_counter() if stats is not None else 0.0
    try:
        index = game.env.teacher_index(cache=cache)
    except Exception as exc:
        raise game.error("teacher query failed", exc) from exc
    if stats is not None:
        stats.seconds += time.perf_counter() - begin
        stats.queries += 1
    game.index = _require_index(game, index, "teacher")


def _apply_batch_choices(
    games: list[_RunningGame], values: object, source: str
) -> None:
    first = games[0]
    if not isinstance(values, (list, tuple)):
        try:
            if isinstance(values, (Mapping, AbstractSet)):
                raise TypeError("choices must be returned in request order")
            if iscoroutine(values):
                values.close()
                raise TypeError("selector must run synchronously")
            values = list(islice(values, len(games) + 1))
        except Exception as exc:
            raise first.error(
                f"{source} did not return an index sequence", exc
            ) from exc
    if len(values) != len(games):
        raise first.error(
            f"{source} returned {len(values)} indices for {len(games)} decisions"
        )
    for game, value in zip(games, values):
        if isinstance(value, Choice):
            game.metadata = value.metadata
            value = value.index
        if type(value) is int and 0 <= value < game.count:
            game.index = value
        else:
            game.index = _require_index(game, value, source)


def _require_index(game: _RunningGame, index: int, source: str) -> int:
    if type(index) is not int:
        from numpy import bool_

        try:
            torch = modules.get("torch")
            torch_bool = getattr(torch, "bool", None)
            if isinstance(index, (bool, bool_)) or (
                torch_bool is not None and getattr(index, "dtype", None) is torch_bool
            ):
                raise TypeError
            index = integer_index(index)
        except TypeError as exc:
            raise game.error(
                f"{source} returned a non-integer candidate index {index!r}"
            ) from exc
    if not 0 <= index < game.count:
        raise game.error(
            f"{source} returned candidate index {index} outside {game.count} candidates"
        )
    return index
