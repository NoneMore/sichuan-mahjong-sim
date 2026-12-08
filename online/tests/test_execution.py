"""Contract tests for policy-neutral game execution."""

from dataclasses import astuple, replace
from types import SimpleNamespace
from weakref import WeakSet

import numpy as np
import pytest
import torch
from mahjong_eval.execution import (
    Choice,
    ExecutionError,
    GameSpec,
    NativeTeacher,
    execute_games,
)
from test_scheduler import EnvLog, FakeTerminal, make_env_factory, script


class Selector:
    def __init__(self, select):
        self.select = select


def game(game_id, seed=0, policy="actor"):
    return GameSpec(game_id, seed, (policy,) * 4)


async def asynchronous_observer(event):
    pytest.fail("asynchronous observer was accepted")


@pytest.mark.parametrize(
    ("game_id", "seed", "seats"),
    [
        ("", 0, ("actor",) * 4),
        (1, 0, ("actor",) * 4),
        ("g", True, ("actor",) * 4),
        ("g", -1, ("actor",) * 4),
        ("g", 2**64, ("actor",) * 4),
        ("g", 0, "abcd"),
        ("g", 0, ("actor",) * 3),
        ("g", 0, ("actor", "actor", "actor", None)),
    ],
)
def test_invalid_game_spec(game_id, seed, seats):
    with pytest.raises(ExecutionError):
        GameSpec(game_id, seed, seats)


@pytest.mark.parametrize(
    "change",
    [
        {"specs": []},
        {"specs": [object()]},
        {"specs": [game("same"), game("same", 1)]},
        {"specs": [game("g", policy="unknown")]},
        {"policies": [("actor", NativeTeacher())]},
        {"policies": {"actor": object()}},
        {"policies": {"actor": Selector(asynchronous_observer)}},
        {"policies": {"actor": NativeTeacher(), "": NativeTeacher()}},
        {"batch_size": 0},
        {"concurrent_games": True},
        {"decision_limit": -1},
        {"decision_limit": 2**64},
        {"on_decision": False},
        {"on_selector_decision": False},
        {"on_terminal": True},
        {"on_decision": asynchronous_observer},
        {"on_selector_decision": asynchronous_observer},
        {"on_decision": lambda _: None, "on_selector_decision": lambda _: None},
        {"env_factory": True},
        {"trace": 1},
        {"diagnostics": "yes"},
        {"schedule": "other"},
        {"schedule": None},
        {"schedule": ["lockstep"]},
    ],
)
def test_validation_precedes_handle_creation(change):
    log = EnvLog()
    args = {
        "specs": [game("g")],
        "policies": {"actor": Selector(lambda _: [0])},
        "env_factory": make_env_factory(log, []),
    }
    with pytest.raises(ExecutionError):
        execute_games(**(args | change))
    assert log.envs == 0


def test_fast_forward_refill_and_two_pass_neural_round():
    log = EnvLog()
    scripts = [
        script(0, [(1, 0, 1), (1, 1, 3)]),  # terminal during initial refill
        script(1, [(0, 0, 1), (0, 2, 3), (0, 3, 1)]),
        script(2, [(1, 1, 2), (2, 2, 2)]),
        script(3, [(0, 2, 2), (1, 3, 2)]),
        script(4, [(0, 2, 2)]),
        script(5, [(0, 2, 1)]),
    ]
    plan = [GameSpec(str(seed), seed, ("A", "T", "B", "A")) for seed in range(6)]

    def select(policy):
        def choose(requests):
            log.events.append((policy, tuple(req.seed for req in requests)))
            return [Choice(1, policy) for _ in requests]

        return Selector(choose)

    def accepted(event):
        request = event.request
        assert log.steps[-1] == (request.seed, request.decision.index, event.index)
        assert event.metadata == (
            None if event.forced or request.policy_id == "T" else request.policy_id
        )
        log.events.append(("accept", request.seed, request.decision.index))

    cache = object()
    result = execute_games(
        plan,
        policies={"A": select("A"), "B": select("B"), "T": NativeTeacher()},
        teacher_cache=cache,
        concurrent_games=4,
        batch_size=2,
        schedule="fast_forward",
        trace=True,
        diagnostics=True,
        env_factory=make_env_factory(log, scripts),
        on_decision=accepted,
        on_terminal=lambda game: log.events.append(("notify", game.seed)),
    )
    assert [e for e in log.events if e[0] != "terminal"] == [
        ("reset", 0),
        ("accept", 0, 0),
        ("accept", 0, 1),
        ("notify", 0),
        ("reset", 1),
        ("accept", 1, 0),
        ("reset", 2),
        ("accept", 2, 0),
        ("reset", 3),
        ("reset", 4),
        ("A", (1, 3)),
        ("A", (4,)),
        ("B", (2,)),
        ("accept", 1, 1),
        ("accept", 2, 1),
        ("notify", 2),
        ("accept", 3, 0),
        ("accept", 4, 0),
        ("notify", 4),
        ("accept", 1, 2),
        ("notify", 1),
        ("accept", 3, 1),
        ("notify", 3),
        ("reset", 5),
        ("accept", 5, 0),
        ("notify", 5),
    ]
    assert log.max_active == 4
    assert log.cache_ids == [id(cache)] * 3
    assert [game.seed for game in result.games] == list(range(6))
    for game, item in zip(result.games, scripts, strict=True):
        expected = [
            (
                i + 1,
                (1 << 32) | (i + 1),
                seat,
                stage,
                count,
                game.seat_policies[seat],
                count == 1,
                0 if count == 1 else count - 1 if seat == 1 else 1,
            )
            for i, (seat, stage, count) in enumerate(item.decisions)
        ]
        assert [astuple(row) for row in game.trace] == expected
    stats = result.diagnostics
    assert (stats.env_resets, stats.env_steps) == (6, 11)
    for policy, rows, batches, queries, accepted_seats, forced in (
        ("A", 3, 2, 0, (6, 0, 0, 0), (3, 0, 0, 0)),
        ("B", 1, 1, 0, (0, 0, 1, 0), (0, 0, 0, 0)),
        ("T", 0, 0, 3, (0, 4, 0, 0), (0, 1, 0, 0)),
    ):
        policy_stats = stats.policies[policy]
        assert astuple(policy_stats)[:-1] == (
            accepted_seats,
            forced,
            rows,
            batches,
            queries,
        )


@pytest.mark.parametrize("count", [1, 2])
def test_fast_forward_completes_plan_without_selector(count):
    log = EnvLog()
    policy = "T" if count > 1 else "ordinary"
    plan = [game("second-id", 2, policy), game("first-id", 1, policy)]
    result = execute_games(
        plan,
        policies={
            "T": NativeTeacher(),
            "ordinary": Selector(lambda _: pytest.fail("selector called")),
        },
        concurrent_games=2,
        schedule="fast_forward",
        diagnostics=True,
        teacher_cache=object(),
        env_factory=make_env_factory(
            log, [script(seed, [(0, 0, count)] * 2) for seed in (1, 2)]
        ),
    )
    assert [item.game_id for item in result.games] == [item.game_id for item in plan]
    assert log.max_active == 1
    assert result.diagnostics.policies["T"].teacher_queries == (4 if count > 1 else 0)
    assert result.diagnostics.policies["ordinary"].selector_batches == 0


@pytest.mark.parametrize("second", [(0, 2, 1), (0, 2, 2), (1, 2, 2)])
def test_fast_forward_checks_limit_before_selection(second):
    log = EnvLog()
    plan = [
        game("valid", 0, "A"),
        GameSpec("limited", 1, ("A", "T", "A", "A")),
        game("not-started", 2, "A"),
    ]
    with pytest.raises(
        ExecutionError, match=r"decision limit 1.*game 'limited'.*seed 1.*seat"
    ):
        execute_games(
            plan,
            policies={
                "T": NativeTeacher(),
                "A": Selector(lambda _: pytest.fail("selector called")),
            },
            schedule="fast_forward",
            concurrent_games=3,
            decision_limit=1,
            teacher_cache=object(),
            env_factory=make_env_factory(
                log,
                [
                    script(0, [(0, 2, 2)]),
                    script(1, [(0, 0, 1), second]),
                    script(2, [(0, 0, 1)]),
                ],
            ),
        )
    assert log.envs == 2
    assert log.steps == [(1, 0, 0)]
    assert not log.cache_ids


def test_fast_forward_prevalidates_all_neural_chunks_before_stepping():
    log = EnvLog()
    plan = [game("first", 0), game("invalid", 1)]
    with pytest.raises(
        ExecutionError, match=r"outside.*game 'invalid'.*seed 1.*policy 'actor'"
    ):
        execute_games(
            plan,
            policies={"actor": Selector(lambda requests: [requests[0].seed + 1])},
            schedule="fast_forward",
            batch_size=1,
            concurrent_games=2,
            env_factory=make_env_factory(
                log, [script(seed, [(0, 0, 1), (0, 2, 2)]) for seed in (0, 1)]
            ),
        )
    assert log.steps == [(0, 0, 0), (1, 0, 0)]


@pytest.mark.parametrize("failure", ["step", "observer"])
def test_fast_forward_fails_contextually_without_refill_or_terminal(failure):
    log = EnvLog()
    item = script(1, [(0, 0, 1), (0, 1, 1)])
    if failure == "step":
        item.fail_on_step = 0

    def observe(_):
        raise ValueError("observer failed")

    with pytest.raises(
        ExecutionError,
        match=r"(step|callback) failed.*game 'bad'.*seed 1.*stage 0.*candidates 1",
    ) as exc:
        execute_games(
            [game("bad", 1), game("not-started", 2)],
            policies={"actor": Selector(lambda _: pytest.fail("selector called"))},
            schedule="fast_forward",
            env_factory=make_env_factory(log, [item]),
            on_decision=observe,
            on_terminal=lambda _: pytest.fail("terminal callback called"),
        )
    assert exc.value.game_id == "bad"
    assert log.envs == 1
    assert log.steps == ([(1, 0, 0)] if failure == "observer" else [])


def test_group_order_chunking_refill_routing_and_observers():
    log = EnvLog()
    scripted = [
        script(0, [(0, 0, 1), (1, 2, 2)]),
        script(1, [(2, 0, 3)]),
        script(2, [(0, 0, 1)]),
        script(3, [(3, 0, 3)]),
        script(4, [(3, 0, 2)]),
        script(5, [(1, 0, 3)]),
        script(6, [(2, 0, 1)]),
    ]
    plan = [
        GameSpec("head", 0, ("A", "B", "B", "A")),
        game("b", 1, "B"),
        game("first-T", 2, "T"),
        game("other-teacher", 3, "U"),
        game("later-T", 4, "T"),
        game("a1", 5, "A"),
        game("a2", 5, "A"),
        game("refill", 6, "A"),
    ]
    base_factory = make_env_factory(log, scripted)

    def factory(*, decision_limit):
        env = base_factory(decision_limit=decision_limit)
        teacher_index = env.teacher_index

        def teacher(*, cache):
            log.events.append(("teacher", env.seed))
            return teacher_index(cache=cache)

        env.teacher_index = teacher
        return env

    observed = []
    metadata = {}

    def select(policy):
        def choose(requests):
            ids = tuple(request.game_id for request in requests)
            log.events.append((policy, ids))
            assert all(req.policy_id == policy for req in requests)
            assert all(req.decision.candidate_count > 1 for req in requests)
            assert all(not hasattr(req, "env") for req in requests)
            choices = []
            for req in requests:
                key = (req.game_id, req.decision.decision_id)
                metadata[key] = object()
                index = np.array(2 if req.game_id == "a2" else 0)
                choices.append(Choice(index, metadata[key]))
            return choices

        return Selector(choose)

    def observe(event):
        assert log.steps[-1] == (
            event.request.seed,
            event.request.decision.index,
            event.index,
        )
        observed.append(event)
        log.events.append(("accepted", event.request.game_id))

    cache = object()
    result = execute_games(
        plan,
        policies={
            "T": NativeTeacher(),
            "U": NativeTeacher(),
            "A": select("A"),
            "B": select("B"),
        },
        teacher_cache=cache,
        env_factory=factory,
        batch_size=2,
        concurrent_games=7,
        decision_limit=2,
        diagnostics=True,
        trace=True,
        on_decision=observe,
        on_terminal=lambda result: log.events.append(("notified", result.game_id)),
    )

    selection = [event for event in log.events if event[0] in ("teacher", "A", "B")]
    assert selection == [
        ("teacher", 4),
        ("teacher", 3),
        ("A", ("a1",)),
        ("A", ("a2",)),
        ("B", ("b",)),
        ("B", ("head",)),
    ]
    assert log.max_active == 7
    assert log.cache_ids == [id(cache), id(cache)]
    assert log.steps[:7] == [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
        (3, 0, 2),
        (4, 0, 1),
        (5, 0, 0),
        (5, 0, 2),
    ]
    assert result.games[5].trace[0].decision_id == result.games[6].trace[0].decision_id
    assert [item.game_id for item in result.games] == [item.game_id for item in plan]
    complete = [item for event, item in log.events if event == "notified"]
    assert complete == [
        "b",
        "first-T",
        "other-teacher",
        "later-T",
        "a1",
        "a2",
        "head",
        "refill",
    ]
    assert log.events.index(("notified", "a2")) < log.events.index(("reset", 6))
    for game_id in complete:
        notify = log.events.index(("notified", game_id))
        assert log.events[notify - 1] == ("accepted", game_id)
    for event in observed:
        request = event.request
        if event.forced:
            assert event.index == 0 and event.metadata is None
        else:
            assert event.metadata is metadata.get(
                (request.game_id, request.decision.decision_id)
            )
    assert result.games[0].decisions_by_seat == (1, 1, 0, 0)
    assert result.games[0].forced_by_seat == (1, 0, 0, 0)

    diag = result.diagnostics
    assert diag.env_resets == 8 and diag.env_steps == 9
    assert diag.policies["A"].accepted_by_seat == (1, 2, 1, 0)
    assert diag.policies["A"].forced_by_seat == (1, 0, 1, 0)
    assert diag.policies["A"].selector_rows == 2
    assert diag.policies["A"].selector_batches == 2
    assert diag.policies["T"].selector_rows == diag.policies["T"].selector_batches == 0
    assert diag.policies["T"].teacher_queries == diag.policies["U"].teacher_queries == 1


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([], "returned 0 indices"),
        ([0, 0], "returned 2 indices"),
        ([True], "non-integer"),
        ([np.bool_(False)], "non-integer"),
        (torch.tensor([True]), "non-integer"),
        ([Choice(1.0)], "non-integer"),
        ([Choice(-1)], "outside 2 candidates"),
        ([2], "outside 2 candidates"),
        (None, "did not return an index sequence"),
        ({0: Choice(1)}, "choices must be returned in request order"),
        ({0}, "choices must be returned in request order"),
    ],
)
def test_invalid_choice_prevents_the_entire_round_from_stepping(values, message):
    log = EnvLog()
    selector_calls = []
    specs = [
        game("teacher", 0, "T"),
        game("valid", 1, "A"),
        game("invalid", 1, "B"),
        game("waiting", 1, "A"),
    ]
    policies = {
        "T": NativeTeacher(),
        "A": Selector(lambda _: selector_calls.append("A") or [0]),
        "B": Selector(lambda _: selector_calls.append("B") or values),
    }
    with pytest.raises(ExecutionError, match=message) as error:
        execute_games(
            specs,
            policies=policies,
            teacher_cache=object(),
            decision_limit=2,
            env_factory=make_env_factory(
                log, [script(seed, [(0, 0, 2)]) for seed in (0, 1)]
            ),
            concurrent_games=3,
            on_decision=lambda _: pytest.fail("unexpected decision"),
            on_terminal=lambda _: pytest.fail("unexpected terminal"),
        )
    assert error.value.game_id == "invalid"
    assert "seed 1" in str(error.value) and "policy 'B'" in str(error.value)
    assert log.steps == [] and log.envs == 3
    assert log.cache_ids and selector_calls == ["A", "B"]


@pytest.mark.parametrize(
    ("change", "message", "schedule"),
    [
        ({"seed": 7}, "terminal seed", "lockstep"),
        ({"decisions": 2}, "terminal decision count", "lockstep"),
        ({"scores": (1, 0, 0, 0)}, "sum to zero", "fast_forward"),
        ({"scores": (False, 0, 0, 0)}, "must be an integer", "lockstep"),
        ({"winners": (True, False, False)}, "four seat flags", "lockstep"),
        ({"winners": (0, 0, 0, 0)}, "four seat flags", "lockstep"),
        ({"end_reason": "three_winners"}, "exactly three winners", "lockstep"),
        (
            {"winners": (True, True, True, False)},
            "fewer than three winners",
            "lockstep",
        ),
    ],
)
def test_invalid_terminal_is_never_published(change, message, schedule):
    log = EnvLog()
    observed = []
    base_factory = make_env_factory(log, [script(0, [(0, 0, 1)])])

    def factory(*, decision_limit):
        env = base_factory(decision_limit=decision_limit)
        step = env.step

        def bad_terminal(*args):
            terminal = step(*args)
            assert isinstance(terminal, FakeTerminal)
            vars(terminal).update(change)
            return terminal

        env.step = bad_terminal
        return env

    with pytest.raises(ExecutionError, match=message):
        execute_games(
            [game("g"), game("waiting")],
            policies={"actor": NativeTeacher()},
            env_factory=factory,
            decision_limit=1,
            teacher_cache=object(),
            on_decision=observed.append,
            on_terminal=lambda _: pytest.fail("invalid terminal"),
            concurrent_games=1,
            schedule=schedule,
        )
    assert len(observed) == 1 and log.envs == 1


@pytest.mark.parametrize("failure", ["observer", "step", "terminal", "deferred"])
def test_failures_stop_immediately_without_fabricating_completion(failure):
    log = EnvLog()
    broken = script(0, [(0, 0, 1)])
    if failure == "step":
        broken = replace(broken, fail_on_step=0)
    observed = []
    terminals = []

    def observe(event):
        observed.append(event)
        if failure == "observer":
            raise OSError("decision observer failed")

    def finish(result):
        terminals.append(result)
        if failure == "terminal":
            raise OSError("terminal observer failed")
        if failure == "deferred":
            return asynchronous_observer(result)

    with pytest.raises(ExecutionError, match="failed|failure") as error:
        execute_games(
            [game("broken"), game("active", 1), game("waiting")],
            policies={"actor": Selector(lambda _: pytest.fail("forced selection"))},
            env_factory=make_env_factory(log, [broken, script(1, [(0, 0, 1)])]),
            concurrent_games=2,
            decision_limit=1,
            on_decision=observe,
            on_terminal=finish,
        )
    assert error.value.game_id == "broken"
    assert len(observed) == (0 if failure == "step" else 1)
    assert len(terminals) == (1 if failure in ("terminal", "deferred") else 0)
    assert len(log.steps) == len(observed) and log.envs == 2


@pytest.mark.parametrize(
    ("schedule", "count"), [("lockstep", 2), ("fast_forward", 2), ("fast_forward", 1)]
)
def test_refill_releases_finished_handles_and_does_not_retain_metadata(schedule, count):
    handles = WeakSet()
    metadata = WeakSet()

    class Env:
        def __init__(self, *, decision_limit):
            assert len(handles) == 0
            handles.add(self)

        def reset(self, seed):
            self.seed = seed
            return SimpleNamespace(
                actor_seat=0, stage=0, decision_id=1, candidate_count=count
            )

        def step(self, decision_id, index):
            assert decision_id == 1 and index == 0
            return FakeTerminal(seed=self.seed, decisions=1)

    class Metadata:
        pass

    def select(requests):
        item = Metadata()
        metadata.add(item)
        return [Choice(0, item)]

    result = execute_games(
        [game("before"), game("after")],
        policies={"actor": Selector(select)},
        env_factory=Env,
        decision_limit=1,
        concurrent_games=1,
        schedule=schedule,
    )
    assert len(result.games) == 2
    assert not handles and not metadata


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("create", "environment creation failed"),
        ("reset", "environment reset failed"),
        ("teacher", "teacher query failed"),
    ],
)
def test_handle_failures_include_context_and_stop_before_stepping(operation, message):
    log = EnvLog()
    base_factory = make_env_factory(log, [script(0, [(0, 0, 2)])])

    def fail(*args, **kwargs):
        raise OSError("native failure")

    def factory(*, decision_limit):
        if operation == "create":
            fail()
        env = base_factory(decision_limit=decision_limit)
        if operation == "reset":
            env.reset = fail
        else:
            env.teacher_index = fail
        return env

    with pytest.raises(ExecutionError, match=message) as error:
        execute_games(
            [game("failed"), game("waiting")],
            policies={"actor": NativeTeacher()},
            teacher_cache=object(),
            decision_limit=1,
            env_factory=factory,
            concurrent_games=1,
        )
    assert error.value.game_id == "failed"
    assert "seed 0" in str(error.value) and "OSError: native failure" in str(
        error.value
    )
    assert log.steps == [] and log.envs <= 1
