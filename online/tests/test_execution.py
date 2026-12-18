"""Contract tests for policy-neutral game execution."""

from dataclasses import astuple, replace
from types import SimpleNamespace
from weakref import WeakSet

import numpy as np
import pytest
import torch
from mahjong_eval import encoding_v2_contract
from mahjong_eval.execution import (
    Choice,
    ExecutionError,
    GameSpec,
    NativeTeacher,
    execute_games,
)
from _fake_env import EnvLog, FakeTerminal, make_env_factory, script


class Selector:
    def __init__(self, select):
        self.select = select


def game(game_id, seed=0, policy="actor"):
    return GameSpec(game_id, seed, (policy,) * 4)


def test_training_observer_only_receives_pre_action_state_for_its_selector():
    observed = []
    public = []
    tensors = encoding_v2_contract()["tensors"]
    concealed = tensors["players"]["fields"].index("concealed_count")
    own_hand = tensors["tiles"]["fields"].index("own_hand_count")
    given = tensors["global_features"]["fields"].index("own_exchange_given_0")

    class PublicSelector:
        encoding_version = 2
        requires_training_hidden = True  # A selector cannot opt itself in.

        def select(self, requests):
            for request in requests:
                assert not hasattr(request, "training_hidden")
                assert not hasattr(request.decision, "training_hidden")
            return [0] * len(requests)

    def capture(event, hidden):
        decision = event.request.decision
        assert not event.forced and event.request.policy_id == "A"
        observed.append((decision.decision_id, hidden.exchange_complete))
        np.testing.assert_array_equal(hidden.hand_counts[0], decision.tiles[:, own_hand])
        np.testing.assert_array_equal(
            hidden.hand_counts.sum(axis=1), decision.players[:, concealed]
        )
        if hidden.exchange_complete:
            np.testing.assert_array_equal(
                hidden.exchanges[0], decision.global_features[given : given + 3]
            )
        else:
            assert (hidden.exchanges == 27).all()
        # Even a mutated snapshot must not affect subsequent decisions.
        hidden.hand_counts[:] = 255

    execute_games(
        [GameSpec("hidden", 7, ("A", "B", "A", "B"))],
        policies={"A": PublicSelector(), "B": PublicSelector()},
        training_observers={"A": capture},
        on_decision=public.append,
    )
    assert any(event.forced for event in public)
    assert {complete for _, complete in observed} == {False, True}
    assert [decision_id for decision_id, _ in observed] == [
        event.request.decision.decision_id
        for event in public
        if not event.forced and event.request.policy_id == "A"
    ]


def test_belief_observer_receives_pre_action_targets_isolated_from_selector():
    observed_hidden = {}
    observed_belief = []
    public = []
    tensors = encoding_v2_contract()["tensors"]
    concealed = tensors["players"]["fields"].index("concealed_count")
    has_won = tensors["players"]["fields"].index("has_won")

    class PublicSelector:
        encoding_version = 2

        def select(self, requests):
            for request in requests:
                assert not hasattr(request, "belief_targets")
                assert not hasattr(request.decision, "belief_targets")
                assert not hasattr(request.decision, "training_belief_targets")
            return [0] * len(requests)

    def capture_hidden(event, hidden):
        observed_hidden[event.request.decision.decision_id] = hidden.hand_counts.copy()

    def capture_belief(event, belief):
        decision = event.request.decision
        assert not event.forced and event.request.policy_id == "A"
        observed_belief.append((decision.decision_id, decision.stage, belief.deal_in_danger_valid))
        np.testing.assert_array_equal(
            belief.opponent_hand_counts,
            observed_hidden[decision.decision_id][1:],
        )
        np.testing.assert_array_equal(
            belief.opponent_hand_counts.sum(axis=1),
            decision.players[1:, concealed],
        )
        np.testing.assert_array_equal(
            belief.opponent_active_mask,
            decision.players[1:, has_won] == 0,
        )
        assert belief.deal_in_danger_valid == (decision.stage == 2)
        # Mutating returned snapshot buffers must not affect subsequent decisions.
        belief.opponent_hand_counts[:] = 255
        belief.tile_deal_in_count[:] = 99

    execute_games(
        [GameSpec("belief", 7, ("A", "B", "A", "B"))],
        policies={"A": PublicSelector(), "B": PublicSelector()},
        training_observers={"A": capture_hidden},
        belief_observers={"A": capture_belief},
        on_decision=public.append,
    )
    assert [decision_id for decision_id, _, _ in observed_belief] == [
        event.request.decision.decision_id
        for event in public
        if not event.forced and event.request.policy_id == "A"
    ]
    assert {valid for _, _, valid in observed_belief} == {False, True}

    with pytest.raises(ExecutionError, match="belief observer"):
        execute_games(
            [GameSpec("bad-belief", 0, ("T", "T", "T", "T"))],
            policies={"T": NativeTeacher()},
            belief_observers={"T": capture_belief},
        )
    with pytest.raises(ExecutionError, match="belief observer"):
        execute_games(
            [GameSpec("bad-async", 0, ("A", "A", "A", "A"))],
            policies={"A": PublicSelector()},
            belief_observers={"A": asynchronous_observer},
        )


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
            env_factory=make_env_factory(log, [item]),
            on_decision=observe,
            on_terminal=lambda _: pytest.fail("terminal callback called"),
        )
    assert exc.value.game_id == "bad"
    assert log.envs == 1
    assert log.steps == ([(1, 0, 0)] if failure == "observer" else [])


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
        game("valid", 1, "A"),
        game("invalid", 1, "B"),
        game("waiting", 1, "A"),
    ]
    policies = {
        "A": Selector(lambda _: selector_calls.append("A") or [0]),
        "B": Selector(lambda _: selector_calls.append("B") or values),
    }
    with pytest.raises(ExecutionError, match=message) as error:
        execute_games(
            specs,
            policies=policies,
            decision_limit=2,
            env_factory=make_env_factory(log, [script(1, [(0, 0, 2)])]),
            concurrent_games=2,
            on_decision=lambda _: pytest.fail("unexpected decision"),
            on_terminal=lambda _: pytest.fail("unexpected terminal"),
        )
    assert error.value.game_id == "invalid"
    assert "seed 1" in str(error.value) and "policy 'B'" in str(error.value)
    assert log.steps == [] and log.envs == 2
    assert selector_calls == ["A", "B"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": 7}, "terminal seed"),
        ({"decisions": 2}, "terminal decision count"),
        ({"scores": (1, 0, 0, 0)}, "sum to zero"),
        ({"scores": (False, 0, 0, 0)}, "must be an integer"),
        ({"winners": (True, False, False)}, "four seat flags"),
        ({"winners": (0, 0, 0, 0)}, "four seat flags"),
        ({"end_reason": "three_winners"}, "exactly three winners"),
        ({"winners": (True, True, True, False)}, "fewer than three winners"),
    ],
)
def test_invalid_terminal_is_never_published(change, message):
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
    assert len(log.steps) == len(observed) and log.envs == 1


@pytest.mark.parametrize("count", [1, 2])
def test_refill_releases_finished_handles_and_does_not_retain_metadata(count):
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


@pytest.mark.parametrize("failure", [None, "submit", "finish", "invalid"])
def test_pipelined_round_finishes_each_submission_before_stepping(failure):
    events = []

    class PipelinedSelector:
        def select(self, requests):
            pytest.fail("expected pipelined selection")

        def submit_select(self, requests):
            policy = requests[0].policy_id
            events.append(("submit", policy))
            if failure == "submit" and policy == "B":
                raise RuntimeError("submit boom")
            return policy

        def finish_select(self, policy):
            events.append(("finish", policy))
            if failure == "finish" and policy == "A":
                raise RuntimeError("finish boom")
            if failure == "invalid" and policy == "A":
                return []
            return [0]

    log = EnvLog()
    specs = [GameSpec("g0", 0, ("A",) * 4), GameSpec("g1", 1, ("B",) * 4)]
    scripts = [script(0, [(0, 0, 2)]), script(1, [(0, 0, 2)])]

    def run():
        return execute_games(
            specs,
            policies={"A": PipelinedSelector(), "B": PipelinedSelector()},
            env_factory=make_env_factory(log, scripts),
            concurrent_games=2,
            diagnostics=True,
        )

    if failure:
        message = "returned 0 indices" if failure == "invalid" else f"{failure} boom"
        with pytest.raises(ExecutionError, match=message):
            run()
        assert not log.steps
    else:
        diagnostics = run().diagnostics
        assert diagnostics.policies["A"].selector_batches == 1
        assert diagnostics.policies["B"].selector_rows == 1
    expected = [("submit", "A"), ("submit", "B"), ("finish", "A")]
    if failure != "submit":
        expected.append(("finish", "B"))
    assert events == expected
