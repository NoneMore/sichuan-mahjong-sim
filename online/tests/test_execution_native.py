"""Exercise neutral policy assignments on the real native environment."""

import mahjong_eval
import numpy as np
import pytest
import torch
from _checkpoint_fixtures import build_checkpoint
from mahjong_bc.constants import ROLE_POLICY
from mahjong_eval.execution import (
    Choice,
    ExecutionError,
    GameSpec,
    NativeTeacher,
    execute_games,
)
from mahjong_eval.inference import FrozenPolicy, SamplingSelector
from test_environment import TRACE_FIXTURE, load_fixture, visible_winner
from test_scheduler import EnvLog, make_env_factory, script


@pytest.fixture(scope="module")
def policies(tmp_path_factory):
    target = tmp_path_factory.mktemp("execution-policies")
    return {
        name: FrozenPolicy(
            build_checkpoint(
                target / f"{name}.pt",
                role=ROLE_POLICY,
                hidden=4,
                model_seed=seed,
            ).path
        )
        for name, seed in (("A", 5), ("B", 7))
    }


def action_wire(row):
    """Decode the selected Encoding v1 candidate as a native wire action."""
    kind = int(row[:9].argmax())
    if kind == 1:
        return [kind, int(row[36:39].argmax())]
    if kind in (0, 2, 5, 6):
        tiles = np.repeat(np.arange(27), (row[9:36] * 4).astype(int))
        return [kind, *tiles.tolist()]
    return [kind]


def test_native_lineups_and_teacher_replay(policies):
    selections = (
        ("A", "T", "T", "A"),
        ("A",) * 4,
        ("T",) * 4,
        ("A", "B", "A", "B"),
    )
    specs = [GameSpec(str(index), 0, seats) for index, seats in enumerate(selections)]
    observed = []

    result = execute_games(
        specs,
        policies=policies | {"T": NativeTeacher()},
        diagnostics=True,
        trace=True,
        on_decision=observed.append,
        batch_size=2,
        concurrent_games=3,
    )
    assert [item.seat_policies for item in result.games] == list(selections)
    assert all(
        sum(item.scores) == 0 and item.decisions == len(item.trace)
        for item in result.games
    )
    assert result.diagnostics.policies["A"].selector_rows > 0
    assert result.diagnostics.policies["B"].selector_rows > 0
    assert result.diagnostics.policies["T"].teacher_queries > 0

    all_teacher = result.games[2]
    expected = mahjong_eval.native_teacher_replay(
        0, cache=mahjong_eval.TeacherCache(budget_bytes=0)
    )
    assert all_teacher.scores == expected["scores"]
    assert all_teacher.end_reason == expected["end_reason"]
    assert all_teacher.winners == tuple(
        i for i, won in enumerate(expected["winners"]) if won
    )
    teacher_actions = [
        event for event in observed if event.request.game_id == all_teacher.game_id
    ]
    assert len(teacher_actions) == expected["decisions"]
    for event, replay in zip(teacher_actions, expected["trace"]):
        decision = event.request.decision
        assert decision.decision_id == replay["decision_id"]
        assert event.request.seat == replay["actor_seat"]
        assert decision.stage == replay["stage"]
        assert event.index == replay["teacher_index"]
        assert (
            action_wire(decision.candidate_features[event.index])
            == replay["action"]["wire"]
        )

    # Snapshots retained by the caller still own their arrays after refill and return.
    first, second = teacher_actions[:2]
    assert first.request.decision.state.flags.owndata
    assert first.request.decision.candidate_features.flags.owndata
    assert not np.shares_memory(
        first.request.decision.state, second.request.decision.state
    )


def test_native_early_hu_continues_to_final_settlement():
    fixture = load_fixture(TRACE_FIXTURE)
    decisions = fixture["decisions"]
    seen = []

    class ScriptedPolicy:
        def select(self, requests):
            choices = []
            for request in requests:
                assert request.game_id == "script"
                turn = request.decision.decision_id - decisions[0]["decision_id"]
                choices.append(Choice(decisions[turn]["chosen_index"], decisions[turn]))
            return choices

    def observe(event):
        assert event.request.decision.decision_id == decisions[len(seen)]["decision_id"]
        assert event.index == decisions[len(seen)]["chosen_index"]
        if event.forced:
            assert event.metadata is None
        else:
            assert event.metadata is decisions[len(seen)]
        seen.append(visible_winner(event.request.decision.state))

    result = execute_games(
        [GameSpec("script", fixture["seed"], ("scripted",) * 4)],
        policies={"scripted": ScriptedPolicy()},
        decision_limit=len(decisions),
        on_decision=observe,
        on_terminal=lambda _: seen.append("terminal"),
    )
    assert seen.index(True) < len(decisions) - 1
    assert len(seen) == len(decisions) + 1 and seen[-1] == "terminal"
    game = result.games[0]
    terminal = fixture["terminal"]
    assert game.scores == tuple(terminal["scores"])
    assert game.winners == tuple(i for i, won in enumerate(terminal["winners"]) if won)
    assert game.end_reason == terminal["end_reason"]
    assert game.decisions == len(decisions)
    assert game.trace is None and result.diagnostics is None


def test_native_sampling_replays_at_fixed_configuration(policies):
    spec = [GameSpec(str(index), index, ("sampled",) * 4) for index in range(3)]
    generator = torch.Generator().manual_seed(10)
    original = generator.get_state()
    selector = SamplingSelector(policies["A"], generator=generator)

    def play():
        return execute_games(
            spec,
            policies={"sampled": selector},
            batch_size=2,
            concurrent_games=3,
            trace=True,
        )

    first = play()
    after = generator.get_state()
    assert not torch.equal(original, after)
    generator.set_state(original)
    assert play() == first
    assert torch.equal(generator.get_state(), after)


def test_forced_kernel_choices_leave_sampling_generator_untouched(policies):
    generator = torch.Generator().manual_seed(10)
    original = generator.get_state()
    selector = SamplingSelector(policies["A"], generator=generator)
    log = EnvLog()
    result = execute_games(
        [GameSpec("forced", 0, ("sampled",) * 4)],
        policies={"sampled": selector},
        env_factory=make_env_factory(log, [script(0, [(0, 0, 1), (3, 1, 1)])]),
        decision_limit=2,
        diagnostics=True,
    )
    assert torch.equal(generator.get_state(), original)
    assert result.games[0].forced_by_seat == (1, 0, 0, 1)
    assert result.diagnostics.policies["sampled"].selector_batches == 0


def test_native_limit_stops_before_another_selection():
    events = []
    selected = []

    class FirstCandidate:
        def select(self, requests):
            selected.extend(requests)
            return [0] * len(requests)

    with pytest.raises(ExecutionError, match="decision limit 1"):
        execute_games(
            [GameSpec("limited", 0, ("first",) * 4)],
            policies={"first": FirstCandidate()},
            decision_limit=1,
            on_decision=events.append,
            on_terminal=lambda _: pytest.fail("unexpected terminal"),
        )
    assert len(events) == 1
    assert selected == [events[0].request]


def test_native_fast_forward_matches_slow_fast_forward_exactly(policies):
    lineups = (
        ("A", "A", "A", "A"),
        ("A", "B", "A", "B"),
        ("A", "T", "T", "A"),
        ("T", "A", "A", "T"),
        ("T", "T", "T", "T"),
    )
    specs = [
        GameSpec(f"g-{index}", seed, seats)
        for index, (seed, seats) in enumerate(
            [(seed, lineups[seed % len(lineups)]) for seed in range(10)]
        )
    ]

    def run_mode(native_fast: bool):
        gen_a = torch.Generator().manual_seed(1234)
        gen_b = torch.Generator().manual_seed(5678)
        batches: list[tuple[str, tuple[tuple[str, int, int, int], ...]]] = []

        class RecordingSelector:
            def __init__(self, name: str, inner):
                self.name = name
                self.inner = inner

            def select(self, requests):
                batches.append(
                    (
                        self.name,
                        tuple(
                            (
                                req.game_id,
                                req.seat,
                                req.decision.decision_id,
                                req.decision.candidate_count,
                            )
                            for req in requests
                        ),
                    )
                )
                indices = self.inner.select(requests)
                return [
                    Choice(
                        idx,
                        (
                            req.game_id,
                            req.seat,
                            req.decision.decision_id,
                            int(idx),
                        ),
                    )
                    for req, idx in zip(requests, indices, strict=True)
                ]

        cache = mahjong_eval.TeacherCache(budget_bytes=27_787_264)
        selector_events = []
        terminal_order = []

        def record_selector(event):
            if event.forced or event.request.policy_id == "T":
                return
            decision = event.request.decision
            assert decision.state.flags["OWNDATA"]
            assert decision.state.base is None
            assert decision.candidate_features.flags["OWNDATA"]
            assert decision.candidate_features.base is None
            selector_events.append(
                (
                    event.request.game_id,
                    event.request.seat,
                    event.request.policy_id,
                    decision.decision_id,
                    decision.stage,
                    decision.candidate_count,
                    event.index,
                    event.metadata,
                    decision.state.view(np.uint32).copy(),
                    decision.candidate_features.view(np.uint32).copy(),
                )
            )

        kwargs = {
            "policies": {
                "A": RecordingSelector(
                    "A", SamplingSelector(policies["A"], generator=gen_a)
                ),
                "B": RecordingSelector(
                    "B", SamplingSelector(policies["B"], generator=gen_b)
                ),
                "T": NativeTeacher(),
            },
            "teacher_cache": cache,
            "batch_size": 4,
            "concurrent_games": 5,
            "schedule": "fast_forward",
            "diagnostics": True,
            "on_terminal": lambda game: terminal_order.append(game.game_id),
        }
        if native_fast:
            kwargs["on_selector_decision"] = record_selector
        else:
            kwargs["on_decision"] = record_selector

        result = execute_games(specs, **kwargs)
        return (
            result,
            batches,
            selector_events,
            terminal_order,
            cache.status(),
            gen_a.get_state(),
            gen_b.get_state(),
        )

    slow, slow_batches, slow_events, slow_terms, slow_cache, slow_ga, slow_gb = (
        run_mode(native_fast=False)
    )
    fast, fast_batches, fast_events, fast_terms, fast_cache, fast_ga, fast_gb = (
        run_mode(native_fast=True)
    )

    assert fast_batches == slow_batches
    assert fast_terms == slow_terms
    assert fast_cache == slow_cache
    assert torch.equal(fast_ga, slow_ga)
    assert torch.equal(fast_gb, slow_gb)
    assert fast.games == slow.games

    assert len(fast_events) == len(slow_events)
    for fast_ev, slow_ev in zip(fast_events, slow_events, strict=True):
        assert fast_ev[:8] == slow_ev[:8]
        np.testing.assert_array_equal(fast_ev[8], slow_ev[8])
        np.testing.assert_array_equal(fast_ev[9], slow_ev[9])

    assert fast.diagnostics is not None and slow.diagnostics is not None
    assert fast.diagnostics.env_resets == slow.diagnostics.env_resets
    assert fast.diagnostics.env_steps == slow.diagnostics.env_steps
    assert fast.diagnostics.env_step_seconds >= 0.0
    for pid in ("A", "B", "T"):
        fp = fast.diagnostics.policies[pid]
        sp = slow.diagnostics.policies[pid]
        assert fp.accepted_by_seat == sp.accepted_by_seat
        assert fp.forced_by_seat == sp.forced_by_seat
        assert fp.selector_rows == sp.selector_rows
        assert fp.selector_batches == sp.selector_batches
        assert fp.teacher_queries == sp.teacher_queries
    assert fast.diagnostics.policies["T"].selection_seconds > 0.0


def test_native_fast_forward_two_stage_callback_order_and_limit(policies):
    events = []

    def on_selector(event):
        assert not event.forced
        events.append(("commit", event.request.game_id, event.request.decision.decision_id))

    def on_terminal(game):
        events.append(("terminal", game.game_id))

    specs = [
        GameSpec("g0", 0, ("A", "T", "A", "T")),
        GameSpec("g1", 1, ("A", "T", "A", "T")),
    ]
    result = execute_games(
        specs,
        policies={"A": policies["A"], "T": NativeTeacher()},
        batch_size=2,
        concurrent_games=2,
        schedule="fast_forward",
        on_selector_decision=on_selector,
        on_terminal=on_terminal,
    )
    assert len(result.games) == 2
    assert any(item[0] == "commit" for item in events)
    assert [item[1] for item in events if item[0] == "terminal"] in (
        ["g0", "g1"],
        ["g1", "g0"],
    )

    with pytest.raises(ExecutionError, match="decision limit 1"):
        execute_games(
            [GameSpec("limited", 0, ("A", "A", "A", "A"))],
            policies={"A": policies["A"]},
            decision_limit=1,
            schedule="fast_forward",
            on_selector_decision=lambda _: None,
            on_terminal=lambda _: pytest.fail("unexpected terminal"),
        )
