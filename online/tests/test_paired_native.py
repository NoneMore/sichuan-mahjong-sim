"""Native paired Encoding v1 + v2 snapshot and fast-forward execution tests."""

from __future__ import annotations

import json
from pathlib import Path

import mahjong_eval
import numpy as np
import pytest
from mahjong_eval import execution

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_TRACE_FIXTURE = (
    REPO_ROOT / "crates" / "python" / "tests" / "fixtures" / "v2_trace_seed_61.json"
)


def test_env_paired_getters_and_validation() -> None:
    env_v1 = mahjong_eval.Env()
    assert env_v1.paired is False
    assert env_v1.encoding_version == 1

    env_paired = mahjong_eval.Env(paired=True)
    assert env_paired.paired is True
    assert env_paired.encoding_version is None

    with pytest.raises(ValueError, match="paired=True"):
        mahjong_eval.Env(encoding_version=2, paired=True)
    with pytest.raises(ValueError, match="paired=True"):
        mahjong_eval.Env(seat_encoding_versions=(1, 1, 1, 1), paired=True)


def test_paired_env_matches_standalone_v1_and_v2_across_all_stages() -> None:
    fixture = json.loads(V2_TRACE_FIXTURE.read_text(encoding="utf-8"))
    decisions_expected = fixture["decisions"]
    seed = fixture["seed"]
    limit = fixture["decision_limit"]

    env_paired = mahjong_eval.Env(decision_limit=limit, paired=True)
    env_v1 = mahjong_eval.Env(decision_limit=limit, encoding_version=1)
    env_v2 = mahjong_eval.Env(decision_limit=limit, encoding_version=2)

    d_paired = env_paired.reset(seed)
    d_v1 = env_v1.reset(seed)
    d_v2 = env_v2.reset(seed)

    stages_seen: set[int] = set()
    for expected in decisions_expected:
        assert isinstance(d_paired, mahjong_eval.PairedDecision)
        assert isinstance(d_paired.v1, mahjong_eval.Decision)
        assert isinstance(d_paired.v2, mahjong_eval.DecisionV2)
        assert d_paired.decision_id == d_v1.decision_id == d_v2.decision_id
        assert d_paired.actor_seat == d_v1.actor_seat == d_v2.actor_seat
        assert d_paired.stage == d_v1.stage == d_v2.stage == expected["stage"]
        assert (
            d_paired.candidate_count
            == d_v1.candidate_count
            == d_v2.candidate_count
            == expected["candidate_count"]
        )
        stages_seen.add(d_paired.stage)

        assert np.array_equal(d_paired.v1.state, d_v1.state)
        assert np.array_equal(d_paired.v1.candidate_features, d_v1.candidate_features)
        assert d_paired.v1.state.flags.owndata
        assert d_paired.v1.candidate_features.flags.owndata

        assert d_paired.v2.history_len == d_v2.history_len == expected["history_len"]
        for field in (
            "tiles",
            "players",
            "player_scores",
            "global_features",
            "history",
            "candidates",
        ):
            paired_arr = getattr(d_paired.v2, field)
            standalone_arr = getattr(d_v2, field)
            assert np.array_equal(paired_arr, standalone_arr), f"mismatch on v2.{field}"
            assert paired_arr.flags.owndata

        idx = expected["chosen_index"]
        d_paired = env_paired.step(d_paired.decision_id, idx)
        d_v1 = env_v1.step(d_v1.decision_id, idx)
        d_v2 = env_v2.step(d_v2.decision_id, idx)

    assert stages_seen == {0, 1, 2, 3, 4}
    assert isinstance(d_paired, mahjong_eval.Terminal)
    assert d_paired.scores == d_v1.scores == d_v2.scores
    assert d_paired.winners == d_v1.winners == d_v2.winners
    assert d_paired.decisions == d_v1.decisions == d_v2.decisions


def test_execute_games_paired_fast_forward_skips_forced_and_rejects_mixing() -> None:
    seen_decisions: list[mahjong_eval.PairedDecision] = []

    class PairedFirstSelector:
        paired_encoding = True

        def select(self, requests):
            for req in requests:
                assert isinstance(req.decision, mahjong_eval.PairedDecision)
                assert req.decision.candidate_count > 1
            return [0] * len(requests)

    def on_selector(event: execution.AcceptedDecision) -> None:
        assert not event.forced
        assert isinstance(event.request.decision, mahjong_eval.PairedDecision)
        assert event.request.decision.candidate_count > 1
        seen_decisions.append(event.request.decision)

    specs = [
        execution.GameSpec("paired-0", 0, ("p", "p", "p", "p")),
        execution.GameSpec("paired-7", 7, ("p", "p", "p", "p")),
    ]
    result = execution.execute_games(
        specs,
        policies={"p": PairedFirstSelector()},
        batch_size=8,
        concurrent_games=2,
        on_selector_decision=on_selector,
    )
    total_decisions = sum(game.decisions for game in result.games)
    forced_decisions = sum(game.forced_decisions for game in result.games)
    assert forced_decisions > 0
    assert len(seen_decisions) == total_decisions - forced_decisions

    class PlainSelector:
        def select(self, requests):
            return [0] * len(requests)

    with pytest.raises(execution.ExecutionError, match="paired_encoding"):
        execution.execute_games(
            [execution.GameSpec("mixed", 0, ("p", "q", "p", "q"))],
            policies={"p": PairedFirstSelector(), "q": PlainSelector()},
        )
