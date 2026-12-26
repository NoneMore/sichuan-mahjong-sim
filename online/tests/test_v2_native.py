"""End-to-end native Encoding v2, Transformer inference, and mixed v1/v2 dispatch tests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import mahjong_bc
import mahjong_eval
import numpy as np
import pytest
import torch
from mahjong_bc import (
    CANDIDATE_FEATURE_WIDTH,
    GLOBAL_FEATURE_WIDTH,
    HISTORY_FEATURE_WIDTH,
    PLAYER_FEATURE_WIDTH,
    PLAYER_TOKEN_COUNT,
    ROLE_POLICY,
    TILE_FEATURE_WIDTH,
    TILE_TOKEN_COUNT,
    DataError,
    ModelConfig,
    TransformerConfig,
    build_policy,
    pad_decision_inputs_v2,
    save_checkpoint,
)
from mahjong_eval import analysis, arena, cli, execution, records
from mahjong_eval.inference import FrozenPolicy, SamplingSelector

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_TRACE_FIXTURE = (
    REPO_ROOT / "crates" / "python" / "tests" / "fixtures" / "v2_trace_seed_61.json"
)


def _sha256(array: np.ndarray, dtype: str) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=dtype).tobytes()
    ).hexdigest()


def test_native_and_python_encoding_v2_contracts_match_exactly() -> None:
    native_contract = mahjong_eval.encoding_v2_contract()
    python_contract = mahjong_bc.encoding_v2_contract()
    assert native_contract == python_contract
    assert mahjong_eval.ENCODING_VERSION == 1
    assert mahjong_eval.ENCODING_V2_VERSION == 2
    assert mahjong_eval.SUPPORTED_ENCODING_VERSIONS == (1, 2)
    compiled = mahjong_eval.compiled_source()
    assert compiled["encoding_version"] == 1
    assert compiled["supported_encoding_versions"] == [1, 2]


def test_env_encoding_version_validation_and_getters() -> None:
    env_v1 = mahjong_eval.Env()
    assert env_v1.encoding_version == 1
    assert env_v1.seat_encoding_versions == (1, 1, 1, 1)

    env_v2 = mahjong_eval.Env(encoding_version=2)
    assert env_v2.encoding_version == 2
    assert env_v2.seat_encoding_versions == (2, 2, 2, 2)
    sample_v2 = env_v2.reset(0)
    assert {name for name in dir(sample_v2) if not name.startswith("__")} == {
        "actor_seat",
        "candidate_count",
        "candidates",
        "decision_id",
        "encoding_version",
        "global_features",
        "history",
        "history_len",
        "player_scores",
        "players",
        "stage",
        "tiles",
    }

    env_mixed = mahjong_eval.Env(seat_encoding_versions=(2, 1, 2, 1))
    assert env_mixed.encoding_version is None
    assert env_mixed.seat_encoding_versions == (2, 1, 2, 1)

    with pytest.raises(ValueError, match="encoding_version"):
        mahjong_eval.Env(encoding_version=3)
    with pytest.raises(ValueError, match="encoding_version"):
        mahjong_eval.Env(seat_encoding_versions=(1, 2, 0, 1))


def test_native_v2_trace_matches_rust_golden_fixture_and_feeds_transformer() -> None:
    fixture = json.loads(V2_TRACE_FIXTURE.read_text(encoding="utf-8"))
    decisions_expected = fixture["decisions"]

    env = mahjong_eval.Env(decision_limit=fixture["decision_limit"], encoding_version=2)
    decision = env.reset(fixture["seed"])
    captured_by_stage: dict[int, mahjong_eval.DecisionV2] = {}
    forced_snapshot: mahjong_eval.DecisionV2 | None = None

    for step, expected in enumerate(decisions_expected):
        assert isinstance(decision, mahjong_eval.DecisionV2)
        assert decision.encoding_version == 2
        assert decision.decision_id == expected["decision_id"]
        assert decision.actor_seat == expected["actor_seat"]
        assert decision.stage == expected["stage"]
        assert decision.candidate_count == expected["candidate_count"]
        assert decision.history_len == expected["history_len"]

        arrays = (
            decision.tiles,
            decision.players,
            decision.player_scores,
            decision.global_features,
            decision.history,
            decision.candidates,
        )
        assert decision.tiles.dtype == np.uint8
        assert decision.tiles.shape == (TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH)
        assert decision.players.dtype == np.uint8
        assert decision.players.shape == (PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH)
        assert decision.player_scores.dtype == np.int32
        assert decision.player_scores.shape == (PLAYER_TOKEN_COUNT,)
        assert decision.global_features.dtype == np.uint8
        assert decision.global_features.shape == (GLOBAL_FEATURE_WIDTH,)
        assert decision.history.dtype == np.uint8
        assert decision.history.shape == (
            expected["history_len"],
            HISTORY_FEATURE_WIDTH,
        )
        assert decision.candidates.dtype == np.uint8
        assert decision.candidates.shape == (
            expected["candidate_count"],
            CANDIDATE_FEATURE_WIDTH,
        )
        for arr in arrays:
            assert arr.flags["C_CONTIGUOUS"]
            assert arr.flags["OWNDATA"]
            assert arr.flags["WRITEABLE"]
            assert arr.base is None

        assert _sha256(decision.tiles, "<u1") == expected["tiles_sha256"]
        assert _sha256(decision.players, "<u1") == expected["players_sha256"]
        assert (
            _sha256(decision.player_scores, "<i4") == expected["player_scores_sha256"]
        )
        assert (
            _sha256(decision.global_features, "<u1")
            == expected["global_features_sha256"]
        )
        assert _sha256(decision.history, "<u1") == expected["history_sha256"]
        assert _sha256(decision.candidates, "<u1") == expected["candidates_sha256"]

        captured_by_stage.setdefault(decision.stage, decision)
        if decision.candidate_count == 1 and forced_snapshot is None:
            forced_snapshot = decision

        if step == 0:
            # The pending action and later observations must not alias NumPy buffers.
            decision.candidates.fill(255)
            decision.tiles.fill(255)
        outcome = env.step(decision.decision_id, expected["chosen_index"])
        if step + 1 < len(decisions_expected):
            decision = outcome
        else:
            assert isinstance(outcome, mahjong_eval.Terminal)
            assert outcome.decisions == fixture["terminal"]["decisions"]
            assert list(outcome.scores) == fixture["terminal"]["scores"]
            assert list(outcome.winners) == fixture["terminal"]["winners"]
            assert outcome.end_reason == fixture["terminal"]["end_reason"]

    # All five real decision stages + forced single-candidate snapshot captured.
    assert set(captured_by_stage) == {0, 1, 2, 3, 4}
    assert forced_snapshot is not None

    captured_by_stage[0] = env.reset(fixture["seed"])
    batch = pad_decision_inputs_v2([*captured_by_stage.values(), forced_snapshot])
    policy = build_policy(TransformerConfig(), seed=13).eval()
    with torch.no_grad():
        assert torch.isfinite(policy(batch)[batch.mask]).all()


def test_v2_teacher_and_fast_forward_match_v1_settlement() -> None:
    seed = 7
    cache = mahjong_eval.TeacherCache(budget_bytes=0)

    def run_teacher(version: int) -> mahjong_eval.Terminal:
        env = mahjong_eval.Env(encoding_version=version)
        pending = env.reset(seed)
        while not isinstance(pending, mahjong_eval.Terminal):
            idx = env.teacher_index(cache=cache)
            pending = env.step(pending.decision_id, idx)
        return pending

    t_v1 = run_teacher(1)
    t_v2 = run_teacher(2)
    assert t_v1.scores == t_v2.scores
    assert t_v1.winners == t_v2.winners
    assert t_v1.decisions == t_v2.decisions
    assert t_v1.end_reason == t_v2.end_reason

    # Fast-forward all-teacher v2 matches exactly.
    env_ff = mahjong_eval.Env(encoding_version=2)
    env_ff.reset_fast(seed)
    t_ff = env_ff.advance(0b1111, cache=cache)
    assert isinstance(t_ff, mahjong_eval.Terminal)
    assert t_ff.scores == t_v2.scores
    assert t_ff.decisions == t_v2.decisions


def test_mixed_v1_and_v2_execution_inference_and_arena(tmp_path) -> None:
    v1_cfg = ModelConfig(
        architecture="suit-rank-resnet", state_hidden=(16,), scorer_hidden=(8,)
    )
    v2_cfg = TransformerConfig(
        d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
    )
    v1_path = tmp_path / "v1_resnet.pt"
    v2_path = tmp_path / "v2_transformer.pt"
    save_checkpoint(v1_path, build_policy(v1_cfg, seed=1), role=ROLE_POLICY)
    save_checkpoint(v2_path, build_policy(v2_cfg, seed=2), role=ROLE_POLICY)

    v1_policy = FrozenPolicy(v1_path)
    v2_policy = FrozenPolicy(v2_path)
    assert v1_policy.encoding_version == 1
    assert v2_policy.encoding_version == 2

    # Cross-version decision inputs are cleanly rejected.
    d1 = mahjong_eval.Env(encoding_version=1).reset(0)
    d2 = mahjong_eval.Env(encoding_version=2).reset(0)
    with pytest.raises(DataError):
        v1_policy.select_indices([d2])
    with pytest.raises(DataError):
        v2_policy.select_indices([d1])

    # Mixed v1/v2 + NativeTeacher execution in fast-forward AND trace mode.
    specs = [
        execution.GameSpec("g-mixed", 2, ("v2", "v1", "v2", "teacher")),
        execution.GameSpec("g-v2-only", 10, ("v2", "teacher", "v2", "teacher")),
    ]
    registry = {
        "v1": v1_policy,
        "v2": v2_policy,
        "teacher": execution.NativeTeacher(),
    }
    fast = execution.execute_games(specs, policies=registry, concurrent_games=2)
    slow = execution.execute_games(
        specs, policies=registry, concurrent_games=2, trace=True
    )
    for fast_game, slow_game in zip(fast.games, slow.games, strict=True):
        assert fast_game.scores == slow_game.scores
        assert fast_game.winners == slow_game.winners
        assert fast_game.decisions == slow_game.decisions

    # SamplingSelector preserves encoding_version and replays deterministically.
    gen_a = torch.Generator(device="cpu").manual_seed(123)
    gen_b = torch.Generator(device="cpu").manual_seed(123)
    samp_a = SamplingSelector(v2_policy, generator=gen_a)
    samp_b = SamplingSelector(v2_policy, generator=gen_b)
    assert samp_a.encoding_version == 2
    res_a = execution.execute_games(
        [execution.GameSpec("s1", 2, ("s", "s", "t", "t"))],
        policies={"s": samp_a, "t": execution.NativeTeacher()},
    )
    res_b = execution.execute_games(
        [execution.GameSpec("s1", 2, ("s", "s", "t", "t"))],
        policies={"s": samp_b, "t": execution.NativeTeacher()},
    )
    assert res_a.games[0].scores == res_b.games[0].scores

    # Arena CLI runs both v2-vs-teacher and mixed v2-vs-v1 cleanly.
    out_mixed = tmp_path / "arena-mixed"
    rc = cli.main(
        [
            "arena",
            "--policy",
            f"v2=checkpoint:{v2_path}",
            "--policy",
            f"v1=checkpoint:{v1_path}",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            "2",
            "--out",
            str(out_mixed),
        ]
    )
    assert rc == 0
    plan = arena.read_arena_plan(out_mixed / "plan.json")
    assert plan.metadata["supported_encoding_versions"] == [1, 2]
    assert plan.policies["v2"]["checkpoint"]["encoding_version"] == 2
    assert plan.policies["v1"]["checkpoint"]["encoding_version"] == 1
    assert (
        analysis.load_run_series(out_mixed, policy_id="v2").provenance[
            "encoding_version"
        ]
        == 2
    )
    with pytest.raises(records.RecordError, match="encoding"):
        replace(plan, metadata={**plan.metadata, "encoding_version": 3})
    with pytest.raises(arena.ArenaError, match="encoding"):
        arena.run_arena(
            plan, policies={"v1": v2_policy, "v2": v1_policy}, out=tmp_path / "swapped"
        )
    summary = arena.summarize_arena_run(out_mixed)
    assert summary["games"] == 6

    out_v2 = tmp_path / "arena-v2"
    rc_v2 = cli.main(
        [
            "arena",
            "--policy",
            f"v2=checkpoint:{v2_path}",
            "--policy",
            "teacher=native_teacher",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            "2",
            "--out",
            str(out_v2),
        ]
    )
    assert rc_v2 == 0
    plan_v2 = arena.read_arena_plan(out_v2 / "plan.json")
    assert plan_v2.metadata["encoding_version"] == 2
    assert "supported_encoding_versions" not in plan_v2.metadata
    assert plan_v2.metadata["selection"]["amp"] is False
    assert plan_v2.metadata["selection"]["cuda_graphs"] is False
    assert plan_v2.metadata["selection"]["pipelined"] is False
    assert plan_v2.metadata["python_source"]["inference"]["package"] == "mahjong-infer"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_arena_v2_defaults_to_fp32_cuda_graphs_and_pipelining(tmp_path) -> None:
    v2_cfg = TransformerConfig(
        d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
    )
    v2_a = tmp_path / "v2_a.pt"
    v2_b = tmp_path / "v2_b.pt"
    save_checkpoint(v2_a, build_policy(v2_cfg, seed=11), role=ROLE_POLICY)
    save_checkpoint(v2_b, build_policy(v2_cfg, seed=13), role=ROLE_POLICY)

    out_cuda = tmp_path / "arena-cuda-default"
    rc = cli.main(
        [
            "arena",
            "--policy",
            f"a=checkpoint:{v2_a}",
            "--policy",
            f"b=checkpoint:{v2_b}",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            "2",
            "--device",
            "cuda:0",
            "--concurrent-games",
            "6",
            "--batch-size",
            "4",
            "--out",
            str(out_cuda),
        ]
    )
    assert rc == 0
    plan_cuda = arena.read_arena_plan(out_cuda / "plan.json")
    sel = plan_cuda.metadata["selection"]
    assert sel["amp"] is False
    assert sel["cuda_graphs"] is True
    assert sel["pipelined"] is True
    costs = json.loads((out_cuda / "costs.json").read_text(encoding="utf-8"))
    assert costs["timings"]["cuda_pipelined_inference"] is True
    assert costs["timings"]["cuda_synchronized_inference"] is False

    out_eager = tmp_path / "arena-cuda-eager"
    rc_eager = cli.main(
        [
            "arena",
            "--policy",
            f"a=checkpoint:{v2_a}",
            "--policy",
            f"b=checkpoint:{v2_b}",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            "2",
            "--device",
            "cuda:0",
            "--no-cuda-graphs",
            "--concurrent-games",
            "6",
            "--batch-size",
            "4",
            "--out",
            str(out_eager),
        ]
    )
    assert rc_eager == 0
    plan_eager = arena.read_arena_plan(out_eager / "plan.json")
    assert plan_eager.metadata["selection"]["cuda_graphs"] is False
    assert arena.summarize_arena_run(out_cuda) == arena.summarize_arena_run(out_eager)

    # AMP opt-in works and is flagged by cross-run comparability unless overridden.
    out_amp = tmp_path / "arena-cuda-amp"
    rc_amp = cli.main(
        [
            "arena",
            "--policy",
            f"a=checkpoint:{v2_a}",
            "--policy",
            f"b=checkpoint:{v2_b}",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            "2",
            "--device",
            "cuda:0",
            "--amp",
            "--out",
            str(out_amp),
        ]
    )
    assert rc_amp == 0
    plan_amp = arena.read_arena_plan(out_amp / "plan.json")
    assert plan_amp.metadata["selection"]["amp"] is True
    s_fp32 = analysis.load_run_series(out_cuda, policy_id="a")
    s_amp = analysis.load_run_series(out_amp, policy_id="a")
    with pytest.raises(analysis.AnalysisError, match="amp"):
        analysis.check_comparability([s_fp32, s_amp])
    report = analysis.analyze_series(series=[s_fp32, s_amp], allow_runtime_mismatch=True)
    assert report["comparability"]["compatible"] is False
