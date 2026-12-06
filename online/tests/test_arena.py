"""General Arena planning, execution, persistence, and CLI contract tests."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import mahjong_eval
import pytest
from _checkpoint_fixtures import build_checkpoint
from mahjong_bc.constants import ROLE_BEST, ROLE_POLICY
from mahjong_eval import analysis, arena, cli, records


def _first_seeds(split: str, count: int) -> list[int]:
    found: list[int] = []
    for seed in range(500):
        if mahjong_eval.seed_split(seed) == split:
            found.append(seed)
            if len(found) == count:
                return found
    raise AssertionError(f"could not find {count} {split} seeds")


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("arena-checkpoints")
    return {
        "a": build_checkpoint(
            directory / "a.pt",
            role=ROLE_BEST,
            hidden=4,
            model_seed=11,
            cache_id="arena-a",
            metrics={"nll": 0.30},
        ).path,
        "b": build_checkpoint(
            directory / "b.pt",
            role=ROLE_POLICY,
            hidden=4,
            model_seed=23,
            cache_id="arena-b",
            metrics={"nll": 0.28},
        ).path,
    }


@pytest.fixture(scope="module")
def val_seeds() -> list[int]:
    return _first_seeds("validation", 2)


# ---------------------------------------------------------------------------
# Matchup templates & parsing


def test_matchup_templates_balance_seats():
    m_1v3, games = arena.build_matchup("1v3", ["a", "b"])
    assert games is None
    assert len(m_1v3["placements"]) == 4
    for seat in range(4):
        assert sum(row[seat] == "a" for row in m_1v3["placements"]) == 1
        assert sum(row[seat] == "b" for row in m_1v3["placements"]) == 3

    m_3v1, _ = arena.build_matchup("3v1", ["a", "b"])
    assert len(m_3v1["placements"]) == 4
    for seat in range(4):
        assert sum(row[seat] == "a" for row in m_3v1["placements"]) == 3
        assert sum(row[seat] == "b" for row in m_3v1["placements"]) == 1

    m_2v2, _ = arena.build_matchup("2v2", ["a", "b"])
    assert len(m_2v2["placements"]) == 6
    for seat in range(4):
        assert sum(row[seat] == "a" for row in m_2v2["placements"]) == 3
        assert sum(row[seat] == "b" for row in m_2v2["placements"]) == 3

    m_4way, _ = arena.build_matchup("4way", ["a", "b", "c", "d"])
    assert len(m_4way["placements"]) == 4
    for seat in range(4):
        assert {row[seat] for row in m_4way["placements"]} == {"a", "b", "c", "d"}

    m_4full, _ = arena.build_matchup("4way_full", ["a", "b", "c", "d"])
    assert len(m_4full["placements"]) == 24
    assert len({tuple(row) for row in m_4full["placements"]}) == 24

    m_rr, _ = arena.build_matchup("round_robin", ["a", "b", "c"])
    assert len(m_rr["placements"]) == 18  # 3 pairs * 6 placements
    counts = Counter(pid for row in m_rr["placements"] for pid in row)
    assert counts == {"a": 24, "b": 24, "c": 24}


def test_matchup_validation_rejects_invalid_inputs():
    with pytest.raises(arena.ArenaError, match="exactly 2"):
        arena.build_matchup("2v2", ["a", "b", "c"])
    with pytest.raises(arena.ArenaError, match="exactly 4"):
        arena.build_matchup("4way", ["a", "b", "c"])
    with pytest.raises(arena.ArenaError, match="at least 2"):
        arena.build_matchup("round_robin", ["a"])
    with pytest.raises(arena.ArenaError, match="unregistered"):
        arena.build_matchup("custom", ["a", "b"], placements=[["a", "b", "c", "a"]])
    with pytest.raises(arena.ArenaError, match="unused"):
        arena.build_matchup("custom", ["a", "b"], placements=[["a", "a", "a", "a"]])


def test_parse_policy_spec_handles_windows_and_posix_paths():
    teacher = arena.parse_policy_spec("teacher=native_teacher")
    assert teacher == arena.PolicySpec("teacher", "native_teacher")

    win = arena.parse_policy_spec(r"rl=checkpoint:C:\models\seed-7.pt")
    assert win.policy_id == "rl"
    assert win.kind == "checkpoint"
    assert win.checkpoint == Path(r"C:\models\seed-7.pt")

    with pytest.raises(arena.ArenaError):
        arena.parse_policy_spec("bad@id=native_teacher")
    with pytest.raises(arena.ArenaError):
        arena.parse_policy_spec("missing-equals")
    with pytest.raises(arena.ArenaError):
        arena.parse_policy_spec("rl=checkpoint:")


def test_parse_seeds_file_supports_comments_and_rejects_duplicates(tmp_path):
    seeds_path = tmp_path / "seeds.txt"
    seeds_path.write_text("# comment\n10\n\n2  # inline\n", encoding="utf-8")
    assert arena.parse_seeds_file(seeds_path) == [2, 10]

    dup_path = tmp_path / "dup.txt"
    dup_path.write_text("2\n2\n", encoding="utf-8")
    with pytest.raises(arena.ArenaError, match="duplicate"):
        arena.parse_seeds_file(dup_path)


# ---------------------------------------------------------------------------
# Parity with legacy `mahjong-eval compare`


def test_arena_2v2_matches_legacy_compare_exactly(checkpoints, val_seeds, tmp_path, capsys):
    seed_arg = ",".join(str(s) for s in val_seeds)
    compare_out = tmp_path / "compare-run"
    arena_out = tmp_path / "arena-run"

    code_cmp = cli.main(
        [
            "compare",
            "--checkpoint",
            str(checkpoints["a"]),
            "--split",
            "validation",
            "--seeds",
            seed_arg,
            "--teacher-cache-bytes",
            "0",
            "--out",
            str(compare_out),
        ]
    )
    assert code_cmp == 0, capsys.readouterr().err
    cmp_payload = json.loads(capsys.readouterr().out)

    code_arena = cli.main(
        [
            "arena",
            "--policy",
            f"neural=checkpoint:{checkpoints['a']}",
            "--policy",
            "teacher=native_teacher",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            seed_arg,
            "--teacher-cache-bytes",
            "0",
            "--out",
            str(arena_out),
        ]
    )
    assert code_arena == 0, capsys.readouterr().err
    arena_payload = json.loads(capsys.readouterr().out)

    cmp_summary = cmp_payload["result"]
    arena_summary = arena_payload["result"]

    assert arena_summary["policies"]["neural"]["deal_mean"] == pytest.approx(
        cmp_summary["neural_mean"], abs=1e-12
    )
    assert arena_summary["policies"]["neural"]["deal_se"] == pytest.approx(
        cmp_summary["neural_mean_se"], abs=1e-12
    )
    assert arena_summary["policies"]["teacher"]["deal_mean"] == pytest.approx(
        cmp_summary["heuristic_mean"], abs=1e-12
    )
    assert arena_summary["pairwise"][0]["mean_diff"] == pytest.approx(
        cmp_summary["delta"], abs=1e-12
    )
    assert arena_summary["pairwise"][0]["deal_se"] == pytest.approx(
        cmp_summary["delta_se"], abs=1e-12
    )

    # Every individual game terminal record matches score-for-score.
    cmp_plan = records.read_plan(records.run_paths(compare_out).plan)
    cmp_recs = records.read_records(
        records.run_paths(compare_out).records, cmp_plan, require_complete=True
    )
    arena_plan = arena.read_arena_plan(records.run_paths(arena_out).plan)
    arena_recs = arena.read_arena_records(
        records.run_paths(arena_out).records, arena_plan, require_complete=True
    )
    assert len(cmp_recs) == len(arena_recs) == len(val_seeds) * 6
    by_key_cmp = {(r.seed, r.neural_seats): r for r in cmp_recs}
    for r in arena_recs:
        neural_seats = tuple(i for i, p in enumerate(r.seat_policies) if p == "neural")
        matched = by_key_cmp[(r.seed, neural_seats)]
        assert r.scores == matched.scores
        assert r.winners == matched.winners
        assert r.end_reason == matched.end_reason
        assert r.decisions == matched.decisions


# ---------------------------------------------------------------------------
# Multi-policy modes & config-driven custom seating


def test_arena_config_supports_custom_placements_and_explicit_games(
    checkpoints, val_seeds, tmp_path, capsys
):
    seeds_file = tmp_path / "val-seeds.txt"
    seeds_file.write_text(
        "\n".join(str(s) for s in val_seeds) + "\n", encoding="utf-8"
    )

    (tmp_path / "a.pt").write_bytes(checkpoints["a"].read_bytes())
    cfg_placements = tmp_path / "custom-placements.json"
    cfg_placements.write_text(
        json.dumps(
            {
                "policies": {
                    "a": {"kind": "checkpoint", "checkpoint": "a.pt"},
                    "b": f"checkpoint:{checkpoints['b']}",
                    "t": {"kind": "native_teacher"},
                },
                "matchup": "custom",
                "placements": [
                    ["a", "b", "t", "t"],
                    ["t", "a", "b", "t"],
                ],
                "split": "validation",
                "seeds_file": "val-seeds.txt",
                "teacher_cache_bytes": 0,
            }
        ),
        encoding="utf-8",
    )
    out1 = tmp_path / "custom-placements-out"
    assert (
        cli.main(["arena", "--config", str(cfg_placements), "--out", str(out1)]) == 0
    ), capsys.readouterr().err
    res1 = json.loads(capsys.readouterr().out)["result"]
    assert res1["games"] == len(val_seeds) * 2
    assert set(res1["policies"]) == {"a", "b", "t"}

    cfg_games = tmp_path / "custom-games.json"
    cfg_games.write_text(
        json.dumps(
            {
                "policies": {
                    "a": {"kind": "checkpoint", "checkpoint": str(checkpoints["a"])},
                    "t": {"kind": "native_teacher"},
                },
                "matchup": "custom",
                "split": "validation",
                "games": [
                    {
                        "game_id": "custom-first",
                        "seed": val_seeds[0],
                        "seat_policies": ["a", "t", "t", "t"],
                    },
                    {
                        "game_id": "custom-second",
                        "seed": val_seeds[1],
                        "seat_policies": ["t", "a", "a", "t"],
                    },
                ],
                "teacher_cache_bytes": 0,
            }
        ),
        encoding="utf-8",
    )
    out2 = tmp_path / "custom-games-out"
    assert (
        cli.main(["arena", "--config", str(cfg_games), "--out", str(out2)]) == 0
    ), capsys.readouterr().err
    res2 = json.loads(capsys.readouterr().out)["result"]
    assert res2["games"] == 2
    assert res2["seeds"] == 2
    plan2 = arena.read_arena_plan(records.run_paths(out2).plan)
    assert [g.game_id for g in plan2.planned_games()] == [
        "custom-first",
        "custom-second",
    ]

    with pytest.raises(analysis.AnalysisError, match="DIR@POLICY"):
        analysis.load_run_series(out1)
    series = analysis.load_run_series(out2, policy_id="a")
    template_series = analysis.load_run_series(out1, policy_id="a")
    with pytest.raises(analysis.AnalysisError, match="seating_design"):
        analysis.check_comparability([template_series, series])
    assert series.scores_per_block == {val_seeds[0]: 1, val_seeds[1]: 2}
    exported = tmp_path / "custom-blocks.csv"
    analysis.write_blocks_csv(exported, [series])
    reloaded = analysis.load_blocks_csv(exported, columns={"a": f"{series.label}_net_sum"})["a"]
    assert reloaded.scores_per_block == series.scores_per_block
    assert reloaded.block_means == series.block_means


# ---------------------------------------------------------------------------
# Native-only Arena without offline dependencies + finalize / failure gates


def test_arena_teacher_only_does_not_import_offline_dependencies(val_seeds, tmp_path):
    cfg_path = tmp_path / "teacher-only.json"
    cfg_path.write_text(
        json.dumps(
            {
                "policies": {"teacher": {"kind": "native_teacher"}},
                "matchup": "custom",
                "placements": [["teacher", "teacher", "teacher", "teacher"]],
                "split": "validation",
                "seeds": [val_seeds[0]],
                "teacher_cache_bytes": 0,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "teacher-run"
    script = """
import sys

class BlockImport:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'mahjong_bc', 'torch'}:
            raise AssertionError(f"unexpected optional import: {name}")
        return None

sys.meta_path.insert(0, BlockImport())
from mahjong_eval import cli
raise SystemExit(cli.main(sys.argv[1:]))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, "arena", "--config", str(cfg_path), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["result"]["games"] == 1
    assert payload["result"]["policies"]["teacher"]["seat_mean"] == 0.0
    plan = arena.read_arena_plan(records.run_paths(out).plan)
    assert plan.metadata["python_source"]["offline_policy"] is None


def test_arena_finalizes_from_records_and_cost_failure_stays_incomplete(
    checkpoints, val_seeds, tmp_path, capsys, monkeypatch
):
    args = [
        "arena", "--policy", f"a=checkpoint:{checkpoints['a']}",
        "--policy", "t=native_teacher", "--matchup", "1v3",
        "--split", "validation", "--seeds", str(val_seeds[0]),
        "--teacher-cache-bytes", "0", "--out",
    ]
    good_out = tmp_path / "arena-ok"
    assert cli.main([*args, str(good_out)]) == 0, capsys.readouterr().err
    original = json.loads(capsys.readouterr().out)["result"]
    records.run_paths(good_out).summary.unlink()
    assert cli.main(["finalize", str(good_out)]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == original

    bad_out = tmp_path / "arena-bad"
    bad_paths = records.run_paths(bad_out)
    write = records._atomic_write_json

    def fail_costs(path, value):
        if path == bad_paths.costs:
            raise OSError("costs write failed")
        write(path, value)

    monkeypatch.setattr(records, "_atomic_write_json", fail_costs)
    assert cli.main([*args, str(bad_out)]) == 2
    assert "costs write failed" in capsys.readouterr().err
    assert not bad_paths.summary.exists()
    plan = arena.read_arena_plan(bad_paths.plan)
    assert arena.read_arena_records(bad_paths.records, plan, require_complete=True)
    assert cli.main(["finalize", str(bad_out)]) == 2
    assert "incomplete" in capsys.readouterr().err
    assert not bad_paths.summary.exists()
