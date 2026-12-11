"""Cross-run paired analysis, Panel aggregation, and RL Baseline v1 regression tests."""

from __future__ import annotations

import json
from pathlib import Path

import mahjong_eval
import pytest
from _checkpoint_fixtures import build_checkpoint
from mahjong_bc.constants import ROLE_BEST, ROLE_POLICY
from mahjong_eval import analysis, cli, records

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_V1_DIR = REPO_ROOT / "rl" / "reference" / "baseline-v1"


def _first_seeds(split: str, count: int) -> list[int]:
    found: list[int] = []
    for seed in range(500):
        if mahjong_eval.seed_split(seed) == split:
            found.append(seed)
            if len(found) == count:
                return found
    raise AssertionError(f"could not find {count} {split} seeds")


# ---------------------------------------------------------------------------
# RL Baseline v1 exact statistical regression verification


def test_student_t_critical_95_matches_reference_values():
    expected = {
        1: 12.706204736174705,
        2: 4.302652729749464,
        3: 3.182446305283710,
        5: 2.570581835636316,
        10: 2.228138851986276,
        30: 2.042272456301235,
        100: 1.983971518523542,
    }
    for df, value in expected.items():
        assert analysis.student_t_critical_95(df) == pytest.approx(value, abs=1e-12)


def test_rl_baseline_v1_statistical_regression():
    """Verify every published RL Baseline v1 statistic reproduces to machine precision."""

    manifest_path = BASELINE_V1_DIR / "manifest.json"
    blocks_path = BASELINE_V1_DIR / "test-blocks.csv"
    assert manifest_path.is_file(), f"missing fixture {manifest_path}"
    assert blocks_path.is_file(), f"missing fixture {blocks_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded = analysis.load_blocks_csv(
        blocks_path,
        columns={
            "bc": "bc_net_sum",
            "seed-7": "p128_seed_7_net_sum",
            "seed-17": "p128_seed_17_net_sum",
            "seed-29": "p128_seed_29_net_sum",
        },
        scores_per_block=manifest["test"]["block_data"]["neural_scores_per_block"],
    )

    report = analysis.analyze_series(
        baseline=loaded["bc"],
        series=[loaded["seed-7"], loaded["seed-17"], loaded["seed-29"]],
        panels={"panel": ["seed-7", "seed-17", "seed-29"]},
    )

    assert report["seeds"] == manifest["test"]["seed_count"] == 4096
    assert report["comparability"]["compatible"] is True

    expected_conf = manifest["confirmation"]
    expected_deals = expected_conf["deal_estimates"]

    def _assert_estimate(actual: dict, expected: dict) -> None:
        for key in ("mean", "deal_se", "deal_ci95_low", "deal_ci95_high"):
            assert actual[key] == pytest.approx(expected[key], abs=1e-12)

    _assert_estimate(
        report["baseline"]["absolute"], expected_deals["bc"]["absolute_vs_teacher"]
    )
    for model in ("seed-7", "seed-17", "seed-29"):
        _assert_estimate(
            report["series"][model]["absolute"],
            expected_deals[model]["absolute_vs_teacher"],
        )
        _assert_estimate(
            report["series"][model]["gain_vs_baseline"],
            expected_deals[model]["gain_vs_bc"],
        )

    panel = report["panels"]["panel"]
    _assert_estimate(
        panel["absolute"], expected_deals["panel"]["absolute_vs_teacher"]
    )
    _assert_estimate(
        panel["gain_vs_baseline"], expected_deals["panel"]["gain_vs_bc"]
    )

    assert panel["confirmation"]["confirmed"] is expected_conf["confirmed"]
    assert (
        panel["confirmation"]["checks"]["panel_absolute_ci_positive"]
        is expected_conf["checks"]["panel_teacher_ci_positive"]
    )
    assert (
        panel["confirmation"]["checks"]["member_gain_ci_positive"]
        == expected_conf["checks"]["p128_gain_ci_positive_by_training_seed"]
    )

    expected_disp = expected_conf["training_seed_dispersion_on_fixed_test"]
    actual_disp = panel["training_seed_dispersion_on_fixed_deals"]
    for actual_key, expected_key in (
        ("gain_vs_baseline", "gain_vs_bc"),
        ("absolute", "absolute_vs_teacher"),
    ):
        for field in (
            "mean",
            "training_seed_sd",
            "training_seed_min",
            "training_seed_max",
            "training_seed_se_fixed_deals",
            "training_seed_t_ci95_low_fixed_deals",
            "training_seed_t_ci95_high_fixed_deals",
        ):
            assert actual_disp[actual_key][field] == pytest.approx(
                expected_disp[expected_key][field], abs=1e-12
            )


# ---------------------------------------------------------------------------
# Cross-run CLI analysis across legacy compare + general Arena runs


def test_analyze_cli_pairs_legacy_compare_and_arena_runs_into_panel(
    tmp_path, capsys
):
    seeds = _first_seeds("validation", 2)
    seed_arg = ",".join(str(s) for s in seeds)

    ckpts = {
        name: build_checkpoint(
            tmp_path / f"{name}.pt",
            role=ROLE_BEST if name == "bc" else ROLE_POLICY,
            hidden=4,
            model_seed=model_seed,
            cache_id=f"analyze-{name}",
        ).path
        for name, model_seed in (("bc", 3), ("s7", 7), ("s17", 17))
    }

    # Baseline produced by `mahjong-eval arena` (2v2 vs teacher).
    bc_dir = tmp_path / "run-bc"
    assert (
        cli.main(
            [
                "arena",
                "--policy",
                f"bc=checkpoint:{ckpts['bc']}",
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
                str(bc_dir),
            ]
        )
        == 0
    ), capsys.readouterr().err
    capsys.readouterr()

    # Candidate 1 produced by general `mahjong-eval arena` (2v2 vs teacher).
    s7_dir = tmp_path / "run-s7"
    assert (
        cli.main(
            [
                "arena",
                "--policy",
                f"s7=checkpoint:{ckpts['s7']}",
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
                str(s7_dir),
            ]
        )
        == 0
    ), capsys.readouterr().err
    capsys.readouterr()

    # Candidate 2 has a different checkpoint but the same evaluation design.
    s17_dir = tmp_path / "run-s17"
    assert (
        cli.main(
            [
                "arena",
                "--policy",
                f"s17=checkpoint:{ckpts['s17']}",
                "--policy",
                "t=native_teacher",
                "--matchup",
                "2v2",
                "--split",
                "validation",
                "--seeds",
                seed_arg,
                "--teacher-cache-bytes",
                "0",
                "--out",
                str(s17_dir),
            ]
        )
        == 0
    ), capsys.readouterr().err
    capsys.readouterr()

    blocks_csv = tmp_path / "exported-blocks.csv"
    report_json = tmp_path / "analysis.json"
    assert (
        cli.main(
            [
                "analyze",
                "--baseline",
                f"bc={bc_dir}",
                "--run",
                f"s7={s7_dir}",
                "--run",
                f"s17={s17_dir}@s17",
                "--panel",
                "rl=s7,s17",
                "--export-blocks",
                str(blocks_csv),
                "--out",
                str(report_json),
            ]
        )
        == 0
    ), capsys.readouterr().err

    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(report_json.read_text(encoding="utf-8"))
    assert stdout_report == file_report
    assert stdout_report["comparability"]["compatible"] is True
    assert not stdout_report["comparability"]["unverified"]

    # Exported CSV round-trips through load_blocks_csv with exact block means.
    reloaded = analysis.load_blocks_csv(
        blocks_csv,
        columns={"bc": "bc_net_sum", "s7": "s7_net_sum", "s17": "s17_net_sum"},
    )
    recomputed = analysis.analyze_series(
        baseline=reloaded["bc"],
        series=[reloaded["s7"], reloaded["s17"]],
        panels={"rl": ["s7", "s17"]},
    )
    assert recomputed["panels"]["rl"]["gain_vs_baseline"]["mean"] == pytest.approx(
        stdout_report["panels"]["rl"]["gain_vs_baseline"]["mean"], abs=1e-12
    )

    # Same seeds and runtime, but comparing the teacher scores changes opponents.
    args = [
        "analyze", "--baseline", f"bc={bc_dir}", "--run", f"other={s7_dir}@teacher",
        "--panel", "exploratory=other",
    ]
    assert cli.main(args) == 2
    assert "seating_design" in capsys.readouterr().err
    assert cli.main([*args, "--allow-runtime-mismatch"]) == 0
    exploratory = json.loads(capsys.readouterr().out)
    assert not exploratory["comparability"]["compatible"]
    assert exploratory["panels"]["exploratory"]["confirmation"]["confirmed"] is None

    paths = records.run_paths(bc_dir)
    original_games = paths.records.read_bytes()
    assert cli.main(["analyze", "--run", f"bc={bc_dir}", "--out", str(paths.records)]) == 2
    assert "must not replace" in capsys.readouterr().err
    assert paths.records.read_bytes() == original_games


# ---------------------------------------------------------------------------
# Comparability and completeness guards


def test_comparability_guards_reject_seed_or_runtime_mismatches(tmp_path):
    s1 = analysis.DealSeries(
        label="a",
        seeds=(1, 2),
        block_means={1: 1.0, 2: 2.0},
        provenance={
            "split": "validation",
            "split_algorithm": "seed-sha256-80-10-10-v1",
            "encoding_version": 1,
            "rust_source_sha256": "a" * 64,
            "decision_limit": 10000,
        },
    )
    s_diff_seeds = analysis.DealSeries(
        label="b",
        seeds=(1, 3),
        block_means={1: 1.0, 3: 2.0},
        provenance=s1.provenance,
    )
    with pytest.raises(analysis.AnalysisError, match="seed sets differ"):
        analysis.check_comparability(
            [s1, s_diff_seeds], allow_runtime_mismatch=True
        )

    s_diff_rust = analysis.DealSeries(
        label="b",
        seeds=(1, 2),
        block_means={1: 1.5, 2: 2.5},
        provenance={**s1.provenance, "rust_source_sha256": "b" * 64},
    )
    with pytest.raises(analysis.AnalysisError, match="rust_source_sha256"):
        analysis.check_comparability([s1, s_diff_rust])

    exploratory = analysis.check_comparability(
        [s1, s_diff_rust], allow_runtime_mismatch=True
    )
    assert exploratory["compatible"] is False
    assert exploratory["mismatches"][0]["field"] == "rust_source_sha256"

    # Incomplete run directory is rejected before reading records.
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    records._write_run_state(
        records.run_paths(incomplete_dir).state, records.STATE_INCOMPLETE
    )
    with pytest.raises(analysis.AnalysisError, match="incomplete"):
        analysis.load_run_series(incomplete_dir)
