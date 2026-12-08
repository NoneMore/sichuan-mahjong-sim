"""Crash recovery, v1 read-only compat, on-demand status, and O(1) commit regression tests."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from mahjong_bc.checkpoint import atomic_torch_save, load_policy_checkpoint
from mahjong_rl import cli, history, profiling, run
from mahjong_rl.config import TrainConfig
from mahjong_rl.history import (
    DIAGNOSTICS_LOG,
    GAMES_DIR,
    HistoryWriter,
    games_shard_name,
)
from mahjong_rl.recovery import (
    COMMIT_NAME,
    LEGACY_SCHEMA_VERSION,
    SCHEMA_VERSION,
    read_commit,
    write_commit,
)


@pytest.fixture
def small_run():
    return TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 1, 0),
        epochs=1,
        minibatch_size=128,
        batch_size=16,
        concurrent_games=1,
        warmup_iterations=1,
        ppo_iterations=2,
        history_capacity=2,
        publication_interval=1,
    )


def _logical_iterations(directory):
    full = run.status(directory, include_games=True)["iterations"]
    for item in full:
        for game in item["games"]:
            if game["opponent"] is not None:
                game["opponent"].pop("sha256", None)
    return full


def test_crash_recovery_truncates_uncommitted_tail_and_cleans_orphan_shards(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    control = tmp_path / "control"
    run.train(bc_checkpoint, control, config=small_run, iteration_limit=1)
    interrupted = tmp_path / "interrupted"
    shutil.copytree(control, interrupted)
    run.resume(control)

    boundary = read_commit(interrupted)
    boundary_bytes = (interrupted / COMMIT_NAME).read_bytes()
    committed_offset = boundary["history"]["diagnostics_bytes"]

    def fail_commit(path, state):
        assert state["progress"]["version"] == 2
        raise OSError("simulated crash before rl_last.pt rename")

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_commit)
        with pytest.raises(OSError, match="simulated crash"):
            run.resume(interrupted, iteration_limit=1)

    # Simulate an extra torn mid-line write, an extra orphan shard, and a stale temp file.
    with (interrupted / DIAGNOSTICS_LOG).open("ab") as handle:
        handle.write(b'{"iteration":999,"truncated":\xff')
    extra_orphan = interrupted / GAMES_DIR / games_shard_name(3)
    extra_orphan.write_bytes(b"not even valid gzip")
    stale_tmp = interrupted / GAMES_DIR / ".iter-000002.jsonl.gz.deadbeef.tmp"
    stale_tmp.write_bytes(b"partial shard write")

    assert (interrupted / COMMIT_NAME).read_bytes() == boundary_bytes
    assert (interrupted / DIAGNOSTICS_LOG).stat().st_size > committed_offset
    assert (interrupted / GAMES_DIR / games_shard_name(2)).is_file()

    # Pure read-only status calls must ignore uncommitted tail and orphan shards.
    light = run.status(interrupted)
    assert "iterations" not in light
    assert light["progress"]["version"] == 1
    assert len(run.status(interrupted, include_diagnostics=True)["iterations"]) == 1
    assert len(run.status(interrupted, include_games=True)["iterations"]) == 1
    assert (interrupted / DIAGNOSTICS_LOG).stat().st_size > committed_offset
    assert extra_orphan.is_file() and stale_tmp.is_file()

    # Resume truncates uncommitted diagnostics tail, deletes orphans, and replays cleanly.
    run.resume(interrupted)
    resumed = read_commit(interrupted)
    assert resumed["progress"]["version"] == 3
    assert (interrupted / DIAGNOSTICS_LOG).stat().st_size == resumed["history"][
        "diagnostics_bytes"
    ]
    assert not stale_tmp.exists()
    assert sorted(p.name for p in (interrupted / GAMES_DIR).iterdir()) == [
        games_shard_name(1),
        games_shard_name(2),
        games_shard_name(3),
    ]
    assert _logical_iterations(interrupted) == _logical_iterations(control)


def test_crash_before_first_iteration_commit_recovers_from_version_zero(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "v0-crash"
    real_write = run.write_commit
    calls = 0

    def fail_on_first_iteration(path, state):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("crash on iteration 1 commit")
        return real_write(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_on_first_iteration)
        with pytest.raises(OSError, match="iteration 1 commit"):
            run.train(bc_checkpoint, directory, config=small_run, iteration_limit=1)

    assert read_commit(directory)["progress"]["version"] == 0
    assert (directory / DIAGNOSTICS_LOG).stat().st_size > 0
    assert (directory / GAMES_DIR / games_shard_name(1)).is_file()
    assert run.status(directory, include_diagnostics=True)["iterations"] == []
    assert run.status(directory, include_games=True)["iterations"] == []

    run.resume(directory, iteration_limit=1)
    after = read_commit(directory)
    assert after["progress"]["version"] == 1
    assert (directory / DIAGNOSTICS_LOG).stat().st_size == after["history"][
        "diagnostics_bytes"
    ]
    assert len(run.status(directory, include_games=True)["iterations"]) == 1


def test_history_integrity_corruption_is_rejected_without_mutating_files(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    base = tmp_path / "base"
    run.train(bc_checkpoint, base, config=small_run, iteration_limit=2)
    monkeypatch.setattr(run, "collect", lambda *a, **k: pytest.fail("should not collect"))

    # 1. Missing diagnostics.jsonl
    case = tmp_path / "missing-diag"
    shutil.copytree(base, case)
    (case / DIAGNOSTICS_LOG).unlink()
    with pytest.raises(ValueError, match="missing RL diagnostics log"):
        run.resume(case)

    # 2. Truncated diagnostics.jsonl
    case = tmp_path / "short-diag"
    shutil.copytree(base, case)
    original = (case / DIAGNOSTICS_LOG).read_bytes()
    (case / DIAGNOSTICS_LOG).write_bytes(original[:-5])
    with pytest.raises(ValueError, match="shorter than committed offset"):
        run.resume(case)

    # 3. Flipped byte inside committed diagnostics prefix (even with uncommitted tail present)
    case = tmp_path / "corrupt-diag"
    shutil.copytree(base, case)
    corrupted = bytearray(original)
    corrupted[10] ^= 0x01
    corrupted.extend(b'{"uncommitted":true}\n')
    (case / DIAGNOSTICS_LOG).write_bytes(bytes(corrupted))
    with pytest.raises(ValueError, match="diagnostics log integrity"):
        run.resume(case)
    # Failed resume must not truncate or alter the file.
    assert (case / DIAGNOSTICS_LOG).read_bytes() == bytes(corrupted)

    # 4. Missing earlier game shard
    case = tmp_path / "missing-shard"
    shutil.copytree(base, case)
    (case / GAMES_DIR / games_shard_name(1)).unlink()
    with pytest.raises(ValueError, match="missing committed RL games shard"):
        run.resume(case)

    # 5. Tampered earlier game shard
    case = tmp_path / "corrupt-early-shard"
    shutil.copytree(base, case)
    shard1 = case / GAMES_DIR / games_shard_name(1)
    shard1.write_bytes(shard1.read_bytes() + b"x")
    with pytest.raises(ValueError, match="games shard integrity"):
        run.resume(case)

    # 6. Tampered boundary game shard
    case = tmp_path / "corrupt-last-shard"
    shutil.copytree(base, case)
    shard2 = case / GAMES_DIR / games_shard_name(2)
    shard2.write_bytes(shard2.read_bytes() + b"x")
    with pytest.raises(ValueError, match="games shard integrity"):
        run.resume(case)

    # 7. Tampered history anchor in rl_last.pt
    case = tmp_path / "corrupt-anchor"
    shutil.copytree(base, case)
    damaged = deepcopy(read_commit(case))
    damaged["history"]["games_chain_sha256"] = "0" * 64
    write_commit(case, damaged)
    with pytest.raises(ValueError, match="chain hash disagrees"):
        run.resume(case)


def test_schema_v1_readonly_status_export_and_resume_rejection(
    tmp_path, bc_checkpoint, small_run, capsys
):
    v2_dir = tmp_path / "v2"
    run.train(bc_checkpoint, v2_dir, config=small_run, iteration_limit=2)
    v2_commit = read_commit(v2_dir)
    v2_full = run.status(v2_dir, include_games=True)["iterations"]

    # Construct a genuine Schema v1 run directory (embedded iterations, no external history).
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    v1_commit = {
        key: value
        for key, value in v2_commit.items()
        if key not in ("last_diagnostics", "history")
    }
    v1_commit["schema_version"] = LEGACY_SCHEMA_VERSION
    v1_commit["iterations"] = v2_full
    atomic_torch_save(v1_commit, v1_dir / COMMIT_NAME)
    v1_bytes = (v1_dir / COMMIT_NAME).read_bytes()

    # Resume is strictly rejected and leaves the v1 directory untouched.
    with pytest.raises(ValueError, match="schema version 1 is read-only"):
        run.resume(v1_dir)
    assert cli.main(["resume", "--run-dir", str(v1_dir)]) == 1
    assert "schema version 1 is read-only" in capsys.readouterr().err
    assert (v1_dir / COMMIT_NAME).read_bytes() == v1_bytes
    assert not (v1_dir / DIAGNOSTICS_LOG).exists()
    assert not (v1_dir / GAMES_DIR).exists()

    # Status supports lightweight and on-demand history queries on v1.
    light = run.status(v1_dir)
    assert light["schema_version"] == LEGACY_SCHEMA_VERSION
    assert "iterations" not in light
    assert light["last_diagnostics"] == v2_full[-1]["diagnostics"]
    assert light["history"] == {"legacy_embedded": True, "iteration_count": 2}

    diag_only = run.status(v1_dir, include_diagnostics=True)
    assert diag_only["iterations"] == [{"diagnostics": i["diagnostics"]} for i in v2_full]

    single_games = run.status(v1_dir, include_games=True, iteration=2)
    assert single_games["iterations"] == [v2_full[1]]

    capsys.readouterr()
    assert cli.main(["status", "--run-dir", str(v1_dir), "--include-games", "--iteration", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["iterations"] == [v2_full[0]]

    # Export works read-only on v1 and preserves exact Actor weights.
    exported_path = tmp_path / "v1-exported.pt"
    assert cli.main(["export", "--run-dir", str(v1_dir), "--out", str(exported_path)]) == 0
    loaded = load_policy_checkpoint(exported_path)
    assert loaded.metrics["iteration"] == 2
    for key, tensor in v2_commit["models"]["actor"].items():
        torch.testing.assert_close(loaded.model.state_dict()[key], tensor, rtol=0, atol=0)
    assert (v1_dir / COMMIT_NAME).read_bytes() == v1_bytes


def test_status_is_lightweight_and_queries_history_on_demand(
    tmp_path, bc_checkpoint, small_run, monkeypatch, capsys
):
    directory = tmp_path / "ondemand"
    run.train(bc_checkpoint, directory, config=small_run)

    # Default status must not touch diagnostics.jsonl or games/.
    with monkeypatch.context() as patch:
        patch.setattr(
            history,
            "read_committed_diagnostics_prefix",
            lambda *a, **k: pytest.fail("lightweight status read diagnostics.jsonl"),
        )
        patch.setattr(
            history,
            "read_iteration_games",
            lambda *a, **k: pytest.fail("lightweight status read games shard"),
        )
        light = run.status(directory)
        assert light["schema_version"] == SCHEMA_VERSION
        assert "iterations" not in light
        assert light["last_diagnostics"]["collection_version"] == 3

    # Diagnostics-only query must not read any games shards.
    with monkeypatch.context() as patch:
        patch.setattr(
            history,
            "read_iteration_games",
            lambda *a, **k: pytest.fail("diagnostics query read games shard"),
        )
        diag = run.status(directory, include_diagnostics=True, from_iteration=2, to_iteration=3)
        assert [i["diagnostics"]["collection_version"] for i in diag["iterations"]] == [2, 3]
        assert all("games" not in i for i in diag["iterations"])

    # Targeted games query reads ONLY the requested shard.
    loaded_shards = []
    real_read_games = history.read_iteration_games

    def spy_read_games(run_dir, games_ref):
        loaded_shards.append(games_ref["file"])
        return real_read_games(run_dir, games_ref)

    with monkeypatch.context() as patch:
        patch.setattr("mahjong_rl.recovery.read_iteration_games", spy_read_games)
        one = run.status(directory, include_games=True, iteration=2)
    assert loaded_shards == [games_shard_name(2)]
    assert len(one["iterations"]) == 1
    assert len(one["iterations"][0]["games"]) == small_run.games_per_iteration

    # Validation errors on bad status filters and path overlaps.
    for bad_args in (
        ["status", "--run-dir", str(directory), "--iteration", "1", "--from-iteration", "1"],
        ["status", "--run-dir", str(directory), "--iteration", "4"],
        ["status", "--run-dir", str(directory), "--from-iteration", "3", "--to-iteration", "2"],
    ):
        assert cli.main(bad_args) == 1
        assert capsys.readouterr().err

    for bad_export in (
        directory / DIAGNOSTICS_LOG,
        directory / GAMES_DIR / "policy.pt",
    ):
        with pytest.raises(ValueError, match="overlaps"):
            run.export_policy(directory, bad_export)

    for bad_profile in (
        directory / DIAGNOSTICS_LOG,
        directory / GAMES_DIR / "profile",
    ):
        with pytest.raises(ValueError, match="overlaps RL recovery paths"):
            profiling.InvocationProfile(
                profiling.ProfileOptions(bad_profile), directory, "cpu"
            )


def test_checkpoint_and_lightweight_status_remain_o1_over_many_iterations(
    tmp_path, bc_checkpoint, small_run
):
    """Regression test: rl_last.pt size and lightweight status do not grow linearly with N."""
    directory = tmp_path / "scale"
    run.train(bc_checkpoint, directory, config=small_run, iteration_limit=1)
    commit = read_commit(directory)
    assert "iterations" not in commit

    # Synthesize 200 iterations x 128 complete games (25,600 games) through the real
    # HistoryWriter + write_commit path to assert strictly O(1) checkpoint serialization.
    synth_dir = tmp_path / "synth"
    writer = HistoryWriter.initialize(synth_dir)
    base_commit = deepcopy(commit)
    sample_games = run.status(directory, include_games=True)["iterations"][0]["games"]
    template_game = sample_games[0]
    template_diag = deepcopy(commit["last_diagnostics"])

    checkpoint_sizes = {}
    status_sizes = {}
    total_iterations = 200
    games_per_iter = 128

    for ordinal in range(1, total_iterations + 1):
        diag = {**template_diag, "iteration": ordinal, "collection_version": ordinal}
        games = [
            {
                **template_game,
                "iteration": ordinal,
                "collection_version": ordinal,
                "game_id": f"{base_commit['run_id']}-{ordinal:06d}-{idx:04d}",
                "seed": f"{ordinal * games_per_iter + idx:016x}",
            }
            for idx in range(games_per_iter)
        ]
        staged = writer.stage(ordinal, diag, games)
        base_commit["progress"]["version"] = ordinal
        base_commit["last_diagnostics"] = diag
        base_commit["history"] = staged.anchor
        write_commit(synth_dir, base_commit)
        writer.mark_committed(staged)
        if ordinal in (2, 50, 200):
            checkpoint_sizes[ordinal] = (synth_dir / COMMIT_NAME).stat().st_size
            status_sizes[ordinal] = len(
                json.dumps(run.status(synth_dir), allow_nan=False).encode("utf-8")
            )

    # rl_last.pt size stays O(1): difference between iter 2 and iter 200 is only a few bytes
    # from larger integer digits (not megabytes of embedded game history).
    assert abs(checkpoint_sizes[200] - checkpoint_sizes[2]) < 512
    assert abs(status_sizes[200] - status_sizes[2]) < 128

    # Verify full fidelity of gzipped game shards (no field stripping).
    shard_200 = synth_dir / GAMES_DIR / games_shard_name(200)
    raw_lines = gzip.decompress(shard_200.read_bytes()).decode("utf-8").splitlines()
    assert len(raw_lines) == games_per_iter
    decoded = json.loads(raw_lines[-1])
    assert decoded.keys() == template_game.keys()
    assert decoded["seed"] == f"{200 * games_per_iter + 127:016x}"
