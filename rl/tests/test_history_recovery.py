"""Recovery and read-only queries for external iteration history."""

import io
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mahjong_bc.checkpoint import atomic_torch_save, load_policy_checkpoint
from mahjong_rl import cli, profiling, run
from mahjong_rl.config import TrainConfig
from mahjong_rl.history import DIAGNOSTICS_LOG, GAMES_DIR, games_shard_name
from mahjong_rl.recovery import COMMIT_NAME, read_commit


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


def test_resume_discards_writes_before_first_iteration_commit(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "run"
    write_commit = run.write_commit

    def interrupted(path, state):
        if state["progress"]["version"]:
            raise OSError("crash on iteration 1 commit")
        write_commit(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", interrupted)
        with pytest.raises(OSError, match="iteration 1 commit"):
            run.train(bc_checkpoint, directory, config=small_run, iteration_limit=1)

    assert (directory / DIAGNOSTICS_LOG).stat().st_size > 0
    assert (directory / GAMES_DIR / games_shard_name(1)).is_file()
    assert run.status(directory, include_games=True)["iterations"] == []

    run.resume(directory, iteration_limit=1)
    assert len(run.status(directory, include_games=True)["iterations"]) == 1


def test_resume_rejects_damaged_boundary_before_cleanup(tmp_path, bc_checkpoint, small_run):
    base = tmp_path / "base"
    run.train(bc_checkpoint, base, config=small_run, iteration_limit=2)
    committed = (base / DIAGNOSTICS_LOG).read_bytes()
    start = read_commit(base)["history"]["last_diagnostics_offset"]
    shard = Path(GAMES_DIR) / games_shard_name(2)
    for name, damaged_path, damage, error in (
        ("short-log", DIAGNOSTICS_LOG, committed[:-1], "shorter"),
        ("bad-log", DIAGNOSTICS_LOG, committed[:start] + b"!" + committed[start + 1 :] + b"tail", "boundary integrity"),
        ("missing-shard", shard, None, "missing committed"),
        ("bad-shard", shard, b"!", "shard integrity"),
    ):
        directory = tmp_path / name
        shutil.copytree(base, directory)
        (directory / DIAGNOSTICS_LOG).write_bytes(committed + b"tail")
        orphan = directory / GAMES_DIR / games_shard_name(3)
        orphan.write_bytes(b"uncommitted")
        path = directory / damaged_path
        if damage is None:
            path.unlink()
        else:
            path.write_bytes(damage)
        before = (directory / DIAGNOSTICS_LOG).read_bytes()
        with pytest.raises(ValueError, match=error):
            run.resume(directory)
        assert orphan.is_file()
        assert (directory / DIAGNOSTICS_LOG).read_bytes() == before


@pytest.mark.parametrize("damage", ["old-log-entry", "old-game-shard"])
def test_verify_history_detects_damage_outside_resume_boundary(
    tmp_path, bc_checkpoint, small_run, capsys, damage
):
    directory = tmp_path / "run"
    run.train(bc_checkpoint, directory, config=small_run, iteration_limit=2)
    log = directory / DIAGNOSTICS_LOG
    committed = log.read_bytes()
    if damage == "old-log-entry":
        # Change a valid JSON value without altering framing or the boundary offset.
        changed = committed.replace(b'"phase":"warmup"', b'"phase":"edited"', 1)
        assert changed != committed
        log.write_bytes(changed)
        error = "diagnostics chain integrity"
    else:
        (directory / GAMES_DIR / games_shard_name(1)).write_bytes(b"damaged")
        error = "shard integrity"

    assert run.resume(directory)["progress"]["version"] == 3
    before = log.read_bytes() + b"torn tail"
    log.write_bytes(before)
    assert cli.main(["verify-history", "--run-dir", str(directory)]) == 1
    assert error in capsys.readouterr().err
    assert log.read_bytes() == before


def test_schema_v1_readonly_status_and_export(tmp_path, bc_checkpoint, small_run):
    directory = tmp_path / "v2"
    run.train(bc_checkpoint, directory, config=small_run, iteration_limit=2)
    legacy = read_commit(directory)
    legacy["schema_version"] = 1
    del legacy["history"], legacy["last_diagnostics"]
    legacy["iterations"] = run.status(directory, include_games=True)["iterations"]
    v1 = tmp_path / "v1"
    atomic_torch_save(legacy, v1 / COMMIT_NAME)
    before = (v1 / COMMIT_NAME).read_bytes()

    with pytest.raises(ValueError, match="schema version 1 is read-only"):
        run.resume(v1)
    assert run.status(v1)["last_diagnostics"] == legacy["iterations"][-1]["diagnostics"]
    assert run.status(v1, include_games=True, iteration=2)["iterations"] == legacy["iterations"][1:]
    exported_path = tmp_path / "policy.pt"
    run.export_policy(v1, exported_path)
    loaded = load_policy_checkpoint(exported_path)
    torch.testing.assert_close(loaded.model.state_dict(), legacy["models"]["actor"], rtol=0, atol=0)
    assert list(v1.iterdir()) == [v1 / COMMIT_NAME]
    assert (v1 / COMMIT_NAME).read_bytes() == before


def test_status_reads_only_requested_history(tmp_path, bc_checkpoint, small_run, capsys):
    directory = tmp_path / "run"
    run.train(bc_checkpoint, directory, config=small_run)
    commit = read_commit(directory)
    log = directory / DIAGNOSTICS_LOG
    moved = log.rename(tmp_path / log.name)
    assert "iterations" not in commit
    status = run.status(directory)
    assert "iterations" not in status
    assert status["last_diagnostics"]["collection_version"] == 3
    moved.rename(log)

    (directory / GAMES_DIR / games_shard_name(1)).unlink()
    diag = run.status(directory, from_iteration=2, to_iteration=3)["iterations"]
    assert [item["diagnostics"]["collection_version"] for item in diag] == [2, 3]
    assert all("games" not in item for item in diag)
    assert len(run.status(directory, include_diagnostics=True)["iterations"]) == 3
    selected = run.status(directory, include_games=True, iteration=2)["iterations"]
    assert len(selected) == 1 and selected[0]["diagnostics"] == diag[0]["diagnostics"]
    assert len(selected[0]["games"]) == small_run.games_per_iteration
    with pytest.raises(ValueError, match="missing committed"):
        run.status(directory, include_games=True)

    for args in (
        ["--iteration", "1", "--from-iteration", "1"],
        ["--iteration", "4"],
        ["--from-iteration", "3", "--to-iteration", "2"],
    ):
        assert cli.main(["status", "--run-dir", str(directory), *args]) == 1
        assert capsys.readouterr().err

    for path in (log, directory / GAMES_DIR / "output"):
        with pytest.raises(ValueError, match="overlaps"):
            run.export_policy(directory, path)
        with pytest.raises(ValueError, match="overlaps RL recovery paths"):
            profiling.InvocationProfile(profiling.ProfileOptions(path), directory, "cpu")


def test_long_run_keeps_checkpoint_and_boundary_io_bounded(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "long-run"
    log = directory / DIAGNOSTICS_LOG
    games = directory / GAMES_DIR
    game_reads, log_reads = [], []
    open_path = Path.open

    class MeasuredLog(io.FileIO):
        def read(self, size=-1):
            offset = self.tell()
            data = super().read(size)
            log_reads.append((offset, len(data)))
            return data

    def track_open(path, mode="r", *args, **kwargs):
        if "r" in mode and path == log:
            return MeasuredLog(path, mode)
        if "r" in mode and path.parent == games:
            game_reads.append(path.name)
        return open_path(path, mode, *args, **kwargs)

    def reject_game_listing(list_directory):
        def wrapped(path="."):
            if not isinstance(path, int) and Path(path) == games:
                pytest.fail("training or recovery enumerated the games directory")
            return list_directory(path)

        return wrapped

    monkeypatch.setattr(Path, "open", track_open)
    monkeypatch.setattr(os, "scandir", reject_game_listing(os.scandir))
    monkeypatch.setattr(os, "listdir", reject_game_listing(os.listdir))

    def inspect(ordinal):
        assert not game_reads and not log_reads
        state = run.status(directory)
        assert state["progress"]["version"] == ordinal
        assert "iterations" not in state
        run.export_policy(directory, tmp_path / "policy.pt")
        assert not game_reads and not log_reads
        return state["history"], (directory / COMMIT_NAME).stat().st_size

    def resume_at(ordinal, anchor, steps):
        result = run.resume(directory, iteration_limit=steps)
        assert result["progress"]["version"] == ordinal + steps
        start = anchor["last_diagnostics_offset"]
        assert log_reads == [(start, anchor["diagnostics_bytes"] - start)]
        assert game_reads == [games_shard_name(ordinal)]
        log_reads.clear()
        game_reads.clear()
        return result["history"]

    # Use real native rollout, PPO, and checkpoint commits, keeping the active pool fixed.
    config = replace(
        small_run, games_per_iteration=1, mode_weights=(0, 1, 0),
        ppo_iterations=128, publication_interval=256, history_capacity=1,
    )
    run.train(bc_checkpoint, directory, config=config, iteration_limit=2)
    small_anchor, small_checkpoint = inspect(2)
    boundary = resume_at(2, small_anchor, 1)
    resume_at(3, boundary, 125)
    large_anchor, large_checkpoint = inspect(128)
    assert large_anchor["diagnostics_bytes"] > 25 * small_anchor["diagnostics_bytes"]
    assert large_checkpoint < small_checkpoint + 4096
    resume_at(128, large_anchor, 1)

    assert run.verify_history(directory)["verified_iterations"] == 129
    assert game_reads == [games_shard_name(ordinal) for ordinal in range(1, 130)]
