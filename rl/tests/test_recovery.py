import hashlib
import json
import shutil
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import mahjong_bc.checkpoint as bc_io
import pytest
import torch
from mahjong_bc.policy import build_policy
from mahjong_eval.execution import ExecutionError
from mahjong_rl import cli, profiling, rollout, run
from mahjong_rl.config import U64_MAX, TrainConfig
from mahjong_rl.planning import Snapshot
from mahjong_rl.recovery import COMMIT_NAME, SNAPSHOT_DIR, read_commit, write_commit


@pytest.fixture
def small_run():
    return TrainConfig(
        games_per_iteration=1,
        mode_weights=(0, 1, 0),
        epochs=1,
        minibatch_size=128,
        batch_size=16,
        concurrent_games=1,
        ppo_iterations=1,
        history_capacity=1,
    )


def equal(expected, actual):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            equal(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        assert len(expected) == len(actual)
        for a, b in zip(expected, actual, strict=True):
            equal(a, b)
    else:
        assert expected == actual


def verify_pool(directory, commit):
    for entry in commit["pool"]:
        snapshot = Snapshot(**entry)
        path = directory / SNAPSHOT_DIR / snapshot.filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == snapshot.sha256


def logical_state(commit):
    value = deepcopy(commit)
    value.pop("budget_extensions")
    for entry in value["pool"]:
        entry.pop("sha256")
    for iteration in value["iterations"]:
        for game in iteration["games"]:
            if game["opponent"] is not None:
                game["opponent"].pop("sha256")
    return value


def trace_actions(monkeypatch):
    real = rollout.execute_games
    traces = []

    def traced(*args, **kwargs):
        result = real(*args, **kwargs, trace=True)
        traces.append([(game.game_id, game.trace) for game in result.games])
        return result

    monkeypatch.setattr(rollout, "execute_games", traced)
    return traces


def fail_collection(*args, **kwargs):
    raise RuntimeError("injected collection failure")


def test_atomic_replay_after_optimizer_and_snapshot_publication(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    initial = tmp_path / "initial"
    with monkeypatch.context() as patch:
        patch.setattr(run, "collect", fail_collection)
        with pytest.raises(RuntimeError, match="injected collection"):
            run.train(bc_checkpoint, initial, config=small_run)
    assert read_commit(initial)["progress"]["version"] == 0
    verify_pool(initial, read_commit(initial))
    interrupted = tmp_path / "interrupted"
    control = tmp_path / "control"
    shutil.copytree(initial, interrupted)
    shutil.copytree(initial, control)
    bc_checkpoint.unlink()
    traces = trace_actions(monkeypatch)
    run.resume(control)
    control_state = read_commit(control)
    assert len(traces) == 2
    warmup_trace, ppo_trace = traces[:]
    traces.clear()
    run.resume(interrupted, iteration_limit=1)
    boundary = read_commit(interrupted)
    boundary_bytes = (interrupted / COMMIT_NAME).read_bytes()
    assert boundary["progress"]["version"] == 1

    def fail_after_optimizers(path, state):
        assert state["progress"]["version"] == 2
        assert state["optimizers"]["actor"]["state"]
        assert any(
            not torch.equal(t, boundary["models"]["actor"][key])
            for key, t in state["models"]["actor"].items()
        )
        verify_pool(path, state)
        raise OSError("injected commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_after_optimizers)
        with pytest.raises(OSError, match="injected commit"):
            run.resume(interrupted)
    assert (interrupted / COMMIT_NAME).read_bytes() == boundary_bytes
    assert [
        entry["publication_index"] for entry in read_commit(interrupted)["pool"]
    ] == [0]
    assert len(list((interrupted / SNAPSHOT_DIR).glob("*.pt"))) == 2
    run.resume(interrupted)
    replay = read_commit(interrupted)
    assert traces == [warmup_trace, ppo_trace, ppo_trace]
    verify_pool(control, control_state)
    verify_pool(interrupted, replay)
    equal(logical_state(control_state), logical_state(replay))
    assert replay["iterations"][0]["games"][0]["opponent"]["publication_index"] == 0
    assert replay["pool"][0]["publication_index"] == 1
    assert (
        interrupted / SNAPSHOT_DIR / Snapshot(**boundary["pool"][0]).filename
    ).is_file()


def test_exhausted_extension_matches_uninterrupted_longer_budget(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="a" * 32))
    short = tmp_path / "short"
    long = tmp_path / "long"
    traces = trace_actions(monkeypatch)
    run.train(
        bc_checkpoint,
        long,
        config=replace(small_run, ppo_iterations=2, publication_interval=2),
    )
    long_traces = traces[:]
    traces.clear()
    run.train(bc_checkpoint, short, config=replace(small_run, publication_interval=2))
    before = read_commit(short)
    assert before["progress"]["ppo"] == 1
    assert [item["publication_index"] for item in before["pool"]] == [0]
    assert len(list((short / SNAPSHOT_DIR).glob("*.pt"))) == 1

    with monkeypatch.context() as patch:
        patch.setattr(run, "collect", fail_collection)
        with pytest.raises(RuntimeError, match="injected collection"):
            run.resume(short, ppo_iterations=2)
    extended = read_commit(short)
    assert extended["budget_extensions"] == [
        {
            "old_total": 1,
            "new_total": 2,
            "completed_warmup": 1,
            "completed_ppo": 1,
        }
    ]
    expected = {
        **before,
        "config": {**before["config"], "ppo_iterations": 2},
        "budget_extensions": extended["budget_extensions"],
    }
    equal(expected, extended)
    with pytest.raises(ValueError, match="budget cannot decrease"):
        run.resume(short, ppo_iterations=1)

    run.resume(short, iteration_limit=1)
    final = read_commit(short)
    assert final["progress"]["warmup"] == 1 and final["progress"]["ppo"] == 2
    assert traces == long_traces
    control = read_commit(long)
    verify_pool(long, control)
    verify_pool(short, final)
    equal(logical_state(control), logical_state(final))
    assert len(list((short / SNAPSHOT_DIR).glob("*.pt"))) == 2


def test_reject_bad_artifacts_source_runtime_and_state_before_collection(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "check"
    run.train(bc_checkpoint, directory, config=small_run, iteration_limit=1)
    commit = read_commit(directory)
    artifact = directory / SNAPSHOT_DIR / Snapshot(**commit["pool"][0]).filename
    contents = artifact.read_bytes()
    monkeypatch.setattr(run, "collect", fail_collection)
    artifact.unlink()
    with pytest.raises(ValueError, match="cannot read checkpoint"):
        run.resume(directory)
    artifact.write_bytes(b"".join((contents, b"trailing bytes change the hash")))
    with pytest.raises(ValueError, match="snapshot integrity"):
        run.resume(directory)
    artifact.write_bytes(contents)

    for identity in ("source", "runtime", "dependencies"):
        damaged = deepcopy(commit)
        damaged["compatibility"][identity].clear()
        write_commit(directory, damaged)
        with pytest.raises(ValueError, match=f"incompatible RL recovery {identity}"):
            run.resume(directory)
    for group in ("actor", "critic", "reference"):
        damaged = deepcopy(commit)
        next(iter(damaged["models"][group].values())).fill_(float("nan"))
        write_commit(directory, damaged)
        with pytest.raises(ValueError, match="nonfinite state"):
            run.resume(directory)
    damaged = deepcopy(commit)
    next(iter(damaged["optimizers"]["critic"]["state"].values()))["exp_avg"].fill_(
        float("inf")
    )
    write_commit(directory, damaged)
    with pytest.raises(ValueError, match="optimizer contains nonfinite"):
        run.resume(directory)
    damaged = deepcopy(commit)
    damaged["progress"]["seed_cursor"] += 1
    write_commit(directory, damaged)
    with pytest.raises(ValueError, match="cursor disagrees"):
        run.resume(directory)


def test_rejects_incompatible_checkpoints_and_execution_failure_is_uncommitted(
    tmp_path, bc_checkpoint, small_run
):
    directory = tmp_path / "reject"
    directory.mkdir()
    bc_io.save_checkpoint(directory / COMMIT_NAME, build_policy(seed=1), role="policy")
    with pytest.raises(ValueError, match="not a supported RL"):
        run.resume(directory)
    with pytest.raises(ValueError, match="suit-rank-resnet"):
        run.train(directory / COMMIT_NAME, tmp_path / "mlp", config=small_run)
    directory = tmp_path / "limit"
    with pytest.raises(ExecutionError, match="decision limit"):
        run.train(bc_checkpoint, directory, config=replace(small_run, decision_limit=1))
    assert run.status(directory)["iterations"] == []


def test_warmup_ordinals_and_an_exhausted_seed_cursor(
    tmp_path, bc_checkpoint, small_run
):
    warmup_only = tmp_path / "warmup"
    config = replace(small_run, warmup_iterations=2)
    run.train(bc_checkpoint, warmup_only, config=config, iteration_limit=1)
    first = read_commit(warmup_only)
    run.resume(warmup_only, iteration_limit=1)
    second = read_commit(warmup_only)
    assert [
        (i["diagnostics"]["phase"], i["diagnostics"]["collection_version"])
        for i in second["iterations"]
    ] == [
        ("warmup", 1),
        ("warmup", 2),
    ]
    equal(first["models"]["actor"], second["models"]["actor"])
    assert not second["optimizers"]["actor"]["state"]

    exhausted = tmp_path / "exhausted"
    run.train(
        bc_checkpoint,
        exhausted,
        config=replace(small_run, train_seed_start=U64_MAX),
        iteration_limit=1,
    )
    last = read_commit(exhausted)
    assert last["iterations"][0]["games"][0]["seed"] == "ffffffffffffffff"
    assert last["progress"]["seed_cursor"] is None
    with pytest.raises(ValueError, match="train seed cursor exhausted"):
        run.resume(exhausted)
    equal(last, read_commit(exhausted))


def test_accepts_compatible_best_checkpoint(
    tmp_path, small_model, small_run, monkeypatch
):
    # Format 2 is still a compatible frozen BC input for the best role.
    path = tmp_path / "best.pt"
    payload = bc_io.build_payload(small_model, role="policy")
    bc_io.atomic_torch_save(
        {**payload, "role": "best", "checkpoint_format_version": 2}, path
    )
    directory = tmp_path / "init"
    monkeypatch.setattr(run, "collect", fail_collection)
    with pytest.raises(RuntimeError, match="injected collection"):
        run.train(path, directory, config=small_run)
    state = read_commit(directory)
    assert state["initial_checkpoint"]["role"] == "best"
    equal(small_model.state_dict(), state["models"]["actor"])


@pytest.mark.parametrize("trace", [False, True])
def test_profile_window_and_replay_equivalence(tmp_path, bc_checkpoint, small_run, trace):
    config = replace(
        small_run, games_per_iteration=3, mode_weights=(1, 1, 1), ppo_iterations=2
    )
    control = tmp_path / "control"
    profiled = tmp_path / "profiled"
    run.train(bc_checkpoint, control, config=config, iteration_limit=1)
    shutil.copytree(control, profiled)
    run.resume(control)

    output = tmp_path / "profile"
    args = [
        "resume",
        "--run-dir", str(profiled),
        "--profile-out", str(output),
        "--profile-skip", "1",
        "--profile-iterations", "3",
        "--iteration-limit", "2",
    ]
    if trace:
        args.append("--profile-trace")
    assert cli.main(args) == 0
    expected, actual = read_commit(control), read_commit(profiled)
    equal(logical_state(expected), logical_state(actual))
    verify_pool(profiled, actual)

    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert plan["starting_progress"]["version"] == 1
    assert plan["run_id"] == actual["run_id"]
    assert plan["config"] == json.loads(json.dumps(actual["config"]))
    assert plan["trace_activities"] == (["CPU"] if trace else [])
    assert plan["profile_iterations"] == 3 and plan["iteration_limit"] == 2
    record = json.loads((output / "iteration-000003.json").read_text(encoding="utf-8"))
    assert record["phase"] == "ppo"
    assert record["iteration"] == 3 and record["invocation_iteration"] == 2
    assert set(record["stage_seconds"]) == {
        "plan", "history", "rollout", "optimize", "publish_snapshot", "commit"
    }
    assert all(
        0 < value <= record["iteration_seconds"]
        for value in record["stage_seconds"].values()
    )
    execution = record["execution"]
    assert execution["env_resets"] == 3
    assert execution["env_steps"] > 0
    assert execution["policies"]["T"]["teacher_queries"] > 0
    learner = execution["policies"]["N"]
    assert learner["selector_batches"] > 0
    assert learner["selector_rows"] == sum(
        mode["eligible"] for mode in record["mode_counts"].values()
    )
    assert record["rollout_games_per_second"] == 3 / record["stage_seconds"]["rollout"]
    files = {"plan.json", "iteration-000003.json"}
    if trace:
        trace_name = "iteration-000003.trace.json"
        assert record["trace"] == trace_name
        trace_path = output / trace_name
        events = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
        assert {"rl.iteration", "rl.rollout", "rl.optimize", "rl.commit"} <= {
            event.get("name") for event in events
        }
        files.add(trace_name)
    else:
        assert record["trace"] is None
    assert {item.name for item in output.iterdir()} == files


def test_profile_artifacts_follow_commit_boundary(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "run"
    interrupted = tmp_path / "interrupted-profile"
    config = replace(small_run, decision_limit=1)
    with pytest.raises(ExecutionError, match="decision limit"):
        run.train(
            bc_checkpoint,
            directory,
            config=config,
            profiling=profiling.ProfileOptions(interrupted),
        )
    assert read_commit(directory)["progress"]["version"] == 0
    assert {p.name for p in interrupted.iterdir()} == {"plan.json"}

    def fail_sidecar(*args, **kwargs):
        raise OSError("injected profiling failure")

    directory = tmp_path / "healthy"
    monkeypatch.setattr(profiling.IterationProfile, "publish", fail_sidecar)
    with pytest.raises(OSError, match="injected profiling failure"):
        run.train(
            bc_checkpoint,
            directory,
            config=small_run,
            profiling=profiling.ProfileOptions(tmp_path / "failed-sidecar"),
        )
    warmup = read_commit(directory)
    assert warmup["progress"]["version"] == 1
    run.resume(directory)
    assert read_commit(directory)["iterations"][0] == warmup["iterations"][0]


def test_invalid_profile_options_do_not_advance_run(
    tmp_path, bc_checkpoint, small_run, capsys
):
    directory = tmp_path / "run"
    run.train(bc_checkpoint, directory, config=small_run, iteration_limit=1)
    args = ["resume", "--run-dir", str(directory), "--ppo-iterations", "2"]
    before = (directory / COMMIT_NAME).read_bytes()
    output = ["--profile-out", str(tmp_path / "new")]
    cases = [
        (["--profile-trace"], "require --profile-out"),
        ([*output, "--profile-skip", "-1"], "profile skip"),
        ([*output, "--profile-iterations", "0"], "profile iterations"),
        (["--profile-out", str(directory / SNAPSHOT_DIR / "profile")], "overlaps RL recovery"),
        (["--profile-out", str(directory.parent)], "overlaps RL recovery"),
        (["--profile-out", str(bc_checkpoint)], "profile output already exists"),
    ]
    for options, message in cases:
        assert cli.main([*args, *options]) == 1
        assert message in capsys.readouterr().err
        assert (directory / COMMIT_NAME).read_bytes() == before
