import gzip
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import mahjong_bc.checkpoint as bc_io
import pytest
import torch
from mahjong_bc import build_policy
from mahjong_eval.execution import ExecutionError
from mahjong_rl import (
    _optimize_batches,
    _optimize_runtime,
    _rollout_runtime,
    cli,
    profiling,
    rollout,
    run,
)
from mahjong_rl.config import U64_MAX, ScheduleConfig, TrainConfig
from mahjong_rl.history import DIAGNOSTICS_LOG, GAMES_DIR, PENDING_SHARD, games_shard_name
from mahjong_rl.planning import Snapshot
from mahjong_rl.recovery import COMMIT_NAME, SNAPSHOT_DIR, read_commit, write_commit

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available()
    or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"),
    reason="requires CUDA with a deterministic cuBLAS workspace",
)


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


def logical_state(commit, directory):
    value = deepcopy(commit)
    value.pop("budget_extensions")
    for entry in value["pool"]:
        entry.pop("sha256")
    value.pop("history")
    value["iterations"] = run.status(directory, include_games=True)["iterations"]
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


def test_post_commit_is_detached_and_numerically_neutral(tmp_path, bc_checkpoint, small_run, monkeypatch):
    control, observed = tmp_path / "control", tmp_path / "observed"
    run.train(bc_checkpoint, control, config=replace(small_run, ppo_iterations=3), iteration_limit=1)
    shutil.copytree(control, observed)
    run.resume(control)
    seen = []

    def observe(summary, seconds):
        committed = read_commit(observed)
        assert summary["history"] == committed["history"]
        assert seconds > 0
        seen.append(summary["progress"]["version"])
        summary["progress"].clear()
        summary["pool"].clear()
        summary["config"].clear()
        return False

    def fail_commit(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_commit)
        with pytest.raises(OSError, match="disk full"):
            run.resume(observed, post_commit=observe)
    assert not seen
    run.resume(observed, post_commit=observe)
    assert seen == [2, 3, 4]
    equal(logical_state(read_commit(control), control), logical_state(read_commit(observed), observed))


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

    output = tmp_path / "interrupted-profile"
    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_after_optimizers)
        with pytest.raises(OSError, match="injected commit"):
            run.resume(interrupted, profiling=profiling.ProfileOptions(output))
    assert {item.name for item in output.iterdir()} == {"plan.json"}
    assert (interrupted / COMMIT_NAME).read_bytes() == boundary_bytes
    assert [
        entry["publication_index"] for entry in read_commit(interrupted)["pool"]
    ] == [0]
    assert len(list((interrupted / SNAPSHOT_DIR).glob("*.pt"))) == 2
    games_dir = interrupted / GAMES_DIR
    orphan = games_dir / games_shard_name(2)
    assert orphan.is_file()
    temp = games_dir / PENDING_SHARD
    temp.write_bytes(b"incomplete shard")
    log = interrupted / DIAGNOSTICS_LOG
    with log.open("ab") as handle:
        handle.write(b'{"torn":\xff')
    uncommitted = log.read_bytes()
    assert len(uncommitted) > boundary["history"]["diagnostics_bytes"]
    assert len(run.status(interrupted, include_games=True)["iterations"]) == 1
    assert log.read_bytes() == uncommitted and orphan.exists() and temp.exists()
    run.resume(interrupted)
    replay = read_commit(interrupted)
    assert log.stat().st_size == replay["history"]["diagnostics_bytes"]
    assert not temp.exists()
    assert traces == [warmup_trace, ppo_trace, ppo_trace]
    verify_pool(control, control_state)
    verify_pool(interrupted, replay)
    equal(logical_state(control_state, control), logical_state(replay, interrupted))
    replay_full = run.status(interrupted, include_games=True)
    assert replay_full["iterations"][0]["games"][0]["opponent"]["publication_index"] == 0
    assert replay["pool"][0]["publication_index"] == 1
    assert (
        interrupted / SNAPSHOT_DIR / Snapshot(**boundary["pool"][0]).filename
    ).is_file()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_nonfinite_adam_state_preserves_ppo_boundary(
    device, tmp_path, bc_checkpoint, small_run, monkeypatch
):
    interrupted, control = tmp_path / "interrupted", tmp_path / "control"
    run.train(
        bc_checkpoint,
        interrupted,
        config=replace(small_run, device=device),
        iteration_limit=1,
    )
    shutil.copytree(interrupted, control)
    committed = (interrupted / COMMIT_NAME).read_bytes()
    step = torch.optim.AdamW.step

    def poison_after_step(optimizer, *args, **kwargs):
        result = step(optimizer, *args, **kwargs)
        next(iter(optimizer.state.values()))["exp_avg"].fill_(float("inf"))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", poison_after_step)
        with pytest.raises(ValueError, match="updated optimizer"):
            run.resume(interrupted)
    assert (interrupted / COMMIT_NAME).read_bytes() == committed
    assert len(list((interrupted / SNAPSHOT_DIR).glob("*.pt"))) == 1

    run.resume(interrupted)
    run.resume(control)
    actual = read_commit(interrupted)
    verify_pool(interrupted, actual)
    equal(logical_state(read_commit(control), control), logical_state(actual, interrupted))


def test_exhausted_extension_preserves_schedules_and_replay(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    config = replace(
        small_run,
        publication_interval=2,
        actor_lr_schedule=ScheduleConfig("cosine", end_factor=0.1, horizon=3),
        critic_lr_schedule=ScheduleConfig("linear", end_factor=0.2, horizon=2),
        entropy_schedule=ScheduleConfig("linear", end_factor=0.0, horizon=2),
    )
    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="a" * 32))
    short = tmp_path / "short"
    long = tmp_path / "long"
    traces = trace_actions(monkeypatch)
    run.train(
        bc_checkpoint,
        long,
        config=replace(config, ppo_iterations=4),
    )
    long_traces = traces[:]
    traces.clear()
    run.train(bc_checkpoint, short, config=config)
    before = read_commit(short)
    assert before["progress"]["ppo"] == 1
    assert [item["publication_index"] for item in before["pool"]] == [0]
    assert len(list((short / SNAPSHOT_DIR).glob("*.pt"))) == 1

    with monkeypatch.context() as patch:
        patch.setattr(run, "collect", fail_collection)
        with pytest.raises(RuntimeError, match="injected collection"):
            run.resume(short, ppo_iterations=4)
    extended = read_commit(short)
    assert extended["budget_extensions"] == [
        {
            "old_total": 1,
            "new_total": 4,
            "completed_warmup": 1,
            "completed_ppo": 1,
        }
    ]
    expected = {
        **before,
        "config": {**before["config"], "ppo_iterations": 4},
        "budget_extensions": extended["budget_extensions"],
    }
    equal(expected, extended)
    with pytest.raises(ValueError, match="budget cannot decrease"):
        run.resume(short, ppo_iterations=1)

    # Resume once more after an iteration with non-base coefficients.
    run.resume(short, iteration_limit=1)
    run.resume(short)
    final = read_commit(short)
    assert final["progress"]["warmup"] == 1 and final["progress"]["ppo"] == 4
    assert traces == long_traces
    control = read_commit(long)
    verify_pool(long, control)
    verify_pool(short, final)
    equal(logical_state(control, long), logical_state(final, short))
    assert len(list((short / SNAPSHOT_DIR).glob("*.pt"))) == 3

    iterations = run.status(short, include_diagnostics=True)["iterations"]
    warmup, *ppo = [entry["diagnostics"] for entry in iterations]
    assert warmup["actor_lr"] is warmup["entropy_coef"] is None
    assert warmup["critic_lr"] == config.critic_optimizer.lr
    assert [d["actor_lr"] for d in ppo] == pytest.approx(
        [1e-4, 0.775e-4, 0.325e-4, 0.1e-4]
    )
    assert [d["critic_lr"] for d in ppo] == pytest.approx([3e-4, 1.8e-4, 0.6e-4, 0.6e-4])
    assert [d["entropy_coef"] for d in ppo] == pytest.approx([0.01, 0.005, 0.0, 0.0])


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

    damaged = deepcopy(commit)
    damaged["compatibility"]["runtime"]["device"] = "cuda:0"
    write_commit(directory, damaged)
    with pytest.raises(ValueError, match="incompatible RL recovery device"):
        run.resume(directory)
    damaged = deepcopy(commit)
    damaged["compatibility"]["source"]["native"]["sha256"] = "0" * 64
    write_commit(directory, damaged)
    with pytest.raises(ValueError, match="incompatible RL recovery source"):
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


def test_history_is_verified_once_per_invocation_and_rotates(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "history"
    config = replace(small_run, history_capacity=2, ppo_iterations=4)
    original_load = run.load_snapshot
    loads = []

    def load(directory, snapshot, commit, config):
        loads.append(snapshot.publication_index)
        return original_load(directory, snapshot, commit, config)

    monkeypatch.setattr(run, "load_snapshot", load)
    run.train(bc_checkpoint, directory, config=config, iteration_limit=3)
    assert loads == []
    before = read_commit(directory)
    assert [entry["publication_index"] for entry in before["pool"]] == [1, 2]

    run.resume(directory)
    assert loads == [1, 2]
    state = read_commit(directory)
    assert [entry["publication_index"] for entry in state["pool"]] == [3, 4]
    verify_pool(directory, state)


def test_rejects_incompatible_checkpoints_and_execution_failure_is_uncommitted(
    tmp_path, bc_checkpoint, small_run
):
    directory = tmp_path / "reject"
    directory.mkdir()
    bc_io.save_checkpoint(directory / COMMIT_NAME, build_policy(seed=1), role="policy")
    with pytest.raises(ValueError, match="not a supported RL"):
        run.resume(directory)
    last_ckpt = tmp_path / "last.pt"
    bc_io.save_checkpoint(last_ckpt, build_policy(seed=5), role="last")
    with pytest.raises(ValueError, match="best or policy"):
        run.train(last_ckpt, tmp_path / "bad-role", config=small_run)
    assert not (tmp_path / "bad-role" / COMMIT_NAME).exists()
    with pytest.raises(ValueError, match="Encoding v2"):
        run.train(
            bc_checkpoint,
            tmp_path / "v1-window",
            config=replace(small_run, max_history_len=16),
        )
    assert not (tmp_path / "v1-window" / COMMIT_NAME).exists()

    mlp_dir = tmp_path / "mlp"
    run.train(
        directory / COMMIT_NAME,
        mlp_dir,
        config=replace(small_run, warmup_iterations=1, ppo_iterations=1),
        iteration_limit=1,
    )
    assert run.status(mlp_dir)["progress"]["version"] == 1
    directory = tmp_path / "limit"
    with pytest.raises(ExecutionError, match="decision limit"):
        run.train(bc_checkpoint, directory, config=replace(small_run, decision_limit=1))
    assert run.status(directory)["progress"]["version"] == 0
    assert run.status(directory, include_diagnostics=True)["iterations"] == []


def test_warmup_ordinals_and_an_exhausted_seed_cursor(
    tmp_path, bc_checkpoint, small_run
):
    warmup_only = tmp_path / "warmup"
    config = replace(small_run, warmup_iterations=2)
    run.train(bc_checkpoint, warmup_only, config=config, iteration_limit=1)
    first = read_commit(warmup_only)
    output = tmp_path / "测试_timing"
    run.resume(
        warmup_only, iteration_limit=1, profiling=profiling.ProfileOptions(output)
    )
    second = read_commit(warmup_only)
    record = json.loads((output / "iteration-000002.json").read_text(encoding="utf-8"))
    assert record["phase"] == "warmup" and record["trace"] is None
    opt = record["optimize"]
    assert opt["actor_updates"] == opt["actor_update_seconds"] == 0
    assert all(
        seconds == 0
        for key, seconds in opt.items()
        if key.startswith("actor_") and key.endswith("_seconds")
    )
    assert opt["critic_updates"] > 0
    assert opt["critic_step_seconds"] > 0
    second_diag = run.status(warmup_only, include_diagnostics=True)["iterations"]
    assert [
        (i["diagnostics"]["phase"], i["diagnostics"]["collection_version"])
        for i in second_diag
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
    last_full = run.status(exhausted, include_games=True)
    assert last_full["iterations"][0]["games"][0]["seed"] == "ffffffffffffffff"
    assert last["progress"]["seed_cursor"] is None
    with pytest.raises(ValueError, match="train seed cursor exhausted"):
        run.resume(exhausted)
    equal(last, read_commit(exhausted))


def test_accepts_compatible_best_checkpoint(
    tmp_path, small_model, small_run, monkeypatch
):
    path = tmp_path / "best.pt"
    bc_io.save_checkpoint(
        path,
        small_model,
        role="best",
        training={"completed_epochs": 1, "device_type": "cpu"},
    )
    directory = tmp_path / "init"
    monkeypatch.setattr(run, "collect", fail_collection)
    with pytest.raises(RuntimeError, match="injected collection"):
        run.train(path, directory, config=small_run)
    state = read_commit(directory)
    assert state["initial_checkpoint"]["role"] == "best"
    equal(small_model.state_dict(), state["models"]["actor"])


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", id="cpu"),
        pytest.param("cuda:0", marks=CUDA, id="cuda"),
    ],
)
def test_profile_window_and_replay_equivalence(
    tmp_path,
    bc_checkpoint,
    small_run,
    device,
    monkeypatch,
):
    config = replace(
        small_run,
        device=device,
        games_per_iteration=3,
        mode_weights=(1, 1, 1),
        epochs=2,
        minibatch_size=16 if device != "cpu" else small_run.minibatch_size,
    )
    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="d" * 32))
    traces = trace_actions(monkeypatch)
    control = tmp_path / "control"
    profiled = tmp_path / "profiled"
    timing_only = tmp_path / "timing"
    run.train(bc_checkpoint, control, config=replace(config, ppo_iterations=2))
    expected_traces = traces[:]
    traces.clear()
    start = run.train(bc_checkpoint, profiled, config=config, iteration_limit=1)
    shutil.copytree(profiled, timing_only)
    run.resume(
        timing_only,
        ppo_iterations=2,
        profiling=profiling.ProfileOptions(tmp_path / "timing-profile"),
    )
    assert traces == expected_traces
    traces[:] = traces[:1]

    output = tmp_path / "profile"
    skipped = 1
    trace_version = 2 + skipped
    stem = f"iteration-{trace_version:06d}"
    args = [
        "resume",
        "--run-dir",
        str(profiled),
        "--ppo-iterations",
        "2",
        "--profile-out",
        str(output),
        "--profile-skip",
        str(skipped),
        "--profile-iterations",
        "3",
        "--iteration-limit",
        "2",
        "--profile-trace",
    ]
    assert cli.main(args) == 0
    expected, actual = read_commit(control), read_commit(profiled)
    assert traces == expected_traces
    equal(
        logical_state(expected, control),
        logical_state(read_commit(timing_only), timing_only),
    )
    equal(logical_state(expected, control), logical_state(actual, profiled))
    verify_pool(profiled, actual)

    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert plan["starting_progress"] == start["progress"]
    assert plan["starting_pool"] == start["pool"]
    assert plan["config"]["ppo_iterations"] == 2
    record = json.loads((output / f"{stem}.json").read_text(encoding="utf-8"))
    assert record["iteration"] == trace_version
    assert record["invocation_iteration"] == 1 + skipped
    stages = record["stage_seconds"]
    assert {"rollout", "optimize", "publish_snapshot", "commit"} <= stages.keys()
    assert all("." not in stage for stage in stages)
    execution = record["execution"]
    assert execution["env_resets"] == 3
    assert execution["policies"]["T"]["teacher_queries"] > 0
    eligible = sum(mode["eligible"] for mode in record["mode_counts"].values())
    assert execution["policies"]["N"]["selector_rows"] == eligible > 0
    rollout_profile = record["rollout"]
    assert (
        2 * eligible
        <= rollout_profile["learner_valid_candidates"]
        <= rollout_profile["learner_padded_candidates"]
    )
    history = [
        stats
        for policy, stats in execution["policies"].items()
        if policy not in {"N", "T"}
    ]
    assert rollout_profile["history_policies"] == len(history) > 0
    assert (
        rollout_profile["history_batches"]
        == sum(stats["selector_batches"] for stats in history)
        > 0
    )
    assert rollout_profile["history_rows"] == sum(
        stats["selector_rows"] for stats in history
    )
    assert rollout_profile["history_select_seconds"] == pytest.approx(
        sum(stats["selection_seconds"] for stats in history)
    )
    assert rollout_profile["learner_actor_seconds"] > 0
    assert rollout_profile["collector_accept_seconds"] > 0
    opt = record["optimize"]
    assert opt["rows"] == eligible
    minibatches = config.epochs * ((eligible - 1) // config.minibatch_size + 1)
    assert opt["actor_updates"] == opt["critic_updates"] == minibatches
    assert (
        2 * eligible * config.epochs
        <= opt["valid_candidates"]
        <= opt["padded_candidates"]
    )
    trace_name = f"{stem}.trace.json.gz"
    assert record["trace"] == trace_name
    with gzip.open(output / trace_name, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    ranges = Counter(
        event["name"]
        for event in events
        if event.get("ph") == "X" and event.get("cat") == "user_annotation"
    )
    for model in ("actor", "critic"):
        assert ranges[f"rl.optimize.{model}_forward"] == minibatches
    assert {
        "rl.rollout.learner_select",
        "rl.rollout.learner_actor",
        "rl.rollout.history_select",
        "rl.rollout.collector_accept",
        "rl.optimize.prepare_targets",
        "rl.optimize.collate",
        "rl.optimize.evaluate_rollout",
        "rl.commit",
    } <= ranges.keys()
    assert {item.name for item in output.iterdir()} == {
        "plan.json",
        f"{stem}.json",
        trace_name,
    }


def test_profile_report_failure_preserves_commit(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    write_json = profiling.atomic_write_json

    def fail_iteration_report(path, value):
        if path.name == "iteration-000001.json":
            raise OSError("injected profile report failure")
        write_json(path, value)

    directory = tmp_path / "run"
    output = tmp_path / "profile"
    monkeypatch.setattr(profiling, "atomic_write_json", fail_iteration_report)
    with pytest.raises(OSError, match="injected profile report failure"):
        run.train(
            bc_checkpoint,
            directory,
            config=small_run,
            profiling=profiling.ProfileOptions(output),
        )
    warmup = read_commit(directory)
    assert warmup["progress"]["version"] == 1
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert plan["starting_progress"]["version"] == 0
    assert plan["starting_pool"] == warmup["pool"]
    warmup_iter = run.status(directory, include_games=True)["iterations"][0]
    run.resume(directory)
    assert run.status(directory, include_games=True)["iterations"][0] == warmup_iter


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
        (
            ["--profile-out", str(directory / SNAPSHOT_DIR / "profile")],
            "overlaps RL recovery",
        ),
        (["--profile-out", str(directory.parent)], "overlaps RL recovery"),
        (["--profile-out", str(bc_checkpoint)], "profile output already exists"),
    ]
    non_ascii = tmp_path / "测试_trace"
    if sys.platform == "win32":
        cases.append(
            (["--profile-out", str(non_ascii), "--profile-trace"], "ASCII-only")
        )
    for options, message in cases:
        assert cli.main([*args, *options]) == 1
        assert message in capsys.readouterr().err
        assert (directory / COMMIT_NAME).read_bytes() == before
    assert not non_ascii.exists()
