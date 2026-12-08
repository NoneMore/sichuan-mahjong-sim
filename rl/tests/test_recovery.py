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
from mahjong_bc.policy import build_policy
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


@pytest.mark.parametrize("schedule", ["lockstep", "fast_forward"])
def test_atomic_replay_after_optimizer_and_snapshot_publication(
    tmp_path, bc_checkpoint, small_run, monkeypatch, schedule
):
    small_run = replace(small_run, rollout_schedule=schedule)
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
        config=replace(small_run, device=device, optimize_cuda="exact"),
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
    # Verify continuation also matches the per-minibatch path on the same device.
    monkeypatch.setattr(_optimize_batches, "MAX_STAGED_BYTES", 0)
    run.resume(control)
    actual = read_commit(interrupted)
    verify_pool(interrupted, actual)
    equal(logical_state(read_commit(control), control), logical_state(actual, interrupted))


@CUDA
@pytest.mark.parametrize("fault", ["forward", "loss", "gradient", "moment"])
def test_optimize_graph_failure_does_not_publish(
    fault, tmp_path, bc_checkpoint, small_run, monkeypatch
):
    config = replace(
        small_run, device="cuda", minibatch_size=8, rollout_cuda_graphs=False
    )
    interrupted, control = tmp_path / "interrupted", tmp_path / "control"
    run.train(bc_checkpoint, interrupted, config=config, iteration_limit=1)
    shutil.copytree(interrupted, control)
    boundary = (interrupted / COMMIT_NAME).read_bytes()
    # Capture the runtime so we can compare the first failed replay in device memory.
    runtime_init = _optimize_runtime.OptimizeRuntime.__init__
    invocations = []

    def remember(self, *args, **kwargs):
        runtime_init(self, *args, **kwargs)
        invocations.append(self)

    real_replay = _optimize_runtime._GraphBucket.replay
    replays = 0

    def replay_with_injection(bucket):
        nonlocal replays
        replays += 1
        if replays != 1:
            return real_replay(bucket)
        runtime = invocations[-1]
        actor, critic = runtime.actor_update, runtime.critic_update
        if fault == "forward":
            bucket.batch.policy.inputs.candidates[0, 0, 0] = float("nan")
        tensors = [
            tensor
            for optimizer in (actor, critic)
            for tensor in (
                *optimizer.params,
                *optimizer.steps,
                *optimizer.moments,
                *optimizer.squares,
            )
        ]
        before = [tensor.detach().clone() for tensor in tensors]
        result = real_replay(bucket)
        if fault == "moment":
            actor.moments[0].fill_(float("inf"))
        else:
            assert all(torch.equal(a, b) for a, b in zip(before, tensors, strict=True))
        return result

    step = _optimize_runtime.OptimizeRuntime._fast_batch

    def with_invalid_gradient(self, batch, *args, **kwargs):
        if batch.policy is None:
            return step(self, batch, *args, **kwargs)
        param = self.actor_update.params[0]
        hook = param.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        try:
            return step(self, batch, *args, **kwargs)
        finally:
            hook.remove()

    with monkeypatch.context() as patch:
        patch.setattr(_optimize_runtime.OptimizeRuntime, "__init__", remember)
        patch.setattr(_optimize_runtime._GraphBucket, "replay", replay_with_injection)
        if fault == "loss":
            actor_loss = _optimize_runtime.training.actor_loss
            patch.setattr(
                _optimize_runtime.training,
                "actor_loss",
                lambda *args: actor_loss(*args) + float("inf"),
            )
        if fault == "gradient":
            patch.setattr(
                _optimize_runtime.OptimizeRuntime, "_fast_batch", with_invalid_gradient
            )
        message = (
            "updated optimizer" if fault == "moment" else "nonfinite CUDA Optimize"
        )
        with pytest.raises(ValueError, match=message):
            run.resume(interrupted)
    assert replays > 0
    assert (interrupted / COMMIT_NAME).read_bytes() == boundary
    assert len(list((interrupted / SNAPSHOT_DIR).glob("*.pt"))) == 1
    run.resume(interrupted)
    run.resume(control)
    equal(read_commit(interrupted), read_commit(control))


@CUDA
@pytest.mark.parametrize("stage", ["rollout", "optimize"])
def test_resume_without_graphs_after_capture_failure(
    tmp_path, bc_checkpoint, small_run, monkeypatch, capsys, stage
):
    directory = tmp_path / "run"
    config = replace(small_run, device="cuda", minibatch_size=8)
    run.train(bc_checkpoint, directory, config=config, iteration_limit=1)
    boundary = (directory / COMMIT_NAME).read_bytes()
    bucket = (
        _rollout_runtime._Bucket
        if stage == "rollout"
        else _optimize_runtime._GraphBucket
    )
    original = bucket._record

    def fail_during_capture(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("injected capture failure")

    monkeypatch.setattr(bucket, "_record", fail_during_capture)
    resume_args = ["resume", "--run-dir", str(directory)]
    assert cli.main(resume_args) == 1
    assert "resume --no-cuda-graphs" in capsys.readouterr().err
    assert (directory / COMMIT_NAME).read_bytes() == boundary
    assert len(list((directory / SNAPSHOT_DIR).glob("*.pt"))) == 1

    monkeypatch.setattr(
        _rollout_runtime, "_Bucket", lambda *args: pytest.fail("Rollout graph captured")
    )
    monkeypatch.setattr(
        _optimize_runtime,
        "_GraphBucket",
        lambda *args: pytest.fail("Optimize graph captured"),
    )
    assert cli.main([*resume_args, "--no-cuda-graphs"]) == 0
    committed = read_commit(directory)
    assert committed["config"] == config.to_dict()
    assert committed["progress"]["ppo"] == config.ppo_iterations
    assert committed["last_diagnostics"]["cuda_graphs_disabled"] is True
    verify_pool(directory, committed)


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
    equal(logical_state(control, long), logical_state(final, short))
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


def test_schedule_is_required_in_resolved_recovery_config(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    directory = tmp_path / "config"
    run.train(
        bc_checkpoint,
        directory,
        config=replace(small_run, rollout_schedule="lockstep"),
        iteration_limit=1,
    )
    state = read_commit(directory)
    assert state["config"]["rollout_schedule"] == "lockstep"
    run.resume(directory)
    state = read_commit(directory)
    assert state["config"]["rollout_schedule"] == "lockstep"
    monkeypatch.setattr(run, "collect", fail_collection)
    del state["config"]["rollout_schedule"]
    write_commit(directory, state)
    with pytest.raises(ValueError, match="resolved configuration"):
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
    assert opt["critic_updates"] == opt["minibatches"] > 0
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


@pytest.mark.parametrize(
    ("device", "cuda_graphs", "optimize_cuda", "stage_rollout"),
    [
        pytest.param("cpu", True, "graphs", True, id="cpu"),
        pytest.param("cuda:0", True, "graphs", True, marks=CUDA, id="cuda-graphs"),
        pytest.param("cuda:0", False, "eager", True, marks=CUDA, id="cuda-eager"),
        pytest.param("cuda:0", True, "exact", True, marks=CUDA, id="cuda-exact"),
        pytest.param("cuda:0", True, "graphs", False, marks=CUDA, id="cuda-unstaged"),
    ],
)
def test_profile_window_and_replay_equivalence(
    tmp_path,
    bc_checkpoint,
    small_run,
    device,
    cuda_graphs,
    optimize_cuda,
    stage_rollout,
    monkeypatch,
):
    config = replace(
        small_run,
        device=device,
        games_per_iteration=3,
        mode_weights=(1, 1, 1),
        epochs=2,
        minibatch_size=16 if device != "cpu" else small_run.minibatch_size,
        rollout_cuda_graphs=cuda_graphs,
        optimize_cuda=optimize_cuda,
    )
    if not stage_rollout:
        monkeypatch.setattr(_optimize_batches, "MAX_STAGED_BYTES", 0)
        monkeypatch.setattr(
            _optimize_runtime,
            "_GraphBucket",
            lambda *args: pytest.fail("Optimize captured an unstaged minibatch"),
        )
    if not cuda_graphs:
        monkeypatch.setattr(
            _rollout_runtime, "_GraphPool", lambda _: pytest.fail("graphs disabled")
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
    graphs_configured = config.fast_optimize and optimize_cuda == "graphs"
    expect_capture = graphs_configured and stage_rollout
    skipped = 0 if graphs_configured else 1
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
        "1" if graphs_configured else "3",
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
    assert (
        opt["minibatches"]
        == opt["actor_updates"]
        == opt["critic_updates"]
        == minibatches
    )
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
    captured = (
        config.epochs * (eligible // config.minibatch_size) if expect_capture else 0
    )
    assert opt["graph_minibatches"] == ranges["rl.optimize.graph_replay"] == captured
    assert opt["eager_minibatches"] == minibatches - captured
    assert bool(ranges["rl.optimize.graph_capture"]) == expect_capture
    for model in ("actor", "critic"):
        assert ranges[f"rl.optimize.{model}_forward"] == minibatches - captured
    assert {
        "rl.rollout.learner_select",
        "rl.rollout.learner_actor",
        "rl.rollout.history_select",
        "rl.rollout.collector_accept",
        "rl.optimize.prepare_targets",
        "rl.optimize.stage_rollout",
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


def test_schedules_log_values_and_preserve_resume_and_extension_equivalence(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    scheduled = replace(
        small_run,
        ppo_iterations=2,
        actor_lr_schedule=ScheduleConfig("cosine", end_factor=0.1, horizon=2),
        critic_lr_schedule=ScheduleConfig("linear", end_factor=0.2, horizon=2),
        entropy_schedule=ScheduleConfig("linear", end_factor=0.0, horizon=2),
    )
    extended_dir = tmp_path / "extended"
    direct_dir = tmp_path / "direct"

    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="7" * 32))
    run.train(bc_checkpoint, extended_dir, config=scheduled, iteration_limit=2)
    run.resume(extended_dir, ppo_iterations=4)
    run.train(bc_checkpoint, direct_dir, config=replace(scheduled, ppo_iterations=4))

    equal(
        logical_state(read_commit(extended_dir), extended_dir),
        logical_state(read_commit(direct_dir), direct_dir),
    )
    commit = read_commit(direct_dir)
    assert commit["optimizers"]["actor"]["param_groups"][0]["lr"] == scheduled.actor_optimizer.lr
    assert commit["optimizers"]["critic"]["param_groups"][0]["lr"] == scheduled.critic_optimizer.lr

    iterations = run.status(direct_dir, include_diagnostics=True)["iterations"]
    diags = [entry["diagnostics"] for entry in iterations]
    assert diags[0]["actor_lr"] is None
    assert diags[0]["entropy_coef"] is None
    assert diags[0]["critic_lr"] == scheduled.critic_optimizer.lr
    assert [d["actor_lr"] for d in diags[1:]] == pytest.approx(
        [1e-4, 0.55e-4, 0.1e-4, 0.1e-4]
    )
    assert [d["critic_lr"] for d in diags[1:]] == pytest.approx(
        [3e-4, 1.8e-4, 0.6e-4, 0.6e-4]
    )
    assert [d["entropy_coef"] for d in diags[1:]] == pytest.approx(
        [0.01, 0.005, 0.0, 0.0]
    )


@CUDA
def test_cuda_graphs_follow_dynamic_lr_and_entropy_schedules_without_recapture(
    tmp_path, bc_checkpoint, small_run, monkeypatch
):
    base = replace(
        small_run,
        device="cuda:0",
        games_per_iteration=2,
        mode_weights=(2, 0, 0),
        concurrent_games=2,
        minibatch_size=16,
        ppo_iterations=3,
        actor_lr_schedule=ScheduleConfig("cosine", end_factor=0.0, horizon=2),
        critic_lr_schedule=ScheduleConfig("linear", end_factor=0.25, horizon=2),
        entropy_schedule=ScheduleConfig("linear", end_factor=0.0, horizon=2),
    )
    captures = []
    init_bucket = _optimize_runtime._GraphBucket.__init__

    def count_captures(self, runtime, width):
        captures.append(width)
        return init_bucket(self, runtime, width)

    graphs_dir = tmp_path / "graphs"
    eager_dir = tmp_path / "eager"
    with monkeypatch.context() as patch:
        patch.setattr(_optimize_runtime._GraphBucket, "__init__", count_captures)
        run.train(bc_checkpoint, graphs_dir, config=replace(base, optimize_cuda="graphs"))
    run.train(
        bc_checkpoint,
        eager_dir,
        config=replace(base, optimize_cuda="eager", rollout_cuda_graphs=False),
    )

    assert len(captures) == len(set(captures))
    assert any(width > 0 for width in captures)
    # At PPO iteration 3 (ppo_step=2 == horizon), actor_lr hits 0.0: actor weights must not change.
    step2 = tmp_path / "step2"
    run.train(
        bc_checkpoint,
        step2,
        config=replace(base, optimize_cuda="graphs"),
        iteration_limit=3,
    )
    actor_before_zero_lr = deepcopy(read_commit(step2)["models"]["actor"])
    run.resume(step2)
    actor_after_zero_lr = read_commit(step2)["models"]["actor"]
    equal(actor_before_zero_lr, actor_after_zero_lr)

    # Eager and graphs must match across all iterations with active schedules.
    g_diags = [
        e["diagnostics"] for e in run.status(graphs_dir, include_diagnostics=True)["iterations"]
    ]
    e_diags = [
        e["diagnostics"] for e in run.status(eager_dir, include_diagnostics=True)["iterations"]
    ]
    for g, e in zip(g_diags, e_diags, strict=True):
        assert g["actor_lr"] == e["actor_lr"]
        assert g["critic_lr"] == e["critic_lr"]
        assert g["entropy_coef"] == e["entropy_coef"]
        assert g["critic_loss"] == pytest.approx(e["critic_loss"], rel=1e-4, abs=1e-5)
        if g["actor_loss"] is not None:
            assert g["actor_loss"] == pytest.approx(e["actor_loss"], rel=1e-4, abs=1e-5)
