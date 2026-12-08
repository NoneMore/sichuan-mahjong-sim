"""Train, resume and export at whole-iteration boundaries."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import mahjong_eval
import torch
from mahjong_bc.checkpoint import save_checkpoint
from mahjong_bc.constants import ROLE_POLICY, SPLIT_ALGORITHM
from mahjong_bc.policy import CandidatePolicy

from ._optimize_runtime import OptimizeRuntime
from ._rollout_runtime import RolloutRuntime
from .config import TrainConfig, integer
from .history import (
    DIAGNOSTICS_LOG,
    GAMES_DIR,
    HistoryWriter,
    restore_history,
    verify_committed_history,
)
from .planning import MIXED_MODES, Snapshot, build_plan
from .profiling import InvocationProfile, ProfileOptions
from .recovery import (
    COMMIT_NAME,
    KIND,
    SCHEMA_VERSION,
    SNAPSHOT_DIR,
    Models,
    Streams,
    build_actor,
    build_status,
    compatibility,
    initial_identity,
    load_snapshot,
    policy_metrics,
    publish_snapshot,
    read_bc,
    read_commit,
    report,
    validate_commit,
    validate_cursors,
    write_commit,
)
from .rollout import LearnerSelector, collect
from .training import finite_state


def _iteration_limit(value: int | None) -> None:
    if value is not None:
        integer(value, "invocation iteration limit")


def _phase(progress: dict, config: TrainConfig) -> str | None:
    if progress["warmup"] < config.warmup_iterations:
        return "warmup"
    if progress["ppo"] < config.ppo_iterations:
        return "ppo"
    return None


def _run_iterations(
    directory: Path,
    commit: dict,
    config: TrainConfig,
    models: Models,
    streams: Streams,
    iteration_limit: int | None,
    profiler: InvocationProfile | None,
    initial_history: dict[Snapshot, CandidatePolicy],
    history_writer: HistoryWriter,
    *,
    cuda_graphs: bool = True,
) -> dict:
    if profiler is not None:
        profiler.write_plan(commit, iteration_limit)
    progress = commit["progress"]
    phase = _phase(progress, config)
    if phase is None:
        return report(commit)
    cache = (
        mahjong_eval.TeacherCache(config.teacher_cache_bytes)
        if config.teacher_cache_bytes
        else None
    )
    device = torch.device(config.device)
    completed = 0
    with (
        torch.enable_grad(),
        torch.device("cpu"),
        torch.cuda.device(device) if device.type == "cuda" else nullcontext(),
        torch.autocast(device.type, enabled=False),
    ):
        runtime = RolloutRuntime(
            models.actor,
            models.critic,
            device,
            streams.sample,
            config.history_capacity,
            cuda_graphs=cuda_graphs and config.rollout_cuda_graphs,
        )
        optimizer = OptimizeRuntime(models, config, cuda_graphs=cuda_graphs)
        for snapshot in tuple(initial_history):
            runtime.adopt(snapshot, initial_history.pop(snapshot))
        while phase is not None and (
            iteration_limit is None or completed < iteration_limit
        ):
            ordinal = progress["version"] + 1
            measured = profiler.select(completed + 1) if profiler is not None else None
            stage = measured.stage if measured is not None else nullcontext
            with measured.measure() if measured is not None else nullcontext():
                with stage("plan"):
                    plan, seed_cursor, placements = build_plan(
                        config,
                        commit["run_id"],
                        ordinal,
                        progress["seed_cursor"],
                        progress["placements"],
                        tuple(runtime.history),
                        streams.plan,
                    )
                with stage("history"):
                    history = runtime.history_selectors(plan)
                with stage("rollout"):
                    learner = LearnerSelector(
                        models.actor,
                        models.critic,
                        device,
                        streams.sample,
                        ordinal,
                        profiler=measured,
                        runtime=runtime,
                    )
                    rollout, execution = collect(
                        plan,
                        learner,
                        history,
                        config,
                        phase,
                        cache,
                        profiler=measured,
                    )
                with stage("optimize"):
                    metrics = optimizer.optimize(
                        rollout,
                        ordinal,
                        phase,
                        streams.shuffle,
                        profiler=measured,
                        ppo_step=progress["ppo"],
                    )

                progress = {
                    **progress,
                    phase: progress[phase] + 1,
                    "phase": phase,
                    "version": ordinal,
                    "seed_cursor": seed_cursor,
                    "placements": placements,
                }
                commit["progress"] = progress
                if (
                    phase == "ppo"
                    and progress["ppo"] % config.publication_interval == 0
                ):
                    with stage("publish_snapshot"):
                        index = progress["ppo"] // config.publication_interval
                        snapshot = publish_snapshot(
                            directory, models.actor, commit, index
                        )
                        runtime.adopt(snapshot, models.actor)
                        commit["pool"] = [asdict(entry) for entry in runtime.history]
                with stage("commit"):
                    diagnostics = {**rollout.diagnostics, **metrics}
                    if device.type == "cuda" and not cuda_graphs:
                        diagnostics["cuda_graphs_disabled"] = True
                    commit["last_diagnostics"] = diagnostics
                    commit["history"] = history_writer.append(ordinal, diagnostics, rollout.games)
                    del rollout
                    models.capture(commit)
                    commit["rng"] = streams.state()
                    write_commit(directory, commit)
            if measured is not None:
                assert execution is not None
                measured.publish(diagnostics, execution)
            completed += 1
            phase = _phase(progress, config)
    return report(commit)


@torch.inference_mode(False)
def train(
    checkpoint: Path | str,
    directory: Path | str,
    *,
    config: TrainConfig | None = None,
    iteration_limit: int | None = None,
    profiling: ProfileOptions | None = None,
) -> dict:
    """Publish the initial commit and execute an optional bounded invocation."""
    _iteration_limit(iteration_limit)
    config = TrainConfig() if config is None else config
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be a resolved TrainConfig")
    directory = Path(directory).resolve()
    if (directory / COMMIT_NAME).exists():
        raise ValueError("run already has an RL commit; use resume")
    runtime = compatibility(config)
    loaded, identity = read_bc(Path(checkpoint))
    models = Models.create(loaded.model, config)
    del loaded
    finite_state(models.critic.state_dict(), "initial Critic")
    streams = Streams.create(config)
    commit = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "run_id": uuid4().hex,
        "config": config.to_dict(),
        "initial_checkpoint": initial_identity(identity),
        "compatibility": runtime,
        "seed_split": SPLIT_ALGORITHM,
        "progress": {
            "warmup": 0,
            "ppo": 0,
            "version": 0,
            "phase": "initial",
            "seed_cursor": config.train_seed_start,
            "placements": dict.fromkeys(MIXED_MODES, 0),
        },
        "last_diagnostics": None,
        "budget_extensions": [],
        "rng": streams.state(),
    }
    profiler = (
        InvocationProfile(profiling, directory, config.device)
        if profiling is not None
        else None
    )
    history_writer = HistoryWriter.initialize(directory)
    commit["history"] = history_writer.anchor
    models.capture(commit)
    p0 = publish_snapshot(directory, models.actor, commit, 0)
    commit["pool"] = [asdict(p0)]
    write_commit(directory, commit)
    return _run_iterations(
        directory,
        commit,
        config,
        models,
        streams,
        iteration_limit,
        profiler,
        {p0: models.actor},
        history_writer,
    )


@torch.inference_mode(False)
def resume(
    directory: Path | str,
    *,
    ppo_iterations: int | None = None,
    iteration_limit: int | None = None,
    profiling: ProfileOptions | None = None,
    cuda_graphs: bool = True,
) -> dict:
    """Restore a run, optionally extending its budget or skipping CUDA Graphs."""
    _iteration_limit(iteration_limit)
    directory = Path(directory).resolve()
    commit = read_commit(directory)
    config = TrainConfig.from_dict(commit["config"])
    extended = config if ppo_iterations is None else config.extend(ppo_iterations)
    try:
        pool = validate_commit(commit, config)
        history_writer, last_seed = restore_history(directory, commit)
        validate_cursors(commit, config, last_seed)
        models = Models.restore(commit, config)
        initial_history = {
            snapshot: load_snapshot(directory, snapshot, commit, config).model
            for snapshot in pool
        }
        streams = Streams.create(config)
        streams.restore(commit["rng"])
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"invalid RL recovery contents: {exc}") from exc

    profiler = (
        InvocationProfile(profiling, directory, extended.device)
        if profiling is not None
        else None
    )
    history_writer.discard_uncommitted(commit["progress"]["version"])
    if extended != config:
        progress = commit["progress"]
        commit["budget_extensions"].append(
            {
                "old_total": config.ppo_iterations,
                "new_total": extended.ppo_iterations,
                "completed_warmup": progress["warmup"],
                "completed_ppo": progress["ppo"],
            }
        )
        commit["config"] = extended.to_dict()
        write_commit(directory, commit)
    return _run_iterations(
        directory,
        commit,
        extended,
        models,
        streams,
        iteration_limit,
        profiler,
        initial_history,
        history_writer,
        cuda_graphs=cuda_graphs,
    )


def status(
    directory: Path | str,
    *,
    include_diagnostics: bool = False,
    include_games: bool = False,
    iteration: int | None = None,
    from_iteration: int | None = None,
    to_iteration: int | None = None,
) -> dict:
    run_dir = Path(directory)
    commit = read_commit(run_dir, allow_legacy=True)
    return build_status(
        run_dir,
        commit,
        include_diagnostics=include_diagnostics,
        include_games=include_games,
        iteration=iteration,
        from_iteration=from_iteration,
        to_iteration=to_iteration,
    )


def verify_history(directory: Path | str) -> dict:
    """Read and authenticate the full committed v2 history without modifying the run."""
    directory = Path(directory)
    commit = read_commit(directory, allow_legacy=True)
    if commit["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Schema v1 checkpoints do not have external history")
    verify_committed_history(directory, commit)
    return {"run_id": commit["run_id"], "verified_iterations": commit["progress"]["version"]}


def export_policy(directory: Path | str, destination: Path | str) -> dict:
    """Write the committed Actor as a standalone BC v3 policy."""
    directory = Path(directory).resolve()
    destination = Path(destination).resolve()
    if any(
        destination.is_relative_to((directory / name).resolve())
        for name in (COMMIT_NAME, SNAPSHOT_DIR, DIAGNOSTICS_LOG, GAMES_DIR)
    ):
        raise ValueError(
            "export destination overlaps RL recovery, snapshot, or history paths"
        )
    commit = read_commit(directory, allow_legacy=True)
    metrics = policy_metrics(commit)
    save_checkpoint(destination, build_actor(commit), role=ROLE_POLICY, metrics=metrics)
    return {"checkpoint": str(destination), "role": ROLE_POLICY, **metrics}
