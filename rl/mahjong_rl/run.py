"""Train, resume and export at whole-iteration boundaries."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import mahjong_eval
import torch
from mahjong_bc.checkpoint import save_checkpoint
from mahjong_bc.config import AnyModelConfig
from mahjong_bc.constants import ROLE_POLICY, SPLIT_ALGORITHM
from mahjong_bc.policy import PolicyModel

from ._cuda_graphs import CUDAGraphV2Runner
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
from .planning import (
    MIXED_MODES,
    FrozenOpponent,
    Snapshot,
    build_plan,
    pfsp_weights,
    sync_opponent_stats,
    update_opponent_stats,
)
from .profiling import InvocationProfile, ProfileOptions, gpu_memory_snapshot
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
    create_random_actor,
    initial_identity,
    load_frozen_opponent,
    load_snapshot,
    policy_metrics,
    publish_frozen_opponent,
    publish_snapshot,
    read_checkpoint,
    read_commit,
    report,
    validate_commit,
    validate_cursors,
    validate_encoding_config,
    write_commit,
)
from .rollout import LearnerSelector, collect
from .training import finite_state


# Detached public summary and iteration duration; return True to stop.
PostCommit = Callable[[dict, float], bool]


def _iteration_limit(value: int | None) -> None:
    if value is not None:
        integer(value, "invocation iteration limit")


def _phase(progress: dict, config: TrainConfig) -> str | None:
    if progress["warmup"] < config.warmup_iterations:
        return "warmup"
    if progress["ppo"] < config.ppo_iterations:
        return "ppo"
    return None


def _iteration_performance(
    ordinal: int,
    phase: str,
    diagnostics: dict,
    *,
    iteration_seconds: float,
    rollout_seconds: float,
    optimize_seconds: float,
    device: torch.device,
) -> dict:
    modes = diagnostics["mode_counts"]
    games = sum(mode["games"] for mode in modes.values())
    eligible = sum(mode["eligible"] for mode in modes.values())
    return {
        "iteration": ordinal,
        "phase": phase,
        "iteration_seconds": iteration_seconds,
        "rollout_seconds": rollout_seconds,
        "optimize_seconds": optimize_seconds,
        "throughput": {
            "games": games,
            "eligible_decisions": eligible,
            "rollout_games_per_second": games / rollout_seconds
            if rollout_seconds > 0
            else None,
            "rollout_decisions_per_second": eligible / rollout_seconds
            if rollout_seconds > 0
            else None,
            "optimize_decisions_per_second": eligible / optimize_seconds
            if optimize_seconds > 0
            else None,
            "iteration_games_per_second": games / iteration_seconds
            if iteration_seconds > 0
            else None,
            "iteration_decisions_per_second": eligible / iteration_seconds
            if iteration_seconds > 0
            else None,
        },
        "history_length_distribution": diagnostics.get("history_length_distribution"),
        "gpu_memory": gpu_memory_snapshot(device),
    }


def _run_iterations(
    directory: Path,
    commit: dict,
    config: TrainConfig,
    models: Models,
    streams: Streams,
    iteration_limit: int | None,
    profiler: InvocationProfile | None,
    initial_history: dict[Snapshot, PolicyModel],
    initial_frozen: dict[FrozenOpponent, tuple[PolicyModel, int | None]],
    history_writer: HistoryWriter,
    post_commit: PostCommit | None,
) -> dict:
    if profiler is not None:
        profiler.write_plan(commit, iteration_limit)
    progress = commit["progress"]
    phase = _phase(progress, config)
    if phase is None:
        return {**report(commit), "performance": []}
    cache = (
        mahjong_eval.TeacherCache(config.teacher_cache_bytes)
        if config.teacher_cache_bytes
        else None
    )
    device = torch.device(config.device)
    completed = 0
    performance: list[dict] = []
    with (
        torch.enable_grad(),
        torch.device("cpu"),
        torch.cuda.device(device) if device.type == "cuda" else nullcontext(),
        torch.autocast(device.type, enabled=False),
    ):
        runtime = RolloutRuntime(
            models.actor,
            device,
            streams.sample,
            config.history_capacity,
            max_history_len=config.max_history_len,
            history_batch_capacity=config.history_batch_capacity,
            candidate_batch_capacity=config.candidate_batch_capacity,
            amp=config.amp,
            cuda_graphs=config.cuda_graphs,
            packed_attention=config.packed_attention,
            history_retention=config.history_retention,
        )
        learner_graph = (
            CUDAGraphV2Runner(
                models.actor,
                amp=config.amp,
                device=device,
                packed_attention=config.packed_attention,
            )
            if config.cuda_graphs
            else None
        )
        optimizer = OptimizeRuntime(models, config)
        for snapshot in tuple(initial_history):
            runtime.adopt(snapshot, initial_history.pop(snapshot))
        for opponent in tuple(initial_frozen):
            model, window = initial_frozen.pop(opponent)
            runtime.adopt_frozen(opponent, model, max_history_len=window)
        while phase is not None and (
            iteration_limit is None or completed < iteration_limit
        ):
            ordinal = progress["version"] + 1
            measured = profiler.select(completed + 1) if profiler is not None else None
            stage = measured.stage if measured is not None else nullcontext
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            iter_start = perf_counter()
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
                        frozen_opponents=tuple(runtime.frozen),
                        opponent_stats=commit.get("opponent_stats"),
                    )
                with stage("history"):
                    history = runtime.history_selectors(plan)
                rollout_start = perf_counter()
                with stage("rollout"):
                    if learner_graph is not None:
                        learner_graph.refresh_learner()
                    learner = LearnerSelector(
                        models.actor,
                        device,
                        streams.sample,
                        ordinal,
                        max_history_len=config.max_history_len,
                        history_batch_capacity=config.history_batch_capacity,
                        candidate_batch_capacity=config.candidate_batch_capacity,
                        amp=config.amp,
                        graph_runner=learner_graph,
                        profiler=measured,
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
                rollout_seconds = perf_counter() - rollout_start
                optimize_start = perf_counter()
                with stage("optimize"):
                    metrics = optimizer.optimize(
                        rollout,
                        ordinal,
                        streams.shuffle,
                        profiler=measured,
                        ppo_step=progress["ppo"] if phase == "ppo" else None,
                    )
                optimize_seconds = perf_counter() - optimize_start
                if config.torch_compile and learner_graph is not None:
                    metrics["compile_execution"]["learner_graph_rows"] = learner.graph_rows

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
                    if config.opponent_sampling == "pfsp":
                        active_opponents = (*runtime.history, *runtime.frozen)
                        updated_stats = update_opponent_stats(
                            commit.get("opponent_stats"),
                            rollout.games,
                            active_opponents,
                            decay=config.pfsp_ema_decay,
                        )
                        commit["opponent_stats"] = updated_stats
                        raw_weights = pfsp_weights(
                            active_opponents,
                            updated_stats,
                            power=config.pfsp_power,
                            score_scale=config.pfsp_score_scale,
                        )
                        total_w = sum(raw_weights)
                        diagnostics["pfsp_weights"] = {
                            op.policy_id.split(":", 1)[1]: weight / total_w
                            for op, weight in zip(
                                active_opponents, raw_weights, strict=True
                            )
                        }
                    commit["last_diagnostics"] = diagnostics
                    commit["history"] = history_writer.append(
                        ordinal, diagnostics, rollout.games
                    )
                    del rollout
                    models.capture(commit)
                    commit["rng"] = streams.state()
                    write_commit(directory, commit)
            iteration_seconds = perf_counter() - iter_start
            performance.append(
                _iteration_performance(
                    ordinal,
                    phase,
                    diagnostics,
                    iteration_seconds=iteration_seconds,
                    rollout_seconds=rollout_seconds,
                    optimize_seconds=optimize_seconds,
                    device=device,
                )
            )
            if measured is not None:
                assert execution is not None
                measured.publish(diagnostics, execution, performance[-1]["gpu_memory"])
            completed += 1
            if post_commit is not None and post_commit(deepcopy(report(commit)), iteration_seconds):
                break
            phase = _phase(progress, config)
    return {**report(commit), "performance": performance}


@torch.inference_mode(False)
def train(
    checkpoint: Path | str | None,
    directory: Path | str,
    *,
    config: TrainConfig | None = None,
    model_config: AnyModelConfig | None = None,
    iteration_limit: int | None = None,
    profiling: ProfileOptions | None = None,
    post_commit: PostCommit | None = None,
) -> dict:
    """Publish the initial commit and execute an optional bounded invocation."""
    _iteration_limit(iteration_limit)
    if (checkpoint is None) == (model_config is None):
        raise ValueError("specify exactly one of checkpoint or model_config")
    config = TrainConfig() if config is None else config
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be a resolved TrainConfig")
    directory = Path(directory).resolve()
    if (directory / COMMIT_NAME).exists():
        raise ValueError("run already has an RL commit; use resume")
    runtime = compatibility(config.device)
    if checkpoint is not None:
        loaded, identity = read_checkpoint(Path(checkpoint))
        validate_encoding_config(
            loaded.encoding_version,
            config,
            checkpoint_window=loaded.max_history_len,
        )
        initial_actor = loaded.model
        del loaded
    else:
        assert model_config is not None
        initial_actor, identity = create_random_actor(model_config, config)

    models = Models.create(initial_actor, config)
    del initial_actor
    finite_state(models.critic.state_dict(), "initial Critic")
    if models.belief_aux is not None:
        finite_state(models.belief_aux.state_dict(), "initial belief auxiliary heads")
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
    initial_frozen: dict[FrozenOpponent, tuple[PolicyModel, int | None]] = {}
    for index, source_path in enumerate(config.frozen_opponents):
        opponent, model, window = publish_frozen_opponent(
            directory, Path(source_path), commit, index
        )
        initial_frozen[opponent] = (model, window)
    commit["frozen_opponents"] = [asdict(opponent) for opponent in initial_frozen]

    history_writer = HistoryWriter.initialize(directory)
    commit["history"] = history_writer.anchor
    models.capture(commit)
    p0 = publish_snapshot(directory, models.actor, commit, 0)
    commit["pool"] = [asdict(p0)]
    if config.opponent_sampling == "pfsp":
        commit["opponent_stats"] = sync_opponent_stats(
            None, (p0, *initial_frozen)
        )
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
        initial_frozen,
        history_writer,
        post_commit,
    )


@torch.inference_mode(False)
def resume(
    directory: Path | str,
    *,
    ppo_iterations: int | None = None,
    iteration_limit: int | None = None,
    profiling: ProfileOptions | None = None,
    post_commit: PostCommit | None = None,
) -> dict:
    """Restore a run, optionally extending its PPO budget."""
    _iteration_limit(iteration_limit)
    directory = Path(directory).resolve()
    commit = read_commit(directory)
    try:
        config = TrainConfig.from_dict(commit["config"])
    except TypeError as exc:
        raise ValueError(
            f"incompatible RL recovery configuration; resume with the original runtime: {exc}"
        ) from exc
    extended = config if ppo_iterations is None else config.extend(ppo_iterations)
    try:
        pool, frozen_opponents = validate_commit(commit, config)
        history_writer, last_seed = restore_history(directory, commit)
        validate_cursors(commit, config, last_seed)
        models = Models.restore(commit, config)
        initial_history = {
            snapshot: load_snapshot(directory, snapshot, commit, config).model
            for snapshot in pool
        }
        initial_frozen = {
            opponent: load_frozen_opponent(directory, opponent)
            for opponent in frozen_opponents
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
        initial_frozen,
        history_writer,
        post_commit,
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
    commit = read_commit(run_dir)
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
    """Read and authenticate the full committed history without modifying the run."""
    directory = Path(directory)
    commit = read_commit(directory)
    verify_committed_history(directory, commit)
    return {"run_id": commit["run_id"], "verified_iterations": commit["progress"]["version"]}


def export_policy(directory: Path | str, destination: Path | str) -> dict:
    """Write the committed Actor as a standalone v3 policy."""
    directory = Path(directory).resolve()
    destination = Path(destination).resolve()
    if any(
        destination.is_relative_to((directory / name).resolve())
        for name in (COMMIT_NAME, SNAPSHOT_DIR, DIAGNOSTICS_LOG, GAMES_DIR)
    ):
        raise ValueError(
            "export destination overlaps RL recovery, snapshot, or history paths"
        )
    commit = read_commit(directory)
    metrics = policy_metrics(commit)
    save_checkpoint(destination, build_actor(commit), role=ROLE_POLICY, metrics=metrics)
    return {"checkpoint": str(destination), "role": ROLE_POLICY, **metrics}
