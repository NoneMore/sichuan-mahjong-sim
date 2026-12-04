"""Invocation-local performance measurements, separate from RL recovery."""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from mahjong_bc.checkpoint import atomic_write_bytes
from mahjong_eval.execution import ExecutionDiagnostics
from torch.profiler import ProfilerActivity, profile, record_function, supported_activities

from .config import TrainConfig, integer
from .recovery import COMMIT_NAME, SNAPSHOT_DIR


def _write_json(path: Path, value: dict) -> None:
    atomic_write_bytes(
        path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )


@dataclass(frozen=True)
class ProfileOptions:
    output: Path
    skip: int = 0
    iterations: int = 1
    trace: bool = False

    def __post_init__(self) -> None:
        integer(self.skip, "profile skip", minimum=0)
        integer(self.iterations, "profile iterations")
        if type(self.trace) is not bool:
            raise ValueError("profile trace must be a boolean")


class InvocationProfile:
    def __init__(
        self,
        options: ProfileOptions,
        run_dir: Path,
        commit: dict,
        config: TrainConfig,
        iteration_limit: int | None,
    ) -> None:
        self.options = options
        self.output = Path(options.output).resolve()
        if run_dir.is_relative_to(self.output) or any(
            self.output.is_relative_to((run_dir / name).resolve())
            for name in (COMMIT_NAME, SNAPSHOT_DIR)
        ):
            raise ValueError("profile output overlaps RL recovery paths")
        self.device = torch.device(config.device)
        self.activities = []
        if options.trace:
            self.activities = [ProfilerActivity.CPU]
            if self.device.type == "cuda":
                self.activities.append(ProfilerActivity.CUDA)
            if not set(self.activities).issubset(supported_activities()):
                raise ValueError(f"Torch profiler activities unavailable for {self.device}")
        try:
            self.output.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"profile output already exists: {self.output}") from exc
        _write_json(
            self.output / "plan.json",
            {
                "schema_version": 1,
                "run_id": commit["run_id"],
                "starting_progress": commit["progress"],
                "starting_pool": commit["pool"],
                "initial_checkpoint_sha256": commit["initial_checkpoint"]["sha256"],
                "config": config.to_dict(),
                "compatibility": commit["compatibility"],
                "iteration_limit": iteration_limit,
                "profile_skip": options.skip,
                "profile_iterations": options.iterations,
                "trace_activities": [activity.name for activity in self.activities],
            },
        )

    def select(self, invocation_iteration: int) -> IterationProfile | None:
        if (
            self.options.skip < invocation_iteration
            <= self.options.skip + self.options.iterations
        ):
            return IterationProfile(self, invocation_iteration)
        return None


class IterationProfile:
    def __init__(self, invocation: InvocationProfile, invocation_iteration: int) -> None:
        self.invocation = invocation
        self.invocation_iteration = invocation_iteration
        self.stage_seconds: dict[str, float] = {}
        self.seconds = 0.0
        self.trace = (
            profile(activities=invocation.activities) if invocation.activities else None
        )

    def _annotation(self, name: str):
        return record_function(f"rl.{name}") if self.trace is not None else nullcontext()

    def _sync(self) -> None:
        if self.invocation.device.type == "cuda":
            torch.cuda.synchronize(self.invocation.device)

    @contextmanager
    def measure(self):
        self._sync()
        with self.trace if self.trace is not None else nullcontext():
            start = perf_counter()
            with self._annotation("iteration"):
                yield
            self.seconds = perf_counter() - start

    @contextmanager
    def stage(self, name: str):
        start = perf_counter()
        with self._annotation(name):
            yield
            # Timed boundaries charge CUDA work to the stage that launched it.
            self._sync()
        self.stage_seconds[name] = perf_counter() - start

    def publish(self, diagnostics: dict, execution: ExecutionDiagnostics) -> None:
        ordinal = diagnostics["iteration"]
        prefix = f"iteration-{ordinal:06d}"
        output = self.invocation.output
        trace_name = None
        if self.trace is not None:
            trace_name = f"{prefix}.trace.json"
            temporary = output / f".{trace_name}.tmp"
            try:
                self.trace.export_chrome_trace(str(temporary))
                temporary.replace(output / trace_name)
            finally:
                temporary.unlink(missing_ok=True)
        modes = diagnostics["mode_counts"]
        games = sum(mode["games"] for mode in modes.values())
        eligible = sum(mode["eligible"] for mode in modes.values())
        rollout_seconds = self.stage_seconds["rollout"]
        _write_json(
            output / f"{prefix}.json",
            {
                "iteration": ordinal,
                "invocation_iteration": self.invocation_iteration,
                "phase": diagnostics["phase"],
                "iteration_seconds": self.seconds,
                "stage_seconds": self.stage_seconds,
                "mode_counts": modes,
                "rollout_games_per_second": games / rollout_seconds,
                "rollout_eligible_learner_decisions_per_second": eligible / rollout_seconds,
                "iteration_games_per_second": games / self.seconds,
                "iteration_eligible_learner_decisions_per_second": eligible / self.seconds,
                "execution": asdict(execution),
                "trace": trace_name,
            },
        )
