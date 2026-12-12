"""Invocation-local performance measurements, separate from RL recovery."""

from __future__ import annotations

import gzip
import shutil
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from mahjong_bc.checkpoint import atomic_write_json
from mahjong_eval.execution import ExecutionDiagnostics
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
    supported_activities,
)

from .config import integer
from .history import DIAGNOSTICS_LOG, GAMES_DIR
from .planning import LEARNER, TEACHER
from .recovery import COMMIT_NAME, SNAPSHOT_DIR


def gpu_memory_snapshot(device: torch.device) -> dict[str, int] | None:
    """Return CUDA allocator byte counters for ``device``, or ``None`` on CPU."""
    if device.type != "cuda":
        return None
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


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
        device: str,
    ) -> None:
        self.options = options
        self.output = Path(options.output).resolve()
        if run_dir.is_relative_to(self.output) or any(
            self.output.is_relative_to((run_dir / name).resolve())
            for name in (COMMIT_NAME, SNAPSHOT_DIR, DIAGNOSTICS_LOG, GAMES_DIR)
        ):
            raise ValueError("profile output overlaps RL recovery paths")
        self.device = torch.device(device)
        self.activities = []
        if options.trace:
            if sys.platform == "win32" and not str(self.output).isascii():
                raise ValueError(
                    "Windows trace export requires an ASCII-only profile output path: "
                    f"{self.output}"
                )
            self.activities = [ProfilerActivity.CPU]
            if self.device.type == "cuda":
                self.activities.append(ProfilerActivity.CUDA)
            if not set(self.activities).issubset(supported_activities()):
                raise ValueError(
                    f"Torch profiler activities unavailable for {self.device}"
                )
        try:
            self.output.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"profile output already exists: {self.output}") from exc

    def write_plan(self, commit: dict, iteration_limit: int | None) -> None:
        atomic_write_json(
            self.output / "plan.json",
            {
                "schema_version": 1,
                "run_id": commit["run_id"],
                "starting_progress": commit["progress"],
                "starting_pool": commit["pool"],
                "initial_checkpoint_sha256": commit["initial_checkpoint"]["sha256"],
                "config": commit["config"],
                "compatibility": commit["compatibility"],
                "iteration_limit": iteration_limit,
                "profile_skip": self.options.skip,
                "profile_iterations": self.options.iterations,
                "trace_activities": [activity.name for activity in self.activities],
            },
        )

    def select(self, invocation_iteration: int) -> IterationProfile | None:
        skip = self.options.skip
        if skip < invocation_iteration <= skip + self.options.iterations:
            return IterationProfile(self, invocation_iteration)
        return None


class IterationProfile:
    def __init__(
        self, invocation: InvocationProfile, invocation_iteration: int
    ) -> None:
        self.invocation = invocation
        self.invocation_iteration = invocation_iteration
        self._section_seconds: dict[str, float] = {}
        self.seconds = 0.0
        self.valid_candidates = 0
        self.padded_candidates = 0
        self.rollout_valid_candidates = 0
        self.rollout_padded_candidates = 0
        self.valid_history_events = 0
        self.padded_history_events = 0
        self.rollout_valid_history_events = 0
        self.rollout_padded_history_events = 0
        self.gpu_memory: dict[str, int] | None = None
        self.trace = (
            profile(activities=invocation.activities) if invocation.activities else None
        )

    def _annotation(self, name: str):
        return (
            record_function(f"rl.{name}") if self.trace is not None else nullcontext()
        )

    def _sync(self) -> None:
        if self.invocation.device.type == "cuda":
            torch.cuda.synchronize(self.invocation.device)

    @contextmanager
    def measure(self):
        self._sync()
        if self.invocation.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.invocation.device)
        with self.trace if self.trace is not None else nullcontext():
            start = perf_counter()
            with self._annotation("iteration"):
                yield
            self.seconds = perf_counter() - start
        self.gpu_memory = gpu_memory_snapshot(self.invocation.device)

    def stage(self, name: str):
        return self._timed_section(name, sync=True)

    def rollout_section(self, name: str):
        return self._timed_section(f"rollout.{name}")

    def optimize_section(self, name: str, *, prefix: str = ""):
        return self._timed_section(f"optimize.{prefix}{name}")

    @contextmanager
    def _timed_section(self, name: str, *, sync: bool = False):
        start = perf_counter()
        with self._annotation(name):
            yield
            # Only top-level stages wait for outstanding CUDA work.
            if sync:
                self._sync()
        elapsed = perf_counter() - start
        self._section_seconds[name] = self._section_seconds.get(name, 0.0) + elapsed

    def publish(self, diagnostics: dict, execution: ExecutionDiagnostics) -> None:
        ordinal = diagnostics["iteration"]
        prefix = f"iteration-{ordinal:06d}"
        output = self.invocation.output
        trace_name = None
        if self.trace is not None:
            trace_name = f"{prefix}.trace.json.gz"
            raw_temporary = output / f".{prefix}.trace.json.tmp"
            gz_temporary = output / f".{trace_name}.tmp"
            try:
                # PyTorch's .gz export sends the raw trace to the system temp
                # directory, which may not satisfy Kineto's Windows path limit.
                self.trace.export_chrome_trace(str(raw_temporary))
                with (
                    raw_temporary.open("rb") as source,
                    gzip.open(gz_temporary, "wb", compresslevel=3) as target,
                ):
                    shutil.copyfileobj(source, target)
                gz_temporary.replace(output / trace_name)
            finally:
                raw_temporary.unlink(missing_ok=True)
                gz_temporary.unlink(missing_ok=True)
        modes = diagnostics["mode_counts"]
        games = sum(mode["games"] for mode in modes.values())
        eligible = sum(mode["eligible"] for mode in modes.values())
        stages = {
            name: seconds
            for name, seconds in self._section_seconds.items()
            if "." not in name
        }
        rollout_seconds = stages["rollout"]
        optimize_seconds = stages["optimize"]
        critic_updates = len(diagnostics["critic_grad_norms"])
        history_policies = [
            stats
            for policy, stats in execution.policies.items()
            if policy not in (LEARNER, TEACHER)
        ]
        atomic_write_json(
            output / f"{prefix}.json",
            {
                "iteration": ordinal,
                "invocation_iteration": self.invocation_iteration,
                "phase": diagnostics["phase"],
                "iteration_seconds": self.seconds,
                "rollout_seconds": rollout_seconds,
                "optimize_seconds": optimize_seconds,
                "stage_seconds": stages,
                "mode_counts": modes,
                "rollout_games_per_second": games / rollout_seconds,
                "rollout_eligible_learner_decisions_per_second": eligible
                / rollout_seconds,
                "optimize_rows_per_second": eligible / optimize_seconds
                if optimize_seconds > 0
                else None,
                "iteration_games_per_second": games / self.seconds,
                "iteration_eligible_learner_decisions_per_second": eligible
                / self.seconds,
                "history_length_distribution": diagnostics.get(
                    "history_length_distribution"
                ),
                "gpu_memory": self.gpu_memory,
                "execution": asdict(execution),
                "rollout": {
                    "learner_valid_candidates": self.rollout_valid_candidates,
                    "learner_padded_candidates": self.rollout_padded_candidates,
                    "learner_valid_history_events": self.rollout_valid_history_events,
                    "learner_padded_history_events": self.rollout_padded_history_events,
                    "history_policies": len(history_policies),
                    "history_batches": sum(
                        stats.selector_batches for stats in history_policies
                    ),
                    "history_rows": sum(
                        stats.selector_rows for stats in history_policies
                    ),
                    "history_select_seconds": sum(
                        (stats.selection_seconds for stats in history_policies), 0.0
                    ),
                    **{
                        f"{name}_seconds": self._section_seconds.get(
                            f"rollout.{name}", 0.0
                        )
                        for name in (
                            "learner_pad",
                            "learner_transfer",
                            "learner_actor",
                            "learner_sample",
                            "learner_critic",
                            "learner_readback",
                            "collector_accept",
                            "collector_complete",
                        )
                    },
                },
                "optimize": {
                    "rows": eligible,
                    "actor_updates": len(diagnostics["actor_grad_norms"]),
                    "critic_updates": critic_updates,
                    "valid_candidates": self.valid_candidates,
                    "padded_candidates": self.padded_candidates,
                    "valid_history_events": self.valid_history_events,
                    "padded_history_events": self.padded_history_events,
                    **{
                        f"{name}_seconds": self._section_seconds.get(
                            f"optimize.{name}", 0.0
                        )
                        for name in (
                            "prepare_targets",
                            "collate",
                            "validate_iteration",
                            "actor_update",
                            "actor_forward",
                            "actor_reference",
                            "actor_terms",
                            "actor_check",
                            "actor_backward",
                            "actor_clip",
                            "actor_step",
                            "critic_update",
                            "critic_forward",
                            "critic_check",
                            "critic_backward",
                            "critic_clip",
                            "critic_step",
                            "evaluate_rollout",
                        )
                    },
                },
                "trace": trace_name,
            },
        )
