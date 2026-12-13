"""Policy distillation from frozen Encoding v1 policies to Encoding v2 Mahjong Transformer.

Supports deterministic Student initialization, paired v1/v2 T=1 rollout
collection, independent train/validation seed splits, masked KL optimization,
per-stage diagnostics, crash-safe iteration commits with resume & budget
extension, standard v3 Encoding v2 policy export (compatible with PPO and Arena),
and Arena comparison against the source ResNet and Native Teacher.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import torch
from mahjong_bc.checkpoint import (
    atomic_torch_save,
    atomic_write_bytes,
    load_checkpoint_bytes,
    save_checkpoint,
)
from mahjong_bc.config import (
    TransformerConfig,
    collect_dependency_versions,
)
from mahjong_bc.constants import (
    ENCODING_VERSION,
    ROLE_BEST,
    ROLE_POLICY,
    SPLIT_ALGORITHM,
)
from mahjong_bc.policy import PolicyModel, build_policy
from mahjong_bc.transformer import MahjongTransformerPolicy
from mahjong_eval import cli as eval_cli

from .config import integer
from .distill_collect import (
    CollectedDataset,
    DistillSample,
    collate_distill_batch,
    collect_paired_dataset,
    scan_split_seeds,
)
from .distill_config import DistillConfig
from .distill_loss import aggregate_distill_metrics, masked_kl_terms
from .encoding import V2Adapter
from .model import FiniteChecks, make_optimizer
from .profiling import gpu_memory_snapshot
from .recovery import (
    INITIAL_FIELDS,
    initial_identity,
    is_sha256,
    load_model_state,
    read_checkpoint,
    require_keys,
    source_identity,
    validate_optimizer,
)
from .training import finite_state, update

DISTILL_COMMIT_NAME = "distill_last.pt"
DISTILL_TEACHER_NAME = "teacher.pt"
DISTILL_DIAGNOSTICS_LOG = "distill_diagnostics.jsonl"
DISTILL_KIND = "mahjong-distill-recovery"
DISTILL_SCHEMA_VERSION = 1

_COMMIT_FIELDS = {
    "kind",
    "schema_version",
    "run_id",
    "config",
    "student_config",
    "teacher_checkpoint",
    "compatibility",
    "seed_split",
    "progress",
    "validation_summary",
    "last_diagnostics",
    "best_validation",
    "budget_extensions",
    "rng",
    "model",
    "best_model",
    "optimizer",
}

_VAL_SEED_XOR = 0x517CC1B727220A95
_SHUFFLE_SEED_XOR = 0x9E3779B97F4A7C15


def _distill_compatibility(config: DistillConfig) -> dict[str, Any]:
    sources = source_identity()
    device = torch.device(config.device)
    runtime: dict[str, Any] = {
        "device": str(device),
        "default_dtype": str(torch.get_default_dtype()),
    }
    if device.type == "cuda":
        runtime["cuda"] = {
            "device_name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
        }
    dependencies = {
        **collect_dependency_versions().to_dict(),
        **{
            name: version(name) for name in ("mahjong-rl", "mahjong-bc", "mahjong-eval")
        },
    }
    return {"source": sources, "dependencies": dependencies, "runtime": runtime}


@dataclass
class _DistillStreams:
    sample: torch.Generator
    shuffle: torch.Generator

    @classmethod
    def create(cls, config: DistillConfig) -> _DistillStreams:
        return cls(
            sample=torch.Generator(device=config.device).manual_seed(config.run_seed),
            shuffle=torch.Generator(device="cpu").manual_seed(
                config.run_seed ^ _SHUFFLE_SEED_XOR
            ),
        )

    def state(self) -> dict[str, Any]:
        return {
            "sample": self.sample.get_state(),
            "shuffle": self.shuffle.get_state(),
        }

    def restore(self, payload: dict[str, Any]) -> None:
        require_keys(payload, {"sample", "shuffle"}, "distillation RNG")
        self.sample.set_state(payload["sample"])
        self.shuffle.set_state(payload["shuffle"])


def _val_generator(config: DistillConfig) -> torch.Generator:
    return torch.Generator(device=config.device).manual_seed(
        config.run_seed ^ _VAL_SEED_XOR
    )


def _create_student(
    student_config: TransformerConfig, run_seed: int
) -> MahjongTransformerPolicy:
    if not isinstance(student_config, TransformerConfig):
        raise TypeError("student_config must be a TransformerConfig")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(run_seed)
        model = build_policy(student_config)
    assert isinstance(model, MahjongTransformerPolicy)
    finite_state(model.state_dict(), "initial Student")
    return model


def _load_and_persist_teacher(
    source_path: Path, run_dir: Path, device: torch.device
) -> tuple[PolicyModel, dict[str, Any]]:
    resolved = Path(source_path).resolve()
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read teacher checkpoint {resolved}: {exc}") from exc
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        loaded = load_checkpoint_bytes(data, path=resolved)
    if loaded.role not in (ROLE_BEST, ROLE_POLICY):
        raise ValueError(
            f"distillation teacher {resolved} requires a best or policy checkpoint"
        )
    if loaded.encoding_version != ENCODING_VERSION:
        raise ValueError(
            f"distillation teacher {resolved} must use Encoding v{ENCODING_VERSION}, "
            f"got v{loaded.encoding_version}"
        )
    finite_state(loaded.model.state_dict(), "teacher weights")
    digest = hashlib.sha256(data).hexdigest()
    identity = {
        "path": str(resolved),
        "sha256": digest,
        "size_bytes": len(data),
        "role": loaded.role,
        "package_version": loaded.package_version,
        "checkpoint_format_version": loaded.checkpoint_format_version,
        "model_format_version": loaded.model_config.model_format_version,
        "encoding_version": loaded.encoding_version,
        "model_config": loaded.model_config.to_dict(),
    }
    destination = run_dir / DISTILL_TEACHER_NAME
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError(f"existing persisted teacher differs at {destination}")
    else:
        atomic_write_bytes(destination, data)
    teacher = loaded.model.to(device).eval().requires_grad_(False)
    return teacher, initial_identity(identity)


def _reload_teacher(
    run_dir: Path, expected_identity: dict[str, Any], device: torch.device
) -> PolicyModel:
    teacher_path = run_dir / DISTILL_TEACHER_NAME
    loaded, actual_identity = read_checkpoint(teacher_path)
    if (
        actual_identity["sha256"] != expected_identity["sha256"]
        or loaded.encoding_version != ENCODING_VERSION
    ):
        raise ValueError(
            f"persisted teacher integrity check failed at {teacher_path}"
        )
    return loaded.model.to(device).eval().requires_grad_(False)


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


@contextmanager
def _scheduled_lr(optimizer: torch.optim.AdamW, lr: float) -> Iterator[None]:
    (group,) = optimizer.param_groups
    base_lr = group["lr"]
    try:
        if base_lr != lr:
            group["lr"] = lr
        yield
    finally:
        group["lr"] = base_lr


def train_distill_epochs(
    student: MahjongTransformerPolicy,
    optimizer: torch.optim.AdamW,
    samples: Sequence[DistillSample],
    v2_adapter: V2Adapter,
    device: torch.device,
    *,
    epochs: int,
    minibatch_size: int,
    max_grad_norm: float,
    shuffle_generator: torch.Generator,
    lr: float | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Train Student on collected paired samples via masked KL divergence."""
    if not samples:
        raise ValueError("cannot train distillation on an empty dataset")
    num_samples = len(samples)
    kl_chunks: list[np.ndarray] = []
    ce_chunks: list[np.ndarray] = []
    t_ent_chunks: list[np.ndarray] = []
    s_ent_chunks: list[np.ndarray] = []
    agree_chunks: list[np.ndarray] = []
    stage_chunks: list[np.ndarray] = []
    grad_norms: list[float] = []

    student.train()
    lr_ctx = _scheduled_lr(optimizer, lr) if lr is not None else nullcontext()
    with lr_ctx:
        for _ in range(epochs):
            order = torch.randperm(num_samples, generator=shuffle_generator).tolist()
            for start in range(0, num_samples, minibatch_size):
                batch_indices = order[start : start + minibatch_size]
                batch_samples = [samples[idx] for idx in batch_indices]
                inputs, teacher_logs, stages = collate_distill_batch(
                    batch_samples, v2_adapter, device
                )
                checks = FiniteChecks()
                logits = student(inputs, validate=False)
                terms = masked_kl_terms(
                    logits,
                    teacher_logs,
                    inputs.candidate_mask,
                    checks=checks,
                    validate=False,
                )
                loss = terms.kl.mean()
                grad_norm = update(
                    student, optimizer, loss, max_grad_norm, checks=checks
                )
                grad_norms.append(float(grad_norm.item()))
                kl_chunks.append(terms.kl.detach().cpu().numpy())
                ce_chunks.append(terms.cross_entropy.detach().cpu().numpy())
                t_ent_chunks.append(terms.teacher_entropy.detach().cpu().numpy())
                s_ent_chunks.append(terms.student_entropy.detach().cpu().numpy())
                agree_chunks.append(terms.top1_agree.detach().cpu().numpy())
                stage_chunks.append(stages)

    metrics = aggregate_distill_metrics(
        np.concatenate(kl_chunks),
        np.concatenate(ce_chunks),
        np.concatenate(t_ent_chunks),
        np.concatenate(s_ent_chunks),
        np.concatenate(agree_chunks),
        np.concatenate(stage_chunks),
    )
    return metrics, grad_norms


@torch.no_grad()
def evaluate_student(
    student: MahjongTransformerPolicy,
    samples: Sequence[DistillSample],
    v2_adapter: V2Adapter,
    device: torch.device,
    *,
    minibatch_size: int,
) -> dict[str, Any]:
    """Evaluate Student against Teacher soft labels without modifying weights."""
    if not samples:
        raise ValueError("cannot evaluate distillation on an empty dataset")
    was_training = student.training
    student.eval()
    kl_chunks: list[np.ndarray] = []
    ce_chunks: list[np.ndarray] = []
    t_ent_chunks: list[np.ndarray] = []
    s_ent_chunks: list[np.ndarray] = []
    agree_chunks: list[np.ndarray] = []
    stage_chunks: list[np.ndarray] = []
    try:
        for start in range(0, len(samples), minibatch_size):
            batch_samples = samples[start : start + minibatch_size]
            inputs, teacher_logs, stages = collate_distill_batch(
                batch_samples, v2_adapter, device
            )
            checks = FiniteChecks()
            logits = student(inputs, validate=False)
            terms = masked_kl_terms(
                logits,
                teacher_logs,
                inputs.candidate_mask,
                checks=checks,
                validate=False,
            )
            checks.validate()
            kl_chunks.append(terms.kl.detach().cpu().numpy())
            ce_chunks.append(terms.cross_entropy.detach().cpu().numpy())
            t_ent_chunks.append(terms.teacher_entropy.detach().cpu().numpy())
            s_ent_chunks.append(terms.student_entropy.detach().cpu().numpy())
            agree_chunks.append(terms.top1_agree.detach().cpu().numpy())
            stage_chunks.append(stages)
    finally:
        if was_training:
            student.train()

    return aggregate_distill_metrics(
        np.concatenate(kl_chunks),
        np.concatenate(ce_chunks),
        np.concatenate(t_ent_chunks),
        np.concatenate(s_ent_chunks),
        np.concatenate(agree_chunks),
        np.concatenate(stage_chunks),
    )


def _read_diagnostics_log(run_dir: Path) -> list[dict[str, Any]]:
    log_path = run_dir / DISTILL_DIAGNOSTICS_LOG
    if not log_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def _write_diagnostics_log(run_dir: Path, entries: Sequence[dict[str, Any]]) -> None:
    log_path = run_dir / DISTILL_DIAGNOSTICS_LOG
    content = "".join(
        json.dumps(entry, sort_keys=True, allow_nan=False) + "\n" for entry in entries
    )
    atomic_write_bytes(log_path, content.encode("utf-8"))


def _append_diagnostics_entry(run_dir: Path, entry: dict[str, Any]) -> None:
    log_path = run_dir / DISTILL_DIAGNOSTICS_LOG
    encoded = json.dumps(entry, sort_keys=True, allow_nan=False) + "\n"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()


def _write_distill_commit(run_dir: Path, commit: dict[str, Any]) -> None:
    atomic_torch_save(commit, run_dir / DISTILL_COMMIT_NAME)


def _read_distill_commit(run_dir: Path) -> dict[str, Any]:
    path = run_dir / DISTILL_COMMIT_NAME
    try:
        commit = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"cannot read distillation recovery state {path}: {exc}") from exc
    if (
        not isinstance(commit, dict)
        or commit.get("kind") != DISTILL_KIND
        or commit.get("schema_version") != DISTILL_SCHEMA_VERSION
    ):
        raise ValueError(f"{path} is not a supported distillation recovery checkpoint")
    require_keys(commit, _COMMIT_FIELDS, "distillation commit")
    if not isinstance(commit["budget_extensions"], list):
        raise ValueError("invalid distillation budget_extensions")
    return commit


def _distill_report(commit: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": commit["schema_version"],
        "run_id": commit["run_id"],
        "config": commit["config"],
        "student_config": commit["student_config"],
        "teacher_checkpoint": commit["teacher_checkpoint"],
        "compatibility": commit["compatibility"],
        "seed_split": commit["seed_split"],
        "progress": commit["progress"],
        "validation_summary": commit["validation_summary"],
        "last_diagnostics": commit["last_diagnostics"],
        "best_validation": commit["best_validation"],
        "budget_extensions": commit["budget_extensions"],
    }


def _iteration_limit(value: int | None) -> None:
    if value is not None:
        integer(value, "invocation iteration limit")


def _run_distill_iterations(
    run_dir: Path,
    commit: dict[str, Any],
    config: DistillConfig,
    teacher: PolicyModel,
    student: MahjongTransformerPolicy,
    optimizer: torch.optim.AdamW,
    streams: _DistillStreams,
    val_dataset: CollectedDataset,
    iteration_limit: int | None,
) -> dict[str, Any]:
    progress = commit["progress"]
    device = torch.device(config.device)
    v2_adapter = V2Adapter(
        max_history_len=config.max_history_len,
        history_batch_capacity=config.history_batch_capacity,
        candidate_batch_capacity=config.candidate_batch_capacity,
    )
    completed = 0
    history_entries: list[dict[str, Any]] = []

    with (
        torch.enable_grad(),
        torch.device("cpu"),
        torch.cuda.device(device) if device.type == "cuda" else nullcontext(),
        torch.autocast(device.type, enabled=False),
    ):
        while progress["iteration"] < config.iterations and (
            iteration_limit is None or completed < iteration_limit
        ):
            step_index = progress["iteration"]
            ordinal = step_index + 1
            if progress["seed_cursor"] is None:
                raise ValueError("train seed cursor exhausted")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            iter_start = perf_counter()

            train_dataset = collect_paired_dataset(
                teacher,
                device,
                streams.sample,
                split="train",
                seed_cursor=progress["seed_cursor"],
                num_games=config.games_per_iteration,
                concurrent_games=config.concurrent_games,
                batch_size=config.batch_size,
                decision_limit=config.decision_limit,
                max_history_len=config.max_history_len,
                history_batch_capacity=config.history_batch_capacity,
                candidate_batch_capacity=config.candidate_batch_capacity,
                verify_candidate_alignment=config.verify_candidate_alignment,
                game_id_prefix=f"distill-{commit['run_id'][:8]}-iter-{ordinal:06d}",
            )

            lr = config.lr_schedule.value(config.optimizer.lr, step_index)
            train_start = perf_counter()
            train_metrics, grad_norms = train_distill_epochs(
                student,
                optimizer,
                train_dataset.samples,
                v2_adapter,
                device,
                epochs=config.epochs,
                minibatch_size=config.minibatch_size,
                max_grad_norm=config.max_grad_norm,
                shuffle_generator=streams.shuffle,
                lr=lr,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = perf_counter() - train_start

            val_start = perf_counter()
            val_metrics = evaluate_student(
                student,
                val_dataset.samples,
                v2_adapter,
                device,
                minibatch_size=config.minibatch_size,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_seconds = perf_counter() - val_start
            iteration_seconds = perf_counter() - iter_start

            train_samples = len(train_dataset.samples)
            val_samples = len(val_dataset.samples)
            total_train_games = progress["total_train_games"] + train_dataset.games_count
            total_train_samples = progress["total_train_samples"] + train_samples

            val_kl = float(val_metrics["kl"])
            best_val_kl = progress["best_val_kl"]
            improved = best_val_kl is None or val_kl < best_val_kl
            if improved:
                progress["best_val_kl"] = val_kl
                progress["best_iteration"] = ordinal
                commit["best_model"] = _cpu_state_dict(student)
                commit["best_validation"] = copy.deepcopy(val_metrics)

            progress = {
                **progress,
                "iteration": ordinal,
                "total_train_games": total_train_games,
                "total_train_samples": total_train_samples,
                "seed_cursor": train_dataset.next_seed_cursor,
            }
            commit["progress"] = progress

            coll_s = train_dataset.collection_seconds
            diagnostics = {
                "iteration": ordinal,
                "lr": float(lr),
                "train_games": train_dataset.games_count,
                "train_samples": train_samples,
                "train_forced_decisions": train_dataset.forced_decisions,
                "total_train_games": total_train_games,
                "total_train_samples": total_train_samples,
                "val_games": val_dataset.games_count,
                "val_samples": val_samples,
                "train_seed_range": [
                    f"{train_dataset.seeds[0]:016x}",
                    f"{train_dataset.seeds[-1]:016x}",
                ],
                "train": train_metrics,
                "validation": val_metrics,
                "is_best": improved,
                "grad_norms": grad_norms,
                "max_grad_norm_observed": max(grad_norms) if grad_norms else 0.0,
                "timings": {
                    "collection_seconds": coll_s,
                    "train_seconds": train_seconds,
                    "val_seconds": val_seconds,
                    "iteration_seconds": iteration_seconds,
                },
                "throughput": {
                    "collection_games_per_second": train_dataset.games_count / coll_s
                    if coll_s > 0
                    else None,
                    "collection_samples_per_second": train_samples / coll_s
                    if coll_s > 0
                    else None,
                    "train_samples_per_second": (train_samples * config.epochs) / train_seconds
                    if train_seconds > 0
                    else None,
                    "iteration_games_per_second": train_dataset.games_count / iteration_seconds
                    if iteration_seconds > 0
                    else None,
                    "iteration_samples_per_second": train_samples / iteration_seconds
                    if iteration_seconds > 0
                    else None,
                },
                "gpu_memory": gpu_memory_snapshot(device),
                "history_length_distribution": {
                    "train": train_dataset.history_length_distribution,
                    "validation": val_dataset.history_length_distribution,
                },
            }
            finite_state(diagnostics, "distillation diagnostics")
            commit["last_diagnostics"] = diagnostics
            commit["model"] = _cpu_state_dict(student)
            commit["optimizer"] = optimizer.state_dict()
            commit["rng"] = streams.state()

            _append_diagnostics_entry(run_dir, diagnostics)
            _write_distill_commit(run_dir, commit)
            history_entries.append(diagnostics)
            completed += 1

    return {**_distill_report(commit), "completed_this_invocation": history_entries}


@torch.inference_mode(False)
def distill_train(
    teacher_checkpoint: Path | str,
    run_dir: Path | str,
    *,
    config: DistillConfig | None = None,
    student_config: TransformerConfig | None = None,
    iteration_limit: int | None = None,
) -> dict[str, Any]:
    """Initialize a fresh policy distillation run and train up to ``iteration_limit``."""
    _iteration_limit(iteration_limit)
    config = DistillConfig() if config is None else config
    if not isinstance(config, DistillConfig):
        raise TypeError("config must be a resolved DistillConfig")
    resolved_student_cfg = (
        TransformerConfig() if student_config is None else student_config
    )
    if not isinstance(resolved_student_cfg, TransformerConfig):
        raise TypeError("student_config must be a TransformerConfig")

    directory = Path(run_dir).resolve()
    if (directory / DISTILL_COMMIT_NAME).exists():
        raise ValueError("run already has a distillation commit; use distill_resume")
    directory.mkdir(parents=True, exist_ok=True)

    compat = _distill_compatibility(config)
    device = torch.device(config.device)
    teacher, teacher_identity = _load_and_persist_teacher(
        Path(teacher_checkpoint), directory, device
    )
    student = _create_student(resolved_student_cfg, config.run_seed).to(device)
    optimizer = make_optimizer(student, config.resolved_optimizer())
    streams = _DistillStreams.create(config)

    run_id = uuid4().hex
    val_dataset = collect_paired_dataset(
        teacher,
        device,
        _val_generator(config),
        split="validation",
        seed_cursor=config.val_seed_start,
        num_games=config.val_games,
        concurrent_games=config.concurrent_games,
        batch_size=config.batch_size,
        decision_limit=config.decision_limit,
        max_history_len=config.max_history_len,
        history_batch_capacity=config.history_batch_capacity,
        candidate_batch_capacity=config.candidate_batch_capacity,
        verify_candidate_alignment=config.verify_candidate_alignment,
        game_id_prefix=f"distill-{run_id[:8]}-val",
    )
    validation_summary = {
        "games": val_dataset.games_count,
        "samples": len(val_dataset.samples),
        "forced_decisions": val_dataset.forced_decisions,
        "seed_range": [
            f"{val_dataset.seeds[0]:016x}",
            f"{val_dataset.seeds[-1]:016x}",
        ],
        "history_length_distribution": val_dataset.history_length_distribution,
    }

    initial_state = _cpu_state_dict(student)
    commit: dict[str, Any] = {
        "kind": DISTILL_KIND,
        "schema_version": DISTILL_SCHEMA_VERSION,
        "run_id": run_id,
        "config": config.to_dict(),
        "student_config": resolved_student_cfg.to_dict(),
        "teacher_checkpoint": teacher_identity,
        "compatibility": compat,
        "seed_split": SPLIT_ALGORITHM,
        "progress": {
            "iteration": 0,
            "total_train_games": 0,
            "total_train_samples": 0,
            "seed_cursor": config.train_seed_start,
            "best_val_kl": None,
            "best_iteration": 0,
        },
        "validation_summary": validation_summary,
        "last_diagnostics": None,
        "best_validation": None,
        "budget_extensions": [],
        "rng": streams.state(),
        "model": initial_state,
        "best_model": copy.deepcopy(initial_state),
        "optimizer": optimizer.state_dict(),
    }
    _write_diagnostics_log(directory, [])
    _write_distill_commit(directory, commit)
    return _run_distill_iterations(
        directory,
        commit,
        config,
        teacher,
        student,
        optimizer,
        streams,
        val_dataset,
        iteration_limit,
    )


def _validate_distill_commit(
    commit: dict[str, Any], config: DistillConfig
) -> TransformerConfig:
    if commit["config"] != config.to_dict() or commit["seed_split"] != SPLIT_ALGORITHM:
        raise ValueError(
            "distillation recovery requires matching resolved configuration and seed split"
        )
    student_config = TransformerConfig.from_dict(commit["student_config"])
    teacher_id = commit["teacher_checkpoint"]
    require_keys(teacher_id, INITIAL_FIELDS, "teacher checkpoint identity")
    if not is_sha256(teacher_id["sha256"]) or teacher_id["encoding_version"] != ENCODING_VERSION:
        raise ValueError("invalid persisted teacher checkpoint identity")

    saved_compat = commit["compatibility"]
    require_keys(saved_compat, {"source", "dependencies", "runtime"}, "compatibility")
    if saved_compat["runtime"].get("device") != config.device:
        raise ValueError("incompatible distillation recovery device")
    if saved_compat["source"] != source_identity():
        raise ValueError(
            "incompatible distillation recovery source; resume with the original runtime"
        )
    run_id = commit["run_id"]
    if not isinstance(run_id, str) or re.fullmatch("[0-9a-f]{32}", run_id) is None:
        raise ValueError("invalid distillation run identity")

    progress = commit["progress"]
    require_keys(
        progress,
        {
            "iteration",
            "total_train_games",
            "total_train_samples",
            "seed_cursor",
            "best_val_kl",
            "best_iteration",
        },
        "distillation progress",
    )
    completed = integer(progress["iteration"], "completed iterations", 0, config.iterations)
    integer(progress["total_train_games"], "total_train_games", 0)
    integer(progress["total_train_samples"], "total_train_samples", 0)
    integer(progress["best_iteration"], "best_iteration", 0, completed)
    if completed == 0 and commit["last_diagnostics"] is not None:
        raise ValueError("initial distillation commit cannot have last_diagnostics")
    if completed > 0:
        last_diag = commit["last_diagnostics"]
        if not isinstance(last_diag, dict) or last_diag.get("iteration") != completed:
            raise ValueError("inconsistent distillation last_diagnostics metadata")
    return student_config


@torch.inference_mode(False)
def distill_resume(
    run_dir: Path | str,
    *,
    iterations: int | None = None,
    iteration_limit: int | None = None,
) -> dict[str, Any]:
    """Resume an existing distillation run, optionally extending its iteration budget."""
    _iteration_limit(iteration_limit)
    directory = Path(run_dir).resolve()
    commit = _read_distill_commit(directory)
    try:
        config = DistillConfig.from_dict(commit["config"])
    except TypeError as exc:
        raise ValueError(
            f"incompatible distillation recovery configuration: {exc}"
        ) from exc
    extended = config if iterations is None else config.extend(iterations)
    student_config = _validate_distill_commit(commit, config)

    device = torch.device(config.device)
    teacher = _reload_teacher(directory, commit["teacher_checkpoint"], device)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        student = build_policy(student_config)
    assert isinstance(student, MahjongTransformerPolicy)
    load_model_state(student, commit["model"], "Student")
    # Also validate best_model integrity before continuing.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        best_probe = build_policy(student_config)
    load_model_state(best_probe, commit["best_model"], "best Student")
    del best_probe

    student.to(device)
    optimizer = make_optimizer(student, config.resolved_optimizer())
    validate_optimizer(
        optimizer, commit["optimizer"], commit["progress"]["iteration"] > 0
    )
    streams = _DistillStreams.create(config)
    streams.restore(commit["rng"])

    # Truncate any uncommitted tail in the diagnostics log.
    committed_count = commit["progress"]["iteration"]
    logged = _read_diagnostics_log(directory)
    if len(logged) < committed_count:
        raise ValueError(
            f"distillation diagnostics log has {len(logged)} entries, "
            f"expected at least {committed_count}"
        )
    if len(logged) > committed_count:
        _write_diagnostics_log(directory, logged[:committed_count])

    val_dataset = collect_paired_dataset(
        teacher,
        device,
        _val_generator(config),
        split="validation",
        seed_cursor=config.val_seed_start,
        num_games=config.val_games,
        concurrent_games=config.concurrent_games,
        batch_size=config.batch_size,
        decision_limit=config.decision_limit,
        max_history_len=config.max_history_len,
        history_batch_capacity=config.history_batch_capacity,
        candidate_batch_capacity=config.candidate_batch_capacity,
        verify_candidate_alignment=config.verify_candidate_alignment,
        game_id_prefix=f"distill-{commit['run_id'][:8]}-val",
    )
    expected_val = commit["validation_summary"]
    actual_val_range = [
        f"{val_dataset.seeds[0]:016x}",
        f"{val_dataset.seeds[-1]:016x}",
    ]
    if (
        val_dataset.games_count != expected_val["games"]
        or actual_val_range != expected_val["seed_range"]
    ):
        raise ValueError("validation seed split mismatch during distillation resume")

    if extended != config:
        commit["budget_extensions"].append(
            {
                "old_total": config.iterations,
                "new_total": extended.iterations,
                "completed_iterations": committed_count,
            }
        )
        commit["config"] = extended.to_dict()
        _write_distill_commit(directory, commit)

    return _run_distill_iterations(
        directory,
        commit,
        extended,
        teacher,
        student,
        optimizer,
        streams,
        val_dataset,
        iteration_limit,
    )


def distill_status(
    run_dir: Path | str,
    *,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Read committed distillation status and optional per-iteration diagnostics."""
    directory = Path(run_dir).resolve()
    commit = _read_distill_commit(directory)
    result = _distill_report(commit)
    if include_diagnostics:
        committed = commit["progress"]["iteration"]
        result["iterations"] = _read_diagnostics_log(directory)[:committed]
    return result


def distill_export(
    run_dir: Path | str,
    destination: Path | str,
    *,
    which: Literal["best", "latest"] = "best",
) -> dict[str, Any]:
    """Export the distilled Student as a standard v3 Encoding v2 policy checkpoint."""
    if which not in ("best", "latest"):
        raise ValueError(f"which must be 'best' or 'latest', got {which!r}")
    directory = Path(run_dir).resolve()
    dest = Path(destination).resolve()
    if any(
        dest.is_relative_to((directory / name).resolve())
        for name in (DISTILL_COMMIT_NAME, DISTILL_TEACHER_NAME, DISTILL_DIAGNOSTICS_LOG)
    ):
        raise ValueError(
            "export destination overlaps distillation recovery or diagnostics paths"
        )
    commit = _read_distill_commit(directory)
    student_config = TransformerConfig.from_dict(commit["student_config"])
    progress = commit["progress"]
    if which == "best" and progress["best_iteration"] > 0:
        state = commit["best_model"]
        selected_iteration = progress["best_iteration"]
        val_metrics = commit["best_validation"]
    else:
        state = commit["model"]
        selected_iteration = progress["iteration"]
        val_metrics = (
            None
            if commit["last_diagnostics"] is None
            else commit["last_diagnostics"]["validation"]
        )

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = build_policy(student_config).eval()
    load_model_state(model, state, f"exported Student ({which})")

    metrics: dict[str, Any] = {
        "source_kind": "policy-distillation",
        "run_id": commit["run_id"],
        "selected_checkpoint": which,
        "iteration": selected_iteration,
        "completed_iterations": progress["iteration"],
        "total_train_games": progress["total_train_games"],
        "total_train_samples": progress["total_train_samples"],
        "source_teacher": commit["teacher_checkpoint"],
        "distill_config": commit["config"],
        "validation": val_metrics,
    }
    window = commit["config"].get("max_history_len")
    if window is not None:
        metrics["max_history_len"] = window

    save_checkpoint(dest, model, role=ROLE_POLICY, metrics=metrics)
    return {"checkpoint": str(dest), "role": ROLE_POLICY, **metrics}


def distill_evaluate_arena(
    student_checkpoint: Path | str,
    teacher_checkpoint: Path | str,
    out_dir: Path | str,
    *,
    seeds: Sequence[int] | None = None,
    num_seeds: int = 4,
    seed_start: int = 0,
    split: Literal["validation", "test"] = "validation",
    matchup: Literal["round_robin", "2v2"] = "round_robin",
    include_native_teacher: bool = True,
    device: str = "cpu",
    batch_size: int = 64,
    concurrent_games: int = 6,
    teacher_cache_bytes: int | None = None,
) -> dict[str, Any]:
    """Compare distilled Student, source ResNet Teacher, and Native Teacher via Arena."""
    if split not in ("validation", "test"):
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")
    if seeds is None:
        resolved_seeds, _ = scan_split_seeds(split, seed_start, num_seeds)
    else:
        resolved_seeds = tuple(int(s) for s in seeds)
        if not resolved_seeds:
            raise ValueError("seeds cannot be empty")
    student_path = str(Path(student_checkpoint).resolve())
    teacher_path = str(Path(teacher_checkpoint).resolve())
    out_path = Path(out_dir).resolve()

    argv = [
        "arena",
        "--policy",
        f"student=checkpoint:{student_path}",
        "--policy",
        f"source_resnet=checkpoint:{teacher_path}",
    ]
    if include_native_teacher:
        argv.extend(["--policy", "native_teacher=native_teacher"])
    elif matchup == "round_robin":
        matchup = "2v2"
    argv.extend(
        [
            "--matchup",
            matchup,
            "--split",
            split,
            "--seeds",
            ",".join(str(s) for s in resolved_seeds),
            "--out",
            str(out_path),
            "--batch-size",
            str(batch_size),
            "--concurrent-games",
            str(concurrent_games),
            "--device",
            device,
        ]
    )
    if teacher_cache_bytes is not None:
        argv.extend(["--teacher-cache-bytes", str(teacher_cache_bytes)])

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        exit_code = eval_cli.main(argv)
    if exit_code != 0:
        detail = err_buf.getvalue().strip() or out_buf.getvalue().strip()
        raise RuntimeError(
            f"Arena evaluation failed with exit code {exit_code}: {detail}"
        )
    summary = json.loads((out_path / "summary.json").read_text(encoding="utf-8"))
    return {
        "out_dir": str(out_path),
        "matchup": matchup,
        "split": split,
        "seeds": list(resolved_seeds),
        "summary": summary,
    }
