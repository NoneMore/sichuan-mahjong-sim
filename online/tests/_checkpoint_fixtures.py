"""Explicit offline checkpoint construction shared by the online test modules."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from mahjong_bc.checkpoint import save_checkpoint
from mahjong_bc.config import ModelConfig, collect_dependency_versions
from mahjong_bc.constants import ENCODING_VERSION, ROLE_BEST, ROLE_POLICY
from mahjong_bc.policy import build_policy


def model_config(hidden: int) -> ModelConfig:
    """One hidden width for both the state encoder and candidate scorer."""

    return ModelConfig(state_hidden=(hidden,), scorer_hidden=(hidden,))


def build_model(*, hidden: int, seed: int):
    """Build a deterministic policy without leaking the fixture seed to callers."""

    config = model_config(hidden)
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        return build_policy(config, seed=seed)


def build_training_state(
    model,
    *,
    cache_id: str,
    train_eligible_decisions: int = 2,
    validation_eligible_decisions: int = 1,
    training_seed: int = 3,
    batch_size: int = 1,
    global_step: int = 4,
    samples_seen: int = 6,
    best_validation_nll: float = 0.25,
) -> dict[str, Any]:
    """Legacy training metadata payload for ``best`` checkpoint fixtures."""

    del model

    def identity(split: str, decisions: int, eligible: int) -> dict[str, Any]:
        return {
            "cache_id": cache_id,
            "split": split,
            "encoding_version": ENCODING_VERSION,
            "preparation_format_version": 1,
            "preparation_version": 1,
            "source_revision": "fixture-revision",
            "decisions": decisions,
            "eligible_decisions": eligible,
        }

    return {
        "training_config": {
            "seed": training_seed,
            "epochs": 1,
            "batch_size": batch_size,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "beta1": 0.9,
            "beta2": 0.999,
            "optimizer": "adamw",
            "num_workers": 0,
        },
        "train_dataset_identity": identity("train", 4, train_eligible_decisions),
        "validation_dataset_identity": identity(
            "validation", 2, validation_eligible_decisions
        ),
        "dependencies": collect_dependency_versions().to_dict(),
        "device_type": "cpu",
        "completed_epochs": 1,
        "global_step": global_step,
        "samples_seen": samples_seen,
        "best_validation_nll": best_validation_nll,
        "best_epoch": 0,
    }


@dataclass(frozen=True)
class CheckpointFixture:
    """A published checkpoint and the in-memory model that produced it."""

    path: Path
    model: Any
    training: dict[str, Any] | None


def build_checkpoint(
    path: Path,
    *,
    role: str = ROLE_BEST,
    hidden: int,
    model_seed: int,
    metrics: Mapping[str, Any] | None = None,
    cache_id: str | None = None,
    training: Mapping[str, Any] | None = None,
    model: Any | None = None,
) -> CheckpointFixture:
    """Write one role-consistent checkpoint and return its source model."""

    target = Path(path)
    if model is None:
        model = build_model(hidden=hidden, seed=model_seed)
    if role == ROLE_POLICY:
        if training is not None:
            raise ValueError("policy checkpoints cannot carry training state")
    elif training is None:
        if cache_id is None:
            raise ValueError(f"{role} checkpoints require an explicit cache_id")
        training = build_training_state(model, cache_id=cache_id)
    save_checkpoint(
        target,
        model,
        role=role,
        training=training,
        metrics=metrics,
    )
    return CheckpointFixture(
        path=target,
        model=model,
        training=None if training is None else dict(training),
    )


def copy_checkpoint(source: Path, destination: Path) -> Path:
    """Copy checkpoint bytes for a test that mutates or removes its path."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return destination
