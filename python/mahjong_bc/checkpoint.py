"""Versioned policy checkpoints and atomic file publication.

Reads and writes checkpoint format 3 policy artifacts (``policy`` and legacy
``best`` checkpoints produced by offline BC). Unsupported container, model, or
encoding versions are rejected before model construction.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Mapping

import torch

from ._device import resolve_device
from .config import AnyModelConfig, model_config_from_dict
from .constants import (
    CHECKPOINT_FORMAT_VERSION,
    CHECKPOINT_KIND,
    ENCODING_V2_VERSION,
    MODEL_FORMAT_VERSION,
    PACKAGE_VERSION,
    ROLE_POLICY,
    ROLES,
    SUIT_RANK_RESNET_MODEL_FORMAT_VERSION,
    SUPPORTED_ENCODING_VERSIONS,
    TRANSFORMER_MODEL_FORMAT_VERSION,
)
from .errors import CheckpointError, ConfigurationError
from .policy import CandidatePolicy, PolicyModel, build_policy
from .transformer import MahjongTransformerPolicy

_CHECKPOINT_KEYS = {
    "kind",
    "checkpoint_format_version",
    "model_format_version",
    "encoding_version",
    "package_version",
    "role",
    "model_config",
    "model_state",
    "training",
    "metrics",
}

_TRAINING_PROVENANCE_KEYS = (
    "training_config",
    "train_dataset_identity",
    "validation_dataset_identity",
    "dependencies",
    "device_type",
    "completed_epochs",
    "global_step",
    "samples_seen",
    "best_validation_nll",
    "best_epoch",
)


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A loaded, eval-mode policy plus optional JSON-safe training metadata."""

    path: Path
    model: PolicyModel
    model_config: AnyModelConfig
    role: str
    package_version: str
    checkpoint_format_version: int
    training: dict[str, Any] | None
    metrics: dict[str, Any] | None

    @property
    def encoding_version(self) -> int:
        return self.model_config.encoding_version

    @property
    def max_history_len(self) -> int | None:
        """Recent-event window shared by inference and PPO checkpoint consumers."""
        window = (self.metrics or {}).get("max_history_len")
        if window is None:
            return None
        if type(window) is not int or window < 0:
            raise CheckpointError(f"{self.path} has invalid metrics.max_history_len {window!r}")
        if self.encoding_version != ENCODING_V2_VERSION:
            raise CheckpointError(f"{self.path} records max_history_len on non-v2 encoding")
        return window

    def metadata(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "role": self.role,
            "package_version": self.package_version,
            "encoding_version": self.encoding_version,
            "model_format_version": self.model_config.model_format_version,
            "checkpoint_format_version": self.checkpoint_format_version,
            "model_config": self.model_config.to_dict(),
            "has_training_state": self.training is not None,
            "completed_epochs": (
                None
                if self.training is None
                else self.training.get("completed_epochs")
            ),
            "metrics": self.metrics,
        }


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    """Publish ``data`` at ``path`` by writing and renaming within one directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    _fsync_directory(destination.parent)


def atomic_write_json(path: Path | str, value: Any) -> None:
    """Atomically publish a sorted, newline-terminated JSON document."""

    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_bytes(path, encoded.encode("utf-8"))


def atomic_torch_save(payload: Any, path: Path | str) -> None:
    """Atomically publish a ``torch.save`` payload."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    _fsync_directory(destination.parent)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CheckpointError(f"{name} must be a mapping")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], name: str
) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unknown {extra}")
        raise CheckpointError(f"{name} has invalid keys: {', '.join(details)}")


def _extract_training_metadata(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    mapping = _require_mapping(raw, "training")
    return {
        key: mapping[key]
        for key in _TRAINING_PROVENANCE_KEYS
        if key in mapping
    }


def _validate_versioned_payload(payload: Any, path: Path) -> Mapping[str, Any]:
    payload = _require_mapping(payload, "checkpoint")
    _require_exact_keys(payload, _CHECKPOINT_KEYS, "checkpoint")
    if payload["kind"] != CHECKPOINT_KIND:
        raise CheckpointError(
            f"{path} is not a {CHECKPOINT_KIND!r} checkpoint "
            f"(found {payload['kind']!r})"
        )
    checkpoint_version = payload["checkpoint_format_version"]
    if checkpoint_version != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"{path} has checkpoint format version {checkpoint_version}; "
            f"supported version is {CHECKPOINT_FORMAT_VERSION}"
        )
    model_version = payload["model_format_version"]
    readable_models = (
        MODEL_FORMAT_VERSION,
        SUIT_RANK_RESNET_MODEL_FORMAT_VERSION,
        TRANSFORMER_MODEL_FORMAT_VERSION,
    )
    if model_version not in readable_models:
        raise CheckpointError(
            f"{path} has model format version {model_version}; "
            f"supported versions are {list(readable_models)}"
        )
    encoding_version = payload["encoding_version"]
    if encoding_version not in SUPPORTED_ENCODING_VERSIONS:
        raise CheckpointError(
            f"{path} has encoding version {encoding_version}; "
            f"supported versions are {list(SUPPORTED_ENCODING_VERSIONS)}"
        )
    role = payload["role"]
    if role not in ROLES:
        raise CheckpointError(f"{path} has unsupported checkpoint role {role!r}")
    training = payload["training"]
    if role == ROLE_POLICY and training is not None:
        raise CheckpointError(
            f"{path} is a policy checkpoint and must not carry training state"
        )
    if training is not None and not isinstance(training, Mapping):
        raise CheckpointError("training must be a mapping or null")
    package_version = payload["package_version"]
    if not isinstance(package_version, str) or not package_version:
        raise CheckpointError(f"{path} has an invalid package_version")
    if not isinstance(payload["model_state"], Mapping):
        raise CheckpointError("model_state must be a mapping")
    metrics = payload["metrics"]
    if metrics is not None and not isinstance(metrics, Mapping):
        raise CheckpointError("metrics must be a mapping or null")
    return payload


def build_payload(
    model: PolicyModel,
    *,
    role: str = ROLE_POLICY,
    training: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the versioned checkpoint payload without touching the filesystem."""

    if not isinstance(model, (CandidatePolicy, MahjongTransformerPolicy)):
        raise ConfigurationError(
            "model must be a CandidatePolicy or MahjongTransformerPolicy"
        )
    if role not in ROLES:
        raise ConfigurationError(f"unsupported checkpoint role {role!r}")
    if role == ROLE_POLICY and training is not None:
        raise ConfigurationError("policy checkpoints cannot carry training state")
    if training is not None and not isinstance(training, Mapping):
        raise ConfigurationError("training must be a mapping or null")
    if metrics is not None and not isinstance(metrics, Mapping):
        raise ConfigurationError("metrics must be a mapping or null")
    return {
        "kind": CHECKPOINT_KIND,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model_format_version": model.config.model_format_version,
        "encoding_version": model.config.encoding_version,
        "package_version": PACKAGE_VERSION,
        "role": role,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "training": None if training is None else dict(training),
        "metrics": None if metrics is None else dict(metrics),
    }


def save_checkpoint(
    path: Path | str,
    model: PolicyModel,
    *,
    role: str = ROLE_POLICY,
    training: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> None:
    """Atomically publish a policy checkpoint."""

    payload = build_payload(
        model, role=role, training=training, metrics=metrics
    )
    atomic_torch_save(payload, path)


def load_checkpoint(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> LoadedCheckpoint:
    """Load and validate a v3 checkpoint, rejecting unsupported formats."""
    source = Path(path)
    return _load_checkpoint(source, source, device)


def load_checkpoint_bytes(
    data: bytes, *, path: Path, device: torch.device | str = "cpu"
) -> LoadedCheckpoint:
    """Load captured checkpoint bytes; keep the original path as provenance."""
    return _load_checkpoint(io.BytesIO(data), path, device)


def _load_checkpoint(
    data: Path | BinaryIO, source: Path, device: torch.device | str
) -> LoadedCheckpoint:
    try:
        raw = torch.load(data, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"failed to read checkpoint {source}: {exc}") from exc
    payload = _validate_versioned_payload(raw, source)
    try:
        model_config = model_config_from_dict(payload["model_config"])
    except ConfigurationError as exc:
        raise CheckpointError(f"invalid model configuration: {exc}") from exc
    if payload["model_format_version"] != model_config.model_format_version:
        raise CheckpointError(
            "checkpoint model format version does not match its architecture"
        )
    if payload["encoding_version"] != model_config.encoding_version:
        raise CheckpointError(
            "checkpoint encoding version does not match its model configuration"
        )
    raw_model_state = payload["model_state"]
    model = build_policy(model_config)
    try:
        model.load_state_dict(raw_model_state, strict=True)
    except Exception as exc:
        raise CheckpointError(f"incompatible model_state: {exc}") from exc
    target_device = resolve_device(device)
    model.to(target_device).float().eval()

    training = _extract_training_metadata(payload["training"])
    metrics = payload["metrics"]
    return LoadedCheckpoint(
        path=source,
        model=model,
        model_config=model_config,
        role=payload["role"],
        package_version=payload["package_version"],
        checkpoint_format_version=payload["checkpoint_format_version"],
        training=training,
        metrics=None if metrics is None else dict(metrics),
    )


def load_policy_checkpoint(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> LoadedCheckpoint:
    """Shared inference/evaluation entry point."""

    return load_checkpoint(path, device=device)
