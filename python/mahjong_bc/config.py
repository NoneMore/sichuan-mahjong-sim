"""Validated immutable model and runtime dependency identities."""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .constants import (
    CANDIDATE_WIDTH,
    ENCODING_VERSION,
    MODEL_FORMAT_VERSION,
    STATE_WIDTH,
    SUIT_RANK_RESNET_MODEL_FORMAT_VERSION,
)
from .errors import ConfigurationError

ACTIVATION_NAMES = ("relu", "gelu", "tanh")
MODEL_ARCHITECTURES = ("mlp", "suit-rank-resnet")


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a JSON object")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unknown {extra}")
        raise ConfigurationError(f"{name} has invalid keys: {', '.join(details)}")


def _normalize_widths(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{name} must be a sequence of positive integers")
    try:
        widths = tuple(value)
    except TypeError as exc:
        raise ConfigurationError(
            f"{name} must be a sequence of positive integers"
        ) from exc
    if not widths:
        raise ConfigurationError(f"{name} must contain at least one layer width")
    for width in widths:
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ConfigurationError(
                f"{name} entries must be positive integers, got {width!r}"
            )
    return widths


@dataclass(frozen=True)
class ModelConfig:
    """Candidate-scoring model architecture."""

    encoding_version: int = ENCODING_VERSION
    state_width: int = STATE_WIDTH
    candidate_width: int = CANDIDATE_WIDTH
    state_hidden: tuple[int, ...] = (256,)
    scorer_hidden: tuple[int, ...] = (128,)
    activation: str = "relu"
    architecture: str = "mlp"

    def __post_init__(self) -> None:
        if self.encoding_version != ENCODING_VERSION:
            raise ConfigurationError(
                f"unsupported encoding_version {self.encoding_version}; "
                f"supported version is {ENCODING_VERSION}"
            )
        if self.state_width != STATE_WIDTH:
            raise ConfigurationError(
                f"state_width must be {STATE_WIDTH} for encoding v1, "
                f"got {self.state_width}"
            )
        if self.candidate_width != CANDIDATE_WIDTH:
            raise ConfigurationError(
                f"candidate_width must be {CANDIDATE_WIDTH} for encoding v1, "
                f"got {self.candidate_width}"
            )
        object.__setattr__(
            self, "state_hidden", _normalize_widths(self.state_hidden, "state_hidden")
        )
        object.__setattr__(
            self,
            "scorer_hidden",
            _normalize_widths(self.scorer_hidden, "scorer_hidden"),
        )
        if self.activation not in ACTIVATION_NAMES:
            raise ConfigurationError(
                f"activation must be one of {list(ACTIVATION_NAMES)}, "
                f"got {self.activation!r}"
            )
        if self.architecture not in MODEL_ARCHITECTURES:
            raise ConfigurationError(
                f"architecture must be one of {list(MODEL_ARCHITECTURES)}, "
                f"got {self.architecture!r}"
            )

    @property
    def model_format_version(self) -> int:
        if self.architecture == "suit-rank-resnet":
            return SUIT_RANK_RESNET_MODEL_FORMAT_VERSION
        return MODEL_FORMAT_VERSION

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["state_hidden"] = list(self.state_hidden)
        value["scorer_hidden"] = list(self.scorer_hidden)
        if self.architecture == "mlp":
            del value["architecture"]  # Preserve the format 1 model configuration.
        return value

    @classmethod
    def from_dict(cls, value: Any) -> ModelConfig:
        value = _require_mapping(value, "model_config")
        keys = {
            "encoding_version",
            "state_width",
            "candidate_width",
            "state_hidden",
            "scorer_hidden",
            "activation",
        }
        if "architecture" in value:
            keys.add("architecture")
        _require_exact_keys(value, keys, "model_config")
        return cls(
            encoding_version=value["encoding_version"],
            state_width=value["state_width"],
            candidate_width=value["candidate_width"],
            state_hidden=value["state_hidden"],
            scorer_hidden=value["scorer_hidden"],
            activation=value["activation"],
            architecture=value.get("architecture", "mlp"),
        )


@dataclass(frozen=True)
class DependencyVersions:
    """Runtime dependency versions."""

    python: str
    torch: str
    numpy: str
    cuda_build: str | None

    def __post_init__(self) -> None:
        for name in ("python", "torch", "numpy"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ConfigurationError(f"{name} version must be a nonempty string")
        if self.cuda_build is not None and not isinstance(self.cuda_build, str):
            raise ConfigurationError("cuda_build must be a string or null")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> DependencyVersions:
        value = _require_mapping(value, "dependencies")
        _require_exact_keys(
            value,
            {"python", "torch", "numpy", "cuda_build"},
            "dependencies",
        )
        return cls(**value)


def collect_dependency_versions() -> DependencyVersions:
    """Return the locally installed versions relevant to reproducibility."""

    import numpy
    import torch

    cuda_build = None if torch.version.cuda is None else str(torch.version.cuda)
    return DependencyVersions(
        python=str(platform.python_version()),
        torch=str(torch.__version__),
        numpy=str(numpy.__version__),
        cuda_build=cuda_build,
    )
