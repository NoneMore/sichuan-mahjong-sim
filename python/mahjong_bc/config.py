"""Validated immutable model and runtime dependency identities."""

from __future__ import annotations

import math
import platform
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Union

from .constants import (
    CANDIDATE_WIDTH,
    ENCODING_V2_VERSION,
    ENCODING_VERSION,
    MODEL_FORMAT_VERSION,
    STATE_WIDTH,
    SUIT_RANK_RESNET_MODEL_FORMAT_VERSION,
    TRANSFORMER_MODEL_FORMAT_VERSION,
)
from .errors import ConfigurationError

ACTIVATION_NAMES = ("relu", "gelu", "tanh")
MODEL_ARCHITECTURES = ("mlp", "suit-rank-resnet")
TRANSFORMER_ARCHITECTURE = "mahjong-transformer"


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


def _require_positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigurationError(f"{name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class TransformerConfig:
    """Unified Encoding v2 Mahjong Transformer architecture configuration.

    Default Small configuration: ``d_model=96``, ``layers=6``, ``heads=4``,
    ``ffn_hidden=256``, ``decoder_layers=1``, ``dropout=0.0``.
    """

    architecture: str = TRANSFORMER_ARCHITECTURE
    encoding_version: int = ENCODING_V2_VERSION
    d_model: int = 96
    layers: int = 6
    heads: int = 4
    ffn_hidden: int = 256
    decoder_layers: int = 1
    dropout: float = 0.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.architecture != TRANSFORMER_ARCHITECTURE:
            raise ConfigurationError(
                f"TransformerConfig architecture must be {TRANSFORMER_ARCHITECTURE!r}, "
                f"got {self.architecture!r}"
            )
        if (
            not isinstance(self.encoding_version, int)
            or isinstance(self.encoding_version, bool)
            or self.encoding_version != ENCODING_V2_VERSION
        ):
            raise ConfigurationError(
                f"TransformerConfig requires encoding_version {ENCODING_V2_VERSION}, "
                f"got {self.encoding_version!r}"
            )
        d_model = _require_positive_int(self.d_model, "d_model")
        layers = _require_positive_int(self.layers, "layers")
        heads = _require_positive_int(self.heads, "heads")
        ffn_hidden = _require_positive_int(self.ffn_hidden, "ffn_hidden")
        decoder_layers = _require_positive_int(self.decoder_layers, "decoder_layers")
        if d_model % heads != 0:
            raise ConfigurationError(
                f"d_model ({d_model}) must be divisible by heads ({heads})"
            )
        dropout = _require_finite_float(self.dropout, "dropout")
        if not 0.0 <= dropout < 1.0:
            raise ConfigurationError(
                f"dropout must be in [0.0, 1.0), got {self.dropout!r}"
            )
        norm_eps = _require_finite_float(self.norm_eps, "norm_eps")
        if norm_eps <= 0.0:
            raise ConfigurationError(
                f"norm_eps must be positive, got {self.norm_eps!r}"
            )
        object.__setattr__(self, "d_model", d_model)
        object.__setattr__(self, "layers", layers)
        object.__setattr__(self, "heads", heads)
        object.__setattr__(self, "ffn_hidden", ffn_hidden)
        object.__setattr__(self, "decoder_layers", decoder_layers)
        object.__setattr__(self, "dropout", dropout)
        object.__setattr__(self, "norm_eps", norm_eps)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.heads

    @property
    def model_format_version(self) -> int:
        return TRANSFORMER_MODEL_FORMAT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> TransformerConfig:
        value = _require_mapping(value, "model_config")
        _require_exact_keys(
            value,
            {
                "architecture",
                "encoding_version",
                "d_model",
                "layers",
                "heads",
                "ffn_hidden",
                "decoder_layers",
                "dropout",
                "norm_eps",
            },
            "model_config",
        )
        return cls(
            architecture=value["architecture"],
            encoding_version=value["encoding_version"],
            d_model=value["d_model"],
            layers=value["layers"],
            heads=value["heads"],
            ffn_hidden=value["ffn_hidden"],
            decoder_layers=value["decoder_layers"],
            dropout=value["dropout"],
            norm_eps=value["norm_eps"],
        )


AnyModelConfig = Union[ModelConfig, TransformerConfig]


def model_config_from_dict(value: Any) -> AnyModelConfig:
    """Deserialize either a v1 ``ModelConfig`` or a v2 ``TransformerConfig``."""

    mapping = _require_mapping(value, "model_config")
    if (
        mapping.get("architecture") == TRANSFORMER_ARCHITECTURE
        or mapping.get("encoding_version") == ENCODING_V2_VERSION
    ):
        return TransformerConfig.from_dict(mapping)
    return ModelConfig.from_dict(mapping)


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
