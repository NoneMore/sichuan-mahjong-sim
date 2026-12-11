"""Shared candidate policy models, masked selection primitives, and v3 checkpoint I/O."""

from __future__ import annotations

from ._device import resolve_device
from .checkpoint import (
    LoadedCheckpoint,
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    build_payload,
    load_checkpoint,
    load_policy_checkpoint,
    save_checkpoint,
)
from .config import (
    DependencyVersions,
    ModelConfig,
    collect_dependency_versions,
)
from .constants import (
    ACTION_KIND_NAMES,
    CANDIDATE_WIDTH,
    CHECKPOINT_FORMAT_VERSION,
    ENCODING_VERSION,
    FORCED_CANDIDATE_COUNT,
    MODEL_FORMAT_VERSION,
    PACKAGE_VERSION,
    ROLE_BEST,
    ROLE_LAST,
    ROLE_POLICY,
    SPLIT_ALGORITHM,
    SPLIT_NAMES,
    STAGE_NAMES,
    STATE_WIDTH,
)
from .data import (
    DecisionInputs,
    derive_target_kind,
    pad_decision_inputs,
)
from .errors import (
    CheckpointError,
    ConfigurationError,
    DataError,
    MahjongBCError,
)
from .policy import (
    CandidatePolicy,
    build_policy,
    greedy_indices,
    masked_log_probs,
    sample_indices,
)

__version__ = PACKAGE_VERSION

__all__ = [
    "ACTION_KIND_NAMES",
    "CandidatePolicy",
    "CANDIDATE_WIDTH",
    "CHECKPOINT_FORMAT_VERSION",
    "CheckpointError",
    "ConfigurationError",
    "DataError",
    "DecisionInputs",
    "DependencyVersions",
    "ENCODING_VERSION",
    "FORCED_CANDIDATE_COUNT",
    "LoadedCheckpoint",
    "MODEL_FORMAT_VERSION",
    "MahjongBCError",
    "ModelConfig",
    "PACKAGE_VERSION",
    "ROLE_BEST",
    "ROLE_LAST",
    "ROLE_POLICY",
    "SPLIT_ALGORITHM",
    "SPLIT_NAMES",
    "STAGE_NAMES",
    "STATE_WIDTH",
    "atomic_torch_save",
    "atomic_write_bytes",
    "atomic_write_json",
    "build_payload",
    "build_policy",
    "collect_dependency_versions",
    "derive_target_kind",
    "greedy_indices",
    "load_checkpoint",
    "load_policy_checkpoint",
    "masked_log_probs",
    "pad_decision_inputs",
    "resolve_device",
    "sample_indices",
    "save_checkpoint",
    "__version__",
]
