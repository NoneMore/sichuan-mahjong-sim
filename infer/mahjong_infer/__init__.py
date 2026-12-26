"""Shared batched, packed, AMP, and CUDA Graph policy inference runtime."""

from __future__ import annotations

from .batching import (
    is_trusted_v1_decisions,
    is_trusted_v2_decisions,
    packed_candidate_layout,
    packed_history_layout,
    pad_v1_decisions,
    pad_v2_decisions,
    window_history,
)
from .config import InferenceConfig
from .cuda_graph import CUDAGraphV2Engine, InferenceHooks, PendingGraphBatch
from .engine import (
    FiniteChecks,
    PendingSelection,
    PolicyInferenceEngine,
    SelectionResult,
    amp_context,
    legal_log_probs,
)

__version__ = "0.1.0"

__all__ = [
    "CUDAGraphV2Engine",
    "FiniteChecks",
    "InferenceConfig",
    "InferenceHooks",
    "PendingGraphBatch",
    "PendingSelection",
    "PolicyInferenceEngine",
    "SelectionResult",
    "__version__",
    "amp_context",
    "is_trusted_v1_decisions",
    "is_trusted_v2_decisions",
    "legal_log_probs",
    "packed_candidate_layout",
    "packed_history_layout",
    "pad_v1_decisions",
    "pad_v2_decisions",
    "window_history",
]
