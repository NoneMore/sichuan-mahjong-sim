"""Unified policy inference engine for CPU/CUDA, v1/v2, eager/AMP/CUDA Graph execution."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from mahjong_bc.constants import (
    ENCODING_V2_VERSION,
    ENCODING_VERSION,
    FORCED_CANDIDATE_COUNT,
)
from mahjong_bc.data import DecisionInputs
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.errors import ConfigurationError, DataError
from mahjong_bc.policy import (
    _masked_log_softmax,
    greedy_indices,
    masked_log_probs,
    score_policy,
)
from mahjong_bc.transformer import MahjongTransformerPolicy, PackedDecisionInputsV2
from torch import Tensor, nn

from .batching import (
    is_trusted_v1_decisions,
    is_trusted_v2_decisions,
    pad_v1_decisions,
    pad_v2_decisions,
)
from .config import InferenceConfig
from .cuda_graph import (
    CUDAGraphV2Engine,
    InferenceHooks,
    PendingGraphBatch,
    SelectionMode,
)

BatchInputs = DecisionInputs | DecisionInputsV2 | PackedDecisionInputsV2

__all__ = [
    "FiniteChecks",
    "PendingSelection",
    "PolicyInferenceEngine",
    "SelectionResult",
    "amp_context",
    "legal_log_probs",
]


def amp_context(device: torch.device, enabled: bool):
    """Enable CUDA FP16 autocast while keeping CPU and disabled paths in FP32.

    ``cache_enabled=False`` prevents stale FP16 weight caching across optimizer
    steps even when called inside an outer ``torch.autocast(..., enabled=False)``.
    """

    if device.type == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.float16, cache_enabled=False)
    return nullcontext()


class FiniteChecks:
    """Reduce checks from one device together; resolve their names only on failure."""

    def __init__(self) -> None:
        self._checks: list[tuple[Tensor, str]] = []

    def add(
        self, values: Tensor, message: str, *, mask: Tensor | None = None
    ) -> None:
        finite = torch.isfinite(values)
        if mask is not None:
            finite = finite | ~mask
        self._checks.append((finite.all(), message))

    def extend(self, other: FiniteChecks) -> None:
        self._checks.extend(other._checks)

    def sample(self, logs: Tensor, generator: torch.Generator) -> Tensor:
        # Reject invalid policy or value outputs before advancing the sampling RNG.
        self.validate()
        return torch.multinomial(logs.exp(), 1, generator=generator).squeeze(1)

    def validate(self) -> None:
        if not self._checks:
            return
        flags = torch.stack([flag for flag, _ in self._checks])
        if not bool(flags.all()):
            for (_, message), ok in zip(self._checks, flags.tolist(), strict=True):
                if not ok:
                    raise DataError(message)


def legal_log_probs(
    actor: nn.Module,
    inputs: BatchInputs,
    *,
    checks: FiniteChecks | None = None,
    validate: bool = True,
    amp: bool = False,
) -> Tensor:
    """Score a batch and compute masked legal log probabilities with finiteness checks."""

    with amp_context(inputs.mask.device, amp):
        logits = score_policy(actor, inputs, validate=validate).float()
    if checks is None:
        logs = masked_log_probs(logits, inputs.mask)
        if not bool(torch.isfinite(logs.masked_fill(~inputs.mask, 0)).all()):
            raise DataError("legal log probabilities must be finite")
        return logs
    # Nonfinite legal logits necessarily leave nonfinite legal log probabilities.
    logs = _masked_log_softmax(logits, inputs.mask)
    checks.add(logs, "legal log probabilities must be finite", mask=inputs.mask)
    return logs


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Selected candidate indices and optional log-probability outputs for a batch."""

    indices: list[int]
    chosen_log_probs: list[float] | None = None
    all_log_probs: list[np.ndarray] | None = None


@dataclass(slots=True)
class PendingSelection:
    """Handle for an in-flight or already completed inference batch."""

    result: SelectionResult | None = None
    graph_batch: PendingGraphBatch | None = None
    total_rows: int = 0
    active_rows: list[int] | None = None

    def finish(self, hooks: InferenceHooks | None = None) -> SelectionResult:
        if self.result is not None:
            return self.result
        assert self.graph_batch is not None
        section = hooks.section if hooks is not None else nullcontext
        with section("learner_readback"):
            chosen, log_probs = self.graph_batch.finish()
        if self.active_rows is None:
            result = SelectionResult(chosen, log_probs)
        else:
            indices = [0] * self.total_rows
            for row, index in zip(self.active_rows, chosen, strict=True):
                indices[row] = index
            scattered_lp: list[float] | None = None
            if log_probs is not None:
                scattered_lp = [0.0] * self.total_rows
                for row, lp in zip(self.active_rows, log_probs, strict=True):
                    scattered_lp[row] = lp
            result = SelectionResult(indices, scattered_lp)
        self.result = result
        self.graph_batch = None
        return result


class PolicyInferenceEngine:
    """Unified batched policy inference across CPU/CUDA, v1/v2, eager/AMP/CUDA Graph."""

    def __init__(
        self,
        model: nn.Module,
        config: InferenceConfig,
        *,
        encoding_version: int | None = None,
        graph_engine: CUDAGraphV2Engine | None = None,
        shared_graph_params: bool = False,
        trusted_types: tuple[type, ...] | None = None,
    ) -> None:
        if not isinstance(config, InferenceConfig):
            raise ConfigurationError("config must be an InferenceConfig")
        resolved_encoding = (
            encoding_version
            if encoding_version is not None
            else getattr(model, "encoding_version", ENCODING_VERSION)
        )
        if resolved_encoding not in (ENCODING_VERSION, ENCODING_V2_VERSION):
            raise ConfigurationError(
                f"unsupported encoding version {resolved_encoding!r}"
            )
        if (
            resolved_encoding == ENCODING_VERSION
            and (
                config.max_history_len is not None
                or config.history_batch_capacity is not None
            )
        ):
            raise ConfigurationError(
                "max_history_len and history_batch_capacity require Encoding v2"
            )
        self._model = model
        self._config = config
        self._device = config.torch_device
        self._encoding_version = resolved_encoding
        self._trusted_types = trusted_types
        self._shared_graph_params = shared_graph_params
        self._graph_params: list[Tensor] | None = None
        self.graph_rows = 0

        if graph_engine is not None:
            self._graph_engine: CUDAGraphV2Engine | None = graph_engine
            self._owns_graph = False
            if shared_graph_params:
                self.bind_params()
        elif (
            config.cuda_graphs
            and resolved_encoding == ENCODING_V2_VERSION
            and isinstance(model, MahjongTransformerPolicy)
        ):
            self._graph_engine = CUDAGraphV2Engine(
                model,
                amp=config.amp,
                device=self._device,
                packed_attention=config.packed_attention,
            )
            self._owns_graph = True
        else:
            self._graph_engine = None
            self._owns_graph = False

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def config(self) -> InferenceConfig:
        return self._config

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def encoding_version(self) -> int:
        return self._encoding_version

    @property
    def max_history_len(self) -> int | None:
        return self._config.max_history_len

    @property
    def graph_engine(self) -> CUDAGraphV2Engine | None:
        return self._graph_engine

    @property
    def uses_cuda_graphs(self) -> bool:
        return self._graph_engine is not None

    @property
    def uses_packed_attention(self) -> bool:
        return (
            self._graph_engine is not None
            and self._graph_engine.supports_packed
            and self._config.history_batch_capacity is None
            and self._config.candidate_batch_capacity is None
        )

    def set_model(self, model: nn.Module) -> None:
        """Replace the underlying callable (disables any stale owned CUDA graph)."""

        self._model = model
        self._graph_engine = None
        self._owns_graph = False
        self._graph_params = None

    def bind_params(self) -> None:
        """Refresh the parameter view bound to a shared CUDA Graph template."""

        if self._graph_engine is not None and self._shared_graph_params:
            # A fresh list invalidates the template's identity cache on weight rotation.
            # Keep the original model intact for eager fallback outside graph bounds.
            self._graph_params = [
                p.half() if self._config.amp else p for p in self._model.parameters()
            ]

    def refresh_weights(self) -> None:
        """Sync live FP32 model weights into an owned FP16 CUDA Graph template."""

        if self._graph_engine is not None and self._owns_graph:
            self._graph_engine.refresh_weights()

    def _pad(self, decisions: Sequence[object]) -> DecisionInputs | DecisionInputsV2:
        if self._encoding_version == ENCODING_V2_VERSION:
            return pad_v2_decisions(
                decisions,
                max_history_len=self._config.max_history_len,
                history_capacity=self._config.history_batch_capacity,
                candidate_capacity=self._config.candidate_batch_capacity,
                trusted_types=self._trusted_types,
            )
        return pad_v1_decisions(
            decisions,
            candidate_capacity=self._config.candidate_batch_capacity,
            trusted_types=self._trusted_types,
        )

    def _is_trusted(self, decisions: Sequence[object]) -> bool:
        if self._encoding_version == ENCODING_V2_VERSION:
            return is_trusted_v2_decisions(decisions, trusted_types=self._trusted_types)
        return is_trusted_v1_decisions(decisions, trusted_types=self._trusted_types)

    def select(
        self,
        decisions: Iterable[object],
        *,
        mode: SelectionMode = "greedy",
        generator: torch.Generator | None = None,
        return_log_probs: bool = False,
        return_all_log_probs: bool = False,
        skip_forced: bool = False,
        hooks: InferenceHooks | None = None,
    ) -> SelectionResult:
        """Run synchronous inference and return selected candidate indices."""

        return self.finish(
            self.submit(
                decisions,
                mode=mode,
                generator=generator,
                pipelined=False,
                return_log_probs=return_log_probs,
                return_all_log_probs=return_all_log_probs,
                skip_forced=skip_forced,
                hooks=hooks,
            ),
            hooks=hooks,
        )

    @torch.no_grad()
    def submit(
        self,
        decisions: Iterable[object],
        *,
        mode: SelectionMode = "greedy",
        generator: torch.Generator | None = None,
        pipelined: bool = True,
        return_log_probs: bool = False,
        return_all_log_probs: bool = False,
        skip_forced: bool = False,
        hooks: InferenceHooks | None = None,
    ) -> PendingSelection:
        """Submit a decision batch for pipelined CUDA Graph or eager execution."""

        if mode not in ("greedy", "sample"):
            raise ConfigurationError(f"unsupported selection mode {mode!r}")
        if mode == "sample":
            if not isinstance(generator, torch.Generator):
                raise ConfigurationError("sampling requires an explicit torch.Generator")
            if generator.device != self._device:
                raise ConfigurationError(
                    f"generator device {generator.device} does not match policy device "
                    f"{self._device}"
                )
        try:
            items = list(decisions)
        except TypeError as exc:
            raise DataError(
                "decisions must be an iterable of decision objects"
            ) from exc
        if not items:
            return PendingSelection(
                result=SelectionResult(
                    [],
                    [] if return_log_probs else None,
                    [] if return_all_log_probs else None,
                )
            )

        total_rows = len(items)
        active_rows: list[int] | None = None
        active_items: list[object] = items
        pre_padded: DecisionInputs | DecisionInputsV2 | None = None

        if skip_forced:
            if self._is_trusted(items):
                active = [
                    row
                    for row, item in enumerate(items)
                    if item.candidate_count > FORCED_CANDIDATE_COUNT
                ]
                if not active:
                    return PendingSelection(
                        result=SelectionResult(
                            [0] * total_rows,
                            [0.0] * total_rows if return_log_probs else None,
                        )
                    )
                if len(active) < total_rows:
                    active_rows = active
                    active_items = [items[row] for row in active]
            else:
                # Untrusted inputs must be fully validated before bypassing forced rows.
                padded = self._pad(items)
                active = [
                    row
                    for row, count in enumerate(padded.mask.sum(dim=1).tolist())
                    if count > FORCED_CANDIDATE_COUNT
                ]
                if not active:
                    return PendingSelection(
                        result=SelectionResult(
                            [0] * total_rows,
                            [0.0] * total_rows if return_log_probs else None,
                        )
                    )
                if len(active) == total_rows:
                    pre_padded = padded
                else:
                    active_rows = active
                    rows_tensor = torch.tensor(active, dtype=torch.int64)
                    pre_padded = padded.index_select(rows_tensor)

        if (
            self._graph_engine is not None
            and not return_all_log_probs
            and pre_padded is None
        ):
            pending = self._graph_engine.submit(
                active_items,
                mode=mode,
                generator=generator,
                pipelined=pipelined,
                return_log_probs=return_log_probs,
                max_history_len=self._config.max_history_len,
                history_batch_capacity=self._config.history_batch_capacity,
                candidate_batch_capacity=self._config.candidate_batch_capacity,
                params=self._graph_params if self._shared_graph_params else None,
                hooks=hooks,
                trusted_types=self._trusted_types,
            )
            if pending is not None:
                self.graph_rows += len(active_items)
                return PendingSelection(
                    graph_batch=pending,
                    total_rows=total_rows,
                    active_rows=active_rows,
                )

        section = hooks.section if hooks is not None else nullcontext
        with section("learner_pad"):
            inputs = pre_padded if pre_padded is not None else self._pad(active_items)
        if hooks is not None:
            valid_c = int(inputs.mask.sum().item())
            padded_c = inputs.mask.numel()
            if isinstance(inputs, DecisionInputsV2):
                valid_h = int(inputs.history_mask.sum().item())
                padded_h = inputs.history_mask.numel()
            else:
                valid_h = padded_h = 0
            hooks.record_batch(
                valid_candidates=valid_c,
                padded_candidates=padded_c,
                valid_history_events=valid_h,
                padded_history_events=padded_h,
            )

        with section("learner_transfer"):
            moved = inputs.to(self._device)

        if mode == "greedy" and not return_log_probs and not return_all_log_probs:
            with section("learner_actor"):
                with amp_context(self._device, self._config.amp):
                    logits = score_policy(self._model, moved, validate=False).float()
            with section("learner_sample"):
                indices_tensor = greedy_indices(logits, moved.mask)
            with section("learner_readback"):
                chosen = [int(v) for v in indices_tensor.tolist()]
            return self._wrap_eager(
                chosen,
                None,
                None,
                total_rows=total_rows,
                active_rows=active_rows,
            )

        checks = FiniteChecks()
        with section("learner_actor"):
            logs = legal_log_probs(
                self._model,
                moved,
                checks=checks,
                validate=False,
                amp=self._config.amp,
            )
        with section("learner_sample"):
            if mode == "greedy":
                checks.validate()
                indices_tensor = greedy_indices(logs, moved.mask, check_finite=False)
            else:
                assert generator is not None
                indices_tensor = checks.sample(logs, generator)
            selected = (
                logs.gather(1, indices_tensor[:, None]).squeeze(1)
                if return_log_probs
                else None
            )
        with section("learner_readback"):
            chosen_lp: list[float] | None = None
            all_lp: list[np.ndarray] | None = None
            if return_all_log_probs:
                chosen_cpu = indices_tensor.to("cpu", non_blocking=True)
                # Blocking log transfer also completes the index copy on this stream.
                logs_cpu = logs.cpu().numpy()
                counts = moved.mask.sum(dim=1).cpu().tolist()
                all_lp = []
                for row, count in enumerate(counts):
                    row_logs = logs_cpu[row, :count].copy()
                    row_logs.setflags(write=False)
                    all_lp.append(row_logs)
                if selected is not None:
                    chosen_lp = selected.tolist()
                chosen = [int(v) for v in chosen_cpu.tolist()]
            elif selected is not None:
                chosen_cpu = indices_tensor.to("cpu", non_blocking=True)
                # Blocking selected.tolist() also completes the index copy on this stream.
                chosen_lp = selected.tolist()
                chosen = [int(v) for v in chosen_cpu.tolist()]
            else:
                chosen = [int(v) for v in indices_tensor.tolist()]
        return self._wrap_eager(
            chosen,
            chosen_lp,
            all_lp,
            total_rows=total_rows,
            active_rows=active_rows,
        )

    def _wrap_eager(
        self,
        chosen: list[int],
        chosen_lp: list[float] | None,
        all_lp: list[np.ndarray] | None,
        *,
        total_rows: int,
        active_rows: list[int] | None,
    ) -> PendingSelection:
        if active_rows is None:
            return PendingSelection(result=SelectionResult(chosen, chosen_lp, all_lp))
        indices = [0] * total_rows
        for row, index in zip(active_rows, chosen, strict=True):
            indices[row] = index
        scattered_lp: list[float] | None = None
        if chosen_lp is not None:
            scattered_lp = [0.0] * total_rows
            for row, lp in zip(active_rows, chosen_lp, strict=True):
                scattered_lp[row] = lp
        return PendingSelection(
            result=SelectionResult(indices, scattered_lp, all_lp)
        )

    def finish(
        self,
        pending: PendingSelection,
        *,
        hooks: InferenceHooks | None = None,
    ) -> SelectionResult:
        """Complete a previously submitted batch and return its selection result."""

        return pending.finish(hooks=hooks)
