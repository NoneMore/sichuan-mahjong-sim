"""Frozen neural policy inference for online game evaluation.

A :class:`FrozenPolicy` owns one eval-mode candidate policy loaded from an
offline checkpoint, or adopted from an already loaded ``LoadedCheckpoint``,
and delegates batched CPU/CUDA execution (fast native padding, packed varlen
attention, CUDA Graphs, and submit/finish pipelining) to ``mahjong_infer``.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

import torch
from mahjong_bc import resolve_device
from mahjong_bc.checkpoint import LoadedCheckpoint, load_policy_checkpoint
from mahjong_bc.config import AnyModelConfig
from mahjong_bc.constants import (
    ENCODING_V2_VERSION,
    ROLE_BEST,
    ROLE_POLICY,
)
from mahjong_bc.errors import CheckpointError, ConfigurationError
from mahjong_infer import InferenceConfig, PendingSelection, PolicyInferenceEngine

from .execution import DecisionRequest

_SUPPORTED_ROLES = (ROLE_BEST, ROLE_POLICY)

__all__ = ["FrozenPolicy", "SamplingSelector"]


class FrozenPolicy:
    """Selected policy weights exposed as a greedy decision selector.

    The checkpoint loader validates container, model, and encoding versions
    before model construction. :meth:`from_loaded` reuses an already validated
    ``LoadedCheckpoint`` without reading its path again. On CUDA, Encoding v2
    policies default to FP32 packed varlen attention + CUDA Graphs + pipelined
    ``submit_select`` / ``finish_select`` execution.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | torch.device = "cpu",
        *,
        max_history_len: int | None = None,
        amp: bool | None = None,
        cuda_graphs: bool | None = None,
        packed_attention: bool | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> None:
        target = resolve_device(device)
        loaded = load_policy_checkpoint(checkpoint, device=target)
        self._adopt(
            loaded,
            target,
            clone_model=False,
            max_history_len=max_history_len,
            amp=amp,
            cuda_graphs=cuda_graphs,
            packed_attention=packed_attention,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )

    @classmethod
    def from_loaded(
        cls,
        loaded: LoadedCheckpoint,
        device: str | torch.device = "cpu",
        *,
        max_history_len: int | None = None,
        amp: bool | None = None,
        cuda_graphs: bool | None = None,
        packed_attention: bool | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> FrozenPolicy:
        """Build a frozen policy from an already loaded checkpoint.

        The checkpoint file is not read again. The policy owns a frozen copy
        of ``loaded.model`` placed on ``device``, so removing or replacing the
        original path, or creating another policy from the same loaded value,
        cannot alter this policy's weights or device.
        """

        if not isinstance(loaded, LoadedCheckpoint):
            raise ConfigurationError("loaded must be a LoadedCheckpoint")
        target = resolve_device(device)
        policy = cls.__new__(cls)
        policy._adopt(
            loaded,
            target,
            clone_model=True,
            max_history_len=max_history_len,
            amp=amp,
            cuda_graphs=cuda_graphs,
            packed_attention=packed_attention,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )
        return policy

    def _adopt(
        self,
        loaded: LoadedCheckpoint,
        target: torch.device,
        *,
        clone_model: bool,
        max_history_len: int | None = None,
        amp: bool | None = None,
        cuda_graphs: bool | None = None,
        packed_attention: bool | None = None,
        history_batch_capacity: int | None = None,
        candidate_batch_capacity: int | None = None,
    ) -> None:
        if loaded.role not in _SUPPORTED_ROLES:
            raise CheckpointError(
                f"{loaded.path} has checkpoint role {loaded.role!r}. Frozen "
                "inference requires a 'best' or 'policy' checkpoint."
            )
        recorded_window = loaded.max_history_len
        if max_history_len is not None:
            if (
                not isinstance(max_history_len, int)
                or isinstance(max_history_len, bool)
                or max_history_len < 0
            ):
                raise ConfigurationError(
                    "max_history_len must be a nonnegative integer or None"
                )
            if loaded.encoding_version != ENCODING_V2_VERSION:
                raise ConfigurationError(
                    "max_history_len is only supported for Encoding v2 checkpoints"
                )
            if recorded_window is not None and recorded_window != max_history_len:
                raise ConfigurationError(
                    f"{loaded.path} was trained with max_history_len={recorded_window}, "
                    f"cannot override with {max_history_len}"
                )
        resolved_window = (
            recorded_window if max_history_len is None else max_history_len
        )
        model = copy.deepcopy(loaded.model) if clone_model else loaded.model
        model.to(target)
        model.eval().requires_grad_(False)
        devices = {parameter.device for parameter in model.parameters()}
        devices.update(buffer.device for buffer in model.buffers())
        if not devices:
            devices = {target}
        if len(devices) != 1:
            raise CheckpointError(
                "loaded policy model spans multiple devices: "
                + ", ".join(sorted(str(device) for device in devices))
            )
        actual = next(iter(devices))
        if actual.type != target.type or (
            target.index is not None and actual.index != target.index
        ):
            raise CheckpointError(
                f"loaded policy model is on {actual}, requested {target}"
            )
        config = InferenceConfig.for_device(
            actual,
            amp=amp,
            cuda_graphs=cuda_graphs,
            packed_attention=packed_attention,
            max_history_len=resolved_window,
            history_batch_capacity=history_batch_capacity,
            candidate_batch_capacity=candidate_batch_capacity,
        )
        self._device = actual
        self._loaded = replace(loaded, model=model) if clone_model else loaded
        self._max_history_len = resolved_window
        self._engine = PolicyInferenceEngine(
            model, config, encoding_version=loaded.encoding_version
        )

    @property
    def _model(self):
        return self._engine.model

    @_model.setter
    def _model(self, value) -> None:
        self._engine.set_model(value)

    @property
    def engine(self) -> PolicyInferenceEngine:
        return self._engine

    @property
    def inference_config(self) -> InferenceConfig:
        return self._engine.config

    @property
    def checkpoint(self) -> Path:
        return self._loaded.path

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def role(self) -> str:
        return self._loaded.role

    @property
    def encoding_version(self) -> int:
        return self._loaded.encoding_version

    @property
    def max_history_len(self) -> int | None:
        return self._max_history_len

    @property
    def amp(self) -> bool:
        return self._engine.config.amp

    @property
    def cuda_graphs(self) -> bool:
        return self._engine.config.cuda_graphs

    @property
    def packed_attention(self) -> bool:
        return self._engine.config.packed_attention

    @property
    def uses_cuda_graphs(self) -> bool:
        return self._engine.uses_cuda_graphs

    @property
    def uses_packed_attention(self) -> bool:
        return self._engine.uses_packed_attention

    @property
    def model_config(self) -> AnyModelConfig:
        return self._loaded.model_config

    @property
    def metrics(self) -> dict[str, object] | None:
        return None if self._loaded.metrics is None else dict(self._loaded.metrics)

    def metadata(self) -> dict[str, object]:
        """Return checkpoint metadata without training or dataset access."""

        return self._loaded.metadata()

    def select_indices(self, decisions: Iterable[object]) -> list[int]:
        """Return one greedy local candidate index per decision, in input order."""

        return self._engine.select(
            decisions, mode="greedy", skip_forced=True
        ).indices

    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        """Select greedily for an execution batch."""

        return self.select_indices(request.decision for request in requests)

    def submit_select(
        self, requests: Sequence[DecisionRequest]
    ) -> PendingSelection:
        """Submit a greedy execution batch for pipelined CUDA Graph or eager evaluation."""

        return self._engine.submit(
            (request.decision for request in requests),
            mode="greedy",
            pipelined=True,
            skip_forced=True,
        )

    def finish_select(self, handle: PendingSelection) -> list[int]:
        """Complete a previously submitted greedy execution batch."""

        return self._engine.finish(handle).indices


class SamplingSelector:
    """Sample legal candidates at T=1 with a caller-owned generator."""

    def __init__(self, policy: FrozenPolicy, *, generator: torch.Generator) -> None:
        if not isinstance(policy, FrozenPolicy):
            raise ConfigurationError("policy must be a FrozenPolicy")
        if not isinstance(generator, torch.Generator):
            raise ConfigurationError("sampling requires an explicit torch.Generator")
        if generator.device != policy.device:
            raise ConfigurationError(
                f"generator device {generator.device} does not match policy device "
                f"{policy.device}"
            )
        self._policy = policy
        self._generator = generator

    @property
    def device(self) -> torch.device:
        return self._policy.device

    @property
    def encoding_version(self) -> int:
        return self._policy.encoding_version

    @property
    def max_history_len(self) -> int | None:
        return self._policy.max_history_len

    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        """Sample one local canonical index per request."""

        return self._policy._engine.select(
            (request.decision for request in requests),
            mode="sample",
            generator=self._generator,
            skip_forced=True,
        ).indices

    def submit_select(
        self, requests: Sequence[DecisionRequest]
    ) -> PendingSelection:
        """Submit a sampled batch for pipelined CUDA Graph or eager evaluation."""

        return self._policy._engine.submit(
            (request.decision for request in requests),
            mode="sample",
            generator=self._generator,
            pipelined=True,
            skip_forced=True,
        )

    def finish_select(self, handle: PendingSelection) -> list[int]:
        """Complete a previously submitted sampled batch."""

        return self._policy._engine.finish(handle).indices
