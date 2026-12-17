"""Frozen neural policy inference for online game evaluation.

A :class:`FrozenPolicy` owns one eval-mode candidate policy loaded from an
offline checkpoint, or adopted from an already loaded ``LoadedCheckpoint``.
The checkpoint selects v1 flat or v2 structured decision inputs. No
native extension, training data, or run directory is required.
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
    ENCODING_VERSION,
    FORCED_CANDIDATE_COUNT,
    ROLE_BEST,
    ROLE_POLICY,
)
from mahjong_bc.data import DecisionInputs, pad_decision_inputs
from mahjong_bc.encoding_v2 import (
    SUIT_TTA_MODES,
    SUIT_TTA_PERMUTATIONS,
    DecisionInputsV2,
    pad_decision_inputs_v2,
    stack_suit_permutations_v2,
)
from mahjong_bc.errors import CheckpointError, ConfigurationError, DataError
from mahjong_bc.policy import greedy_indices, masked_log_probs, sample_indices, score_policy
from torch import Tensor

from .execution import DecisionRequest

_SUPPORTED_ROLES = (ROLE_BEST, ROLE_POLICY)

__all__ = ["FrozenPolicy", "SamplingSelector"]


class FrozenPolicy:
    """Selected policy weights exposed as a greedy decision selector.

    The checkpoint loader validates container, model, and encoding versions
    before model construction. :meth:`from_loaded` reuses an already validated
    ``LoadedCheckpoint`` without reading its path again. The policy is
    evaluated in eval mode without gradients; single-candidate decisions are
    submitted as index zero without model inference.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | torch.device = "cpu",
        *,
        max_history_len: int | None = None,
        suit_tta: int = 1,
    ) -> None:
        target = resolve_device(device)
        loaded = load_policy_checkpoint(checkpoint, device=target)
        self._adopt(
            loaded,
            target,
            clone_model=False,
            max_history_len=max_history_len,
            suit_tta=suit_tta,
        )

    @classmethod
    def from_loaded(
        cls,
        loaded: LoadedCheckpoint,
        device: str | torch.device = "cpu",
        *,
        max_history_len: int | None = None,
        suit_tta: int = 1,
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
            suit_tta=suit_tta,
        )
        return policy

    def _adopt(
        self,
        loaded: LoadedCheckpoint,
        target: torch.device,
        *,
        clone_model: bool,
        max_history_len: int | None = None,
        suit_tta: int = 1,
    ) -> None:
        if loaded.role not in _SUPPORTED_ROLES:
            raise CheckpointError(
                f"{loaded.path} has checkpoint role {loaded.role!r}. Frozen "
                "inference requires a 'best' or 'policy' checkpoint."
            )
        if type(suit_tta) is not int or suit_tta not in SUIT_TTA_MODES:
            raise ConfigurationError(
                f"suit_tta must be one of {list(SUIT_TTA_MODES)}, got {suit_tta!r}"
            )
        if suit_tta > 1 and loaded.encoding_version != ENCODING_V2_VERSION:
            raise ConfigurationError(
                "suit_tta > 1 is only supported for Encoding v2 checkpoints"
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
        self._device = actual
        self._loaded = replace(loaded, model=model) if clone_model else loaded
        self._model = model
        self._max_history_len = resolved_window
        self._suit_tta = suit_tta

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
    def suit_tta(self) -> int:
        return self._suit_tta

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
        """Return one greedy local candidate index per decision, in input order.

        Each decision must match the checkpoint encoding.
        Multi-candidate decisions are padded to the batch maximum and scored
        together; ties choose the lowest local index, which is canonical order.
        Valid non-finite logits raise :class:`~mahjong_bc.errors.DataError`
        before any index is returned. A single-candidate decision bypasses
        inference and contributes index zero, preserving input counts and
        alignment.
        """

        return self._select_indices(decisions, generator=None)

    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        """Select greedily for an execution batch."""

        return self.select_indices(request.decision for request in requests)

    def _select_indices(
        self, decisions: Iterable[object], *, generator: torch.Generator | None
    ) -> list[int]:
        try:
            items = list(decisions)
        except TypeError as exc:
            raise DataError(
                "decisions must be an iterable of decision objects"
            ) from exc
        if not items:
            return []

        if self.encoding_version == ENCODING_V2_VERSION:
            inputs = pad_decision_inputs_v2(
                items, max_history_len=self._max_history_len
            )
        else:
            for item in items:
                version = getattr(item, "encoding_version", ENCODING_VERSION)
                if version != ENCODING_VERSION:
                    raise DataError(f"expected Encoding v{ENCODING_VERSION}, got {version!r}")
            inputs = pad_decision_inputs(items)

        selected = [0] * len(items)
        active = [
            row
            for row, count in enumerate(inputs.mask.sum(dim=1).tolist())
            if count > FORCED_CANDIDATE_COUNT
        ]
        if not active:
            return selected
        if len(active) == len(items):
            return self._select(inputs, generator=generator)
        rows = torch.tensor(active, dtype=torch.int64)
        indices = self._select(inputs.index_select(rows), generator=generator)
        for row, index in zip(active, indices, strict=True):
            selected[row] = index
        return selected

    def _score(self, inputs: DecisionInputs | DecisionInputsV2) -> Tensor:
        """Score one batch already placed on the policy device."""

        with torch.no_grad():
            if self._suit_tta == 1:
                return score_policy(self._model, inputs, validate=False)
            assert isinstance(inputs, DecisionInputsV2)
            perms = SUIT_TTA_PERMUTATIONS[self._suit_tta]
            stacked = stack_suit_permutations_v2(inputs, perms)
            raw_logits = score_policy(self._model, stacked, validate=False)
            log_probs = masked_log_probs(raw_logits, stacked.mask)
            valid = inputs.mask
            views = log_probs.view(
                len(perms), inputs.batch_size, inputs.candidate_count
            )
            mean_logs = views.masked_fill(~valid.unsqueeze(0), 0.0).mean(dim=0)
            return torch.where(valid, mean_logs, float("-inf"))

    def _select(
        self,
        inputs: DecisionInputs | DecisionInputsV2,
        *,
        generator: torch.Generator | None,
    ) -> list[int]:
        moved = inputs.to(self._device)
        logits = self._score(moved)
        if generator is None:
            indices = greedy_indices(logits, moved.mask)
        else:
            indices = sample_indices(logits, moved.mask, generator=generator)
        return [int(value) for value in indices.tolist()]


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
    def encoding_version(self) -> int:
        return self._policy.encoding_version

    @property
    def max_history_len(self) -> int | None:
        return self._policy.max_history_len

    def select(self, requests: Sequence[DecisionRequest]) -> list[int]:
        """Sample one local canonical index per request."""

        return self._policy._select_indices(
            (request.decision for request in requests), generator=self._generator
        )
