"""Paired Encoding v1/v2 rollout collection using a frozen v1 RL Teacher."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.constants import ENCODING_VERSION
from mahjong_bc.encoding_v2 import (
    CANDIDATE_PADDING_ROW,
    HISTORY_PADDING_ROW,
    DecisionInputsV2,
)
from mahjong_bc.policy import PolicyModel
from mahjong_eval.execution import (
    AcceptedDecision,
    Choice,
    DecisionRequest,
    GameSpec,
    execute_games,
)
from torch import Tensor

from .config import U64_MAX, integer
from .distill_loss import verify_paired_decision_alignment
from .encoding import SnapshotV2, V1Adapter, V2Adapter
from .model import FiniteChecks, legal_log_probs

TEACHER_POLICY_ID = "teacher_v1"
_HISTORY_PAD_NP = np.asarray(HISTORY_PADDING_ROW, dtype=np.uint8)
_CANDIDATE_PAD_NP = np.asarray(CANDIDATE_PADDING_ROW, dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class DistillSample(SnapshotV2):
    teacher_log_probs: np.ndarray


@dataclass(frozen=True)
class CollectedDataset:
    """Collected paired multi-candidate distillation dataset and collection metadata."""

    samples: tuple[DistillSample, ...]
    seeds: tuple[int, ...]
    next_seed_cursor: int | None
    games_count: int
    total_decisions: int
    forced_decisions: int
    history_length_distribution: dict[str, Any]
    collection_seconds: float


def scan_split_seeds(split: str, start: int, count: int) -> tuple[tuple[int, ...], int | None]:
    """Scan ``count`` ascending seeds belonging strictly to ``split``."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"unsupported seed split {split!r}")
    integer(start, "seed start", 0, U64_MAX)
    integer(count, "seed count")
    seeds: list[int] = []
    cursor = start
    while len(seeds) < count:
        if cursor > U64_MAX:
            raise ValueError(f"u64 seed range exhausted while scanning {split} split")
        if mahjong_eval.seed_split(cursor) == split:
            seeds.append(cursor)
        cursor += 1
    next_cursor = cursor if cursor <= U64_MAX else None
    return tuple(seeds), next_cursor


class TeacherDistillSelector:
    """Batched T=1 sampling selector for a frozen Encoding v1 Teacher over PairedDecision."""

    paired_encoding: bool = True

    def __init__(
        self,
        teacher: PolicyModel,
        device: torch.device,
        generator: torch.Generator,
        *,
        candidate_batch_capacity: int | None = None,
    ) -> None:
        if teacher.encoding_version != ENCODING_VERSION:
            raise ValueError(
                f"distillation teacher must use Encoding v{ENCODING_VERSION}, "
                f"got v{teacher.encoding_version}"
            )
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise ValueError("distillation teacher must be frozen in eval mode")
        self.teacher = teacher
        self.device = device
        self.generator = generator
        self.v1_adapter = V1Adapter(candidate_batch_capacity=candidate_batch_capacity)

    @torch.no_grad()
    def select(self, requests: Sequence[DecisionRequest]) -> list[Choice]:
        v1_decisions = [request.decision.v1 for request in requests]
        inputs = self.v1_adapter.pad_decisions(v1_decisions).to(self.device)
        checks = FiniteChecks()
        logs = legal_log_probs(self.teacher, inputs, checks=checks, validate=False)
        indices = checks.sample(logs, self.generator).to("cpu", non_blocking=True)
        # The blocking log transfer also completes the index copy on this stream.
        logs_cpu = logs.cpu().numpy()
        chosen = indices.tolist()

        choices: list[Choice] = []
        for row, (request, index) in enumerate(zip(requests, chosen, strict=True)):
            count = request.decision.candidate_count
            row_logs = logs_cpu[row, :count].copy()
            row_logs.setflags(write=False)
            choices.append(Choice(index, row_logs))
        return choices


def collect_paired_dataset(
    teacher: PolicyModel,
    device: torch.device,
    generator: torch.Generator,
    *,
    split: str,
    seed_cursor: int,
    num_games: int,
    concurrent_games: int,
    batch_size: int,
    decision_limit: int,
    max_history_len: int | None = None,
    history_batch_capacity: int | None = None,
    candidate_batch_capacity: int | None = None,
    verify_candidate_alignment: bool = False,
) -> CollectedDataset:
    """Roll out complete games with a frozen v1 Teacher and collect paired v2 samples."""
    seeds, next_cursor = scan_split_seeds(split, seed_cursor, num_games)
    specs = [
        GameSpec(
            f"distill-{split}-{seed:016x}",
            seed,
            (TEACHER_POLICY_ID,) * 4,
        )
        for seed in seeds
    ]
    v2_adapter = V2Adapter(
        max_history_len=max_history_len,
        history_batch_capacity=history_batch_capacity,
        candidate_batch_capacity=candidate_batch_capacity,
    )
    selector = TeacherDistillSelector(
        teacher,
        device,
        generator,
        candidate_batch_capacity=candidate_batch_capacity,
    )
    samples: list[DistillSample] = []

    def accept(event: AcceptedDecision) -> None:
        # Native fast-forward exposes only non-forced, candidate-aligned pairs.
        decision = event.request.decision
        v2 = decision.v2
        if verify_candidate_alignment:
            verify_paired_decision_alignment(decision.v1, v2)
        if type(v2) is mahjong_eval.DecisionV2:
            tiles = v2.tiles
            players = v2.players
            player_scores = v2.player_scores
            global_features = v2.global_features
            history = v2_adapter._window(v2.history)
            if not history.flags.owndata:
                history = history.copy()
            candidates = v2.candidates
            tiles.setflags(write=False)
            players.setflags(write=False)
            player_scores.setflags(write=False)
            global_features.setflags(write=False)
            history.setflags(write=False)
            candidates.setflags(write=False)
            samples.append(
                DistillSample(
                    tiles=tiles,
                    players=players,
                    player_scores=player_scores,
                    global_features=global_features,
                    history=history,
                    candidates=candidates,
                    history_len=v2.history_len,
                    stage=v2.stage,
                    teacher_log_probs=event.metadata,
                )
            )
            return
        samples.append(
            DistillSample(
                **v2_adapter.snapshot_fields(v2, trusted_native=True),
                teacher_log_probs=event.metadata,
            )
        )

    started = perf_counter()
    execution = execute_games(
        specs,
        policies={TEACHER_POLICY_ID: selector},
        batch_size=batch_size,
        concurrent_games=concurrent_games,
        decision_limit=decision_limit,
        on_selector_decision=accept,
    )
    elapsed = perf_counter() - started

    total_decisions = sum(game.decisions for game in execution.games)
    forced_decisions = sum(game.forced_decisions for game in execution.games)
    expected_non_forced = total_decisions - forced_decisions
    if len(samples) != expected_non_forced:
        raise ValueError(
            f"collected {len(samples)} samples, expected {expected_non_forced} "
            f"non-forced decisions across {len(execution.games)} games"
        )
    return CollectedDataset(
        samples=tuple(samples),
        seeds=seeds,
        next_seed_cursor=next_cursor,
        games_count=len(execution.games),
        total_decisions=total_decisions,
        forced_decisions=forced_decisions,
        history_length_distribution=v2_adapter.history_length_distribution(samples),
        collection_seconds=elapsed,
    )


def collate_distill_batch(
    samples: Sequence[DistillSample],
    v2_adapter: V2Adapter,
    device: torch.device,
) -> tuple[DecisionInputsV2, Tensor, np.ndarray]:
    """Collate Encoding v2 Student inputs, padded Teacher log-probs, and stage codes."""
    inputs, _ = v2_adapter.collate_steps(samples, device, include_candidates=True)
    batch_size = len(samples)
    cand_width = inputs.candidate_count
    teacher_logs = np.zeros((batch_size, cand_width), dtype=np.float32)
    stages = np.empty(batch_size, dtype=np.int64)
    for row, sample in enumerate(samples):
        count = sample.candidate_count
        teacher_logs[row, :count] = sample.teacher_log_probs
        stages[row] = sample.stage
    return inputs, torch.from_numpy(teacher_logs).to(device), stages


class PrepackedDistillDataset:
    """Device-resident CSR storage for fast multi-epoch distillation batch gathering."""

    def __init__(
        self,
        samples: Sequence[DistillSample],
        v2_adapter: V2Adapter,
        device: torch.device,
    ) -> None:
        if not samples:
            raise ValueError("cannot prepack an empty distillation dataset")
        n = len(samples)
        self.size = n
        self.device = device
        self.history_batch_capacity = v2_adapter.history_batch_capacity
        self.candidate_batch_capacity = v2_adapter.candidate_batch_capacity
        non_blocking = device.type == "cuda"

        self.history_counts = np.fromiter(
            (len(sample.history) for sample in samples), dtype=np.int64, count=n
        )
        self.candidate_counts = np.fromiter(
            (sample.candidate_count for sample in samples), dtype=np.int64, count=n
        )
        self.stages = np.fromiter(
            (sample.stage for sample in samples), dtype=np.int64, count=n
        )

        history_offsets = np.zeros(n, dtype=np.int64)
        if n > 1:
            np.cumsum(self.history_counts[:-1], out=history_offsets[1:])
        candidate_offsets = np.zeros(n, dtype=np.int64)
        if n > 1:
            np.cumsum(self.candidate_counts[:-1], out=candidate_offsets[1:])

        # Append one sentinel padding row to each flat table so masked gathers
        # populate exact v2 padding rows and zero Teacher padding log-probs.
        history_flat = np.concatenate(
            [*(sample.history for sample in samples), _HISTORY_PAD_NP[None, :]],
            axis=0,
        )
        candidate_flat = np.concatenate(
            [*(sample.candidates for sample in samples), _CANDIDATE_PAD_NP[None, :]],
            axis=0,
        )
        teacher_flat = np.concatenate(
            [
                *(sample.teacher_log_probs for sample in samples),
                np.zeros(1, dtype=np.float32),
            ],
            axis=0,
        )
        self._history_pad_idx = len(history_flat) - 1
        self._candidate_pad_idx = len(candidate_flat) - 1

        self._tiles = torch.from_numpy(
            np.stack([sample.tiles for sample in samples])
        ).to(device, non_blocking=non_blocking)
        self._players = torch.from_numpy(
            np.stack([sample.players for sample in samples])
        ).to(device, non_blocking=non_blocking)
        self._player_scores = torch.from_numpy(
            np.stack([sample.player_scores for sample in samples])
        ).to(device, non_blocking=non_blocking)
        self._global_features = torch.from_numpy(
            np.stack([sample.global_features for sample in samples])
        ).to(device, non_blocking=non_blocking)
        self._history_lengths = torch.tensor(
            [sample.history_len for sample in samples], dtype=torch.int32
        ).to(device, non_blocking=non_blocking)

        self._history_flat = torch.from_numpy(history_flat).to(
            device, non_blocking=non_blocking
        )
        self._candidate_flat = torch.from_numpy(candidate_flat).to(
            device, non_blocking=non_blocking
        )
        self._teacher_flat = torch.from_numpy(teacher_flat).to(
            device, non_blocking=non_blocking
        )
        self._history_offsets = torch.from_numpy(history_offsets).to(
            device, non_blocking=non_blocking
        )
        self._history_counts_t = torch.from_numpy(self.history_counts).to(
            device, non_blocking=non_blocking
        )
        self._candidate_offsets = torch.from_numpy(candidate_offsets).to(
            device, non_blocking=non_blocking
        )
        self._candidate_counts_t = torch.from_numpy(self.candidate_counts).to(
            device, non_blocking=non_blocking
        )

    def batch(
        self, positions: Tensor
    ) -> tuple[DecisionInputsV2, Tensor, np.ndarray]:
        """Gather a padded minibatch directly on the target device."""
        idx_cpu = positions.to(device="cpu", dtype=torch.int64)
        idx_np = idx_cpu.numpy()
        idx_dev = idx_cpu.to(self.device, non_blocking=self.device.type == "cuda")

        history_width = max(
            self.history_batch_capacity or 0, int(self.history_counts[idx_np].max())
        )
        candidate_width = max(
            self.candidate_batch_capacity or 0, int(self.candidate_counts[idx_np].max())
        )

        h_counts = self._history_counts_t.index_select(0, idx_dev)
        h_offsets = self._history_offsets.index_select(0, idx_dev)
        h_arange = torch.arange(history_width, device=self.device)
        history_mask = h_arange.unsqueeze(0) < h_counts.unsqueeze(1)
        h_gather = torch.where(
            history_mask,
            h_offsets.unsqueeze(1) + h_arange.unsqueeze(0),
            self._history_pad_idx,
        )
        history = self._history_flat[h_gather]

        c_counts = self._candidate_counts_t.index_select(0, idx_dev)
        c_offsets = self._candidate_offsets.index_select(0, idx_dev)
        c_arange = torch.arange(candidate_width, device=self.device)
        candidate_mask = c_arange.unsqueeze(0) < c_counts.unsqueeze(1)
        c_gather = torch.where(
            candidate_mask,
            c_offsets.unsqueeze(1) + c_arange.unsqueeze(0),
            self._candidate_pad_idx,
        )
        candidates = self._candidate_flat[c_gather]
        teacher_logs = self._teacher_flat[c_gather]

        inputs = DecisionInputsV2(
            tiles=self._tiles.index_select(0, idx_dev),
            players=self._players.index_select(0, idx_dev),
            player_scores=self._player_scores.index_select(0, idx_dev),
            global_features=self._global_features.index_select(0, idx_dev),
            history_lengths=self._history_lengths.index_select(0, idx_dev),
            history=history,
            history_mask=history_mask,
            candidates=candidates,
            candidate_mask=candidate_mask,
        )
        return inputs, teacher_logs, self.stages[idx_np]
