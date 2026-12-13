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
from mahjong_bc.encoding_v2 import DecisionInputsV2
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
        if self.device.type == "cuda":
            valid_flag = checks.all_finite_tensor()
            safe_probs = torch.where(
                valid_flag, logs.exp(), inputs.mask.to(logs.dtype)
            )
            indices = torch.multinomial(safe_probs, 1, generator=self.generator).squeeze(1)
            # Transfer indices, validity flag, and log-probs together.
            packed_meta = torch.cat(
                (indices, valid_flag.to(indices.dtype).unsqueeze(0))
            ).to(device="cpu", non_blocking=True)
            logs_cpu = logs.detach().to(device="cpu", dtype=torch.float32).numpy()
            meta_list = packed_meta.tolist()
            if meta_list[-1] != 1:
                checks.validate()
            chosen = meta_list[:-1]
        else:
            checks.validate()
            indices = torch.multinomial(logs.exp(), 1, generator=self.generator).squeeze(1)
            chosen = indices.tolist()
            logs_cpu = logs.detach().to(device="cpu", dtype=torch.float32).numpy()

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
        if verify_candidate_alignment:
            verify_paired_decision_alignment(decision.v1, decision.v2)
        samples.append(
            DistillSample(
                **v2_adapter.snapshot_fields(decision.v2, trusted_native=True),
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
