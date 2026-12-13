"""Paired Encoding v1/v2 rollout collection using a frozen v1 RL Teacher."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.constants import ENCODING_V2_VERSION, ENCODING_VERSION
from mahjong_bc.encoding_v2 import DecisionInputsV2, pad_decision_inputs_v2
from mahjong_bc.policy import PolicyModel
from mahjong_eval.execution import (
    AcceptedDecision,
    Choice,
    DecisionRequest,
    GameSpec,
    execute_games,
)
from torch import Tensor

from .config import U64_MAX
from .distill_loss import verify_paired_decision_alignment
from .encoding import V1Adapter, V2Adapter
from .model import FiniteChecks, legal_log_probs

TEACHER_POLICY_ID = "teacher_v1"


@dataclass(frozen=True, slots=True)
class DistillSample:
    """One multi-candidate Encoding v2 decision paired with frozen Teacher log-probs."""

    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int
    stage: int
    teacher_log_probs: np.ndarray

    @property
    def encoding_version(self) -> int:
        return ENCODING_V2_VERSION

    @property
    def candidate_count(self) -> int:
        return int(self.candidates.shape[0])


@dataclass(frozen=True, slots=True)
class _TeacherChoiceMeta:
    key: tuple[str, int, int]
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
    if count <= 0:
        raise ValueError("seed count must be positive")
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
        checks.validate()
        indices = torch.multinomial(logs.exp(), 1, generator=self.generator).squeeze(1)
        chosen = indices.tolist()
        logs_cpu = logs.detach().to(device="cpu", dtype=torch.float32).numpy()

        choices: list[Choice] = []
        for row, (request, index) in enumerate(zip(requests, chosen, strict=True)):
            count = request.decision.candidate_count
            row_logs = np.array(logs_cpu[row, :count], dtype=np.float32, copy=True)
            row_logs.setflags(write=False)
            key = (request.game_id, request.seat, request.decision.decision_id)
            choices.append(Choice(int(index), _TeacherChoiceMeta(key, row_logs)))
        return choices


class _PairedCollector:
    def __init__(
        self,
        v2_adapter: V2Adapter,
        *,
        verify_alignment: bool = False,
        trusted_native: bool = True,
    ) -> None:
        self.v2_adapter = v2_adapter
        self.verify_alignment = verify_alignment
        self.trusted_native = trusted_native
        self.samples: list[DistillSample] = []

    def accept(self, event: AcceptedDecision) -> None:
        if event.forced:
            return
        decision = event.request.decision
        if decision.candidate_count <= 1:
            return

        meta = event.metadata
        expected_key = (event.request.game_id, event.request.seat, decision.decision_id)
        if (
            type(meta) is not _TeacherChoiceMeta
            or meta.key != expected_key
            or meta.teacher_log_probs.shape != (decision.candidate_count,)
            or meta.teacher_log_probs.dtype != np.float32
            or not np.isfinite(meta.teacher_log_probs).all()
        ):
            raise ValueError("distillation teacher metadata is invalid or misaligned")

        v1_decision = decision.v1
        v2_decision = decision.v2
        if self.verify_alignment:
            verify_paired_decision_alignment(v1_decision, v2_decision)
        elif (
            v1_decision.decision_id != v2_decision.decision_id
            or v1_decision.actor_seat != v2_decision.actor_seat
            or v1_decision.stage != v2_decision.stage
            or v1_decision.candidate_count != v2_decision.candidate_count
        ):
            raise ValueError("paired v1/v2 decision header mismatch")

        owned = self.trusted_native and type(v2_decision) is mahjong_eval.DecisionV2
        if not owned:
            self.v2_adapter.validate_forced_decision(v2_decision)
            pad_decision_inputs_v2([v2_decision])

        def snapshot(array: np.ndarray) -> np.ndarray:
            if not owned or not array.flags.owndata:
                array = array.copy()
            array.setflags(write=False)
            return array

        history = v2_decision.history
        length = int(getattr(v2_decision, "history_len", len(history)))
        max_len = self.v2_adapter.max_history_len
        if max_len is not None and len(history) > max_len:
            history = history[len(history) - max_len :]

        self.samples.append(
            DistillSample(
                tiles=snapshot(v2_decision.tiles),
                players=snapshot(v2_decision.players),
                player_scores=snapshot(v2_decision.player_scores),
                global_features=snapshot(v2_decision.global_features),
                history=snapshot(history),
                candidates=snapshot(v2_decision.candidates),
                history_len=length,
                stage=int(v2_decision.stage),
                teacher_log_probs=meta.teacher_log_probs,
            )
        )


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
    game_id_prefix: str = "distill",
) -> CollectedDataset:
    """Roll out complete games with a frozen v1 Teacher and collect paired v2 samples."""
    seeds, next_cursor = scan_split_seeds(split, seed_cursor, num_games)
    specs = [
        GameSpec(
            f"{game_id_prefix}-{split}-{index:06d}-{seed:016x}",
            seed,
            (TEACHER_POLICY_ID,) * 4,
        )
        for index, seed in enumerate(seeds)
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
    collector = _PairedCollector(
        v2_adapter,
        verify_alignment=verify_candidate_alignment,
        trusted_native=True,
    )

    started = perf_counter()
    execution = execute_games(
        specs,
        policies={TEACHER_POLICY_ID: selector},
        batch_size=batch_size,
        concurrent_games=concurrent_games,
        decision_limit=decision_limit,
        on_selector_decision=collector.accept,
    )
    elapsed = perf_counter() - started

    total_decisions = sum(game.decisions for game in execution.games)
    forced_decisions = sum(game.forced_decisions for game in execution.games)
    expected_non_forced = total_decisions - forced_decisions
    if len(collector.samples) != expected_non_forced:
        raise ValueError(
            f"collected {len(collector.samples)} samples, expected {expected_non_forced} "
            f"non-forced decisions across {len(execution.games)} games"
        )
    if not collector.samples:
        raise ValueError("paired distillation collection produced zero multi-candidate samples")

    samples = tuple(collector.samples)
    hist_dist = v2_adapter.history_length_distribution(samples)
    return CollectedDataset(
        samples=samples,
        seeds=seeds,
        next_seed_cursor=next_cursor,
        games_count=len(execution.games),
        total_decisions=total_decisions,
        forced_decisions=forced_decisions,
        history_length_distribution=hist_dist,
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
