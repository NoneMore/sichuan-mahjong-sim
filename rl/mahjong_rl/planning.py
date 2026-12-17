"""Canonical game allocation, seed selection and historical/frozen opponents."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import mahjong_eval
from mahjong_eval.execution import GameSpec

from .config import U64_MAX, TrainConfig, allocate_games

LEARNER = "N"
TEACHER = "T"
SEATS = tuple(range(4))
PAIRS = tuple(combinations(SEATS, 2))
MIXED_MODES = ("2N2P", "2N2T")


@dataclass(frozen=True)
class Snapshot:
    run_id: str
    publication_index: int
    sha256: str

    @property
    def policy_id(self) -> str:
        return f"{self.run_id}:P{self.publication_index}"

    @property
    def filename(self) -> str:
        return f"p{self.publication_index}-{self.sha256}.pt"


@dataclass(frozen=True)
class FrozenOpponent:
    """Immutable external checkpoint opponent (v1 or v2) pinned in the run."""

    run_id: str
    index: int
    sha256: str
    encoding_version: int

    @property
    def policy_id(self) -> str:
        return f"{self.run_id}:F{self.index}"

    @property
    def filename(self) -> str:
        return f"f{self.index}-{self.sha256}.pt"


Opponent = Snapshot | FrozenOpponent


@dataclass(frozen=True)
class PlannedGame:
    spec: GameSpec
    mode: str
    opponent: Opponent | None


def next_train_seed(cursor: int | None) -> tuple[int, int | None]:
    while cursor is not None:
        seed = cursor
        cursor = seed + 1 if seed < U64_MAX else None
        if mahjong_eval.seed_split(seed) == "train":
            return seed, cursor
    raise ValueError("train seed cursor exhausted")


def select_eviction_index(
    indices: Sequence[int], new_index: int, capacity: int, retention: str
) -> int:
    """Choose the publication index to evict when adding ``new_index`` to a full pool."""
    if len(indices) != capacity or capacity < 1:
        raise ValueError("eviction requires a full history pool")
    if retention == "fifo":
        return indices[0]
    if retention != "anchor_fifo":
        raise ValueError(f"unsupported history_retention {retention!r}")
    anchor_slots = 0 if capacity < 2 else min(max(1, capacity // 3), capacity - 1)
    if anchor_slots == 0:
        return indices[0]
    if anchor_slots == 1:
        return indices[1]
    best_pos = 1
    best_score: tuple[int, int, int] | None = None
    for pos in range(1, anchor_slots + 1):
        kept = [*indices[:pos], *indices[pos + 1 : anchor_slots + 1], new_index]
        gaps = [kept[i + 1] - kept[i] for i in range(len(kept) - 1)]
        score = (max(gaps), sum(gap * gap for gap in gaps), -pos)
        if best_score is None or score < best_score:
            best_score = score
            best_pos = pos
    return indices[best_pos]


def expected_pool_indices(
    last_pub: int, capacity: int, retention: str = "fifo"
) -> list[int]:
    """Return the exact active snapshot publication indices after ``last_pub``."""
    if retention == "fifo":
        return list(range(max(0, last_pub + 1 - capacity), last_pub + 1))
    if retention != "anchor_fifo":
        raise ValueError(f"unsupported history_retention {retention!r}")
    pool: list[int] = []
    for pub_index in range(last_pub + 1):
        if len(pool) == capacity:
            victim = select_eviction_index(pool, pub_index, capacity, retention)
            pool.remove(victim)
        pool.append(pub_index)
    return pool


def sync_opponent_stats(
    stats: Mapping[str, Mapping[str, float | int]] | None,
    opponents: Sequence[Opponent],
) -> dict[str, dict[str, float | int]]:
    """Keep PFSP stats aligned with active historical and frozen opponents."""
    active: dict[str, dict[str, float | int]] = {}
    for opponent in opponents:
        pid = opponent.policy_id
        if stats is not None and pid in stats:
            entry = stats[pid]
            active[pid] = {
                "games": int(entry["games"]),
                "ema_score": float(entry["ema_score"]),
            }
        else:
            active[pid] = {"games": 0, "ema_score": 0.0}
    return active


def update_opponent_stats(
    stats: Mapping[str, Mapping[str, float | int]] | None,
    games: Sequence[Mapping[str, object]],
    opponents: Sequence[Opponent],
    *,
    decay: float,
) -> dict[str, dict[str, float | int]]:
    """Update per-opponent learner net-score EMAs from committed 2N2P games."""
    totals: dict[str, list[float]] = {}
    for game in games:
        if game.get("mode") != "2N2P":
            continue
        seat_policies = game["seat_policies"]
        scores = game["scores"]
        assert isinstance(seat_policies, (list, tuple))
        assert isinstance(scores, (list, tuple))
        other_ids = {pid for pid in seat_policies if pid != LEARNER}
        if len(other_ids) != 1:
            continue
        opponent_id = next(iter(other_ids))
        learner_scores = [
            float(score)
            for pid, score in zip(seat_policies, scores, strict=True)
            if pid == LEARNER
        ]
        if not learner_scores:
            continue
        totals.setdefault(opponent_id, []).append(
            sum(learner_scores) / len(learner_scores)
        )

    merged: dict[str, dict[str, float | int]] = (
        {
            pid: {"games": int(entry["games"]), "ema_score": float(entry["ema_score"])}
            for pid, entry in stats.items()
        }
        if stats is not None
        else {}
    )
    for opponent_id, per_game in totals.items():
        iter_mean = sum(per_game) / len(per_game)
        prev = merged.get(opponent_id, {"games": 0, "ema_score": 0.0})
        prev_games = int(prev["games"])
        ema = (
            iter_mean
            if prev_games == 0
            else decay * float(prev["ema_score"]) + (1.0 - decay) * iter_mean
        )
        merged[opponent_id] = {"games": prev_games + len(per_game), "ema_score": ema}
    return sync_opponent_stats(merged, opponents)


def pfsp_weights(
    opponents: Sequence[Opponent],
    stats: Mapping[str, Mapping[str, float | int]] | None,
    *,
    power: float,
    score_scale: float,
) -> list[float]:
    """Map learner EMA scores vs opponents to PFSP sampling weights ``(1 - p)^power``."""
    weights: list[float] = []
    for opponent in opponents:
        entry = None if stats is None else stats.get(opponent.policy_id)
        ema = (
            float(entry["ema_score"])
            if entry is not None and int(entry["games"]) > 0
            else 0.0
        )
        z = max(-6.0, min(6.0, ema / score_scale))
        win_proxy = 1.0 / (1.0 + math.exp(-z))
        weights.append((1.0 - win_proxy) ** power)
    return weights


def build_plan(
    config: TrainConfig,
    run_id: str,
    version: int,
    seed_cursor: int | None,
    placements: dict[str, int],
    pool: tuple[Snapshot, ...],
    rng: random.Random,
    *,
    frozen_opponents: tuple[FrozenOpponent, ...] = (),
    opponent_stats: Mapping[str, Mapping[str, float | int]] | None = None,
) -> tuple[list[PlannedGame], int | None, dict[str, int]]:
    placement = dict(placements)
    opponents: tuple[Opponent, ...] = (*pool, *frozen_opponents)
    weights = (
        pfsp_weights(
            opponents,
            opponent_stats,
            power=config.pfsp_power,
            score_scale=config.pfsp_score_scale,
        )
        if config.opponent_sampling == "pfsp" and opponents
        else None
    )
    plan = []
    for mode, count in allocate_games(
        config.games_per_iteration, config.mode_weights
    ).items():
        for _ in range(count):
            seed, seed_cursor = next_train_seed(seed_cursor)
            opponent = None
            if mode == "4N":
                seats = (LEARNER,) * 4
            else:
                pair = PAIRS[placement[mode]]
                placement[mode] = (placement[mode] + 1) % len(PAIRS)
                if mode == "2N2P":
                    opponent = (
                        rng.choices(opponents, weights=weights, k=1)[0]
                        if weights is not None
                        else rng.choice(opponents)
                    )
                other = TEACHER if opponent is None else opponent.policy_id
                seats = tuple(LEARNER if seat in pair else other for seat in SEATS)
            game_id = f"{run_id}:{version}:{len(plan)}"
            plan.append(PlannedGame(GameSpec(game_id, seed, seats), mode, opponent))
    return plan, seed_cursor, placement
