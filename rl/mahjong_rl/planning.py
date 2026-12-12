"""Canonical game allocation, seed selection and historical/frozen opponents."""

from __future__ import annotations

import random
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
) -> tuple[list[PlannedGame], int | None, dict[str, int]]:
    placement = dict(placements)
    opponents: tuple[Opponent, ...] = (*pool, *frozen_opponents)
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
                opponent = rng.choice(opponents) if mode == "2N2P" else None
                other = TEACHER if opponent is None else opponent.policy_id
                seats = tuple(LEARNER if seat in pair else other for seat in SEATS)
            game_id = f"{run_id}:{version}:{len(plan)}"
            plan.append(PlannedGame(GameSpec(game_id, seed, seats), mode, opponent))
    return plan, seed_cursor, placement
