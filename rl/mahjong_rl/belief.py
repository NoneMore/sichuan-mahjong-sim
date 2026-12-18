"""Actor-relative belief supervision targets, batching, validation, and S3 symmetry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import mahjong_eval
import numpy as np
import torch
from mahjong_bc.encoding_v2 import (
    MAX_TILE_COPIES,
    PLAYER_TOKEN_COUNT,
    TILE_TOKEN_COUNT,
    suit_permutation_tables,
)
from torch import Tensor

BELIEF_TARGET_SCHEMA_VERSION = 1
OPPONENT_COUNT = PLAYER_TOKEN_COUNT - 1
MAX_DEAL_IN_COUNT = OPPONENT_COUNT

BELIEF_TARGET_ARRAY_FIELDS: tuple[str, ...] = (
    "opponent_hand_counts",
    "opponent_active_mask",
    "opponent_wait_mask",
    "opponent_shape_tenpai",
    "opponent_shape_waits",
    "opponent_legal_hu_ready",
    "opponent_legal_hu_waits",
    "tile_deal_in_danger",
    "tile_deal_in_count",
)


def freeze_native_belief_targets(
    targets: mahjong_eval.TrainingBeliefTargets,
) -> mahjong_eval.TrainingBeliefTargets:
    """Validate and mark a native belief-target snapshot read-only."""
    if not isinstance(targets, mahjong_eval.TrainingBeliefTargets):
        raise ValueError("expected a native TrainingBeliefTargets snapshot")
    for name in BELIEF_TARGET_ARRAY_FIELDS:
        getattr(targets, name).setflags(write=False)
    return targets


@dataclass(frozen=True)
class BeliefTargets:
    """Batched actor-relative belief supervision targets and validity masks.

    Opponent axis (size 3) is ordered clockwise from the deciding actor:
    ``0 = NextClockwise``, ``1 = Opposite``, ``2 = PreviousClockwise``.
    Tile axis (size 27) matches canonical Encoding v2 suit-major tile IDs.
    """

    opponent_hand_counts: Tensor
    opponent_active_mask: Tensor
    opponent_wait_mask: Tensor
    opponent_shape_tenpai: Tensor
    opponent_shape_waits: Tensor
    opponent_legal_hu_ready: Tensor
    opponent_legal_hu_waits: Tensor
    deal_in_danger_mask: Tensor
    tile_deal_in_danger: Tensor
    tile_deal_in_count: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.opponent_hand_counts.shape[0])

    @property
    def device(self) -> torch.device:
        return self.opponent_hand_counts.device

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> BeliefTargets:
        return BeliefTargets(
            **{
                f.name: getattr(self, f.name).to(device, non_blocking=non_blocking)
                for f in fields(self)
            }
        )

    def index_select(self, indices: Tensor) -> BeliefTargets:
        return BeliefTargets(
            **{
                f.name: getattr(self, f.name).index_select(0, indices)
                for f in fields(self)
            }
        )

    def validate(self) -> None:
        if not isinstance(self.opponent_hand_counts, Tensor) or self.opponent_hand_counts.ndim != 3:
            raise ValueError("belief opponent_hand_counts must be a 3D uint8 tensor")
        batch = self.batch_size
        if batch < 1:
            raise ValueError("belief targets batch must be nonempty")
        specs = (
            ("opponent_hand_counts", (OPPONENT_COUNT, TILE_TOKEN_COUNT), torch.uint8),
            ("opponent_active_mask", (OPPONENT_COUNT,), torch.bool),
            ("opponent_wait_mask", (OPPONENT_COUNT,), torch.bool),
            ("opponent_shape_tenpai", (OPPONENT_COUNT,), torch.bool),
            ("opponent_shape_waits", (OPPONENT_COUNT, TILE_TOKEN_COUNT), torch.bool),
            ("opponent_legal_hu_ready", (OPPONENT_COUNT,), torch.bool),
            ("opponent_legal_hu_waits", (OPPONENT_COUNT, TILE_TOKEN_COUNT), torch.bool),
            ("deal_in_danger_mask", (), torch.bool),
            ("tile_deal_in_danger", (TILE_TOKEN_COUNT,), torch.bool),
            ("tile_deal_in_count", (TILE_TOKEN_COUNT,), torch.uint8),
        )
        device = self.device
        for name, shape, dtype in specs:
            tensor = getattr(self, name)
            if not isinstance(tensor, Tensor) or tensor.shape != (batch, *shape) or tensor.dtype != dtype:
                raise ValueError(f"invalid belief {name} shape or dtype")
            if tensor.device != device:
                raise ValueError(f"belief {name} must share the opponent_hand_counts device")

        if (self.opponent_hand_counts > MAX_TILE_COPIES).any():
            raise ValueError("belief opponent_hand_counts must be in 0..=4")
        if (self.tile_deal_in_count > MAX_DEAL_IN_COUNT).any():
            raise ValueError("belief tile_deal_in_count must be in 0..=3")
        if (self.opponent_wait_mask & ~self.opponent_active_mask).any():
            raise ValueError("inactive opponents cannot be wait-valid")

        inactive_wait = ~self.opponent_wait_mask
        if (inactive_wait & self.opponent_shape_tenpai).any() or (
            inactive_wait & self.opponent_legal_hu_ready
        ).any():
            raise ValueError("wait-masked opponents must have zero tenpai/legal-Hu flags")
        if (inactive_wait.unsqueeze(-1) & self.opponent_shape_waits).any() or (
            inactive_wait.unsqueeze(-1) & self.opponent_legal_hu_waits
        ).any():
            raise ValueError("wait-masked opponents must have zero wait vectors")

        if not torch.equal(self.opponent_shape_waits.any(dim=-1), self.opponent_shape_tenpai):
            raise ValueError("opponent_shape_tenpai must match opponent_shape_waits.any(-1)")
        if not torch.equal(
            self.opponent_legal_hu_waits.any(dim=-1), self.opponent_legal_hu_ready
        ):
            raise ValueError(
                "opponent_legal_hu_ready must match opponent_legal_hu_waits.any(-1)"
            )
        if (self.opponent_legal_hu_waits & ~self.opponent_shape_waits).any():
            raise ValueError("opponent_legal_hu_waits must be a subset of opponent_shape_waits")

        expected_count = torch.where(
            self.deal_in_danger_mask[:, None],
            self.opponent_legal_hu_waits.sum(dim=1, dtype=torch.uint8),
            torch.zeros_like(self.tile_deal_in_count),
        )
        if not torch.equal(self.tile_deal_in_count, expected_count):
            raise ValueError("tile_deal_in_count disagrees with opponent_legal_hu_waits and mask")
        if not torch.equal(self.tile_deal_in_danger, self.tile_deal_in_count > 0):
            raise ValueError("tile_deal_in_danger must match tile_deal_in_count > 0")


def collate_belief_targets(
    targets: Sequence[mahjong_eval.TrainingBeliefTargets],
    *,
    device: torch.device | str = "cpu",
    non_blocking: bool = False,
) -> BeliefTargets:
    """Stack native per-decision belief snapshots into a device batch."""
    if not targets:
        raise ValueError("cannot collate an empty sequence of belief targets")
    for item in targets:
        if not isinstance(item, mahjong_eval.TrainingBeliefTargets):
            raise ValueError("expected native TrainingBeliefTargets snapshots")
    target_device = torch.device(device)

    def upload(array: np.ndarray) -> Tensor:
        return torch.from_numpy(array).to(target_device, non_blocking=non_blocking)

    return BeliefTargets(
        opponent_hand_counts=upload(
            np.stack([t.opponent_hand_counts for t in targets])
        ),
        opponent_active_mask=upload(
            np.stack([t.opponent_active_mask for t in targets])
        ),
        opponent_wait_mask=upload(np.stack([t.opponent_wait_mask for t in targets])),
        opponent_shape_tenpai=upload(
            np.stack([t.opponent_shape_tenpai for t in targets])
        ),
        opponent_shape_waits=upload(
            np.stack([t.opponent_shape_waits for t in targets])
        ),
        opponent_legal_hu_ready=upload(
            np.stack([t.opponent_legal_hu_ready for t in targets])
        ),
        opponent_legal_hu_waits=upload(
            np.stack([t.opponent_legal_hu_waits for t in targets])
        ),
        deal_in_danger_mask=upload(
            np.asarray([t.deal_in_danger_valid for t in targets], dtype=np.bool_)
        ),
        tile_deal_in_danger=upload(
            np.stack([t.tile_deal_in_danger for t in targets])
        ),
        tile_deal_in_count=upload(np.stack([t.tile_deal_in_count for t in targets])),
    )


def permute_belief_targets(
    targets: BeliefTargets, perm: Sequence[int]
) -> BeliefTargets:
    """Apply an exact S3 suit permutation to actor-relative belief targets.

    Tile-indexed axes (size 27) are reordered identically to ``permute_suits_v2``;
    per-opponent and scalar masks/flags are suit-invariant.
    """
    _, _, inv_tile_idx = suit_permutation_tables(perm, targets.device)
    if tuple(perm) == (0, 1, 2):
        return targets
    return BeliefTargets(
        opponent_hand_counts=targets.opponent_hand_counts.index_select(-1, inv_tile_idx),
        opponent_active_mask=targets.opponent_active_mask,
        opponent_wait_mask=targets.opponent_wait_mask,
        opponent_shape_tenpai=targets.opponent_shape_tenpai,
        opponent_shape_waits=targets.opponent_shape_waits.index_select(-1, inv_tile_idx),
        opponent_legal_hu_ready=targets.opponent_legal_hu_ready,
        opponent_legal_hu_waits=targets.opponent_legal_hu_waits.index_select(
            -1, inv_tile_idx
        ),
        deal_in_danger_mask=targets.deal_in_danger_mask,
        tile_deal_in_danger=targets.tile_deal_in_danger.index_select(-1, inv_tile_idx),
        tile_deal_in_count=targets.tile_deal_in_count.index_select(-1, inv_tile_idx),
    )
