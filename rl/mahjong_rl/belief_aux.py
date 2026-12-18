"""Training-only Actor belief auxiliary heads, masked losses, and rollout diagnostics."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from mahjong_bc.config import TransformerConfig
from mahjong_bc.encoding_v2 import MAX_TILE_COPIES, TILE_TOKEN_COUNT
from mahjong_bc.transformer import STATIC_TOKEN_COUNT
from torch import Tensor, nn

from .belief import OPPONENT_COUNT, BeliefTargets
from .model import FiniteChecks, amp_context

HAND_COUNT_CLASSES = MAX_TILE_COPIES + 1
OPPONENT_TOKEN_SLICE = slice(2, 2 + OPPONENT_COUNT)
TILE_TOKEN_SLICE = slice(2 + OPPONENT_COUNT, STATIC_TOKEN_COUNT)


class BeliefAuxOutputs(NamedTuple):
    hand_logits: Tensor | None
    tenpai_logits: Tensor | None
    danger_logits: Tensor | None


class ActorBeliefAuxHeads(nn.Module):
    """Lightweight training-only belief heads over Actor final normalized static tokens.

    Consumes ``static_tokens`` of shape ``[B, 32, d_model]`` produced by
    :meth:`MahjongTransformerPolicy.score_with_static_tokens` or
    :meth:`MahjongTransformerPolicy.encode_static_tokens` (ordered
    ``[Global, Self, NextCW, Opposite, PrevCW, Tile_0..Tile_26]``).

    Only enabled heads are instantiated so every parameter receives a gradient
    on every PPO minibatch and AdamW state slots stay exact for recovery.
    """

    def __init__(
        self,
        config: TransformerConfig,
        *,
        hand: bool,
        tenpai: bool,
        danger: bool,
    ) -> None:
        super().__init__()
        if not (hand or tenpai or danger):
            raise ValueError("ActorBeliefAuxHeads requires at least one enabled head")
        self.d_model = config.d_model
        self.has_hand = bool(hand)
        self.has_tenpai = bool(tenpai)
        self.has_danger = bool(danger)

        if self.has_hand:
            self.hand_tile_proj = nn.Linear(self.d_model, self.d_model)
            self.hand_opp_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            self.hand_out = nn.Linear(self.d_model, HAND_COUNT_CLASSES)
        if self.has_tenpai:
            self.tenpai_hidden = nn.Linear(self.d_model, self.d_model)
            self.tenpai_out = nn.Linear(self.d_model, 2)
        if self.has_danger:
            self.danger_hidden = nn.Linear(self.d_model, self.d_model)
            self.danger_out = nn.Linear(self.d_model, 1)

        self._init_weights()
        self.float()

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith("_out"):
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                else:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, static_tokens: Tensor) -> BeliefAuxOutputs:
        opp_tokens = static_tokens[:, OPPONENT_TOKEN_SLICE, :]
        tile_tokens = static_tokens[:, TILE_TOKEN_SLICE, :]

        hand_logits: Tensor | None = None
        if self.has_hand:
            hidden = F.silu(
                self.hand_tile_proj(tile_tokens).unsqueeze(1)
                + self.hand_opp_proj(opp_tokens).unsqueeze(2)
            )
            hand_logits = self.hand_out(hidden)

        tenpai_logits: Tensor | None = None
        if self.has_tenpai:
            tenpai_logits = self.tenpai_out(F.silu(self.tenpai_hidden(opp_tokens)))

        danger_logits: Tensor | None = None
        if self.has_danger:
            danger_logits = self.danger_out(
                F.silu(self.danger_hidden(tile_tokens))
            ).squeeze(-1)

        return BeliefAuxOutputs(hand_logits, tenpai_logits, danger_logits)


def masked_hand_ce_sum(
    logits: Tensor,
    opponent_hand_counts: Tensor,
    opponent_active_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sum of valid 5-class CE losses and valid element count in float32."""
    logits_f32 = logits.float()
    per_elem = F.cross_entropy(
        logits_f32.reshape(-1, HAND_COUNT_CLASSES),
        opponent_hand_counts.reshape(-1).long(),
        reduction="none",
    ).view_as(opponent_hand_counts)
    mask = opponent_active_mask.unsqueeze(-1)
    masked = torch.where(mask, per_elem, torch.zeros_like(per_elem))
    valid = mask.to(dtype=torch.float32).sum() * float(TILE_TOKEN_COUNT)
    return masked.sum(), valid


def masked_tenpai_bce_sums(
    logits: Tensor,
    opponent_shape_tenpai: Tensor,
    opponent_legal_hu_ready: Tensor,
    opponent_wait_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sums of valid shape-tenpai and legal-Hu-ready BCE losses and valid count in float32."""
    logits_f32 = logits.float()
    shape_bce = F.binary_cross_entropy_with_logits(
        logits_f32[..., 0],
        opponent_shape_tenpai.to(dtype=torch.float32),
        reduction="none",
    )
    legal_bce = F.binary_cross_entropy_with_logits(
        logits_f32[..., 1],
        opponent_legal_hu_ready.to(dtype=torch.float32),
        reduction="none",
    )
    zeros = torch.zeros_like(shape_bce)
    shape_masked = torch.where(opponent_wait_mask, shape_bce, zeros)
    legal_masked = torch.where(opponent_wait_mask, legal_bce, zeros)
    valid = opponent_wait_mask.to(dtype=torch.float32).sum()
    return shape_masked.sum(), legal_masked.sum(), valid


def masked_danger_bce_sum(
    logits: Tensor,
    tile_deal_in_danger: Tensor,
    deal_in_danger_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sum of valid per-tile legal deal-in danger BCE losses and valid count in float32."""
    logits_f32 = logits.float()
    per_elem = F.binary_cross_entropy_with_logits(
        logits_f32,
        tile_deal_in_danger.to(dtype=torch.float32),
        reduction="none",
    )
    mask = deal_in_danger_mask.unsqueeze(-1)
    masked = torch.where(mask, per_elem, torch.zeros_like(per_elem))
    valid = mask.to(dtype=torch.float32).sum() * float(TILE_TOKEN_COUNT)
    return masked.sum(), valid


def belief_aux_outputs(
    heads: ActorBeliefAuxHeads,
    static_tokens: Tensor,
    *,
    checks: FiniteChecks | None = None,
    amp: bool = False,
) -> BeliefAuxOutputs:
    """Evaluate auxiliary heads under optional AMP and cast logits to FP32."""
    with amp_context(static_tokens.device, amp):
        raw = heads(static_tokens)
    hand = None if raw.hand_logits is None else raw.hand_logits.float()
    tenpai = None if raw.tenpai_logits is None else raw.tenpai_logits.float()
    danger = None if raw.danger_logits is None else raw.danger_logits.float()
    if checks is not None:
        if hand is not None:
            checks.add(hand, "belief hand logits must be finite")
        if tenpai is not None:
            checks.add(tenpai, "belief tenpai logits must be finite")
        if danger is not None:
            checks.add(danger, "belief danger logits must be finite")
    return BeliefAuxOutputs(hand, tenpai, danger)


def belief_aux_task_losses(
    heads: ActorBeliefAuxHeads,
    static_tokens: Tensor,
    *,
    opponent_hand_counts: Tensor,
    opponent_active_mask: Tensor,
    opponent_wait_mask: Tensor,
    opponent_shape_tenpai: Tensor,
    opponent_legal_hu_ready: Tensor,
    deal_in_danger_mask: Tensor,
    tile_deal_in_danger: Tensor,
    checks: FiniteChecks | None = None,
    amp: bool = False,
) -> dict[str, Tensor]:
    """Compute unweighted FP32 valid-element-normalized losses for each enabled head.

    All-zero valid masks return an exact finite ``0.0`` tensor still connected
    to the head parameters so autograd produces zero gradients rather than ``None``.
    """
    outputs = belief_aux_outputs(heads, static_tokens, checks=checks, amp=amp)
    losses: dict[str, Tensor] = {}
    if outputs.hand_logits is not None:
        hand_sum, hand_valid = masked_hand_ce_sum(
            outputs.hand_logits, opponent_hand_counts, opponent_active_mask
        )
        losses["hand"] = hand_sum / hand_valid.clamp_min(1.0)
    if outputs.tenpai_logits is not None:
        shape_sum, legal_sum, wait_valid = masked_tenpai_bce_sums(
            outputs.tenpai_logits,
            opponent_shape_tenpai,
            opponent_legal_hu_ready,
            opponent_wait_mask,
        )
        denom = wait_valid.clamp_min(1.0)
        losses["tenpai"] = 0.5 * (shape_sum + legal_sum) / denom
    if outputs.danger_logits is not None:
        danger_sum, danger_valid = masked_danger_bce_sum(
            outputs.danger_logits, tile_deal_in_danger, deal_in_danger_mask
        )
        losses["danger"] = danger_sum / danger_valid.clamp_min(1.0)
    return losses


def belief_aux_loss(
    heads: ActorBeliefAuxHeads,
    static_tokens: Tensor,
    *,
    opponent_hand_counts: Tensor,
    opponent_active_mask: Tensor,
    opponent_wait_mask: Tensor,
    opponent_shape_tenpai: Tensor,
    opponent_legal_hu_ready: Tensor,
    deal_in_danger_mask: Tensor,
    tile_deal_in_danger: Tensor,
    hand_coef: float,
    tenpai_coef: float,
    danger_coef: float,
    checks: FiniteChecks | None = None,
    amp: bool = False,
) -> Tensor:
    """Compute the weighted FP32 belief auxiliary loss for joint Actor optimization."""
    losses = belief_aux_task_losses(
        heads,
        static_tokens,
        opponent_hand_counts=opponent_hand_counts,
        opponent_active_mask=opponent_active_mask,
        opponent_wait_mask=opponent_wait_mask,
        opponent_shape_tenpai=opponent_shape_tenpai,
        opponent_legal_hu_ready=opponent_legal_hu_ready,
        deal_in_danger_mask=deal_in_danger_mask,
        tile_deal_in_danger=tile_deal_in_danger,
        checks=checks,
        amp=amp,
    )
    terms: list[Tensor] = []
    if "hand" in losses:
        terms.append(hand_coef * losses["hand"])
    if "tenpai" in losses:
        terms.append(tenpai_coef * losses["tenpai"])
    if "danger" in losses:
        terms.append(danger_coef * losses["danger"])
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    if checks is not None:
        checks.add(total, "belief auxiliary loss must be finite")
    return total


def _binary_entropy(rate: float) -> float:
    if rate <= 0.0 or rate >= 1.0:
        return 0.0
    return -(rate * math.log(rate) + (1.0 - rate) * math.log(1.0 - rate))


def _categorical_entropy(rates: list[float]) -> float:
    return -sum(p * math.log(p) for p in rates if p > 0.0)


class BeliefAuxEvalAccumulator:
    """Exact valid-element-weighted rollout accumulator for aux losses and baselines."""

    def __init__(
        self,
        *,
        hand_coef: float,
        tenpai_coef: float,
        danger_coef: float,
    ) -> None:
        self.hand_coef = hand_coef
        self.tenpai_coef = tenpai_coef
        self.danger_coef = danger_coef
        self.has_hand = hand_coef > 0.0
        self.has_tenpai = tenpai_coef > 0.0
        self.has_danger = danger_coef > 0.0

        self._hand_loss_sum = 0.0
        self._hand_valid = 0
        self._hand_class_counts = [0] * HAND_COUNT_CLASSES

        self._shape_loss_sum = 0.0
        self._legal_loss_sum = 0.0
        self._wait_valid = 0
        self._shape_pos = 0
        self._legal_pos = 0

        self._danger_loss_sum = 0.0
        self._danger_valid = 0
        self._danger_pos = 0

    def update(
        self,
        outputs: BeliefAuxOutputs,
        targets: BeliefTargets,
        *,
        record_baselines: bool = False,
    ) -> None:
        if self.has_hand:
            assert outputs.hand_logits is not None
            loss_sum, valid = masked_hand_ce_sum(
                outputs.hand_logits,
                targets.opponent_hand_counts,
                targets.opponent_active_mask,
            )
            self._hand_loss_sum += float(loss_sum.double().item())
            self._hand_valid += int(round(valid.double().item()))
            if record_baselines:
                active = targets.opponent_active_mask.unsqueeze(-1).expand_as(
                    targets.opponent_hand_counts
                )
                valid_counts = targets.opponent_hand_counts[active]
                if valid_counts.numel():
                    hist = torch.bincount(
                        valid_counts.long(), minlength=HAND_COUNT_CLASSES
                    ).tolist()
                    for cls_idx, count in enumerate(hist):
                        self._hand_class_counts[cls_idx] += int(count)

        if self.has_tenpai:
            assert outputs.tenpai_logits is not None
            shape_sum, legal_sum, valid = masked_tenpai_bce_sums(
                outputs.tenpai_logits,
                targets.opponent_shape_tenpai,
                targets.opponent_legal_hu_ready,
                targets.opponent_wait_mask,
            )
            self._shape_loss_sum += float(shape_sum.double().item())
            self._legal_loss_sum += float(legal_sum.double().item())
            self._wait_valid += int(round(valid.double().item()))
            if record_baselines:
                self._shape_pos += int(
                    (targets.opponent_shape_tenpai & targets.opponent_wait_mask)
                    .sum()
                    .item()
                )
                self._legal_pos += int(
                    (targets.opponent_legal_hu_ready & targets.opponent_wait_mask)
                    .sum()
                    .item()
                )

        if self.has_danger:
            assert outputs.danger_logits is not None
            loss_sum, valid = masked_danger_bce_sum(
                outputs.danger_logits,
                targets.tile_deal_in_danger,
                targets.deal_in_danger_mask,
            )
            self._danger_loss_sum += float(loss_sum.double().item())
            self._danger_valid += int(round(valid.double().item()))
            if record_baselines:
                mask = targets.deal_in_danger_mask.unsqueeze(-1)
                self._danger_pos += int(
                    (targets.tile_deal_in_danger & mask).sum().item()
                )

    def losses_summary(self) -> dict[str, float | None]:
        result: dict[str, float | None] = {}
        weighted = 0.0
        if self.has_hand:
            hand_ce = (
                self._hand_loss_sum / self._hand_valid if self._hand_valid else None
            )
            result["hand_ce"] = hand_ce
            if hand_ce is not None:
                weighted += self.hand_coef * hand_ce
        if self.has_tenpai:
            shape_bce = (
                self._shape_loss_sum / self._wait_valid if self._wait_valid else None
            )
            legal_bce = (
                self._legal_loss_sum / self._wait_valid if self._wait_valid else None
            )
            tenpai_bce = (
                0.5 * (shape_bce + legal_bce)
                if shape_bce is not None and legal_bce is not None
                else None
            )
            result["shape_tenpai_bce"] = shape_bce
            result["legal_hu_ready_bce"] = legal_bce
            result["tenpai_bce"] = tenpai_bce
            if tenpai_bce is not None:
                weighted += self.tenpai_coef * tenpai_bce
        if self.has_danger:
            danger_bce = (
                self._danger_loss_sum / self._danger_valid
                if self._danger_valid
                else None
            )
            result["danger_bce"] = danger_bce
            if danger_bce is not None:
                weighted += self.danger_coef * danger_bce
        result["total_weighted_loss"] = weighted
        return result

    def baselines_summary(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self.has_hand:
            result["hand_valid_elements"] = self._hand_valid
            if self._hand_valid:
                rates = [c / self._hand_valid for c in self._hand_class_counts]
                result["hand_class_rates"] = rates
                result["hand_nonzero_rate"] = 1.0 - rates[0]
                result["hand_marginal_ce"] = _categorical_entropy(rates)
            else:
                result["hand_class_rates"] = None
                result["hand_nonzero_rate"] = None
                result["hand_marginal_ce"] = None
        if self.has_tenpai:
            result["wait_valid_elements"] = self._wait_valid
            if self._wait_valid:
                shape_rate = self._shape_pos / self._wait_valid
                legal_rate = self._legal_pos / self._wait_valid
                shape_ent = _binary_entropy(shape_rate)
                legal_ent = _binary_entropy(legal_rate)
                result["shape_tenpai_pos_rate"] = shape_rate
                result["shape_tenpai_marginal_bce"] = shape_ent
                result["legal_hu_ready_pos_rate"] = legal_rate
                result["legal_hu_ready_marginal_bce"] = legal_ent
                result["tenpai_marginal_bce"] = 0.5 * (shape_ent + legal_ent)
            else:
                result["shape_tenpai_pos_rate"] = None
                result["shape_tenpai_marginal_bce"] = None
                result["legal_hu_ready_pos_rate"] = None
                result["legal_hu_ready_marginal_bce"] = None
                result["tenpai_marginal_bce"] = None
        if self.has_danger:
            result["danger_valid_elements"] = self._danger_valid
            if self._danger_valid:
                danger_rate = self._danger_pos / self._danger_valid
                result["danger_pos_rate"] = danger_rate
                result["danger_marginal_bce"] = _binary_entropy(danger_rate)
            else:
                result["danger_pos_rate"] = None
                result["danger_marginal_bce"] = None
        return result
