"""HL-Gauss Distributional Critic value head, target projection, and diagnostics."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from mahjong_bc.config import TransformerConfig
from mahjong_bc.transformer import EncodedState, RMSNorm, _init_transformer_module
from torch import Tensor, nn

DEFAULT_HL_GAUSS_BINS = 51
DEFAULT_HL_GAUSS_V_MIN = -2.0
DEFAULT_HL_GAUSS_V_MAX = 2.0
DEFAULT_HL_GAUSS_SIGMA_RATIO = 0.75
HL_GAUSS_SCHEMA_VERSION = 1


def default_hl_gauss_sigma(v_min: float, v_max: float, num_bins: int) -> float:
    """Farebrother et al. (2024) default Gaussian smoothing width (0.75 * bin_width)."""
    if num_bins < 2:
        raise ValueError("critic_hl_gauss_bins must be at least 2")
    if not (math.isfinite(v_min) and math.isfinite(v_max) and v_min < v_max):
        raise ValueError("critic_hl_gauss_v_min must be strictly less than v_max")
    return DEFAULT_HL_GAUSS_SIGMA_RATIO * (v_max - v_min) / float(num_bins)


def hl_gauss_support(
    v_min: float, v_max: float, num_bins: int
) -> tuple[Tensor, Tensor]:
    """Return equal-width float32 bin edges ``[K + 1]`` and centers ``[K]``."""
    if num_bins < 2:
        raise ValueError("num_bins must be at least 2")
    if not (math.isfinite(v_min) and math.isfinite(v_max) and v_min < v_max):
        raise ValueError("v_min must be finite and strictly less than v_max")
    edges_f64 = torch.linspace(v_min, v_max, num_bins + 1, dtype=torch.float64)
    centers_f64 = 0.5 * (edges_f64[:-1] + edges_f64[1:])
    return edges_f64.float(), centers_f64.float()


def hl_gauss_target_probs(
    targets: Tensor,
    bin_edges: Tensor,
    *,
    v_min: float,
    v_max: float,
    sigma: float,
) -> Tensor:
    """Project scalar targets onto fixed bins with truncated Gaussian smoothing.

    Out-of-support targets are explicitly clamped to ``[v_min, v_max]`` before
    computing bin CDF integrals over ``[v_min, v_max]`` and normalizing to a
    valid probability distribution.
    """
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError("sigma must be a finite positive number")
    clamped = targets.float().clamp(min=v_min, max=v_max)
    edges = bin_edges.to(device=clamped.device, dtype=torch.float32)
    inv_scale = 1.0 / (math.sqrt(2.0) * sigma)
    # Phi(b) - Phi(a) = 0.5 * (erf(b) - erf(a)) avoids +1.0 cancellation near 0.
    erf_vals = torch.erf((edges - clamped.unsqueeze(-1)) * inv_scale)
    cdf_diff = (0.5 * (erf_vals[..., 1:] - erf_vals[..., :-1])).clamp_min(0.0)
    total = cdf_diff.sum(dim=-1, keepdim=True)
    uniform = 1.0 / float(edges.shape[0] - 1)
    return torch.where(total > 0.0, cdf_diff / total.clamp_min(1e-38), uniform)


def hl_gauss_expected_value(logits: Tensor, bin_centers: Tensor) -> Tensor:
    """Restore scalar value ``V(s) = E_{Z ~ p}[Z]`` in float32 from bin logits."""
    logits_f32 = logits.float()
    centers = bin_centers.to(device=logits_f32.device, dtype=torch.float32)
    probs = F.softmax(logits_f32, dim=-1)
    return (probs * centers).sum(dim=-1)


def hl_gauss_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    bin_edges: Tensor,
    *,
    v_min: float,
    v_max: float,
    sigma: float,
    reduction: str = "mean",
) -> Tensor:
    """Compute FP32 HL-Gauss cross-entropy between predicted bin logits and scalar targets."""
    logits_f32 = logits.float()
    target_probs = hl_gauss_target_probs(
        targets, bin_edges, v_min=v_min, v_max=v_max, sigma=sigma
    )
    log_probs = F.log_softmax(logits_f32, dim=-1)
    per_row = -(target_probs * log_probs).sum(dim=-1)
    if reduction == "mean":
        return per_row.mean()
    if reduction == "sum":
        return per_row.sum()
    if reduction == "none":
        return per_row
    raise ValueError(f"unsupported reduction {reduction!r}")


def support_coverage_stats(
    targets: Tensor, *, v_min: float, v_max: float
) -> dict[str, int | float]:
    """Summarize return coverage and out-of-support truncation rates for diagnostics."""
    vals = targets.detach().double().reshape(-1)
    count = int(vals.numel())
    if count == 0:
        raise ValueError("support_coverage_stats requires at least one target")
    below = int((vals < v_min).sum().item())
    above = int((vals > v_max).sum().item())
    clipped = below + above
    in_support = count - clipped
    return {
        "count": count,
        "in_support_rate": in_support / count,
        "below_support_rate": below / count,
        "above_support_rate": above / count,
        "clipped_rate": clipped / count,
        "min": float(vals.min().item()),
        "max": float(vals.max().item()),
    }


class HLGaussValueHead(nn.Module):
    """Distributional HL-Gauss value head mirroring :class:`MahjongValueHead`.

    Produces ``[B, num_bins]`` bin logits; scalar values are restored as the
    float32 expectation over the fixed discrete bin centers.
    """

    hl_gauss_spec: Tensor
    bin_edges: Tensor
    bin_centers: Tensor

    def __init__(
        self,
        config: TransformerConfig,
        *,
        num_bins: int = DEFAULT_HL_GAUSS_BINS,
        v_min: float = DEFAULT_HL_GAUSS_V_MIN,
        v_max: float = DEFAULT_HL_GAUSS_V_MAX,
        sigma: float | None = None,
    ) -> None:
        super().__init__()
        if num_bins < 2:
            raise ValueError("num_bins must be at least 2")
        if not (math.isfinite(v_min) and math.isfinite(v_max) and v_min < v_max):
            raise ValueError("v_min must be finite and strictly less than v_max")
        resolved_sigma = (
            default_hl_gauss_sigma(v_min, v_max, num_bins)
            if sigma is None
            else float(sigma)
        )
        if not (math.isfinite(resolved_sigma) and resolved_sigma > 0.0):
            raise ValueError("sigma must be a finite positive number")

        self.config = config
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma = resolved_sigma

        self.register_buffer(
            "hl_gauss_spec",
            torch.tensor(
                [
                    float(HL_GAUSS_SCHEMA_VERSION),
                    float(self.num_bins),
                    self.v_min,
                    self.v_max,
                    self.sigma,
                ],
                dtype=torch.float64,
            ),
        )
        edges, centers = hl_gauss_support(self.v_min, self.v_max, self.num_bins)
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)

        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.hidden = nn.Linear(config.d_model, config.d_model)
        self.out = nn.Linear(config.d_model, self.num_bins)
        _init_transformer_module(self, residual_scale=1.0)

    def forward(self, state: EncodedState | Tensor) -> Tensor:
        pooled = state.pooled if isinstance(state, EncodedState) else state
        h = F.silu(self.hidden(self.norm(pooled)))
        return self.out(h)

    def target_probs(self, targets: Tensor) -> Tensor:
        return hl_gauss_target_probs(
            targets,
            self.bin_edges,
            v_min=self.v_min,
            v_max=self.v_max,
            sigma=self.sigma,
        )

    def expected_value(self, logits: Tensor) -> Tensor:
        return hl_gauss_expected_value(logits, self.bin_centers)

    def loss(
        self, logits: Tensor, targets: Tensor, *, reduction: str = "mean"
    ) -> Tensor:
        return hl_gauss_cross_entropy(
            logits,
            targets,
            self.bin_edges,
            v_min=self.v_min,
            v_max=self.v_max,
            sigma=self.sigma,
            reduction=reduction,
        )
