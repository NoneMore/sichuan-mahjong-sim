"""Fixed rollout targets, independent updates and final-policy diagnostics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .model import FiniteChecks, require_finite

if TYPE_CHECKING:
    from ._optimize_batches import PolicyBatch
    from .config import TrainConfig
    from .encoding import RolloutStep
    from .rollout import Rollout


type _Section = Callable[[str], AbstractContextManager[object]]


def trajectory_targets(
    values: list[float], reward: float, gae_lambda: float
) -> tuple[list, list, list]:
    """Gamma is one, and only the final eligible row receives the terminal reward."""
    advantages, returns = [], []
    next_value = advantage = 0.0
    for offset, value in enumerate(reversed(values)):
        immediate = reward if offset == 0 else 0.0
        advantage = immediate + next_value - value + gae_lambda * advantage
        advantages.append(advantage)
        returns.append(advantage + value)
        next_value = value
    return advantages[::-1], returns[::-1], [reward] * len(values)


def normalize(advantages: Tensor) -> Tensor:
    require_finite(advantages, "advantages")
    if bool((advantages == advantages[0]).all()):
        return torch.zeros_like(advantages)
    return (advantages - advantages.mean()) / (advantages.std(correction=0) + 1e-8)


@dataclass(frozen=True)
class Targets:
    rows: tuple[RolloutStep, ...]
    indices: Tensor
    old_logs: Tensor
    advantages: Tensor
    returns: Tensor
    mc: Tensor


def prepare_targets(
    rollout: Rollout, expected_version: int, config: TrainConfig
) -> Targets:
    if rollout.version != expected_version:
        raise ValueError("stale rollout collection version")
    rows = []
    advantages, returns, mc = [], [], []
    for trajectory in rollout.trajectories:
        if any(step.behavior.version != expected_version for step in trajectory.steps):
            raise ValueError("stale or mixed learner collection versions")
        a, r, m = trajectory_targets(
            [step.behavior.value for step in trajectory.steps],
            trajectory.terminal_reward,
            config.gae_lambda,
        )
        rows.extend(trajectory.steps)
        advantages.extend(a)
        returns.extend(r)
        mc.extend(m)
    if not rows:
        raise ValueError("rollout has no eligible training rows")
    targets = Targets(
        tuple(rows),
        torch.tensor([step.behavior.index for step in rows], dtype=torch.int64),
        torch.tensor([step.behavior.log_prob for step in rows], dtype=torch.float32),
        normalize(torch.tensor(advantages, dtype=torch.float64)).float(),
        torch.tensor(returns, dtype=torch.float32),
        torch.tensor(mc, dtype=torch.float32),
    )
    for name in ("old_logs", "advantages", "returns", "mc"):
        require_finite(getattr(targets, name), name)
    return targets


def policy_terms(
    logs: Tensor,
    reference_logs: Tensor | None,
    mask: Tensor,
    selected: Tensor,
    old_logs: Tensor,
    *,
    checks: FiniteChecks,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
    zero_padded_logs = logs.masked_fill(~mask, 0)
    probabilities = logs.exp()
    new_logs = logs.gather(1, selected[:, None]).squeeze(1)
    checks.add(new_logs, "selected log probabilities must be finite")
    delta = new_logs - old_logs
    ratio = delta.exp()
    checks.add(ratio, "PPO ratios must be finite")
    kl: Tensor | None = None
    if reference_logs is not None:
        ref_zero = reference_logs.masked_fill(~mask, 0)
        kl = (probabilities * (zero_padded_logs - ref_zero)).sum(dim=1)
        checks.add(kl, "reference KL must be finite")
    entropy = -(probabilities * zero_padded_logs).sum(dim=1)
    checks.add(entropy, "entropy must be finite")
    return ratio, delta, kl, entropy


def actor_loss(
    ratio: Tensor,
    advantages: Tensor,
    kl: Tensor | None,
    entropy: Tensor,
    config: TrainConfig,
    entropy_coef: float | Tensor,
) -> Tensor:
    epsilon = config.clip_epsilon
    surrogate = torch.minimum(
        ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages
    )
    objective = -surrogate
    if kl is not None:
        objective = objective + config.kl_coef * kl
    elif config.kl_coef:
        raise ValueError("kl terms are required when kl_coef > 0")
    return (objective - entropy_coef * entropy).mean()


def _floating_tensors(value: object) -> Iterator[Tensor]:
    if isinstance(value, Tensor):
        if value.is_floating_point() or value.is_complex():
            yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _floating_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _floating_tensors(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite scalar in training state")


def _validate_states(*states: tuple[object, str]) -> None:
    checks = defaultdict(FiniteChecks)
    groups: dict[tuple[torch.device, torch.dtype, str], list[Tensor]] = defaultdict(
        list
    )
    for state, label in states:
        message = f"{label} contains nonfinite state"
        for tensor in _floating_tensors(state):
            if tensor.is_cuda and tensor.numel() and not tensor.is_complex():
                groups[tensor.device, tensor.dtype, message].append(tensor)
            else:
                checks[tensor.device].add(tensor, message)
    for (device, _, message), group in groups.items():
        norms = torch._foreach_norm(group, ord=float("inf"))
        checks[device].add(torch.stack(norms), message)
    for device_checks in checks.values():
        device_checks.validate()


def finite_state(value: object, label: str) -> None:
    _validate_states((value, label))


def make_grad_scaler(enabled: bool) -> torch.amp.GradScaler:
    # torch.amp.GradScaler was introduced in PyTorch 2.3.
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def optimizer_steps(optimizer: torch.optim.AdamW) -> int:
    """All model parameters participate in every successful AdamW update."""
    if not optimizer.state:
        return 0
    return int(next(iter(optimizer.state.values()))["step"].item())


def update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: Tensor,
    maximum: float,
    *,
    checks: FiniteChecks,
    section: _Section = nullcontext,
    scaler: torch.amp.GradScaler | None = None,
) -> Tensor:
    with section("check"):
        # GradScaler guards gradients, not invalid forward terms (e.g. a PPO
        # ratio hidden by clipping). Reject those before touching the model.
        checks.add(loss, "training loss must be finite")
        checks.validate()
    if scaler is not None and not scaler.is_enabled():
        scaler = None
    try:
        with section("backward"):
            (loss if scaler is None else scaler.scale(loss)).backward()
        with section("clip"):
            if scaler is not None:
                scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), maximum, error_if_nonfinite=scaler is None
            )
        with section("step"):
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
                # An overflow skips the update. Keep diagnostics JSON finite;
                # optimizer_steps records actual updates, not attempts.
                norm = torch.where(torch.isfinite(norm), norm, 0.0)
    finally:
        optimizer.zero_grad(set_to_none=True)
    return norm.detach()


def evaluation_rows(
    values: Tensor,
    policy: PolicyBatch,
    logs: Tensor,
    reference_logs: Tensor,
    config: TrainConfig,
    checks: FiniteChecks,
) -> Tensor:
    ratio, delta, kl, entropy = policy_terms(
        logs,
        reference_logs,
        policy.inputs.mask,
        policy.selected,
        policy.old_logs,
        checks=checks,
    )
    assert kl is not None
    delta = delta.double()
    return torch.stack(
        (
            values.double(),
            kl.double(),
            entropy.double(),
            (ratio.sub(1).abs() > config.clip_epsilon).double(),
            delta.expm1() - delta,
        )
    )


def evaluation_summary(metrics: Tensor, mc: Tensor) -> dict:
    ppo = metrics.ndim == 2
    values = metrics[0] if ppo else metrics
    mc = mc.double()
    variance = mc.var(correction=0).item()
    ev = 1 - (mc - values).var(correction=0).item() / variance if variance else None
    policy_metrics = metrics[1:].mean(dim=1).tolist() if ppo else [None] * 4
    diagnostics = dict(
        zip(
            ("reference_kl", "entropy", "clipping_fraction", "approx_old_new_kl"),
            policy_metrics,
            strict=True,
        )
    )
    diagnostics["explained_variance"] = ev
    return diagnostics


def _update_metrics(
    updates: list[tuple[Tensor, Tensor, int]],
) -> tuple[list[float], float]:
    if not updates:
        return [], 0.0
    # Read all minibatches together, but keep Python's original accumulation
    # order and sample weighting (the last minibatch can be short).
    norms, losses, sizes = zip(*updates, strict=True)
    stats = torch.stack((*norms, *losses)).tolist()
    total = 0.0
    for loss, size in zip(stats[len(norms) :], sizes, strict=True):
        total += loss * size
    return stats[: len(norms)], total


def update_summary(
    diagnostics: dict,
    actor_updates: list[tuple[Tensor, Tensor, int]],
    critic_updates: list[tuple[Tensor, Tensor, int]],
    occurrences: int,
) -> dict:
    actor_norms, actor_total = _update_metrics(actor_updates)
    critic_norms, critic_total = _update_metrics(critic_updates)
    diagnostics.update(
        actor_loss=actor_total / occurrences if actor_norms else None,
        critic_loss=critic_total / occurrences,
        actor_grad_norms=actor_norms,
        critic_grad_norms=critic_norms,
    )
    finite_state(diagnostics, "training diagnostics")
    return diagnostics
