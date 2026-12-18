"""Fixed rollout targets, independent updates and final-policy diagnostics."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .encoding import StepV2
from .model import FiniteChecks, require_finite

if TYPE_CHECKING:
    from ._optimize_batches import PolicyBatch
    from .config import TrainConfig
    from .encoding import RolloutStep
    from .rollout import Rollout


type _Section = Callable[[str], AbstractContextManager[object]]

_SCORE_SCALE = 16.0


def trajectory_targets(
    values: list[float],
    reward: float,
    gae_lambda: float,
    *,
    immediate_rewards: Sequence[float] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Gamma is one; rewards are terminal-only unless immediate_rewards is given."""
    if immediate_rewards is not None and len(immediate_rewards) != len(values):
        raise ValueError("immediate_rewards length must match values length")
    advantages, returns, mc = [], [], []
    next_value = advantage = mc_return = 0.0
    for offset, value in enumerate(reversed(values)):
        immediate = (
            float(immediate_rewards[len(values) - 1 - offset])
            if immediate_rewards is not None
            else (reward if offset == 0 else 0.0)
        )
        mc_return += immediate
        advantage = immediate + next_value - value + gae_lambda * advantage
        advantages.append(advantage)
        returns.append(advantage + value)
        mc.append(mc_return)
        next_value = value
    return advantages[::-1], returns[::-1], mc[::-1]


def trajectory_immediate_rewards(
    steps: Sequence[RolloutStep], terminal_reward: float
) -> list[float]:
    """Decompose terminal settlement into unbiased per-step score deltas."""
    if not steps:
        return []
    scores = []
    for step in steps:
        if not isinstance(step, StepV2):
            raise ValueError("reward_mode='immediate' requires Encoding v2 steps")
        scores.append(float(step.player_scores[0]) / _SCORE_SCALE)
    rewards = [scores[i + 1] - scores[i] for i in range(len(scores) - 1)]
    rewards.append(terminal_reward - scores[-1])
    return rewards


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
    raw_advantages: Tensor


def rollout_rows(
    rollout: Rollout, expected_version: int
) -> tuple[RolloutStep, ...]:
    """Validate and flatten eligible learner rows in deterministic order."""
    if rollout.version != expected_version:
        raise ValueError("stale rollout collection version")
    rows = []
    for trajectory in rollout.trajectories:
        if any(step.behavior.version != expected_version for step in trajectory.steps):
            raise ValueError("stale or mixed learner collection versions")
        rows.extend(trajectory.steps)
    if not rows:
        raise ValueError("rollout has no eligible training rows")
    return tuple(rows)


def prepare_targets(
    rollout: Rollout,
    rows: tuple[RolloutStep, ...],
    config: TrainConfig,
    values: Tensor,
) -> Targets:
    """Use the same validated row order as the pre-update valuation pass."""
    if values.shape != (len(rows),):
        raise ValueError("critic values must contain one entry per rollout row")
    values_by_row = values.tolist()
    advantages, returns, mc = [], [], []
    offset = 0
    use_immediate = config.reward_mode == "immediate"
    for trajectory in rollout.trajectories:
        count = len(trajectory.steps)
        immediate = (
            trajectory_immediate_rewards(trajectory.steps, trajectory.terminal_reward)
            if use_immediate
            else None
        )
        a, r, m = trajectory_targets(
            values_by_row[offset : offset + count],
            trajectory.terminal_reward,
            config.gae_lambda,
            immediate_rewards=immediate,
        )
        offset += count
        advantages.extend(a)
        returns.extend(r)
        mc.extend(m)
    raw_advantages = torch.tensor(advantages, dtype=torch.float64)
    targets = Targets(
        rows,
        torch.tensor([step.behavior.index for step in rows], dtype=torch.int64),
        torch.tensor([step.behavior.log_prob for step in rows], dtype=torch.float32),
        normalize(raw_advantages).float(),
        torch.tensor(returns, dtype=torch.float32),
        torch.tensor(mc, dtype=torch.float32),
        raw_advantages,
    )
    # normalize already checked the raw float64 advantages.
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


def update_with_aux(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    aux_model: nn.Module,
    aux_optimizer: torch.optim.Optimizer,
    loss: Tensor,
    maximum: float,
    *,
    checks: FiniteChecks,
    section: _Section = nullcontext,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[Tensor, Tensor]:
    """Jointly update Actor and training-only auxiliary heads from one backward pass."""
    with section("check"):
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
                scaler.unscale_(aux_optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), maximum, error_if_nonfinite=scaler is None
            )
            aux_norm = torch.nn.utils.clip_grad_norm_(
                aux_model.parameters(), maximum, error_if_nonfinite=scaler is None
            )
        with section("step"):
            if scaler is None:
                optimizer.step()
                aux_optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.step(aux_optimizer)
                scaler.update()
                norm = torch.where(torch.isfinite(norm), norm, 0.0)
                aux_norm = torch.where(torch.isfinite(aux_norm), aux_norm, 0.0)
    finally:
        optimizer.zero_grad(set_to_none=True)
        aux_optimizer.zero_grad(set_to_none=True)
    return norm.detach(), aux_norm.detach()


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


def explained_variance(values: Tensor, mc: Tensor) -> float | None:
    values = values.double()
    mc = mc.double()
    variance = mc.var(correction=0).item()
    return (
        1 - (mc - values).var(correction=0).item() / variance if variance else None
    )


def value_mae(values: Tensor, mc: Tensor) -> float:
    return (values.double() - mc.double()).abs().mean().item()


def evaluation_summary(metrics: Tensor, mc: Tensor) -> dict:
    ppo = metrics.ndim == 2
    values = metrics[0] if ppo else metrics
    ev = explained_variance(values, mc)
    mae = value_mae(values, mc)
    policy_metrics = metrics[1:].mean(dim=1).tolist() if ppo else [None] * 4
    diagnostics = dict(
        zip(
            ("reference_kl", "entropy", "clipping_fraction", "approx_old_new_kl"),
            policy_metrics,
            strict=True,
        )
    )
    diagnostics["explained_variance"] = ev
    diagnostics["value_mae"] = mae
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


def gradient_probe_positions(
    rows: tuple[RolloutStep, ...],
    *,
    seed: int,
    max_rows: int | None,
    groups: int = 4,
) -> list[Tensor]:
    """Sample equal row counts from disjoint games without consuming training RNG."""
    if groups < 2:
        raise ValueError("gradient probe requires at least two groups")
    if max_rows is not None and max_rows < 1:
        raise ValueError("gradient probe row cap must be positive")
    by_game = defaultdict(list)
    for index, step in enumerate(rows):
        by_game[step.behavior.key[0]].append(index)
    groups = min(groups, len(by_game))
    if groups < 2:
        return []
    rng = random.Random(seed)
    games = list(by_game.values())
    rng.shuffle(games)
    pools = [[] for _ in range(groups)]
    for i, game in enumerate(games):
        pools[i % groups].extend(game)
    limit = min(len(pool) for pool in pools)
    size = limit if max_rows is None else min(max_rows, limit)
    return [torch.tensor(rng.sample(pool, size)) for pool in pools]


def gradient_statistics(vectors: Iterator[Tensor]) -> dict:
    """Welford estimate of trace(sample covariance), not variance of norms."""
    mean = next(vectors).clone()
    squared_deviations = mean.new_zeros(())
    count = 1
    for count, vector in enumerate(vectors, start=2):
        delta = vector - mean
        mean.add_(delta, alpha=1 / count)
        squared_deviations.add_(delta.dot(delta), alpha=(count - 1) / count)
    if count < 2:
        raise ValueError("gradient variance requires at least two groups")
    variance, signal = torch.stack(
        (squared_deviations / (count - 1), mean.dot(mean))
    ).tolist()
    return {
        "actor_gradient_groups": count,
        "actor_gradient_variance": variance,
        "actor_gradient_mean_norm_sq": signal,
        "actor_gradient_noise_ratio": variance / signal if signal else None,
    }


def _norm_statistics(norms: list[float]) -> tuple[float | None, float | None]:
    if not norms:
        return None, None
    values = torch.tensor(norms, dtype=torch.float64)
    mean = values.mean().item()
    variance = values.var(correction=0).item()
    return mean, variance


def update_summary(
    diagnostics: dict,
    actor_updates: list[tuple[Tensor, Tensor, int]],
    critic_updates: list[tuple[Tensor, Tensor, int]],
    occurrences: int,
) -> dict:
    actor_norms, actor_total = _update_metrics(actor_updates)
    critic_norms, critic_total = _update_metrics(critic_updates)
    actor_mean, actor_variance = _norm_statistics(actor_norms)
    critic_mean, critic_variance = _norm_statistics(critic_norms)
    diagnostics.update(
        actor_loss=actor_total / occurrences if actor_norms else None,
        critic_loss=critic_total / occurrences,
        actor_grad_norms=actor_norms,
        critic_grad_norms=critic_norms,
        actor_grad_norm_mean=actor_mean,
        actor_grad_norm_variance=actor_variance,
        critic_grad_norm_mean=critic_mean,
        critic_grad_norm_variance=critic_variance,
    )
    finite_state(diagnostics, "training diagnostics")
    return diagnostics
