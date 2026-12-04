"""Fixed rollout targets, independent updates and final-policy diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mahjong_bc.data import DecisionInputs, pad_decision_inputs
from mahjong_bc.policy import CandidatePolicy
from torch import Tensor, nn
from torch.nn import functional as F

from .config import TrainConfig
from .model import Critic, legal_log_probs, require_finite
from .rollout import Rollout, Step

if TYPE_CHECKING:
    from .profiling import IterationProfile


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
    rows: tuple[Step, ...]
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


def collate(targets: Targets, positions: Tensor, device: str) -> DecisionInputs:
    return pad_decision_inputs([targets.rows[i] for i in positions.tolist()]).to(device)


def policy_terms(
    actor: CandidatePolicy,
    reference: CandidatePolicy,
    inputs: DecisionInputs,
    selected: Tensor,
    old_logs: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    logs = legal_log_probs(actor, inputs)
    with torch.no_grad():
        reference_logs = legal_log_probs(reference, inputs)
    zero_padded_logs = logs.masked_fill(~inputs.mask, 0)
    reference_logs = reference_logs.masked_fill(~inputs.mask, 0)
    probabilities = logs.exp()
    new_logs = logs.gather(1, selected[:, None]).squeeze(1)
    require_finite(new_logs, "selected log probabilities")
    delta = new_logs - old_logs
    ratio = delta.exp()
    require_finite(ratio, "PPO ratios")
    kl = (probabilities * (zero_padded_logs - reference_logs)).sum(dim=1)
    entropy = -(probabilities * zero_padded_logs).sum(dim=1)
    require_finite(kl, "reference KL")
    require_finite(entropy, "entropy")
    return ratio, delta, kl, entropy


def actor_loss(
    ratio: Tensor, advantages: Tensor, kl: Tensor, entropy: Tensor, config: TrainConfig
) -> Tensor:
    epsilon = config.clip_epsilon
    surrogate = torch.minimum(
        ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages
    )
    return (-surrogate + config.kl_coef * kl - config.entropy_coef * entropy).mean()


def _floating_checks(value: object, checks: dict[torch.device, list[Tensor]]) -> None:
    if isinstance(value, Tensor):
        if value.is_floating_point() or value.is_complex():
            checks.setdefault(value.device, []).append(torch.isfinite(value).all())
    elif isinstance(value, Mapping):
        for item in value.values():
            _floating_checks(item, checks)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _floating_checks(item, checks)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite scalar in training state")


def finite_state(value: object, label: str) -> None:
    checks: dict[torch.device, list[Tensor]] = {}
    _floating_checks(value, checks)
    if any(not bool(torch.stack(group).all()) for group in checks.values()):
        raise ValueError(f"{label} contains nonfinite state")


def update(
    model: nn.Module, optimizer: torch.optim.Optimizer, loss: Tensor, maximum: float
) -> float:
    require_finite(loss, "training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), maximum, error_if_nonfinite=True
    )
    optimizer.step()
    finite_state(model.state_dict(), "updated model")
    finite_state(optimizer.state_dict(), "updated optimizer")
    optimizer.zero_grad(set_to_none=True)
    return norm.item()


@torch.no_grad()
def evaluate_rollout(
    actor: CandidatePolicy,
    critic: Critic,
    reference: CandidatePolicy,
    targets: Targets,
    config: TrainConfig,
    ppo: bool,
) -> dict:
    values, policy_metrics = [], []
    for positions in torch.arange(len(targets.rows)).split(config.minibatch_size):
        inputs = collate(targets, positions, config.device)
        values.append(critic(inputs.states).cpu().double())
        if ppo:
            ratio, delta, kl, entropy = policy_terms(
                actor,
                reference,
                inputs,
                targets.indices[positions].to(config.device),
                targets.old_logs[positions].to(config.device),
            )
            delta = delta.double()
            policy_metrics.append(
                torch.stack(
                    (
                        kl.double(),
                        entropy.double(),
                        (ratio.sub(1).abs() > config.clip_epsilon).double(),
                        delta.expm1() - delta,
                    )
                ).cpu()
            )
    mc = targets.mc.double()
    variance = mc.var(correction=0).item()
    ev = (
        1 - (mc - torch.cat(values)).var(correction=0).item() / variance
        if variance
        else None
    )
    metrics = (
        torch.cat(policy_metrics, dim=1).mean(dim=1).tolist() if ppo else [None] * 4
    )
    diagnostics = dict(
        zip(
            ("reference_kl", "entropy", "clipping_fraction", "approx_old_new_kl"),
            metrics,
            strict=True,
        )
    )
    diagnostics["explained_variance"] = ev
    return diagnostics


def optimize(
    actor: CandidatePolicy,
    critic: Critic,
    reference: CandidatePolicy,
    actor_optimizer: torch.optim.AdamW,
    critic_optimizer: torch.optim.AdamW,
    rollout: Rollout,
    version: int,
    phase: str,
    config: TrainConfig,
    shuffle: torch.Generator,
    *,
    profiler: IterationProfile | None = None,
) -> dict:
    section = profiler.optimize_section if profiler is not None else nullcontext
    with section("prepare_targets"):
        targets = prepare_targets(rollout, version, config)
    if profiler is not None:
        profiler.valid_candidates = (
            sum(step.candidate_features.shape[0] for step in targets.rows)
            * config.epochs
        )
    ppo = phase == "ppo"
    critic_targets = targets.returns if ppo else targets.mc
    actor_norms, critic_norms = [], []
    actor_total = critic_total = 0.0
    occurrences = len(targets.rows) * config.epochs
    for _ in range(config.epochs):
        order = torch.randperm(len(targets.rows), generator=shuffle)
        for positions in order.split(config.minibatch_size):
            with section("collate"):
                inputs = collate(targets, positions, config.device)
            if profiler is not None:
                profiler.padded_candidates += inputs.mask.numel()
            size = len(positions)
            if ppo:
                with section("actor_update"):
                    ratio, _, kl, entropy = policy_terms(
                        actor,
                        reference,
                        inputs,
                        targets.indices[positions].to(config.device),
                        targets.old_logs[positions].to(config.device),
                    )
                    loss = actor_loss(
                        ratio,
                        targets.advantages[positions].to(config.device),
                        kl,
                        entropy,
                        config,
                    )
                    actor_norms.append(
                        update(actor, actor_optimizer, loss, config.actor_max_grad_norm)
                    )
                    actor_total += loss.item() * size
            with section("critic_update"):
                loss = F.huber_loss(
                    critic(inputs.states),
                    critic_targets[positions].to(config.device),
                    delta=config.huber_delta,
                )
                critic_norms.append(
                    update(critic, critic_optimizer, loss, config.critic_max_grad_norm)
                )
                critic_total += loss.item() * size
    with section("evaluate_rollout"):
        diagnostics = evaluate_rollout(actor, critic, reference, targets, config, ppo)
    diagnostics.update(
        actor_loss=actor_total / occurrences if ppo else None,
        critic_loss=critic_total / occurrences,
        actor_grad_norms=actor_norms,
        critic_grad_norms=critic_norms,
    )
    finite_state(diagnostics, "training diagnostics")
    return diagnostics
