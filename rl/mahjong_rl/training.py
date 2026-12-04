"""Fixed rollout targets, independent updates and final-policy diagnostics."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import CandidatePolicy
from torch import Tensor, nn
from torch.nn import functional as F

from ._optimize_batches import OptimizeBatches
from .config import TrainConfig
from .model import Critic, FiniteChecks, legal_log_probs, require_finite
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


def policy_terms(
    actor: CandidatePolicy,
    reference: CandidatePolicy,
    inputs: DecisionInputs,
    selected: Tensor,
    old_logs: Tensor,
    *,
    checks: FiniteChecks | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    logs = legal_log_probs(actor, inputs, checks=checks)
    with torch.no_grad():
        reference_logs = legal_log_probs(reference, inputs, checks=checks)
    validate = require_finite if checks is None else checks.add
    zero_padded_logs = logs.masked_fill(~inputs.mask, 0)
    reference_logs = reference_logs.masked_fill(~inputs.mask, 0)
    probabilities = logs.exp()
    new_logs = logs.gather(1, selected[:, None]).squeeze(1)
    validate(new_logs, "selected log probabilities")
    delta = new_logs - old_logs
    ratio = delta.exp()
    validate(ratio, "PPO ratios")
    kl = (probabilities * (zero_padded_logs - reference_logs)).sum(dim=1)
    entropy = -(probabilities * zero_padded_logs).sum(dim=1)
    validate(kl, "reference KL")
    validate(entropy, "entropy")
    return ratio, delta, kl, entropy


def actor_loss(
    ratio: Tensor, advantages: Tensor, kl: Tensor, entropy: Tensor, config: TrainConfig
) -> Tensor:
    epsilon = config.clip_epsilon
    surrogate = torch.minimum(
        ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages
    )
    return (-surrogate + config.kl_coef * kl - config.entropy_coef * entropy).mean()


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


def finite_state(value: object, label: str) -> None:
    checks: dict[torch.device, list[Tensor]] = {}
    for tensor in _floating_tensors(value):
        checks.setdefault(tensor.device, []).append(torch.isfinite(tensor).all())
    if any(not bool(torch.stack(group).all()) for group in checks.values()):
        raise ValueError(f"{label} contains nonfinite state")


def _check_state_group(checks: FiniteChecks, group: list[Tensor]) -> None:
    # Bound concatenation overhead for wide checkpoint topologies. Large
    # tensors already amortize their reduction without copying into a group.
    limit = 2**20
    pending, size = [], 0
    for tensor in group:
        count = tensor.numel()
        if pending and size + count > limit:
            checks.add(torch.cat(pending), "updated state")
            pending, size = [], 0
        if count >= limit:
            checks.add(tensor, "updated state")
        else:
            pending.append(tensor.reshape(-1))
            size += count
    if pending:
        checks.add(torch.cat(pending), "updated state")


def _validate_update(
    model: nn.Module, optimizer: torch.optim.Optimizer, *, cuda: bool
) -> None:
    model_state, optimizer_state = model.state_dict(), optimizer.state_dict()
    if cuda:
        # Many small tensors otherwise launch one finite reduction each.
        # Group by dtype as well as device to avoid casts or overflow from
        # substituting a norm for elementwise finiteness.
        groups: dict[tuple[torch.device, torch.dtype], list[Tensor]] = {}
        for tensor in _floating_tensors((model_state, optimizer_state)):
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor)
        checks: dict[torch.device, FiniteChecks] = {}
        for (device, _), group in groups.items():
            _check_state_group(checks.setdefault(device, FiniteChecks()), group)
        try:
            for device_checks in checks.values():
                device_checks.validate()
        except ValueError:
            # Keep the precise model/optimizer diagnostic on the error path.
            finite_state(model_state, "updated model")
            finite_state(optimizer_state, "updated optimizer")
            raise
    else:
        finite_state(model_state, "updated model")
        finite_state(optimizer_state, "updated optimizer")


def update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: Tensor,
    maximum: float,
    *,
    checks: FiniteChecks | None = None,
) -> Tensor:
    if checks is None:
        require_finite(loss, "training loss")
    else:
        checks.add(loss, "training loss")
        checks.validate()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), maximum, error_if_nonfinite=True
    )
    optimizer.step()
    _validate_update(model, optimizer, cuda=loss.is_cuda)
    optimizer.zero_grad(set_to_none=True)
    return norm.detach()


@torch.no_grad()
def evaluate_rollout(
    actor: CandidatePolicy,
    critic: Critic,
    reference: CandidatePolicy,
    targets: Targets,
    batches: OptimizeBatches,
    config: TrainConfig,
) -> dict:
    values, policy_metrics = [], []
    checks = FiniteChecks()
    for positions in torch.arange(len(targets.rows)).split(config.minibatch_size):
        batch = batches.batch(positions, training=False)
        values.append(critic(batch.states, checks=checks))
        if batch.policy is not None:
            policy = batch.policy
            ratio, delta, kl, entropy = policy_terms(
                actor,
                reference,
                policy.inputs,
                policy.selected,
                policy.old_logs,
                checks=checks,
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
                )
            )
    checks.validate()
    values = torch.cat(values).cpu().double()
    mc = targets.mc.double()
    variance = mc.var(correction=0).item()
    ev = 1 - (mc - values).var(correction=0).item() / variance if variance else None
    metrics = (
        torch.cat(policy_metrics, dim=1).cpu().mean(dim=1).tolist()
        if policy_metrics
        else [None] * 4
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


def _update_metrics(
    updates: list[tuple[Tensor, Tensor, int]],
) -> tuple[list[float], float]:
    if not updates:
        return [], 0.0
    # Read all minibatches together, but keep Python's original accumulation
    # order and sample weighting (the last minibatch can be short).
    stats = torch.stack(
        [torch.stack((norm, loss)) for norm, loss, _ in updates]
    ).tolist()
    norms, total = [], 0.0
    for (norm, loss), (_, _, size) in zip(stats, updates, strict=True):
        norms.append(norm)
        total += loss * size
    return norms, total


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
    ppo = phase == "ppo"
    with section("stage_rollout"):
        batches = OptimizeBatches(targets, config.device, ppo=ppo)
    if profiler is not None:
        profiler.staged_rollout_bytes = batches.staged_bytes
        if ppo:
            profiler.valid_candidates = (
                sum(step.candidate_features.shape[0] for step in targets.rows)
                * config.epochs
            )
    actor_updates, critic_updates = [], []
    occurrences = len(targets.rows) * config.epochs
    for _ in range(config.epochs):
        order = torch.randperm(len(targets.rows), generator=shuffle)
        for positions in order.split(config.minibatch_size):
            with section("collate"):
                batch = batches.batch(positions, training=True)
            size = len(positions)
            if batch.policy is not None:
                policy = batch.policy
                assert policy.advantages is not None
                if profiler is not None:
                    profiler.padded_candidates += policy.inputs.mask.numel()
                with section("actor_update"):
                    checks = FiniteChecks()
                    ratio, _, kl, entropy = policy_terms(
                        actor,
                        reference,
                        policy.inputs,
                        policy.selected,
                        policy.old_logs,
                        checks=checks,
                    )
                    loss = actor_loss(ratio, policy.advantages, kl, entropy, config)
                    norm = update(
                        actor,
                        actor_optimizer,
                        loss,
                        config.actor_max_grad_norm,
                        checks=checks,
                    )
                    actor_updates.append((norm, loss.detach(), size))
            with section("critic_update"):
                checks = FiniteChecks()
                assert batch.critic_targets is not None
                loss = F.huber_loss(
                    critic(batch.states, checks=checks),
                    batch.critic_targets,
                    delta=config.huber_delta,
                )
                norm = update(
                    critic,
                    critic_optimizer,
                    loss,
                    config.critic_max_grad_norm,
                    checks=checks,
                )
                critic_updates.append((norm, loss.detach(), size))
    with section("evaluate_rollout"):
        diagnostics = evaluate_rollout(
            actor, critic, reference, targets, batches, config
        )
    actor_norms, actor_total = _update_metrics(actor_updates)
    critic_norms, critic_total = _update_metrics(critic_updates)
    diagnostics.update(
        actor_loss=actor_total / occurrences if ppo else None,
        critic_loss=critic_total / occurrences,
        actor_grad_norms=actor_norms,
        critic_grad_norms=critic_norms,
    )
    finite_state(diagnostics, "training diagnostics")
    return diagnostics
