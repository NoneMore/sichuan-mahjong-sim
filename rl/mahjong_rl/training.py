"""Fixed rollout targets, independent updates and final-policy diagnostics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
from mahjong_bc.policy import CandidatePolicy
from torch import Tensor, nn
from torch.nn import functional as F

from ._optimize_batches import OptimizeBatches, PolicyBatch
from .config import TrainConfig
from .model import Critic, FiniteChecks, legal_log_probs, require_finite
from .rollout import Rollout, Step

if TYPE_CHECKING:
    from ._optimize_runtime import OptimizeRuntime
    from .profiling import IterationProfile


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
    logs: Tensor,
    reference_logs: Tensor,
    mask: Tensor,
    selected: Tensor,
    old_logs: Tensor,
    *,
    checks: FiniteChecks,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    zero_padded_logs = logs.masked_fill(~mask, 0)
    reference_logs = reference_logs.masked_fill(~mask, 0)
    probabilities = logs.exp()
    new_logs = logs.gather(1, selected[:, None]).squeeze(1)
    checks.add(new_logs, "selected log probabilities must be finite")
    delta = new_logs - old_logs
    ratio = delta.exp()
    checks.add(ratio, "PPO ratios must be finite")
    kl = (probabilities * (zero_padded_logs - reference_logs)).sum(dim=1)
    entropy = -(probabilities * zero_padded_logs).sum(dim=1)
    checks.add(kl, "reference KL must be finite")
    checks.add(entropy, "entropy must be finite")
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


def _state_chunks(group: list[Tensor]) -> Iterator[Tensor]:
    # Amortize CUDA reductions for small tensors without copying wide weights.
    limit = 2**20
    pending, size = [], 0
    for tensor in group:
        count = tensor.numel()
        if pending and size + count > limit:
            yield torch.cat(pending)
            pending, size = [], 0
        if count >= limit:
            yield tensor
        else:
            pending.append(tensor.reshape(-1))
            size += count
    if pending:
        yield torch.cat(pending)


def _validate_states(*states: tuple[object, str]) -> None:
    checks = defaultdict(FiniteChecks)
    groups: dict[tuple[torch.device, torch.dtype, str], list[Tensor]] = defaultdict(
        list
    )
    for state, label in states:
        message = f"{label} contains nonfinite state"
        for tensor in _floating_tensors(state):
            if tensor.is_cuda:
                groups[tensor.device, tensor.dtype, message].append(tensor)
            else:
                checks[tensor.device].add(tensor, message)
    for (device, _, message), group in groups.items():
        device_checks = checks[device]
        if all(tensor.numel() and not tensor.is_complex() for tensor in group):
            norms = torch._foreach_norm(group, ord=float("inf"))
            device_checks.add(torch.stack(norms), message)
        else:
            for chunk in _state_chunks(group):
                device_checks.add(chunk, message)
    for device_checks in checks.values():
        device_checks.validate()


def finite_state(value: object, label: str) -> None:
    _validate_states((value, label))


def update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: Tensor,
    maximum: float,
    *,
    checks: FiniteChecks,
    section: _Section = nullcontext,
    clean_grad: bool = False,
    validate_state: bool = True,
) -> Tensor:
    with section("check"):
        checks.add(loss, "training loss must be finite")
        checks.validate()
    if not clean_grad:
        optimizer.zero_grad(set_to_none=True)
    try:
        with section("backward"):
            loss.backward()
        with section("clip"):
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), maximum, error_if_nonfinite=True
            )
        with section("step"):
            optimizer.step()
        if validate_state:
            with section("validate"):
                # AdamW updates the slot tensors, not the validated options.
                _validate_states(
                    (model.state_dict(), "updated model"),
                    (optimizer.state, "updated optimizer"),
                )
    finally:
        optimizer.zero_grad(set_to_none=True)
    return norm.detach()


def _update_actor(
    actor: CandidatePolicy,
    reference: CandidatePolicy,
    optimizer: torch.optim.AdamW,
    policy: PolicyBatch,
    config: TrainConfig,
    section: _Section,
) -> tuple[Tensor, Tensor]:
    assert policy.advantages is not None
    checks = FiniteChecks()
    with section("forward"):
        logs = legal_log_probs(actor, policy.inputs, checks=checks)
    with section("reference"), torch.no_grad():
        reference_logs = legal_log_probs(reference, policy.inputs, checks=checks)
    with section("terms"):
        ratio, _, kl, entropy = policy_terms(
            logs,
            reference_logs,
            policy.inputs.mask,
            policy.selected,
            policy.old_logs,
            checks=checks,
        )
        loss = actor_loss(ratio, policy.advantages, kl, entropy, config)
    norm = update(
        actor,
        optimizer,
        loss,
        config.actor_max_grad_norm,
        checks=checks,
        section=section,
    )
    return norm, loss.detach()


@torch.no_grad()
def evaluate_rollout(
    actor: CandidatePolicy,
    critic: Critic,
    reference: CandidatePolicy,
    targets: Targets,
    batches: OptimizeBatches,
    config: TrainConfig,
) -> dict:
    metrics = []
    for positions in torch.arange(len(targets.rows)).split(config.minibatch_size):
        batch = batches.batch(positions, training=False)
        checks = FiniteChecks()
        values = critic(batch.states, checks=checks).double()
        if batch.policy is not None:
            policy = batch.policy
            values = evaluation_rows(
                values,
                policy,
                legal_log_probs(actor, policy.inputs, checks=checks),
                legal_log_probs(reference, policy.inputs, checks=checks),
                config,
                checks,
            )
        checks.validate()
        # Keep only one minibatch of evaluation diagnostics on the device.
        metrics.append(values.cpu())
    return evaluation_summary(torch.cat(metrics, dim=-1), targets.mc)


def evaluation_rows(values, policy, logs, reference_logs, config, checks):
    ratio, delta, kl, entropy = policy_terms(
        logs,
        reference_logs,
        policy.inputs.mask,
        policy.selected,
        policy.old_logs,
        checks=checks,
    )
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
    runtime: OptimizeRuntime | None = None,
) -> dict:
    if runtime is not None:
        return runtime.optimize(rollout, version, phase, shuffle, profiler)
    if profiler is None:
        section = actor_section = critic_section = nullcontext
    else:
        section = profiler.optimize_section
        actor_section = partial(section, prefix="actor_")
        critic_section = partial(section, prefix="critic_")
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
                if profiler is not None:
                    profiler.padded_candidates += batch.policy.inputs.mask.numel()
                with actor_section("update"):
                    norm, loss = _update_actor(
                        actor,
                        reference,
                        actor_optimizer,
                        batch.policy,
                        config,
                        actor_section,
                    )
                    actor_updates.append((norm, loss, size))
            with critic_section("update"):
                checks = FiniteChecks()
                assert batch.critic_targets is not None
                with critic_section("forward"):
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
                    section=critic_section,
                )
                critic_updates.append((norm, loss.detach(), size))
    with section("evaluate_rollout"):
        diagnostics = evaluate_rollout(
            actor, critic, reference, targets, batches, config
        )
        actor_norms, actor_total = _update_metrics(actor_updates)
        critic_norms, critic_total = _update_metrics(critic_updates)
    return update_summary(
        diagnostics, actor_norms, critic_norms, actor_total, critic_total, occurrences
    )


def update_summary(
    diagnostics, actor_norms, critic_norms, actor_total, critic_total, occurrences
):
    diagnostics.update(
        actor_loss=actor_total / occurrences if actor_norms else None,
        critic_loss=critic_total / occurrences,
        actor_grad_norms=actor_norms,
        critic_grad_norms=critic_norms,
    )
    finite_state(diagnostics, "training diagnostics")
    return diagnostics
