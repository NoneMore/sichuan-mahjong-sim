"""Encoding-agnostic eager PPO and Critic warmup optimization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING

import torch
from mahjong_bc.constants import ENCODING_V2_VERSION
from mahjong_bc.encoding_v2 import DecisionInputsV2
from torch import Tensor
from torch.nn import functional as F

from . import training
from ._optimize_batches import OptimizeBatches, PolicyBatch
from .encoding import adapter_for_encoding, bucketed_minibatches
from .model import FiniteChecks, critic_values, legal_log_probs

if TYPE_CHECKING:
    from .config import TrainConfig
    from .profiling import IterationProfile
    from .recovery import Models
    from .rollout import Rollout


class OptimizeRuntime:
    """Run eager Critic warmup and PPO updates through public model interfaces."""

    def __init__(self, models: Models, config: TrainConfig) -> None:
        self.models = models
        self.config = config
        self.adapter = adapter_for_encoding(
            models.actor.encoding_version,
            max_history_len=config.max_history_len,
            history_batch_capacity=config.history_batch_capacity,
            candidate_batch_capacity=config.candidate_batch_capacity,
        )

    @contextmanager
    def _learning_rates(
        self, critic_lr: float, actor_lr: float | None
    ) -> Iterator[None]:
        restore = []
        models = self.models
        try:
            for optimizer, lr in (
                (models.critic_optimizer, critic_lr),
                (models.actor_optimizer, actor_lr),
            ):
                if lr is None:
                    continue
                (group,) = optimizer.param_groups
                if group["lr"] != lr:
                    restore.append((group, group["lr"]))
                    group["lr"] = lr
            yield
        finally:
            for group, base in restore:
                group["lr"] = base

    def _actor_loss(
        self,
        policy: PolicyBatch,
        checks: FiniteChecks,
        entropy_coef: float,
        section,
    ) -> Tensor:
        amp = self.config.amp
        with section("forward"):
            logs = legal_log_probs(
                self.models.actor,
                policy.inputs,
                checks=checks,
                validate=False,
                amp=amp,
            )
        if self.config.kl_coef > 0.0:
            with section("reference"):
                with torch.no_grad():
                    reference = legal_log_probs(
                        self.models.reference,
                        policy.inputs,
                        checks=checks,
                        validate=False,
                        amp=amp,
                    )
        else:
            reference = None
        with section("terms"):
            ratio, _, kl, entropy = training.policy_terms(
                logs,
                reference,
                policy.inputs.mask,
                policy.selected,
                policy.old_logs,
                checks=checks,
            )
            return training.actor_loss(
                ratio, policy.advantages, kl, entropy, self.config, entropy_coef
            )

    def _critic_loss(
        self,
        critic_inputs: Tensor | DecisionInputsV2,
        targets: Tensor,
        checks: FiniteChecks,
    ) -> Tensor:
        return F.huber_loss(
            critic_values(
                self.models.critic,
                critic_inputs,
                checks=checks,
                validate=False,
                amp=self.config.amp,
            ),
            targets,
            delta=self.config.huber_delta,
        )

    @torch.no_grad()
    def _evaluate(self, targets, batches: OptimizeBatches) -> dict:
        checks = FiniteChecks()
        metrics = []
        rows = len(targets.rows)
        size = self.config.minibatch_size
        amp = self.config.amp
        if (
            self.config.length_bucketing
            and self.adapter.encoding_version == ENCODING_V2_VERSION
        ):
            eval_order = torch.tensor(
                sorted(range(rows), key=lambda i: len(targets.rows[i].history)),
                dtype=torch.int64,
            )
            positions_iter = eval_order.split(size)
            mc = targets.mc.index_select(0, eval_order)
        else:
            positions_iter = [slice(start, start + size) for start in range(0, rows, size)]
            mc = targets.mc
        for positions in positions_iter:
            batch = batches.batch(positions, training=False)
            values = critic_values(
                self.models.critic,
                batch.critic_inputs,
                checks=checks,
                validate=False,
                amp=amp,
            )
            if batch.policy is not None:
                policy = batch.policy
                values = training.evaluation_rows(
                    values,
                    policy,
                    legal_log_probs(
                        self.models.actor,
                        policy.inputs,
                        checks=checks,
                        validate=False,
                        amp=amp,
                    ),
                    legal_log_probs(
                        self.models.reference,
                        policy.inputs,
                        checks=checks,
                        validate=False,
                        amp=amp,
                    ),
                    self.config,
                    checks,
                )
            metrics.append(values.double())
        checks.validate()
        return training.evaluation_summary(torch.cat(metrics, dim=-1).cpu(), mc)

    def _validate_models(self) -> None:
        models = self.models
        training._validate_states(
            (models.actor_optimizer.state, "updated optimizer (Actor)"),
            (models.critic_optimizer.state, "updated optimizer (Critic)"),
            (models.actor.state_dict(), "updated model (Actor)"),
            (models.critic.state_dict(), "updated model (Critic)"),
        )

    def optimize(
        self,
        rollout: Rollout,
        version: int,
        shuffle: torch.Generator,
        profiler: IterationProfile | None = None,
        *,
        ppo_step: int | None,
    ) -> dict:
        section = profiler.optimize_section if profiler is not None else nullcontext
        actor_section = (
            partial(section, prefix="actor_") if profiler is not None else section
        )
        critic_section = (
            partial(section, prefix="critic_") if profiler is not None else section
        )
        config = self.config
        critic_lr = config.critic_optimizer.lr
        actor_lr = entropy_coef = None
        ppo = ppo_step is not None
        if ppo_step is not None:
            critic_lr = config.critic_lr_schedule.value(critic_lr, ppo_step)
            actor_lr = config.actor_lr_schedule.value(
                config.actor_optimizer.lr, ppo_step
            )
            entropy_coef = config.entropy_schedule.value(config.entropy_coef, ppo_step)
        with section("prepare_targets"):
            targets = training.prepare_targets(rollout, version, config)
        rows = len(targets.rows)
        batches = OptimizeBatches(targets, config.device, ppo=ppo, adapter=self.adapter)
        if profiler is not None:
            if ppo:
                profiler.valid_candidates = (
                    sum(step.candidate_count for step in targets.rows) * config.epochs
                )
            if self.adapter.encoding_version == ENCODING_V2_VERSION:
                profiler.valid_history_events = (
                    sum(len(step.history) for step in targets.rows) * config.epochs
                )

        actor_updates, critic_updates = [], []
        models = self.models
        use_bucketing = (
            config.length_bucketing
            and self.adapter.encoding_version == ENCODING_V2_VERSION
        )
        history_lengths = (
            [len(step.history) for step in targets.rows] if use_bucketing else None
        )
        defer_checks = config.amp
        with self._learning_rates(critic_lr, actor_lr):
            for _ in range(config.epochs):
                epoch_checks = FiniteChecks() if defer_checks else None
                if use_bucketing:
                    assert history_lengths is not None
                    minibatches = bucketed_minibatches(
                        history_lengths, config.minibatch_size, shuffle
                    )
                else:
                    minibatches = torch.randperm(rows, generator=shuffle).split(
                        config.minibatch_size
                    )
                for positions in minibatches:
                    size = len(positions)
                    with section("collate"):
                        batch = batches.batch(positions, training=True)
                    if profiler is not None and isinstance(
                        batch.critic_inputs, DecisionInputsV2
                    ):
                        profiler.padded_history_events += (
                            batch.critic_inputs.history_mask.numel()
                        )
                    if batch.policy is not None:
                        if profiler is not None:
                            profiler.padded_candidates += batch.policy.inputs.mask.numel()
                        assert entropy_coef is not None
                        with actor_section("update"):
                            checks = epoch_checks if epoch_checks is not None else FiniteChecks()
                            loss = self._actor_loss(
                                batch.policy, checks, entropy_coef, actor_section
                            )
                            norm = training.update(
                                models.actor,
                                models.actor_optimizer,
                                loss,
                                config.actor_max_grad_norm,
                                checks=checks,
                                section=actor_section,
                                scaler=models.actor_scaler,
                                defer_checks=defer_checks,
                            )
                            actor_updates.append((norm, loss.detach(), size))
                    with critic_section("update"):
                        checks = epoch_checks if epoch_checks is not None else FiniteChecks()
                        with critic_section("forward"):
                            loss = self._critic_loss(
                                batch.critic_inputs, batch.critic_targets, checks
                            )
                        norm = training.update(
                            models.critic,
                            models.critic_optimizer,
                            loss,
                            config.critic_max_grad_norm,
                            checks=checks,
                            section=critic_section,
                            scaler=models.critic_scaler,
                            defer_checks=defer_checks,
                        )
                        critic_updates.append((norm, loss.detach(), size))
                if epoch_checks is not None:
                    epoch_checks.validate()
        with section("validate_iteration"):
            self._validate_models()
        with section("evaluate_rollout"):
            diagnostics = self._evaluate(targets, batches)
            diagnostics.update(
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                entropy_coef=entropy_coef,
            )
            return training.update_summary(
                diagnostics,
                actor_updates,
                critic_updates,
                rows * config.epochs,
            )
