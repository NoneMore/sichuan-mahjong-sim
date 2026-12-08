"""Optimize an iteration and own its invocation-local CUDA buffers.

CPU and CUDA exact retain original batch shapes and pre-backward forward
checks. Fast modes factor scoring without changing the checkpoint layout.
Joint graphs bind persistent parameters and AdamW slots; a device flag
skips both updates on invalid forward, loss or gradient norm. The iteration
validates parameters and moments before publishing recovery state.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING

import torch
from mahjong_bc.constants import CANDIDATE_WIDTH
from mahjong_bc.data import DecisionInputs
from mahjong_bc.policy import (
    _GLOBAL_FIELDS,
    _RANKS,
    _SUITS,
    _TILE_PLANES,
    _masked_log_softmax,
    _suit_rank_features,
)
from torch import Tensor
from torch.nn import functional as F

from . import training
from ._cuda_graph import capture_graph
from ._optimize_batches import (
    CANDIDATE_BUCKETS,
    OptimizeBatch,
    OptimizeBatches,
    PolicyBatch,
    StagingBuffer,
)
from .model import FiniteChecks

if TYPE_CHECKING:
    from .config import TrainConfig
    from .profiling import IterationProfile
    from .recovery import Models
    from .rollout import Rollout


class _Optimizer:
    """Bind the persistent AdamW slots outside capture."""

    def __init__(self, optimizer: torch.optim.AdamW) -> None:
        self.optimizer = optimizer
        (self.group,) = optimizer.param_groups
        self.params = self.group["params"]
        self.base_lr: float = self.group["lr"]
        self.lr: Tensor | None = None
        if self.group["fused"]:
            for param in self.params:
                slot = optimizer.state[param]
                if not slot:
                    slot["step"] = torch.zeros(
                        (), device=param.device, dtype=torch.float32
                    )
                    slot["exp_avg"] = torch.zeros_like(param)
                    slot["exp_avg_sq"] = torch.zeros_like(param)
                    if self.group["amsgrad"]:
                        slot["max_exp_avg_sq"] = torch.zeros_like(param)
            self.steps = self._slots("step")
            self.moments = self._slots("exp_avg")
            self.squares = self._slots("exp_avg_sq")
            self.max_squares = (
                self._slots("max_exp_avg_sq") if self.group["amsgrad"] else []
            )
            self.lr = torch.tensor(
                self.base_lr, device=self.params[0].device, dtype=torch.float32
            )

    def set_lr(self, lr: float) -> None:
        if self.lr is not None:
            self.lr.fill_(lr)
        else:
            self.group["lr"] = lr

    def reset_lr(self) -> None:
        if self.lr is None:
            self.group["lr"] = self.base_lr

    def _slots(self, name: str) -> list[Tensor]:
        return [self.optimizer.state[param][name] for param in self.params]

    @torch.no_grad()
    def step(self, grads: tuple[Tensor, ...], found_inf: Tensor | None) -> None:
        options = self.group
        if not options["fused"]:
            for param, grad in zip(self.params, grads, strict=True):
                param.grad = grad
            try:
                self.optimizer.step()
            finally:
                self.optimizer.zero_grad(set_to_none=True)
            return
        if found_inf is None:
            torch._foreach_add_(self.steps, 1.0)
        else:
            # A list of CUDA scalars takes the TensorList overload, without
            # fetching a scalar on the host during capture or replay.
            torch._foreach_add_(self.steps, [1.0 - found_inf] * len(self.steps))
        assert self.lr is not None
        torch._fused_adamw_(
            self.params,
            grads,
            self.moments,
            self.squares,
            self.max_squares,
            self.steps,
            amsgrad=options["amsgrad"],
            lr=self.lr,
            beta1=options["betas"][0],
            beta2=options["betas"][1],
            weight_decay=options["weight_decay"],
            eps=options["eps"],
            maximize=False,
            found_inf=found_inf,
        )


def _clip(grads: tuple[Tensor, ...], maximum: float) -> Tensor:
    norms = torch._foreach_norm(grads, ord=2.0)
    total = torch.linalg.vector_norm(torch.stack(norms), ord=2.0)
    torch._foreach_mul_(grads, (maximum / (total + 1e-6)).clamp(max=1.0))
    return total


_MAX_GRAPH_ROWS = 256


class _GraphBucket:
    """Capture consumes fixed tensors; only intermediates share the graph pool."""

    def __init__(self, runtime: OptimizeRuntime, width: int) -> None:
        rows = runtime.config.minibatch_size
        options = {"device": runtime.device, "dtype": torch.float32}
        features = (
            torch.zeros((rows, _TILE_PLANES, _SUITS, _RANKS), **options),
            torch.zeros((rows, _GLOBAL_FIELDS), **options),
        )
        states = torch.empty((rows, 0), **options)  # Encoding is already staged.
        policy = None
        if width:
            inputs = DecisionInputs(
                states,
                torch.zeros((rows, width, CANDIDATE_WIDTH), **options),
                torch.zeros((rows, width), device=runtime.device, dtype=torch.bool),
            )
            inputs.mask[:, 0] = True
            policy = PolicyBatch(
                inputs,
                torch.zeros(rows, device=runtime.device, dtype=torch.int64),
                torch.zeros(rows, **options),
                torch.zeros(rows, **options),
                torch.zeros((rows, width), **options),
            )
        self.batch = OptimizeBatch(
            states, torch.zeros(rows, **options), policy, features
        )
        self.output = torch.empty(4 if width else 2, **options)
        self.width = width
        with torch.cuda.device(runtime.device):
            self.graph = capture_graph(
                runtime.capture_stream,
                runtime.graph_pool,
                # Warm libraries without advancing weights or optimizer slots.
                lambda: self._record(runtime, dry=True),
                lambda: self._record(runtime),
            )

    def _record(self, runtime: OptimizeRuntime, *, dry: bool = False) -> None:
        actor, critic = runtime._fast_batch(
            self.batch,
            nullcontext,
            nullcontext,
            nullcontext,
            dry=dry,
        )
        metrics = critic if actor is None else (*actor, *critic)
        self.output.copy_(torch.stack(metrics))

    def replay(self):
        self.graph.replay()
        # A later replay can overwrite the bucket output before diagnostics read it.
        result = self.output.clone().unbind()
        return (result[:2], result[2:]) if self.width else (None, result)


class OptimizeRuntime:
    """Keep all CUDA-only Optimize state outside the recovery commit."""

    def __init__(
        self, models: Models, config: TrainConfig, *, cuda_graphs: bool = True
    ) -> None:
        self.models = models
        self.config = config
        self.device = torch.device(config.device)
        self.fast = config.fast_optimize
        self.staging = (
            StagingBuffer(self.device) if self.device.type == "cuda" else None
        )
        self.critic_update: _Optimizer | None = None
        self.actor_update: _Optimizer | None = None
        self.entropy_coef_value: float = config.entropy_coef
        self.entropy_coef: Tensor | None = None
        if self.fast:
            self.failed = torch.zeros((), dtype=torch.bool, device=self.device)
            self.entropy_coef = torch.tensor(
                config.entropy_coef, dtype=torch.float32, device=self.device
            )
        self.format = torch.contiguous_format if self.fast else torch.channels_last
        self.graphs: dict[int, _GraphBucket] = {}
        self.graph_enabled = (
            cuda_graphs
            and self.fast
            and config.optimize_cuda == "graphs"
            and config.minibatch_size <= _MAX_GRAPH_ROWS
        )
        if self.graph_enabled:
            with torch.cuda.device(self.device):
                self.capture_stream = torch.cuda.Stream(device=self.device)
                self.graph_pool = torch.cuda.graph_pool_handle()

    def _bucket_width(self, batches, positions, ppo):
        if (
            not self.graph_enabled
            or not batches.staged_bytes
            or len(positions) != self.config.minibatch_size
        ):
            return None
        if not ppo:
            return 0
        width = batches.width(positions)
        return next((bucket for bucket in CANDIDATE_BUCKETS if width <= bucket), None)

    def _init_updates(self, ppo: bool) -> None:
        if self.critic_update is None:
            self.critic_update = _Optimizer(self.models.critic_optimizer)
        if ppo and self.actor_update is None:
            self.actor_update = _Optimizer(self.models.actor_optimizer)

    def _encode(self, network, features: tuple[Tensor, Tensor]) -> Tensor:
        return network.state_encoder._encode_features(
            *features, memory_format=self.format
        )

    def _logs(
        self, network, features, policy: PolicyBatch, checks: FiniteChecks
    ) -> Tensor:
        hidden = self._encode(network, features)
        candidates, mask = policy.inputs.candidates, policy.inputs.mask
        # Collation has already zeroed padding and guarantees a legal action.
        if self.fast:
            first, *rest = network.candidate_scorer
            width = hidden.shape[-1]
            state_term = F.linear(hidden, first.weight[:, :width], first.bias)
            candidate_term = F.linear(candidates, first.weight[:, width:])
            logits = state_term.unsqueeze(1) + candidate_term
            for layer in rest:
                logits = layer(logits)
        else:
            expanded = hidden.unsqueeze(1).expand(-1, candidates.shape[1], -1)
            logits = network.candidate_scorer(torch.cat((expanded, candidates), dim=-1))
        logs = _masked_log_softmax(logits.squeeze(-1), mask)
        checks.add(logs, "legal log probabilities must be finite", mask=mask)
        return logs

    def _reference(self, features, policy: PolicyBatch, checks: FiniteChecks) -> Tensor:
        if policy.reference_logs is not None:
            return policy.reference_logs
        with torch.no_grad():
            return self._logs(self.models.reference, features, policy, checks)

    def _values(self, features, checks: FiniteChecks) -> Tensor:
        model = self.models.critic
        values = model._value_from_encoded(self._encode(model, features))
        checks.add(values, "Critic values must be finite")
        return values

    @torch.no_grad()
    def _cache_reference(self, batches: OptimizeBatches, rows: int) -> None:
        checks = FiniteChecks()
        cache = torch.zeros(
            (rows, batches.storage_columns), device=self.device, dtype=torch.float32
        )
        for start in range(0, rows, 512):
            chunk = slice(start, start + 512)
            batch = batches.batch(chunk, training=False, width=batches.columns)
            assert batch.policy is not None and batch.features is not None
            logs = self._logs(
                self.models.reference, batch.features, batch.policy, checks
            )
            cache[chunk, : batches.columns].copy_(logs)
        checks.validate()
        batches.reference_logs = cache

    @staticmethod
    def _features(batch: OptimizeBatch) -> tuple[Tensor, Tensor]:
        return (
            batch.features
            if batch.features is not None
            else _suit_rank_features(batch.states)
        )

    def _actor_loss(self, features, policy, checks, section) -> Tensor:
        with section("forward"):
            logs = self._logs(self.models.actor, features, policy, checks)
        with section("reference"):
            reference = self._reference(features, policy, checks)
        with section("terms"):
            ratio, _, kl, entropy = training.policy_terms(
                logs,
                reference,
                policy.inputs.mask,
                policy.selected,
                policy.old_logs,
                checks=checks,
            )
            coef: float | Tensor = (
                self.entropy_coef
                if self.entropy_coef is not None
                else self.entropy_coef_value
            )
            return training.actor_loss(
                ratio, policy.advantages, kl, entropy, self.config, coef
            )

    def _critic_loss(self, batch, features, checks) -> Tensor:
        return F.huber_loss(
            self._values(features, checks),
            batch.critic_targets,
            delta=self.config.huber_delta,
        )

    def _exact_batch(self, batch, actor_section, critic_section):
        features = self._features(batch)
        models, config = self.models, self.config
        actor = None
        if batch.policy is not None:
            with actor_section("update"):
                checks = FiniteChecks()
                loss = self._actor_loss(features, batch.policy, checks, actor_section)
                norm = training.update(
                    models.actor,
                    models.actor_optimizer,
                    loss,
                    config.actor_max_grad_norm,
                    checks=checks,
                    section=actor_section,
                )
                actor = norm, loss.detach()
        with critic_section("update"):
            checks = FiniteChecks()
            with critic_section("forward"):
                loss = self._critic_loss(batch, features, checks)
            norm = training.update(
                models.critic,
                models.critic_optimizer,
                loss,
                config.critic_max_grad_norm,
                checks=checks,
                section=critic_section,
            )
        return actor, (norm, loss.detach())

    def _fast_batch(self, batch, actor_section, critic_section, section, *, dry=False):
        features = self._features(batch)
        config = self.config
        critic = self.critic_update
        actor = self.actor_update if batch.policy is not None else None
        assert critic is not None
        updates = (critic,) if actor is None else (actor, critic)
        params = critic.params if actor is None else [*actor.params, *critic.params]
        checks = FiniteChecks()
        with critic_section("forward"):
            critic_loss = self._critic_loss(batch, features, checks)
        losses = (critic_loss,)
        if actor is not None:
            actor_loss = self._actor_loss(features, batch.policy, checks, actor_section)
            losses = actor_loss, critic_loss
        with section("check"):
            for loss in losses:
                checks.add(loss, "training loss must be finite")
            guarded = all(update.group["fused"] for update in updates)
            if not guarded:
                checks.validate()
        with section("backward"):
            # Gradients are consumed inside this replay. Direct autograd outputs
            # avoid a zero plus an accumulation kernel for each .grad buffer.
            grads = torch.autograd.grad(losses, params)
            grads = tuple(
                g if g.stride() == param.stride() else g.contiguous()
                for g, param in zip(grads, params, strict=True)
            )
        with section("clip"):
            critic_grads = grads[-len(critic.params) :]
            grad_lists = (critic_grads,)
            critic_norm = _clip(critic_grads, config.critic_max_grad_norm)
            checks.add(critic_norm, "Critic gradient norm must be finite")
            if actor is not None:
                actor_grads = grads[: len(actor.params)]
                grad_lists = actor_grads, critic_grads
                actor_norm = _clip(actor_grads, config.actor_max_grad_norm)
                checks.add(actor_norm, "Actor gradient norm must be finite")
            if not guarded:
                checks.validate()
        with section("step"):
            found_inf = None
            if guarded:
                invalid = ~checks.flags().all()
                if not dry:
                    self.failed.logical_or_(invalid)
                found_inf = (
                    torch.ones_like(invalid, dtype=torch.float32)
                    if dry
                    else invalid.float()
                )
            for update, gradient in zip(updates, grad_lists, strict=True):
                update.step(gradient, found_inf)
        return (
            None if actor is None else (actor_norm.detach(), actor_loss.detach()),
            (critic_norm.detach(), critic_loss.detach()),
        )

    @torch.no_grad()
    def _evaluate(self, targets, batches) -> dict:
        checks = FiniteChecks()
        metrics = []
        rows = len(targets.rows)
        size = 512 if self.fast and batches.staged_bytes else self.config.minibatch_size
        if self.fast:
            chunks = ((slice(i, i + size), None) for i in range(0, rows, size))
        else:
            order = torch.arange(rows)
            device_order = order.to(self.device) if batches.staged_bytes else order
            chunks = zip(order.split(size), device_order.split(size), strict=True)
        for chunk, device_chunk in chunks:
            batch = batches.batch(chunk, training=False, device_positions=device_chunk)
            features = self._features(batch)
            values = self._values(features, checks)
            if batch.policy is not None:
                policy = batch.policy
                values = training.evaluation_rows(
                    values,
                    policy,
                    self._logs(self.models.actor, features, policy, checks),
                    self._reference(features, policy, checks),
                    self.config,
                    checks,
                )
            metrics.append(values.double())
        checks.validate()
        return training.evaluation_summary(torch.cat(metrics, dim=-1).cpu(), targets.mc)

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
        phase: str,
        shuffle: torch.Generator,
        profiler: IterationProfile | None = None,
        *,
        ppo_step: int = 0,
    ) -> dict:
        section = profiler.optimize_section if profiler is not None else nullcontext
        actor_section = (
            partial(section, prefix="actor_") if profiler is not None else section
        )
        critic_section = (
            partial(section, prefix="critic_") if profiler is not None else section
        )
        config = self.config
        ppo = phase == "ppo"
        critic_lr = (
            config.critic_lr_schedule.value(config.critic_optimizer.lr, ppo_step)
            if ppo
            else config.critic_optimizer.lr
        )
        actor_lr = (
            config.actor_lr_schedule.value(config.actor_optimizer.lr, ppo_step)
            if ppo
            else None
        )
        entropy_coef = (
            config.entropy_schedule.value(config.entropy_coef, ppo_step)
            if ppo
            else None
        )
        with section("prepare_targets"):
            targets = training.prepare_targets(rollout, version, config)
        rows = len(targets.rows)
        with section("stage_rollout"):
            batches = OptimizeBatches(
                targets,
                config.device,
                ppo=ppo,
                staging=self.staging,
                fast=self.fast,
                graphs=self.graph_enabled,
            )
        if profiler is not None:
            profiler.staged_rollout_bytes = batches.staged_bytes
            if ppo:
                profiler.valid_candidates = (
                    sum(len(step.candidate_features) for step in targets.rows)
                    * config.epochs
                )
        if self.fast:
            self._init_updates(ppo)
            assert self.critic_update is not None
            self.critic_update.set_lr(critic_lr)
            if ppo:
                assert self.actor_update is not None
                assert actor_lr is not None and entropy_coef is not None
                assert self.entropy_coef is not None
                self.actor_update.set_lr(actor_lr)
                self.entropy_coef.fill_(entropy_coef)
            self.failed.zero_()
            if ppo and batches.staged_bytes:
                with section("cache_reference"):
                    self._cache_reference(batches, rows)
        else:
            self.models.critic_optimizer.param_groups[0]["lr"] = critic_lr
            if ppo:
                assert actor_lr is not None and entropy_coef is not None
                self.models.actor_optimizer.param_groups[0]["lr"] = actor_lr
                self.entropy_coef_value = entropy_coef
        actor_updates, critic_updates = [], []
        try:
            for _ in range(config.epochs):
                order = torch.randperm(rows, generator=shuffle)
                device_order = (
                    order.to(self.device, non_blocking=True)
                    if batches.staged_bytes
                    else order
                )
                for positions, device_positions in zip(
                    order.split(config.minibatch_size),
                    device_order.split(config.minibatch_size),
                    strict=True,
                ):
                    size = len(positions)
                    width = self._bucket_width(batches, positions, ppo)
                    if width is not None:
                        bucket = self.graphs.get(width)
                        if bucket is None:
                            with section("graph_capture"):
                                bucket = self.graphs[width] = _GraphBucket(self, width)
                        with section("collate"):
                            batches.gather_into(bucket.batch, device_positions)
                        with section("graph_replay"):
                            actor, critic = bucket.replay()
                        if profiler is not None:
                            profiler.optimize_graph_minibatches += 1
                            profiler.padded_candidates += size * width
                    else:
                        with section("collate"):
                            batch = batches.batch(
                                positions,
                                training=True,
                                device_positions=device_positions,
                            )
                        if profiler is not None and ppo:
                            profiler.padded_candidates += (
                                batch.policy.inputs.mask.numel()
                            )
                        if self.fast:
                            actor, critic = self._fast_batch(
                                batch, actor_section, critic_section, section
                            )
                        else:
                            actor, critic = self._exact_batch(
                                batch, actor_section, critic_section
                            )
                    if actor is not None:
                        actor_updates.append((*actor, size))
                    critic_updates.append((*critic, size))
        finally:
            if self.fast:
                assert self.critic_update is not None
                self.critic_update.reset_lr()
                if ppo and self.actor_update is not None:
                    self.actor_update.reset_lr()
            else:
                self.models.critic_optimizer.param_groups[0]["lr"] = (
                    config.critic_optimizer.lr
                )
                self.models.actor_optimizer.param_groups[0]["lr"] = (
                    config.actor_optimizer.lr
                )
        with section("validate_iteration"):
            self._validate_models()
            if self.fast and bool(self.failed):
                raise ValueError("nonfinite CUDA Optimize forward, loss or gradient")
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
