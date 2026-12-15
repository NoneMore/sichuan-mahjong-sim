"""Encoding-agnostic eager and Inductor-compiled PPO and Critic warmup optimization."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from mahjong_bc.encoding_v2 import DecisionInputsV2
from mahjong_bc.transformer import (
    _INITIAL_TEMPORAL_CACHE,
    PackedDecisionInputsV2,
    can_use_packed_attention,
)
from torch import Tensor
from torch.nn import functional as F

from . import training
from ._optimize_batches import OptimizeBatches, PolicyBatch
from .asymmetric import PrivilegedCritic, PrivilegedInputs
from .encoding import (
    PrepackedV2Table,
    V2Adapter,
    adapter_for_encoding,
    shuffled_minibatches,
)
from .model import FiniteChecks, critic_values, legal_log_probs

if TYPE_CHECKING:
    from .config import TrainConfig
    from .profiling import IterationProfile
    from .recovery import Models
    from .rollout import Rollout

_COMPILE_FALLBACK_ERRORS = (RuntimeError, AssertionError, ImportError, OSError)


def can_use_inductor(device: torch.device) -> bool:
    """Check whether CUDA Inductor + Triton compilation is supported."""
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or torch.are_deterministic_algorithms_enabled()
        or not hasattr(torch, "compile")
        or not hasattr(torch.library, "custom_op")
    ):
        return False
    try:
        from torch.utils._triton import has_triton

        return has_triton()
    except (ImportError, OSError, RuntimeError):
        return False


class OptimizeRuntime:
    """Run Critic warmup and PPO updates (eager or Inductor-compiled for v2 CUDA)."""

    def __init__(self, models: Models, config: TrainConfig) -> None:
        self.models = models
        self.config = config
        self.privileged = isinstance(models.critic, PrivilegedCritic)
        self.adapter = adapter_for_encoding(
            models.actor.encoding_version,
            max_history_len=config.max_history_len,
            history_batch_capacity=config.history_batch_capacity,
            candidate_batch_capacity=config.candidate_batch_capacity,
        )

        device = torch.device(config.device)
        self.packed = (
            config.packed_attention
            and isinstance(self.adapter, V2Adapter)
            and config.history_batch_capacity is None
            and config.candidate_batch_capacity is None
            and can_use_packed_attention(
                device,
                models.actor.config,
                torch.float16 if config.amp else torch.float32,
            )
        )
        self._actor_train_fn = self._policy_fn = self._critic_fn = None
        self._entropy_buf: Tensor | None = None
        self._last_entropy_value: float | None = None
        self._dummy_c_packed: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self._dummy_c_padded: tuple[Tensor, Tensor] | None = None
        if config.torch_compile and isinstance(self.adapter, V2Adapter):
            if can_use_inductor(device):
                self._init_compiled(device)
            else:
                warnings.warn(
                    "torch_compile requested but CUDA Inductor/Triton is unavailable; "
                    "falling back to eager Optimize",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _init_compiled(self, device: torch.device) -> None:
        config = self.config
        amp = config.amp
        actor = self.models.actor
        critic = self.models.critic
        compile_kwargs = {"backend": "inductor", "dynamic": True}

        def restore_packed(
            inputs: DecisionInputsV2 | PackedDecisionInputsV2,
            max_h_tok: Tensor | None,
        ) -> DecisionInputsV2 | PackedDecisionInputsV2:
            if max_h_tok is not None:
                return replace(
                    inputs,
                    max_history_len=max_h_tok.shape[0] - 2,
                    max_seqlen_c=inputs.candidate_mask.shape[1],
                )
            return inputs

        def policy_logs(inputs, max_h_tok, checks, model):
            inputs = restore_packed(inputs, max_h_tok)
            return legal_log_probs(model, inputs, checks=checks, validate=False, amp=amp)

        def actor_train(
            inputs, max_h_tok, checks, selected, old_logs, advantages, reference,
            entropy_coef,
        ):
            logs = policy_logs(inputs, max_h_tok, checks, actor)
            ratio, _, kl, entropy = training.policy_terms(
                logs, reference, inputs.mask, selected, old_logs, checks=checks
            )
            return training.actor_loss(
                ratio, advantages, kl, entropy, config, entropy_coef
            )

        def critic_forward(inputs, max_h_tok, checks, targets):
            inputs = restore_packed(inputs, max_h_tok)
            values = critic_values(critic, inputs, checks=checks, validate=False, amp=amp)
            if targets is None:
                return values
            return F.huber_loss(values, targets, delta=config.huber_delta)

        try:
            self._actor_train_fn = torch.compile(actor_train, **compile_kwargs)
            self._policy_fn = torch.compile(policy_logs, **compile_kwargs)
            self._critic_fn = (
                None
                if self.privileged
                else torch.compile(critic_forward, **compile_kwargs)
            )
            self._entropy_buf = torch.zeros((), dtype=torch.float32, device=device)
            # Constant dummy candidate tensors keep Critic input shapes identical
            # between Critic warmup (no candidates) and PPO (populated candidates).
            self._dummy_c_packed = (
                torch.empty((0, 6), dtype=torch.uint8, device=device),
                torch.empty((0,), dtype=torch.int32, device=device),
                torch.empty((0, 0), dtype=torch.bool, device=device),
                torch.empty((0,), dtype=torch.int64, device=device),
            )
            self._dummy_c_padded = (
                torch.empty((1, 0, 6), dtype=torch.uint8, device=device),
                torch.empty((1, 0), dtype=torch.bool, device=device),
            )
        except torch.cuda.OutOfMemoryError:
            raise
        except _COMPILE_FALLBACK_ERRORS as error:
            self._fallback_to_eager(error)

    def _fallback_to_eager(self, error: BaseException) -> None:
        warnings.warn(
            f"torch_compile failed ({type(error).__name__}: {error}); "
            "falling back to eager Optimize",
            RuntimeWarning,
            stacklevel=3,
        )
        self._actor_train_fn = self._policy_fn = self._critic_fn = None

    @property
    def compiled(self) -> bool:
        return self._actor_train_fn is not None

    def _try_compiled(
        self, fn, inputs, checks: FiniteChecks, *args, critic: bool = False
    ) -> Tensor | None:
        if fn is None:
            return None
        prepared = self._prepare_compiled_inputs(inputs, critic=critic)
        if prepared is None:
            return None
        # A failed trace must not leak partial checks into the eager retry.
        pending = FiniteChecks()
        try:
            result = fn(*prepared, pending, *args)
        except torch.cuda.OutOfMemoryError:
            raise
        except _COMPILE_FALLBACK_ERRORS as error:
            self._fallback_to_eager(error)
            return None
        checks.extend(pending)
        return result

    def _prepare_compiled_inputs(
        self,
        inputs: Tensor | DecisionInputsV2 | PackedDecisionInputsV2,
        *,
        critic: bool,
    ) -> tuple[DecisionInputsV2 | PackedDecisionInputsV2, Tensor | None] | None:
        if isinstance(inputs, PackedDecisionInputsV2):
            if inputs.max_history_len > _INITIAL_TEMPORAL_CACHE:
                return None
            # Offset by +2 so Dynamo never applies 0/1 specialization, and allocate
            # a standalone 1-D tensor to avoid duck-shaping against a shared base.
            tok = torch.empty(
                (inputs.max_history_len + 2,), dtype=torch.uint8, device="cpu"
            )
            torch._dynamo.mark_dynamic(tok, 0)
            if critic:
                assert self._dummy_c_packed is not None
                cands, cu_c, c_mask, c_slots = self._dummy_c_packed
                return (
                    replace(
                        inputs,
                        max_history_len=0,
                        max_seqlen_c=0,
                        candidates=cands,
                        cu_seqlens_c=cu_c,
                        candidate_mask=c_mask,
                        candidate_slot_indices=c_slots,
                    ),
                    tok,
                )
            return replace(inputs, max_history_len=0, max_seqlen_c=0), tok
        if isinstance(inputs, DecisionInputsV2):
            if inputs.history_mask.shape[1] > _INITIAL_TEMPORAL_CACHE:
                return None
            if critic:
                assert self._dummy_c_padded is not None
                b = inputs.tiles.shape[0]
                cands, c_mask = self._dummy_c_padded
                return (
                    replace(
                        inputs,
                        candidates=cands.expand(b, 0, 6),
                        candidate_mask=c_mask.expand(b, 0),
                    ),
                    None,
                )
            return inputs, None
        return None

    def _entropy_tensor(self, entropy_coef: float) -> Tensor:
        assert self._entropy_buf is not None
        if self._last_entropy_value != entropy_coef:
            self._entropy_buf.fill_(entropy_coef)
            self._last_entropy_value = entropy_coef
        return self._entropy_buf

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
        if self.compiled and (
            policy.reference_logs is not None or self.config.kl_coef == 0.0
        ):
            with section("forward"):
                loss = self._try_compiled(
                    self._actor_train_fn,
                    policy.inputs,
                    checks,
                    policy.selected,
                    policy.old_logs,
                    policy.advantages,
                    policy.reference_logs,
                    self._entropy_tensor(entropy_coef),
                )
            if loss is not None:
                return loss

        amp = self.config.amp
        with section("forward"):
            logs = legal_log_probs(
                self.models.actor,
                policy.inputs,
                checks=checks,
                validate=False,
                amp=amp,
            )
        reference = policy.reference_logs
        if reference is None and self.config.kl_coef > 0.0:
            with section("reference"), torch.no_grad():
                reference = legal_log_probs(
                    self.models.reference,
                    policy.inputs,
                    checks=checks,
                    validate=False,
                    amp=amp,
                )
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
        critic_inputs: Tensor
        | DecisionInputsV2
        | PackedDecisionInputsV2
        | PrivilegedInputs,
        targets: Tensor,
        checks: FiniteChecks,
    ) -> Tensor:
        loss = self._try_compiled(
            self._critic_fn, critic_inputs, checks, targets, critic=True
        )
        if loss is not None:
            return loss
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

    def _eval_policy_logs(
        self,
        model: torch.nn.Module,
        inputs: DecisionInputsV2 | PackedDecisionInputsV2,
        checks: FiniteChecks,
    ) -> Tensor:
        logs = self._try_compiled(self._policy_fn, inputs, checks, model)
        if logs is not None:
            return logs
        return legal_log_probs(
            model, inputs, checks=checks, validate=False, amp=self.config.amp
        )

    def _eval_critic_values(
        self,
        inputs: Tensor
        | DecisionInputsV2
        | PackedDecisionInputsV2
        | PrivilegedInputs,
        checks: FiniteChecks,
    ) -> Tensor:
        values = self._try_compiled(self._critic_fn, inputs, checks, None, critic=True)
        if values is not None:
            return values
        return critic_values(
            self.models.critic,
            inputs,
            checks=checks,
            validate=False,
            amp=self.config.amp,
        )

    @torch.no_grad()
    def _rollout_values(self, rollout: Rollout, version: int) -> Tensor:
        """Evaluate all rollout rows with the Critic in batched pre-update passes."""
        rows = training.rollout_rows(rollout, version)
        device = torch.device(self.config.device)
        checks = FiniteChecks()
        values: list[Tensor] = []
        batch_size = self.config.minibatch_size
        if isinstance(self.adapter, V2Adapter):
            table = PrepackedV2Table(
                rows, self.adapter, device, include_candidates=False
            )
            if self.privileged and not table.has_privileged:
                raise ValueError(
                    "privileged Critic requires training hidden state for every rollout row"
                )
            for chunk in torch.arange(len(rows)).split(batch_size):
                inputs = (
                    table.gather_privileged(chunk)
                    if self.privileged
                    else table.gather(chunk)[0]
                )
                values.append(
                    critic_values(
                        self.models.critic,
                        inputs,
                        checks=checks,
                        validate=False,
                        amp=self.config.amp,
                    )
                )
        else:
            for start in range(0, len(rows), batch_size):
                chunk = list(rows[start : start + batch_size])
                inputs, _ = self.adapter.collate_steps(
                    chunk, device, include_candidates=False
                )
                values.append(
                    critic_values(
                        self.models.critic,
                        inputs,
                        checks=checks,
                        validate=False,
                        amp=self.config.amp,
                    )
                )
        checks.validate()
        return torch.cat(values).detach().float().cpu()

    @torch.no_grad()
    def _precompute_reference_logs(self, batches: OptimizeBatches) -> None:
        table = batches.table
        assert table is not None
        # Training can introduce padding even when every evaluation batch is dense.
        flat = torch.full(
            (table.total_candidates + 1,),
            -torch.inf,
            device=table.device,
            dtype=torch.float32,
        )
        checks = FiniteChecks()
        for positions in batches.eval_positions:
            inputs, _, candidate_idx = batches.gather_inputs(positions)
            assert candidate_idx is not None
            logs = self._eval_policy_logs(self.models.reference, inputs, checks)
            # Each legal candidate is unique. All padding writes the same -inf
            # to the extra slot, never into another decision's distribution.
            flat.scatter_(0, candidate_idx.flatten(), logs.flatten())
        checks.validate()
        batches.reference_logs = flat

    @torch.no_grad()
    def _evaluate(self, batches: OptimizeBatches) -> dict:
        checks = FiniteChecks()
        metrics = []
        for positions in batches.eval_positions:
            batch = batches.batch(positions, training=False)
            values = self._eval_critic_values(batch.critic_inputs, checks)
            if batch.policy is not None:
                policy = batch.policy
                reference_logs = (
                    policy.reference_logs
                    if policy.reference_logs is not None
                    else self._eval_policy_logs(
                        self.models.reference, policy.inputs, checks
                    )
                )
                actor_logs = self._eval_policy_logs(
                    self.models.actor, policy.inputs, checks
                )
                values = training.evaluation_rows(
                    values,
                    policy,
                    actor_logs,
                    reference_logs,
                    self.config,
                    checks,
                )
            metrics.append(values.double())
        checks.validate()
        return training.evaluation_summary(
            torch.cat(metrics, dim=-1).cpu(), batches.eval_mc
        )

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
        with section("critic_values"):
            values = self._rollout_values(rollout, version)
        with section("prepare_targets"):
            targets = training.prepare_targets(rollout, version, config, values)
        out_of_sample_ev = training.explained_variance(
            values.double(), targets.mc
        )
        rows = len(targets.rows)
        with section("collate"):
            batches = OptimizeBatches(
                targets,
                config,
                ppo=ppo,
                adapter=self.adapter,
                packed=self.packed,
                privileged=self.privileged,
            )
        if ppo and config.kl_coef > 0.0 and batches.table is not None:
            with actor_section("reference"):
                self._precompute_reference_logs(batches)
        if profiler is not None:
            if batches.table is not None:
                profiler.valid_history_events = (
                    int(batches.table.history_counts.sum()) * config.epochs
                )
            if ppo:
                candidates = (
                    batches.table.total_candidates if batches.table is not None
                    else sum(step.candidate_count for step in targets.rows)
                )
                profiler.valid_candidates = candidates * config.epochs

        actor_updates, critic_updates = [], []
        models = self.models
        with self._learning_rates(critic_lr, actor_lr):
            for _ in range(config.epochs):
                for positions in shuffled_minibatches(
                    rows,
                    config.minibatch_size,
                    shuffle,
                    history_lengths=batches.history_lengths,
                ):
                    size = len(positions)
                    with section("collate"):
                        batch = batches.batch(positions, training=True)
                    if profiler is not None:
                        profile_inputs = (
                            batch.policy.inputs
                            if batch.policy is not None
                            else batch.critic_inputs
                        )
                        if isinstance(
                            profile_inputs, (DecisionInputsV2, PackedDecisionInputsV2)
                        ):
                            history = profile_inputs.history
                            profiler.padded_history_events += (
                                history.numel() // history.shape[-1]
                            )
                    if batch.policy is not None:
                        if profiler is not None:
                            candidates = batch.policy.inputs.candidates
                            profiler.padded_candidates += (
                                candidates.numel() // candidates.shape[-1]
                            )
                        assert entropy_coef is not None
                        with actor_section("update"):
                            checks = FiniteChecks()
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
                            )
                            actor_updates.append((norm, loss.detach(), size))
                    with critic_section("update"):
                        checks = FiniteChecks()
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
                        )
                        critic_updates.append((norm, loss.detach(), size))
        with section("validate_iteration"):
            self._validate_models()
        with section("evaluate_rollout"):
            diagnostics = self._evaluate(batches)
            diagnostics.update(
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                entropy_coef=entropy_coef,
                out_of_sample_explained_variance=out_of_sample_ev,
            )
            if config.amp:
                diagnostics["actor_optimizer_steps"] = training.optimizer_steps(
                    models.actor_optimizer
                )
                diagnostics["critic_optimizer_steps"] = training.optimizer_steps(
                    models.critic_optimizer
                )
            return training.update_summary(
                diagnostics,
                actor_updates,
                critic_updates,
                rows * config.epochs,
            )
