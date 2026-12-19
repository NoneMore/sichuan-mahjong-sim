"""Encoding-agnostic eager and Inductor-compiled PPO and Critic warmup optimization."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from mahjong_bc.encoding_v2 import SUIT_PERMUTATIONS, DecisionInputsV2
from mahjong_bc.transformer import (
    _INITIAL_TEMPORAL_CACHE,
    MahjongTransformerPolicy,
    PackedDecisionInputsV2,
    can_use_packed_attention,
)
from torch import Tensor
from torch.nn import functional as F

from . import training
from ._optimize_batches import OptimizeBatches, PolicyBatch, permute_optimize_batch
from .belief_aux import (
    BeliefAuxEvalAccumulator,
    BeliefAuxOutputs,
    belief_aux_loss,
    belief_aux_outputs,
    belief_aux_task_losses,
)
from .distributional import (
    hl_gauss_cross_entropy,
    support_coverage_stats,
)
from .encoding import (
    CriticInputs,
    V2Adapter,
    adapter_for_encoding,
    shuffled_minibatches,
)
from .model import (
    FiniteChecks,
    actor_static_tokens,
    critic_logits,
    critic_values,
    hl_gauss_head,
    legal_log_probs,
    legal_log_probs_with_static_tokens,
)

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
        self._belief_aux_eval_fn = None
        self._entropy_buf: Tensor | None = None
        self._last_entropy_value: float | None = None
        self._dummy_c_packed: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self._dummy_c_padded: tuple[Tensor, Tensor] | None = None
        self._execution = Counter()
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
        belief_aux = self.models.belief_aux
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
            logs = legal_log_probs(model, inputs, checks=checks, validate=False, amp=amp)
            return logs, torch.compiler.is_compiling()

        def actor_train(
            inputs, max_h_tok, checks, selected, old_logs, advantages, reference,
            entropy_coef,
        ):
            logs, compiled = policy_logs(inputs, max_h_tok, checks, actor)
            ratio, _, kl, entropy = training.policy_terms(
                logs, reference, inputs.mask, selected, old_logs, checks=checks
            )
            loss = training.actor_loss(
                ratio, advantages, kl, entropy, config, entropy_coef
            )
            return loss, compiled

        def actor_train_with_aux(
            inputs,
            max_h_tok,
            checks,
            selected,
            old_logs,
            advantages,
            reference,
            entropy_coef,
            hand_counts,
            active_mask,
            wait_mask,
            shape_tenpai,
            legal_hu_ready,
            danger_mask,
            tile_danger,
        ):
            inputs = restore_packed(inputs, max_h_tok)
            assert isinstance(actor, MahjongTransformerPolicy)
            assert belief_aux is not None
            logs, static_tokens = legal_log_probs_with_static_tokens(
                actor, inputs, checks=checks, validate=False, amp=amp
            )
            ratio, _, kl, entropy = training.policy_terms(
                logs, reference, inputs.mask, selected, old_logs, checks=checks
            )
            ppo_loss = training.actor_loss(
                ratio, advantages, kl, entropy, config, entropy_coef
            )
            aux_loss = belief_aux_loss(
                belief_aux,
                static_tokens,
                opponent_hand_counts=hand_counts,
                opponent_active_mask=active_mask,
                opponent_wait_mask=wait_mask,
                opponent_shape_tenpai=shape_tenpai,
                opponent_legal_hu_ready=legal_hu_ready,
                deal_in_danger_mask=danger_mask,
                tile_deal_in_danger=tile_danger,
                hand_coef=config.belief_aux_hand_coef,
                tenpai_coef=config.belief_aux_tenpai_coef,
                danger_coef=config.belief_aux_danger_coef,
                checks=checks,
                amp=amp,
            )
            return ppo_loss + aux_loss, torch.compiler.is_compiling()

        def belief_aux_eval(inputs, max_h_tok, checks):
            inputs = restore_packed(inputs, max_h_tok)
            assert isinstance(actor, MahjongTransformerPolicy)
            assert belief_aux is not None
            static_tokens = actor_static_tokens(actor, inputs, validate=False, amp=amp)
            outputs = belief_aux_outputs(
                belief_aux, static_tokens, checks=checks, amp=amp
            )
            return outputs, torch.compiler.is_compiling()

        dist_head = hl_gauss_head(critic)

        def critic_forward(inputs, max_h_tok, checks, targets):
            inputs = restore_packed(inputs, max_h_tok)
            if dist_head is not None:
                logits = critic_logits(
                    critic, inputs, checks=checks, validate=False, amp=amp
                )
                if targets is not None:
                    return dist_head.loss(logits, targets), torch.compiler.is_compiling()
                return logits, torch.compiler.is_compiling()
            values = critic_values(critic, inputs, checks=checks, validate=False, amp=amp)
            if targets is not None:
                values = F.huber_loss(values, targets, delta=config.huber_delta)
            return values, torch.compiler.is_compiling()

        try:
            self._actor_train_fn = torch.compile(
                actor_train_with_aux if belief_aux is not None else actor_train,
                **compile_kwargs,
            )
            self._policy_fn = torch.compile(policy_logs, **compile_kwargs)
            self._entropy_buf = torch.zeros((), dtype=torch.float32, device=device)
            if belief_aux is not None:
                self._belief_aux_eval_fn = torch.compile(
                    belief_aux_eval, **compile_kwargs
                )
            need_dummy_candidates = (
                config.critic_architecture != "privileged" or belief_aux is not None
            )
            if need_dummy_candidates:
                # Constant dummy candidate tensors keep state-only input shapes
                # identical between Critic warmup, PPO Critic, and belief aux eval.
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
            if config.critic_architecture == "privileged":
                return
            self._critic_fn = torch.compile(critic_forward, **compile_kwargs)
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
        self._belief_aux_eval_fn = None

    @property
    def compiled(self) -> bool:
        return self._actor_train_fn is not None

    def _record_execution(self, kind: str, eager_reason: str | None = None) -> None:
        if self.config.torch_compile:
            self._execution[kind, eager_reason] += 1

    def execution_stats(self) -> dict:
        """Snapshot calls since the start of the current Optimize iteration."""
        calls = {}
        reasons = {}
        kinds = (
            ("actor_train", "actor_eval", "belief_aux_eval", "critic_train", "critic_eval")
            if self.models.belief_aux is not None
            else ("actor_train", "actor_eval", "critic_train", "critic_eval")
        )
        for kind in kinds:
            eager = {
                reason: count
                for (name, reason), count in self._execution.items()
                if name == kind and reason is not None
            }
            calls[kind] = {
                "compiled": self._execution[kind, None],
                "eager": sum(eager.values()),
            }
            if eager:
                reasons[kind] = eager
        return {
            "compiled_initialized": self.compiled,
            "packed_attention": self.packed,
            "privileged_critic_eager": (
                self.config.critic_architecture == "privileged"
                and self._critic_fn is None
            ),
            "calls": calls,
            "eager_reasons": reasons,
        }

    def _try_compiled(
        self,
        fn,
        inputs,
        checks: FiniteChecks,
        *args,
        critic: bool = False,
        kind: str,
    ) -> Any:
        if fn is None:
            self._record_execution(kind, "compiled_function_unavailable")
            return None
        prepared = self._prepare_compiled_inputs(inputs, critic=critic)
        if prepared is None:
            self._record_execution(kind, "uncompiled_input")
            return None
        # A failed trace must not leak partial checks into the eager retry.
        pending = FiniteChecks()
        try:
            # Dynamo can bypass a compiled callable without raising (e.g. cache limits).
            result, compiled = fn(*prepared, pending, *args)
        except torch.cuda.OutOfMemoryError:
            raise
        except _COMPILE_FALLBACK_ERRORS as error:
            self._fallback_to_eager(error)
            self._record_execution(kind, "runtime_fallback")
            return None
        checks.extend(pending)
        self._record_execution(kind, None if compiled else "compiler_bypassed")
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
        reference = policy.reference_logs
        if (
            self.compiled
            and reference is None
            and self.config.kl_coef > 0.0
            and isinstance(policy.inputs, (DecisionInputsV2, PackedDecisionInputsV2))
        ):
            with section("reference"), torch.no_grad():
                reference = self._eval_policy_logs(
                    self.models.reference, policy.inputs, checks
                )
        belief_aux = self.models.belief_aux
        if self.compiled and (reference is not None or self.config.kl_coef == 0.0):
            with section("forward"):
                if belief_aux is not None:
                    bt = policy.belief_targets
                    assert bt is not None
                    extra_args = (
                        bt.opponent_hand_counts,
                        bt.opponent_active_mask,
                        bt.opponent_wait_mask,
                        bt.opponent_shape_tenpai,
                        bt.opponent_legal_hu_ready,
                        bt.deal_in_danger_mask,
                        bt.tile_deal_in_danger,
                    )
                else:
                    extra_args = ()
                loss = self._try_compiled(
                    self._actor_train_fn,
                    policy.inputs,
                    checks,
                    policy.selected,
                    policy.old_logs,
                    policy.advantages,
                    reference,
                    self._entropy_tensor(entropy_coef),
                    *extra_args,
                    kind="actor_train",
                )
            if loss is not None:
                return loss
        else:
            self._record_execution(
                "actor_train",
                "compiled_function_unavailable"
                if not self.compiled
                else "reference_not_precomputed",
            )

        amp = self.config.amp
        static_tokens: Tensor | None = None
        with section("forward"):
            if belief_aux is not None:
                assert isinstance(self.models.actor, MahjongTransformerPolicy)
                assert isinstance(
                    policy.inputs, (DecisionInputsV2, PackedDecisionInputsV2)
                )
                logs, static_tokens = legal_log_probs_with_static_tokens(
                    self.models.actor,
                    policy.inputs,
                    checks=checks,
                    validate=False,
                    amp=amp,
                )
            else:
                logs = legal_log_probs(
                    self.models.actor,
                    policy.inputs,
                    checks=checks,
                    validate=False,
                    amp=amp,
                )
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
            ppo_loss = training.actor_loss(
                ratio, policy.advantages, kl, entropy, self.config, entropy_coef
            )
            if belief_aux is None:
                return ppo_loss
            assert static_tokens is not None
            bt = policy.belief_targets
            assert bt is not None
            aux_loss = belief_aux_loss(
                belief_aux,
                static_tokens,
                opponent_hand_counts=bt.opponent_hand_counts,
                opponent_active_mask=bt.opponent_active_mask,
                opponent_wait_mask=bt.opponent_wait_mask,
                opponent_shape_tenpai=bt.opponent_shape_tenpai,
                opponent_legal_hu_ready=bt.opponent_legal_hu_ready,
                deal_in_danger_mask=bt.deal_in_danger_mask,
                tile_deal_in_danger=bt.tile_deal_in_danger,
                hand_coef=self.config.belief_aux_hand_coef,
                tenpai_coef=self.config.belief_aux_tenpai_coef,
                danger_coef=self.config.belief_aux_danger_coef,
                checks=checks,
                amp=amp,
            )
            return ppo_loss + aux_loss

    def _critic_loss(
        self,
        critic_inputs: CriticInputs,
        targets: Tensor,
        checks: FiniteChecks,
    ) -> Tensor:
        loss = self._try_compiled(
            self._critic_fn,
            critic_inputs,
            checks,
            targets,
            critic=True,
            kind="critic_train",
        )
        if loss is not None:
            return loss
        dist_head = hl_gauss_head(self.models.critic)
        if dist_head is not None:
            logits = critic_logits(
                self.models.critic,
                critic_inputs,
                checks=checks,
                validate=False,
                amp=self.config.amp,
            )
            return dist_head.loss(logits, targets)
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
        logs = self._try_compiled(
            self._policy_fn, inputs, checks, model, kind="actor_eval"
        )
        if logs is not None:
            return logs
        return legal_log_probs(
            model, inputs, checks=checks, validate=False, amp=self.config.amp
        )

    def _eval_belief_aux(
        self,
        inputs: DecisionInputsV2 | PackedDecisionInputsV2,
        checks: FiniteChecks,
    ) -> BeliefAuxOutputs:
        outputs = self._try_compiled(
            self._belief_aux_eval_fn,
            inputs,
            checks,
            critic=True,
            kind="belief_aux_eval",
        )
        if outputs is not None:
            return outputs
        assert isinstance(self.models.actor, MahjongTransformerPolicy)
        assert self.models.belief_aux is not None
        static_tokens = actor_static_tokens(
            self.models.actor, inputs, validate=False, amp=self.config.amp
        )
        return belief_aux_outputs(
            self.models.belief_aux, static_tokens, checks=checks, amp=self.config.amp
        )

    @torch.no_grad()
    def _eval_belief_aux_rollout(
        self, batches: OptimizeBatches, *, record_baselines: bool
    ) -> tuple[dict, dict | None]:
        assert batches.table is not None
        acc = BeliefAuxEvalAccumulator(
            hand_coef=self.config.belief_aux_hand_coef,
            tenpai_coef=self.config.belief_aux_tenpai_coef,
            danger_coef=self.config.belief_aux_danger_coef,
        )
        checks = FiniteChecks()
        for positions in batches.eval_positions:
            inputs, idx, _ = batches.gather_inputs(positions, state_only=True)
            targets = batches.table.gather_belief_targets(idx)
            outputs = self._eval_belief_aux(inputs, checks)
            acc.update(outputs, targets, record_baselines=record_baselines)
        checks.validate()
        return acc.losses_summary(), (
            acc.baselines_summary() if record_baselines else None
        )

    def _shared_encoder_grad_probe(
        self,
        batches: OptimizeBatches,
        targets: training.Targets,
        entropy_coef: float,
    ) -> dict:
        """Measure pre-update PPO vs weighted auxiliary gradient scale on state_encoder."""
        assert isinstance(self.models.actor, MahjongTransformerPolicy)
        assert self.models.belief_aux is not None
        assert batches.table is not None
        rows = len(targets.rows)
        sample_count = min(256, rows)
        pos = torch.linspace(0, rows - 1, steps=sample_count, dtype=torch.float64).long()
        inputs, idx, _ = batches.table.gather(pos)
        bt = batches.table.gather_belief_targets(idx)
        device = torch.device(self.config.device)
        selected = targets.indices[pos].to(device)
        old_logs = targets.old_logs[pos].to(device)
        advantages = targets.advantages[pos].to(device)

        encoder_params = tuple(
            p for p in self.models.actor.state_encoder.parameters() if p.requires_grad
        )

        def flatten_grads(grads: tuple[Tensor | None, ...]) -> Tensor:
            return torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).reshape(-1).double()
                    for g, p in zip(grads, encoder_params, strict=True)
                ]
            )

        with torch.enable_grad():
            checks = FiniteChecks()
            logs, static_tokens = legal_log_probs_with_static_tokens(
                self.models.actor, inputs, checks=checks, validate=False, amp=False
            )
            reference = None
            if self.config.kl_coef > 0.0:
                with torch.no_grad():
                    reference = legal_log_probs(
                        self.models.reference,
                        inputs,
                        checks=checks,
                        validate=False,
                        amp=False,
                    )
            ratio, _, kl, entropy = training.policy_terms(
                logs, reference, inputs.mask, selected, old_logs, checks=checks
            )
            ppo_loss = training.actor_loss(
                ratio, advantages, kl, entropy, self.config, entropy_coef
            )
            task_losses = belief_aux_task_losses(
                self.models.belief_aux,
                static_tokens,
                opponent_hand_counts=bt.opponent_hand_counts,
                opponent_active_mask=bt.opponent_active_mask,
                opponent_wait_mask=bt.opponent_wait_mask,
                opponent_shape_tenpai=bt.opponent_shape_tenpai,
                opponent_legal_hu_ready=bt.opponent_legal_hu_ready,
                deal_in_danger_mask=bt.deal_in_danger_mask,
                tile_deal_in_danger=bt.tile_deal_in_danger,
                checks=checks,
                amp=False,
            )
            checks.validate()
            coefs = {
                "hand": self.config.belief_aux_hand_coef,
                "tenpai": self.config.belief_aux_tenpai_coef,
                "danger": self.config.belief_aux_danger_coef,
            }
            active_tasks = [(name, coefs[name] * loss) for name, loss in task_losses.items()]
            g_ppo = flatten_grads(
                torch.autograd.grad(
                    ppo_loss, encoder_params, retain_graph=True, allow_unused=True
                )
            )
            g_aux = torch.zeros_like(g_ppo)
            task_norms: dict[str, float] = {}
            for i, (name, weighted_loss) in enumerate(active_tasks):
                retain = i + 1 < len(active_tasks)
                g_task = flatten_grads(
                    torch.autograd.grad(
                        weighted_loss,
                        encoder_params,
                        retain_graph=retain,
                        allow_unused=True,
                    )
                )
                g_aux = g_aux + g_task
                task_norms[f"{name}_norm"] = float(g_task.norm().item())

        ppo_norm = float(g_ppo.norm().item())
        aux_norm = float(g_aux.norm().item())
        ratio_val = aux_norm / ppo_norm if ppo_norm > 0.0 else None
        cosine_val = (
            float(torch.dot(g_ppo, g_aux).item() / (ppo_norm * aux_norm))
            if ppo_norm > 0.0 and aux_norm > 0.0
            else None
        )
        stats: dict[str, object] = {
            "rows": sample_count,
            "ppo_norm": ppo_norm,
            "aux_norm": aux_norm,
            "aux_to_ppo_ratio": ratio_val,
            "ppo_aux_cosine": cosine_val,
            **task_norms,
        }
        training.finite_state(stats, "shared encoder gradient probe")
        return stats

    def _eval_critic_logits(
        self,
        inputs: CriticInputs,
        checks: FiniteChecks,
    ) -> Tensor:
        logits = self._try_compiled(
            self._critic_fn,
            inputs,
            checks,
            None,
            critic=True,
            kind="critic_eval",
        )
        if logits is not None:
            return logits
        return critic_logits(
            self.models.critic,
            inputs,
            checks=checks,
            validate=False,
            amp=self.config.amp,
        )

    def _eval_critic_values(
        self,
        inputs: CriticInputs,
        checks: FiniteChecks,
    ) -> Tensor:
        dist_head = hl_gauss_head(self.models.critic)
        if dist_head is not None:
            logits = self._eval_critic_logits(inputs, checks)
            values = dist_head.expected_value(logits)
            checks.add(values, "Critic values must be finite")
            return values
        values = self._try_compiled(
            self._critic_fn,
            inputs,
            checks,
            None,
            critic=True,
            kind="critic_eval",
        )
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
    def _rollout_values(self, batches: OptimizeBatches) -> Tensor:
        checks = FiniteChecks()
        dist_head = hl_gauss_head(self.models.critic)
        if dist_head is not None:
            logits_chunks: list[Tensor] = []
            values_chunks: list[Tensor] = []
            for pos in batches.eval_positions:
                logits = self._eval_critic_logits(batches.valuation_inputs(pos), checks)
                values = dist_head.expected_value(logits)
                checks.add(values, "Critic values must be finite")
                logits_chunks.append(logits.float().cpu())
                values_chunks.append(values)
            checks.validate()
            batches.eval_pre_logits = torch.cat(logits_chunks)
            ordered = torch.cat(values_chunks).float().cpu()
            return torch.empty_like(ordered).index_copy_(0, batches.eval_order, ordered)
        values = [
            self._eval_critic_values(batches.valuation_inputs(pos), checks)
            for pos in batches.eval_positions
        ]
        checks.validate()
        # Evaluation buckets are sorted by history length, GAE is trajectory-major.
        ordered = torch.cat(values).float().cpu()
        return torch.empty_like(ordered).index_copy_(0, batches.eval_order, ordered)

    def _prepare_batches(
        self, rollout: Rollout, version: int, *, ppo: bool, section=nullcontext
    ) -> tuple[OptimizeBatches, training.Targets, Tensor]:
        with section("collate"):
            rows = training.rollout_rows(rollout, version)
            batches = OptimizeBatches(
                rows,
                self.config,
                ppo=ppo,
                adapter=self.adapter,
                packed=self.packed,
            )
        with section("critic_values"):
            values = self._rollout_values(batches)
        with section("prepare_targets"):
            targets = training.prepare_targets(rollout, rows, self.config, values)
            batches.bind_targets(targets)
        return batches, targets, values

    def actor_gradient_groups(
        self,
        batches: OptimizeBatches,
        targets: training.Targets,
        positions: Sequence[Tensor],
        advantages: Tensor,
    ) -> Iterator[Tensor]:
        """Pre-update score gradients, without KL, entropy, AMP or clipping."""
        actor = self.models.actor
        params = tuple(p for p in actor.parameters() if p.requires_grad)
        device = torch.device(self.config.device)
        for pos in positions:
            # Padded FP32 also works on devices with FP16-only packed attention.
            if batches.table is not None:
                inputs = batches.table.gather(pos)[0]
            else:
                _, inputs = batches.v1_inputs(pos, include_candidates=True)
                assert inputs is not None
            selected = targets.indices[pos].to(device)
            with torch.enable_grad():
                logs = legal_log_probs(actor, inputs, validate=False)
                chosen = logs.gather(1, selected[:, None]).squeeze(1)
                loss = -(chosen * advantages[pos].to(device)).mean()
                grads = torch.autograd.grad(loss, params)
            yield torch.nn.utils.parameters_to_vector(grads)

    def _actor_gradient_probe(
        self, batches: OptimizeBatches, targets: training.Targets, ppo_step: int
    ) -> dict:
        groups = training.gradient_probe_positions(
            targets.rows,
            seed=self.config.run_seed + ppo_step,
            max_rows=min(128, self.config.minibatch_size),
        )
        if not groups:
            return {"actor_gradient_groups": 0}
        stats = training.gradient_statistics(
            self.actor_gradient_groups(batches, targets, groups, targets.advantages)
        )
        stats["actor_gradient_rows_per_group"] = len(groups[0])
        training.finite_state(stats, "actor gradient probe")
        return stats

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
        dist_head = hl_gauss_head(self.models.critic)
        metrics = []
        post_mc_ce_sums: list[Tensor] = []
        post_target_ce_sums: list[Tensor] = []
        offset = 0
        for positions in batches.eval_positions:
            batch = batches.batch(positions, training=False)
            if dist_head is not None:
                logits = self._eval_critic_logits(batch.critic_inputs, checks)
                values = dist_head.expected_value(logits)
                checks.add(values, "Critic values must be finite")
                chunk_len = len(positions)
                mc_slice = batches.eval_mc[offset : offset + chunk_len].to(
                    logits.device
                )
                tgt_slice = batches.eval_critic_targets[offset : offset + chunk_len].to(
                    logits.device
                )
                post_mc_ce_sums.append(
                    dist_head.loss(logits, mc_slice, reduction="sum").double()
                )
                post_target_ce_sums.append(
                    dist_head.loss(logits, tgt_slice, reduction="sum").double()
                )
                offset += chunk_len
            else:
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
        summary = training.evaluation_summary(
            torch.cat(metrics, dim=-1).cpu(), batches.eval_mc
        )
        if dist_head is not None:
            mc_total, tgt_total = torch.stack(
                (torch.stack(post_mc_ce_sums).sum(), torch.stack(post_target_ce_sums).sum())
            ).tolist()
            summary["distributional_critic"] = {
                "post_mc_ce": mc_total / offset,
                "post_target_ce": tgt_total / offset,
            }
        return summary

    def _validate_models(self) -> None:
        models = self.models
        states: list[tuple[object, str]] = [
            (models.actor_optimizer.state, "updated optimizer (Actor)"),
            (models.critic_optimizer.state, "updated optimizer (Critic)"),
            (models.actor.state_dict(), "updated model (Actor)"),
            (models.critic.state_dict(), "updated model (Critic)"),
        ]
        if models.belief_aux is not None:
            assert models.belief_aux_optimizer is not None
            states.append(
                (models.belief_aux_optimizer.state, "updated optimizer (belief aux)")
            )
            states.append(
                (models.belief_aux.state_dict(), "updated model (belief aux)")
            )
        training._validate_states(*states)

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
        self._execution.clear()
        batches, targets, values = self._prepare_batches(
            rollout, version, ppo=ppo, section=section
        )
        out_of_sample_ev = training.explained_variance(values, targets.mc)
        out_of_sample_mae = training.value_mae(values, targets.mc)
        dist_head = hl_gauss_head(self.models.critic)
        dist_oos: dict[str, object] | None = None
        if dist_head is not None:
            pre_logits = batches.eval_pre_logits
            batches.eval_pre_logits = None
            assert pre_logits is not None
            edges_cpu = dist_head.bin_edges.cpu()
            oos_mc_ce = float(
                hl_gauss_cross_entropy(
                    pre_logits,
                    batches.eval_mc,
                    edges_cpu,
                    v_min=dist_head.v_min,
                    v_max=dist_head.v_max,
                    sigma=dist_head.sigma,
                    reduction="mean",
                )
                .double()
                .item()
            )
            oos_target_ce = float(
                hl_gauss_cross_entropy(
                    pre_logits,
                    batches.eval_critic_targets,
                    edges_cpu,
                    v_min=dist_head.v_min,
                    v_max=dist_head.v_max,
                    sigma=dist_head.sigma,
                    reduction="mean",
                )
                .double()
                .item()
            )
            del pre_logits
            dist_oos = {
                "kind": "hl_gauss",
                "num_bins": dist_head.num_bins,
                "v_min": dist_head.v_min,
                "v_max": dist_head.v_max,
                "sigma": dist_head.sigma,
                "oos_target_ce": oos_target_ce,
                "oos_mc_ce": oos_mc_ce,
                "target_support": support_coverage_stats(
                    batches.eval_critic_targets,
                    v_min=dist_head.v_min,
                    v_max=dist_head.v_max,
                ),
                "mc_support": support_coverage_stats(
                    batches.eval_mc,
                    v_min=dist_head.v_min,
                    v_max=dist_head.v_max,
                ),
            }
        rows = len(targets.rows)
        if (
            ppo
            and config.kl_coef > 0.0
            and not config.actor_suit_augmentation
            and batches.table is not None
        ):
            with actor_section("reference"):
                self._precompute_reference_logs(batches)
        if profiler is not None:
            if batches.table is not None and (ppo or config.critic_architecture == "full"):
                profiler.valid_history_events = (
                    int(batches.table.history_counts.sum()) * config.epochs
                )
            if ppo:
                candidates = (
                    batches.table.total_candidates if batches.table is not None
                    else sum(step.candidate_count for step in targets.rows)
                )
                profiler.valid_candidates = candidates * config.epochs

        probe = {}
        interval = config.actor_gradient_probe_interval
        if interval and ppo_step is not None and (ppo_step + 1) % interval == 0:
            with section("actor_gradient_probe"):
                probe = self._actor_gradient_probe(batches, targets, ppo_step)

        belief_aux_oos = belief_aux_baselines = shared_encoder_grad = None
        models = self.models
        if ppo and models.belief_aux is not None:
            assert entropy_coef is not None
            with section("belief_aux_oos"):
                belief_aux_oos, belief_aux_baselines = self._eval_belief_aux_rollout(
                    batches, record_baselines=True
                )
            # Match scheduled Actor probes; interval zero retains legacy B diagnostics.
            if not interval or (ppo_step is not None and (ppo_step + 1) % interval == 0):
                with section("belief_aux_grad_probe"):
                    shared_encoder_grad = self._shared_encoder_grad_probe(
                        batches, targets, entropy_coef
                    )

        actor_updates, critic_updates = [], []
        aux_grad_norms: list[Tensor] = []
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
                        permute_actor = bool(
                            config.actor_suit_augmentation and batch.policy is not None
                        )
                        permute_critic = bool(config.critic_suit_augmentation)
                        if permute_actor or permute_critic:
                            perm_idx = int(
                                torch.randint(
                                    len(SUIT_PERMUTATIONS), (), generator=shuffle
                                ).item()
                            )
                            batch = permute_optimize_batch(
                                batch,
                                SUIT_PERMUTATIONS[perm_idx],
                                permute_actor=permute_actor,
                                permute_critic=permute_critic,
                            )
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
                            if models.belief_aux is not None:
                                assert models.belief_aux_optimizer is not None
                                norm, aux_norm = training.update_with_aux(
                                    models.actor,
                                    models.actor_optimizer,
                                    models.belief_aux,
                                    models.belief_aux_optimizer,
                                    loss,
                                    config.actor_max_grad_norm,
                                    checks=checks,
                                    section=actor_section,
                                    scaler=models.actor_scaler,
                                )
                                aux_grad_norms.append(aux_norm)
                            else:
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
                out_of_sample_value_mae=out_of_sample_mae,
                **probe,
            )
            if dist_oos is not None:
                post_dist = diagnostics.get("distributional_critic", {})
                diagnostics["distributional_critic"] = {
                    **dist_oos,
                    **post_dist,
                }
            if ppo and models.belief_aux is not None:
                belief_aux_post, _ = self._eval_belief_aux_rollout(
                    batches, record_baselines=False
                )
                aux_norms_list = (
                    torch.stack(aux_grad_norms).tolist() if aux_grad_norms else []
                )
                aux_grad_mean, aux_grad_var = training._norm_statistics(aux_norms_list)
                diagnostics["belief_aux"] = {
                    "oos": belief_aux_oos,
                    "post": belief_aux_post,
                    "baselines": belief_aux_baselines,
                    "grad_norm_mean": aux_grad_mean,
                    "grad_norm_variance": aux_grad_var,
                    "shared_encoder_grad": shared_encoder_grad,
                }
            if config.torch_compile:
                diagnostics["compile_execution"] = self.execution_stats()
            if config.amp:
                diagnostics["actor_optimizer_steps"] = training.optimizer_steps(
                    models.actor_optimizer
                )
                diagnostics["critic_optimizer_steps"] = training.optimizer_steps(
                    models.critic_optimizer
                )
                if models.belief_aux_optimizer is not None:
                    diagnostics["belief_aux_optimizer_steps"] = (
                        training.optimizer_steps(models.belief_aux_optimizer)
                    )
            return training.update_summary(
                diagnostics,
                actor_updates,
                critic_updates,
                rows * config.epochs,
            )
