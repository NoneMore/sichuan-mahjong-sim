"""Correctness, parity, stability, and recovery tests for Transformer perf optimizations."""

from __future__ import annotations

import copy
from dataclasses import fields
from pathlib import Path

import mahjong_eval
import pytest
import torch
from mahjong_bc import (
    ROLE_POLICY,
    MahjongValueNetwork,
    ModelConfig,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    pad_decision_inputs_v2,
    save_checkpoint,
)
from mahjong_rl import profiling, rollout, run, training
from mahjong_rl._cuda_graphs import CUDAGraphV2Runner
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl._rollout_runtime import RolloutRuntime
from mahjong_rl.config import AdamWConfig, TrainConfig
from mahjong_rl.distill import (
    distill_export,
    distill_resume,
    distill_status,
    distill_train,
    evaluate_student,
    train_distill_epochs,
)
from mahjong_rl.distill_collect import collect_paired_dataset
from mahjong_rl.distill_config import DistillConfig
from mahjong_rl.distill_loss import masked_kl_terms
from mahjong_rl.encoding import V2Adapter, bucketed_minibatches
from mahjong_rl.model import FiniteChecks, critic_values, legal_log_probs
from mahjong_rl.planning import Snapshot, build_plan
from mahjong_rl.recovery import Models, read_commit
from mahjong_rl.rollout import LearnerSelector

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA GPU",
)


def _make_v1_teacher(path: Path, seed: int = 13) -> Path:
    cfg = ModelConfig(
        architecture="suit-rank-resnet",
        state_hidden=(64,),
        scorer_hidden=(32,),
        activation="relu",
    )
    model = build_policy(cfg, seed=seed).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


def _relax_cuda_determinism():
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    return prev_det, prev_warn


def _restore_cuda_determinism(prev_det: bool, prev_warn: bool) -> None:
    torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


def test_fast_native_v2_padding_matches_reference_bit_for_bit() -> None:
    env = mahjong_eval.Env(encoding_version=2)
    d = env.reset(7)
    decisions = []
    while not isinstance(d, mahjong_eval.Terminal) and len(decisions) < 40:
        decisions.append(d)
        d = env.step(d.decision_id, 0)
    assert len(decisions) >= 10
    assert len(decisions[0].history) == 0  # Opening exchange has H=0

    for subset, max_h, h_cap, c_cap in [
        (decisions[:1], None, None, None),  # H=0 batch
        (decisions[:16], None, None, None),
        (decisions[:24], 16, None, None),
        (decisions[:24], None, 64, 32),
    ]:
        adapter = V2Adapter(
            max_history_len=max_h,
            history_batch_capacity=h_cap,
            candidate_batch_capacity=c_cap,
        )
        fast = adapter.pad_decisions(subset)
        ref = pad_decision_inputs_v2(
            subset,
            max_history_len=max_h,
            history_capacity=h_cap,
            candidate_capacity=c_cap,
        )
        for f in fields(ref):
            assert torch.equal(getattr(fast, f.name), getattr(ref, f.name)), f.name


def test_bucketed_minibatches_visits_every_sample_once_without_truncation() -> None:
    lengths = [0, 0, 1, 5, 100, 2, 50, 88, 12, 0, 120, 45, 7, 3]
    gen = torch.Generator().manual_seed(42)
    batches = bucketed_minibatches(lengths, 4, gen)
    seen = [idx for b in batches for idx in b.tolist()]
    assert sorted(seen) == list(range(len(lengths)))
    # Most chunks have tight length spread compared to global [0, 120].
    spreads = [max(lengths[i] for i in b.tolist()) - min(lengths[i] for i in b.tolist()) for b in batches]
    assert sum(spreads) < 120 * len(batches) / 2


def test_kl_coef_zero_skips_reference_forward_with_identical_updates() -> None:
    model_a = build_policy(SMALL_V2, seed=17)
    model_b = copy.deepcopy(model_a)

    cfg = TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 1, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=16,
        kl_coef=0.0,
        entropy_coef=0.01,
    )
    models_a = Models.create(model_a, cfg)
    models_b = Models.create(model_b, cfg)

    snapshot = Snapshot("kl0", 0, "0" * 64)
    import random

    plan, _, _ = build_plan(
        cfg, "kl0", 1, 0, {"2N2P": 0, "2N2T": 0}, (snapshot,), random.Random(7)
    )
    gen = torch.Generator().manual_seed(11)
    rt = RolloutRuntime(models_a.actor, torch.device("cpu"), gen, 1)
    rt.adopt(snapshot, models_a.actor)
    learner = LearnerSelector(models_a.actor, models_a.critic, torch.device("cpu"), gen, 1)
    out, _ = rollout.collect(plan, learner, rt.history_selectors(plan), cfg, "ppo", None)

    ref_calls_during_train = 0
    orig_ref_forward = models_a.reference.forward
    in_evaluate = False

    def counted_ref(*args, **kwargs):
        nonlocal ref_calls_during_train
        if not in_evaluate:
            ref_calls_during_train += 1
        return orig_ref_forward(*args, **kwargs)

    models_a.reference.forward = counted_ref  # type: ignore[method-assign]
    opt_a = OptimizeRuntime(models_a, cfg)
    orig_eval = opt_a._evaluate

    def wrapped_eval(*args, **kwargs):
        nonlocal in_evaluate
        in_evaluate = True
        try:
            return orig_eval(*args, **kwargs)
        finally:
            in_evaluate = False

    opt_a._evaluate = wrapped_eval  # type: ignore[method-assign]
    diag_a = opt_a.optimize(out, 1, torch.Generator().manual_seed(5), ppo_step=0)
    assert ref_calls_during_train == 0
    assert diag_a["reference_kl"] is not None

    # Compare against explicitly computing kl with kl_coef=0.0 via monkeypatch.
    opt_b = OptimizeRuntime(models_b, cfg)
    orig_actor_loss = opt_b._actor_loss

    def forced_ref_actor_loss(policy, checks, entropy_coef, section):
        logs = legal_log_probs(models_b.actor, policy.inputs, checks=checks, validate=False)
        with torch.no_grad():
            ref = legal_log_probs(models_b.reference, policy.inputs, checks=checks, validate=False)
        ratio, _, kl, entropy = training.policy_terms(
            logs, ref, policy.inputs.mask, policy.selected, policy.old_logs, checks=checks
        )
        return training.actor_loss(ratio, policy.advantages, kl, entropy, cfg, entropy_coef)

    opt_b._actor_loss = forced_ref_actor_loss  # type: ignore[method-assign]
    diag_b = opt_b.optimize(out, 1, torch.Generator().manual_seed(5), ppo_step=0)

    for k, v in models_a.actor.state_dict().items():
        torch.testing.assert_close(v, models_b.actor.state_dict()[k], rtol=0, atol=0)
    assert diag_a["actor_loss"] == pytest.approx(diag_b["actor_loss"], abs=1e-7)
    assert diag_a["reference_kl"] == pytest.approx(diag_b["reference_kl"], abs=1e-7)


def test_bucketed_evaluation_matches_unbucketed_exact_metrics(tmp_path: Path) -> None:
    teacher_ckpt = _make_v1_teacher(tmp_path / "teacher.pt")
    teacher = load_policy_checkpoint(teacher_ckpt).model.eval().requires_grad_(False)
    ds = collect_paired_dataset(
        teacher,
        torch.device("cpu"),
        torch.Generator().manual_seed(7),
        split="train",
        seed_cursor=0,
        num_games=2,
        concurrent_games=2,
        batch_size=16,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
    )
    student = build_policy(SMALL_V2, seed=9)
    adapter = V2Adapter()
    m_plain = evaluate_student(
        student, ds.samples, adapter, torch.device("cpu"), minibatch_size=16, length_bucketing=False
    )
    m_bucket = evaluate_student(
        student, ds.samples, adapter, torch.device("cpu"), minibatch_size=16, length_bucketing=True
    )
    for key in ("kl", "cross_entropy", "teacher_entropy", "student_entropy", "top1_agreement"):
        assert m_bucket[key] == pytest.approx(m_plain[key], abs=1e-5)


def test_config_rejects_invalid_v1_and_cpu_perf_options(tmp_path: Path, bc_checkpoint: Path) -> None:
    with pytest.raises(ValueError, match="CUDA"):
        TrainConfig(device="cpu", amp=True)
    with pytest.raises(ValueError, match="CUDA"):
        TrainConfig(device="cpu", cuda_graphs=True)
    with pytest.raises(ValueError, match="CUDA"):
        DistillConfig(device="cpu", amp=True)
    with pytest.raises(ValueError, match="Encoding v2"):
        run.train(
            bc_checkpoint,
            tmp_path / "v1-bucket",
            config=TrainConfig(length_bucketing=True),
        )


@CUDA
def test_cuda_amp_and_cuda_graph_parity_and_padding_mask_invariance() -> None:
    prev = _relax_cuda_determinism()
    try:
        device = torch.device("cuda:0")
        env = mahjong_eval.Env(encoding_version=2)
        d = env.reset(7)
        decisions = []
        while not isinstance(d, mahjong_eval.Terminal) and len(decisions) < 24:
            if d.candidate_count > 1:
                decisions.append(d)
            d = env.step(d.decision_id, 0)

        adapter = V2Adapter()
        inp = adapter.pad_decisions(decisions).to(device)
        actor = build_policy(TransformerConfig(), seed=7).to(device).eval()
        critic = MahjongValueNetwork.from_policy(actor).to(device).eval()

        actor_cg = CUDAGraphV2Runner(actor, is_critic=False, amp=True, device=device)
        critic_cg = CUDAGraphV2Runner(critic, is_critic=True, amp=True, device=device)

        with torch.no_grad():
            logs_fp32 = legal_log_probs(actor, inp, validate=False, amp=False)
            logs_fp16 = legal_log_probs(actor, inp, validate=False, amp=True)
            logs_cg = legal_log_probs(actor, inp, validate=False, amp=True, runner=actor_cg)

            val_fp32 = critic_values(critic, inp, validate=False, amp=False)
            val_fp16 = critic_values(critic, inp, validate=False, amp=True)
            val_cg = critic_values(critic, inp, validate=False, amp=True, runner=critic_cg)

        # Padded entries must remain -inf and have 0 probability mass.
        assert torch.isneginf(logs_fp16[~inp.mask]).all()
        assert torch.isneginf(logs_cg[~inp.mask]).all()
        torch.testing.assert_close(
            logs_fp16.exp().sum(dim=1), torch.ones(inp.batch_size, device=device), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(
            logs_cg.exp().sum(dim=1), torch.ones(inp.batch_size, device=device), atol=1e-5, rtol=0
        )

        # CUDA Graph FP16 closely matches eager FP16 and eager FP32.
        torch.testing.assert_close(logs_cg[inp.mask], logs_fp16[inp.mask], atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(logs_fp16[inp.mask], logs_fp32[inp.mask], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(val_cg, val_fp16, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(val_fp16, val_fp32, atol=1e-2, rtol=1e-2)
    finally:
        _restore_cuda_determinism(*prev)


@CUDA
def test_cuda_ppo_rollout_recompute_parity_and_recovery_with_all_optimizations(
    tmp_path: Path,
) -> None:
    prev = _relax_cuda_determinism()
    try:
        cfg = TrainConfig(
            device="cuda:0",
            games_per_iteration=4,
            mode_weights=(2, 1, 1),
            concurrent_games=4,
            batch_size=16,
            warmup_iterations=1,
            ppo_iterations=2,
            epochs=2,
            minibatch_size=32,
            kl_coef=0.0,
            entropy_coef=0.002,
            history_capacity=2,
            publication_interval=1,
            max_history_len=None,
            amp=True,
            length_bucketing=True,
            cuda_graphs=True,
        )

        # 1) Verify rollout vs PPO recomputation parity before any update.
        device = torch.device("cuda:0")
        actor = build_policy(SMALL_V2, seed=31)
        models = Models.create(actor, cfg)
        snapshot = Snapshot("parity", 0, "0" * 64)
        import random

        plan, _, _ = build_plan(
            cfg, "parity", 1, 0, {"2N2P": 0, "2N2T": 0}, (snapshot,), random.Random(7)
        )
        gen = torch.Generator(device=device).manual_seed(7)
        rt = RolloutRuntime(
            models.actor, device, gen, cfg.history_capacity, amp=True, cuda_graphs=True
        )
        rt.adopt(snapshot, models.actor)
        actor_runner = CUDAGraphV2Runner(models.actor, is_critic=False, amp=True, device=device)
        critic_runner = CUDAGraphV2Runner(models.critic, is_critic=True, amp=True, device=device)
        learner = LearnerSelector(
            models.actor,
            models.critic,
            device,
            gen,
            1,
            amp=True,
            actor_runner=actor_runner,
            critic_runner=critic_runner,
        )
        out, _ = rollout.collect(plan, learner, rt.history_selectors(plan), cfg, "ppo", None)
        targets = training.prepare_targets(out, 1, cfg)
        opt_rt = OptimizeRuntime(models, cfg)
        eval_metrics = opt_rt._evaluate(
            targets, OptimizeBatches(targets, "cuda:0", ppo=True, adapter=opt_rt.adapter)
        )
        assert eval_metrics["clipping_fraction"] == 0.0
        assert abs(eval_metrics["approx_old_new_kl"]) < 1e-4

        # 2) Full train -> interrupt -> resume -> verify-history -> export with AMP + Bucketing + CUDA Graphs.
        run_dir = tmp_path / "ppo-opt"
        prof_dir = tmp_path / "ppo-opt-prof"
        run.train(None, run_dir, config=cfg, model_config=SMALL_V2, iteration_limit=1)
        c1 = read_commit(run_dir)
        assert "grad_scalers" in c1
        assert c1["progress"]["warmup"] == 1

        res = run.resume(
            run_dir,
            profiling=profiling.ProfileOptions(prof_dir, skip=1, iterations=1),
        )
        assert res["progress"]["ppo"] == 2
        assert run.verify_history(run_dir)["verified_iterations"] == 3
        c3 = read_commit(run_dir)
        assert c3["last_diagnostics"]["history_length_distribution"]["truncated_decisions"] == 0
        export_path = tmp_path / "ppo-opt.pt"
        run.export_policy(run_dir, export_path)
        assert load_policy_checkpoint(export_path).encoding_version == 2
    finally:
        _restore_cuda_determinism(*prev)


@CUDA
def test_cuda_distill_amp_bucketing_recovery_and_overflow_safety(tmp_path: Path) -> None:
    prev = _relax_cuda_determinism()
    try:
        teacher_ckpt = _make_v1_teacher(tmp_path / "teacher.pt")
        cfg = DistillConfig(
            device="cuda:0",
            iterations=2,
            games_per_iteration=4,
            val_games=2,
            concurrent_games=4,
            batch_size=16,
            epochs=2,
            minibatch_size=32,
            optimizer=AdamWConfig(lr=3e-4),
            max_history_len=None,
            amp=True,
            length_bucketing=True,
        )
        run_dir = tmp_path / "distill-opt"
        p1 = distill_train(
            teacher_ckpt, run_dir, config=cfg, student_config=SMALL_V2, iteration_limit=1
        )
        assert p1["progress"]["iteration"] == 1
        p2 = distill_resume(run_dir, iterations=3)
        assert p2["progress"]["iteration"] == 3
        assert p2["last_diagnostics"]["history_length_distribution"]["train"]["truncated_decisions"] == 0
        st = distill_status(run_dir, include_diagnostics=True)
        assert len(st["iterations"]) == 3
        out_ckpt = tmp_path / "distill-opt.pt"
        distill_export(run_dir, out_ckpt, which="best")
        assert load_policy_checkpoint(out_ckpt).encoding_version == 2

        # Verify GradScaler handles synthetic gradient overflow without corrupting weights.
        device = torch.device("cuda:0")
        model = torch.nn.Linear(4, 2, device=device)
        before = model.weight.detach().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=65536.0, enabled=True)
        x = torch.ones((2, 4), device=device)
        # Produce huge finite loss whose scaled backward overflows FP16/FP32 grad.
        loss = (model(x).sum() * 1e35)
        checks = FiniteChecks()
        norm = training.update(
            model, opt, loss, 1.0, checks=checks, scaler=scaler, defer_checks=True
        )
        assert torch.isfinite(norm).all()
        assert torch.equal(model.weight, before)
        assert scaler.get_scale() < 65536.0

        # Regression test: AMP must never reuse stale cached FP16 weights across steps
        # even when invoked under an outer torch.autocast("cuda", enabled=False).
        teacher_model = load_policy_checkpoint(teacher_ckpt, device=device).model.eval().requires_grad_(False)
        ds = collect_paired_dataset(
            teacher_model,
            device,
            torch.Generator(device=device).manual_seed(7),
            split="train",
            seed_cursor=0,
            num_games=4,
            concurrent_games=4,
            batch_size=32,
            decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
        )
        m32 = build_policy(SMALL_V2, seed=7).to(device)
        m16 = build_policy(SMALL_V2, seed=7).to(device)
        opt32 = torch.optim.AdamW(m32.parameters(), lr=1e-3, fused=True)
        opt16 = torch.optim.AdamW(m16.parameters(), lr=1e-3, fused=True)
        scaler16 = torch.amp.GradScaler("cuda", enabled=True)
        with torch.autocast("cuda", enabled=False):
            met32, gns32 = train_distill_epochs(
                m32, opt32, ds.samples, V2Adapter(), device,
                epochs=2, minibatch_size=32, max_grad_norm=1.0,
                shuffle_generator=torch.Generator().manual_seed(11),
                amp=False,
            )
            met16, gns16 = train_distill_epochs(
                m16, opt16, ds.samples, V2Adapter(), device,
                epochs=2, minibatch_size=32, max_grad_norm=1.0,
                shuffle_generator=torch.Generator().manual_seed(11),
                amp=True, scaler=scaler16,
            )
        assert abs(met16["kl"] - met32["kl"]) < 5e-3
        for a, b in zip(gns16, gns32, strict=True):
            assert abs(a - b) < 2e-2
    finally:
        _restore_cuda_determinism(*prev)
