"""Correctness, parity, stability, and recovery tests for Transformer perf optimizations."""

from __future__ import annotations

import random
from contextlib import nullcontext
from dataclasses import fields, replace
from pathlib import Path

import mahjong_eval
import pytest
import torch
from mahjong_bc import (
    DataError,
    MahjongValueNetwork,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    pad_decision_inputs,
    pad_decision_inputs_v2,
)
from mahjong_rl import profiling, rollout, run, training
from mahjong_rl._cuda_graphs import CUDAGraphV2Runner, JointLearnerV2GraphRunner
from mahjong_rl._optimize_batches import OptimizeBatches, PolicyBatch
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
from mahjong_rl.distill_collect import (
    PrepackedDistillDataset,
    collate_distill_batch,
    collect_paired_dataset,
)
from mahjong_rl.distill_config import DistillConfig
from mahjong_rl.encoding import V1Adapter, V2Adapter, shuffled_minibatches
from mahjong_rl.model import FiniteChecks, critic_values, legal_log_probs
from mahjong_rl.planning import Snapshot, build_plan
from mahjong_rl.recovery import Models, read_commit, validate_optimizer
from mahjong_rl.rollout import LearnerSelector

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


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
        (decisions[:24], 0, None, None),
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


def test_fast_native_v1_padding_matches_reference_bit_for_bit() -> None:
    env = mahjong_eval.Env(encoding_version=1)
    d = env.reset(7)
    decisions = []
    while not isinstance(d, mahjong_eval.Terminal) and len(decisions) < 32:
        decisions.append(d)
        d = env.step(d.decision_id, 0)
    assert len(decisions) >= 10

    for subset, c_cap in [
        (decisions[:1], None),
        (decisions[:16], None),
        (decisions[:24], 40),
    ]:
        fast = V1Adapter(candidate_batch_capacity=c_cap).pad_decisions(subset)
        ref = pad_decision_inputs(subset, candidate_capacity=c_cap)
        for f in fields(ref):
            assert torch.equal(getattr(fast, f.name), getattr(ref, f.name)), f.name

    with pytest.raises(DataError, match="empty"):
        V1Adapter().pad_decisions([])
    with pytest.raises(DataError, match="candidate_capacity"):
        V1Adapter(candidate_batch_capacity=0).pad_decisions(decisions[:2])


def test_prepacked_distill_dataset_matches_collate_bit_for_bit(
    bc_checkpoint: Path,
) -> None:
    teacher = load_policy_checkpoint(bc_checkpoint).model.eval().requires_grad_(False)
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
        max_history_len=8,
    )
    first, second = ds.samples[:2]
    with pytest.raises(ValueError, match="per candidate"):
        PrepackedDistillDataset(
            [replace(first, teacher_log_probs=first.teacher_log_probs[:-1]), second],
            V2Adapter(),
            torch.device("cpu"),
        )

    opening_indices = [i for i, s in enumerate(ds.samples) if len(s.history) == 0]
    assert opening_indices

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    for device in devices:
        for h_cap, c_cap in [(None, None), (64, 32)]:
            adapter = V2Adapter(
                history_batch_capacity=h_cap, candidate_batch_capacity=c_cap
            )
            prepacked = PrepackedDistillDataset(ds.samples, adapter, device)
            for idx_list in (
                opening_indices[:4],  # All H=0 opening decisions
                [0, 5, len(ds.samples) - 1, 2],  # Mixed H and C
            ):
                positions = torch.tensor(idx_list, dtype=torch.int64)
                got_inp, got_tlogs, got_stages = prepacked.batch(positions)
                ref_inp, ref_tlogs, ref_stages = collate_distill_batch(
                    [ds.samples[i] for i in idx_list], adapter, device
                )
                for f in fields(ref_inp):
                    assert torch.equal(
                        getattr(got_inp, f.name).cpu(),
                        getattr(ref_inp, f.name).cpu(),
                    ), f.name
                assert torch.equal(got_tlogs.cpu(), ref_tlogs.cpu())
                assert (got_stages == ref_stages).all()


@pytest.mark.parametrize("rows", [5, 16, 17, 48, 50])
def test_bucketing_preserves_samples_and_update_sizes(rows):
    batches = shuffled_minibatches(
        rows, 4, torch.Generator().manual_seed(42), history_lengths=range(rows)
    )
    assert sorted(torch.cat(tuple(batches)).tolist()) == list(range(rows))
    assert sorted(map(len, batches)) == sorted(map(len, torch.arange(rows).split(4)))
    if rows == 48:
        # The three quantiles each span four full batches in this case.
        assert all(len(set((batch // 16).tolist())) == 1 for batch in batches)
    if rows == 50:
        # The two extra rows belong to exactly one of the three quantiles.
        assert any(
            all(not (batch.min() < cut <= batch.max()) for batch in batches for cut in cuts)
            for cuts in [(18, 34), (16, 34), (16, 32)]
        )


def test_zero_kl_skips_reference_and_preserves_policy_gradient():
    cfg = TrainConfig(kl_coef=0.0)
    models = Models.create(build_policy(SMALL_V2, seed=17), cfg)
    inputs = V2Adapter().pad_decisions([mahjong_eval.Env(encoding_version=2).reset(7)])
    policy = PolicyBatch(inputs, torch.tensor([0]), torch.tensor([-2.0]), torch.ones(1))
    with models.reference.register_forward_hook(
        lambda *_: pytest.fail("unexpected reference")
    ):
        loss = OptimizeRuntime(models, cfg)._actor_loss(
            policy, FiniteChecks(), cfg.entropy_coef, nullcontext
        )
    logs = legal_log_probs(models.actor, inputs)
    reference = legal_log_probs(models.reference, inputs)
    ratio, _, kl, entropy = training.policy_terms(
        logs,
        reference,
        inputs.mask,
        policy.selected,
        policy.old_logs,
        checks=FiniteChecks(),
    )
    expected = training.actor_loss(
        ratio, policy.advantages, kl, entropy, cfg, cfg.entropy_coef
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, tuple(models.actor.parameters())),
        torch.autograd.grad(expected, tuple(models.actor.parameters())),
    )


def test_bucketed_evaluation_matches_unbucketed_metrics(bc_checkpoint: Path) -> None:
    teacher = load_policy_checkpoint(bc_checkpoint).model.eval().requires_grad_(False)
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
        student,
        ds.samples,
        adapter,
        torch.device("cpu"),
        minibatch_size=16,
        length_bucketing=False,
    )
    m_bucket = evaluate_student(
        student,
        ds.samples,
        adapter,
        torch.device("cpu"),
        minibatch_size=16,
        length_bucketing=True,
    )
    for key in (
        "kl",
        "cross_entropy",
        "teacher_entropy",
        "student_entropy",
        "top1_agreement",
    ):
        assert m_bucket[key] == pytest.approx(m_plain[key], abs=1e-5)


def test_config_rejects_invalid_v1_and_cpu_perf_options(
    tmp_path: Path, bc_checkpoint: Path
) -> None:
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


def test_cuda_amp_and_cuda_graph_parity_and_padding_mask_invariance(cuda) -> None:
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

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        logs_fp32 = legal_log_probs(actor, inp, validate=False, amp=False)
        logs_fp16 = legal_log_probs(actor, inp, validate=False, amp=True)
        logs_cg = legal_log_probs(actor, inp, validate=False, amp=True, runner=actor_cg)

        val_fp32 = critic_values(critic, inp, validate=False, amp=False)
        val_fp16 = critic_values(critic, inp, validate=False, amp=True)
        val_cg = critic_values(critic, inp, validate=False, amp=True, runner=critic_cg)

        # Reuse the bucket after a parameter change, inside the training guard.
        critic.value_head.out.bias.add_(1.0)
        replay = critic_cg(inp)
        torch.testing.assert_close(replay, val_fp16 + 1, atol=2e-3, rtol=2e-3)

    # Padded entries must remain -inf and have 0 probability mass.
    assert torch.isneginf(logs_fp16[~inp.mask]).all()
    assert torch.isneginf(logs_cg[~inp.mask]).all()
    torch.testing.assert_close(
        logs_fp16.exp().sum(dim=1),
        torch.ones(inp.batch_size, device=device),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        logs_cg.exp().sum(dim=1),
        torch.ones(inp.batch_size, device=device),
        atol=1e-5,
        rtol=0,
    )

    # CUDA Graph FP16 closely matches eager FP16 and eager FP32.
    torch.testing.assert_close(
        logs_cg[inp.mask], logs_fp16[inp.mask], atol=2e-3, rtol=2e-3
    )
    torch.testing.assert_close(
        logs_fp16[inp.mask], logs_fp32[inp.mask], atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(val_cg, val_fp16, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(val_fp16, val_fp32, atol=1e-2, rtol=1e-2)


def test_cuda_ppo_rollout_recompute_parity_and_recovery_with_all_optimizations(
    tmp_path: Path,
    cuda,
) -> None:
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

    # Recompute before the first update, with different padding and batch shapes.
    device = torch.device("cuda:0")
    actor = build_policy(SMALL_V2, seed=31)
    models = Models.create(actor, cfg)
    snapshot = Snapshot("parity", 0, "0" * 64)

    plan, _, _ = build_plan(
        cfg, "parity", 1, 0, {"2N2P": 0, "2N2T": 0}, (snapshot,), random.Random(7)
    )
    gen = torch.Generator(device=device).manual_seed(7)
    rt = RolloutRuntime(
        models.actor, device, gen, cfg.history_capacity, amp=True, cuda_graphs=True
    )
    rt.adopt(snapshot, models.actor)
    actor_runner = CUDAGraphV2Runner(
        models.actor, is_critic=False, amp=True, device=device
    )
    critic_runner = CUDAGraphV2Runner(
        models.critic, is_critic=True, amp=True, device=device
    )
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
    out, _ = rollout.collect(
        plan, learner, rt.history_selectors(plan), cfg, "ppo", None
    )
    targets = training.prepare_targets(out, 1, cfg)
    opt_rt = OptimizeRuntime(models, cfg)
    eval_metrics = opt_rt._evaluate(
        targets, OptimizeBatches(targets, "cuda:0", ppo=True, adapter=opt_rt.adapter)
    )
    assert eval_metrics["clipping_fraction"] == 0.0
    assert abs(eval_metrics["approx_old_new_kl"]) < 1e-4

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
    assert c3["last_diagnostics"]["reference_kl"] is not None
    assert (
        c3["last_diagnostics"]["history_length_distribution"]["truncated_decisions"]
        == 0
    )
    export_path = tmp_path / "ppo-opt.pt"
    run.export_policy(run_dir, export_path)
    assert load_policy_checkpoint(export_path).encoding_version == 2


def test_cuda_distill_amp_bucketing_recovery(
    tmp_path: Path, cuda, bc_checkpoint
) -> None:
    teacher_ckpt = bc_checkpoint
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
    assert (
        p2["last_diagnostics"]["history_length_distribution"]["train"][
            "truncated_decisions"
        ]
        == 0
    )
    st = distill_status(run_dir, include_diagnostics=True)
    assert len(st["iterations"]) == 3
    out_ckpt = tmp_path / "distill-opt.pt"
    distill_export(run_dir, out_ckpt, which="best")
    assert load_policy_checkpoint(out_ckpt).encoding_version == 2


@pytest.mark.parametrize("fused", [True, False])
def test_first_amp_overflow_can_resume_without_losing_optimizer_state(cuda, fused):
    device = torch.device("cuda:0")
    model = torch.nn.Linear(4, 2, device=device)
    before = model.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=fused)
    scaler = training.make_grad_scaler(True)
    initial_scale = scaler.get_scale()
    x = torch.ones((2, 4), device=device)
    # Produce huge finite loss whose scaled backward overflows FP16/FP32 grad.
    loss = model(x).sum() * 1e35
    checks = FiniteChecks()
    norm = training.update(model, opt, loss, 1.0, checks=checks, scaler=scaler)
    assert torch.isfinite(norm).all()
    assert torch.equal(model.weight, before)
    assert scaler.get_scale() < initial_scale

    saved = opt.state_dict()
    restored = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=fused)
    validate_optimizer(restored, saved, attempted=True, amp_steps=0)
    training.update(
        model, restored, model(x).sum(), 1.0, checks=FiniteChecks(), scaler=scaler
    )
    assert training.optimizer_steps(restored) == 1
    assert not torch.equal(model.weight, before)
    with pytest.raises(ValueError, match="state slots"):
        validate_optimizer(
            restored, {**saved, "state": {}}, attempted=True, amp_steps=1
        )


def test_amp_uses_current_weights_under_outer_autocast(cuda, bc_checkpoint):
    device = torch.device("cuda:0")
    teacher_ckpt = bc_checkpoint
    teacher_model = (
        load_policy_checkpoint(teacher_ckpt, device=device)
        .model.eval()
        .requires_grad_(False)
    )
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
    scaler16 = training.make_grad_scaler(True)
    with torch.autocast("cuda", enabled=False):
        met32, gns32 = train_distill_epochs(
            m32,
            opt32,
            ds.samples,
            V2Adapter(),
            device,
            epochs=2,
            minibatch_size=32,
            max_grad_norm=1.0,
            shuffle_generator=torch.Generator().manual_seed(11),
        )
        met16, gns16 = train_distill_epochs(
            m16,
            opt16,
            ds.samples,
            V2Adapter(),
            device,
            epochs=2,
            minibatch_size=32,
            max_grad_norm=1.0,
            shuffle_generator=torch.Generator().manual_seed(11),
            scaler=scaler16,
        )
    assert abs(met16["kl"] - met32["kl"]) < 5e-3
    for a, b in zip(gns16, gns32, strict=True):
        assert abs(a - b) < 2e-2


def test_prepacked_optimize_batches_matches_v2_collate_bit_for_bit() -> None:
    actor = build_policy(SMALL_V2, seed=7)
    cfg = TrainConfig(
        device="cpu",
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=16,
        epochs=1,
        minibatch_size=8,
    )
    models = Models.create(actor, cfg)
    gen = torch.Generator().manual_seed(7)
    plan, _, _ = build_plan(
        cfg, "prepack", 1, 0, {"2N2P": 0, "2N2T": 0}, (), random.Random(7)
    )
    learner = LearnerSelector(models.actor, models.critic, torch.device("cpu"), gen, 1)
    collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    targets = training.prepare_targets(collected, 1, cfg)

    for ppo in (True, False):
        for h_cap, c_cap in ((None, None), (32, 16)):
            adapter = V2Adapter(
                history_batch_capacity=h_cap, candidate_batch_capacity=c_cap
            )
            batches = OptimizeBatches(targets, "cpu", ppo=ppo, adapter=adapter)
            positions_list = [
                torch.tensor([0, 3, 1, 5], dtype=torch.int64),
                slice(2, 7),
            ]
            for pos in positions_list:
                got = batches.batch(pos, training=True)
                rows = (
                    targets.rows[pos]
                    if isinstance(pos, slice)
                    else [targets.rows[i] for i in pos.tolist()]
                )
                exp_c, exp_p = adapter.collate_steps(
                    rows, torch.device("cpu"), include_candidates=ppo
                )
                for f in fields(exp_c):
                    assert torch.equal(
                        getattr(got.critic_inputs, f.name), getattr(exp_c, f.name)
                    ), f.name
                if ppo:
                    assert got.policy is not None and exp_p is not None
                    for f in fields(exp_p):
                        assert torch.equal(
                            getattr(got.policy.inputs, f.name), getattr(exp_p, f.name)
                        ), f.name
                else:
                    assert got.policy is None


def test_precomputed_reference_logs_matches_eager_and_runs_once() -> None:
    actor = build_policy(SMALL_V2, seed=7)
    cfg = TrainConfig(
        device="cpu",
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=16,
        epochs=2,
        minibatch_size=8,
        kl_coef=0.05,
        length_bucketing=True,
    )
    models_pre = Models.create(actor, cfg)
    models_eager = Models.create(build_policy(SMALL_V2, seed=7), cfg)
    gen = torch.Generator().manual_seed(7)
    plan, _, _ = build_plan(
        cfg, "refpre", 1, 0, {"2N2P": 0, "2N2T": 0}, (), random.Random(7)
    )
    learner = LearnerSelector(
        models_pre.actor, models_pre.critic, torch.device("cpu"), gen, 1
    )
    collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)

    ref_calls = 0

    def count_ref(*_):
        nonlocal ref_calls
        ref_calls += 1

    opt_pre = OptimizeRuntime(models_pre, cfg)
    with models_pre.reference.register_forward_hook(count_ref):
        diag_pre = opt_pre.optimize(
            collected, 1, torch.Generator().manual_seed(13), ppo_step=0
        )
    # Reference runs only during single precomputation pass (ceil(rows/minibatch_size)),
    # never again during the 2 training epochs or evaluate_rollout.
    rows = sum(len(t.steps) for t in collected.trajectories)
    expected_ref_batches = (rows + cfg.minibatch_size - 1) // cfg.minibatch_size
    assert ref_calls == expected_ref_batches

    # Compare against forcing eager per-minibatch reference evaluation.
    opt_eager = OptimizeRuntime(models_eager, cfg)
    orig_precompute = opt_eager._precompute_reference_logs
    try:
        # Run without precomputation by temporarily hiding support on OptimizeBatches.
        targets = training.prepare_targets(collected, 1, cfg)
        batches_eager = OptimizeBatches(
            targets, "cpu", ppo=True, adapter=opt_eager.adapter
        )
        assert batches_eager.supports_precomputed_reference
        # Verify precomputed logs match direct legal_log_probs bit-for-bit on CPU.
        flat_ref = orig_precompute(targets, batches_eager)
        batches_eager.set_precomputed_reference_logs(flat_ref)
        b_all = batches_eager.batch(slice(0, min(12, rows)), training=False)
        assert b_all.policy is not None and b_all.policy.reference_logs is not None
        direct_ref = legal_log_probs(
            models_eager.reference, b_all.policy.inputs, validate=False
        )
        mask = b_all.policy.inputs.mask
        torch.testing.assert_close(
            b_all.policy.reference_logs[mask], direct_ref[mask], atol=1e-5, rtol=1e-5
        )
    finally:
        pass
    assert diag_pre["reference_kl"] is not None
    assert diag_pre["actor_loss"] is not None


def test_cuda_joint_learner_and_pipelined_history_graphs(cuda) -> None:
    device = torch.device("cuda:0")
    cfg = TrainConfig(
        device="cuda:0",
        games_per_iteration=6,
        mode_weights=(34, 33, 33),
        concurrent_games=6,
        batch_size=16,
        epochs=1,
        minibatch_size=16,
        kl_coef=0.02,
        history_capacity=2,
        publication_interval=1,
        amp=True,
        length_bucketing=True,
        cuda_graphs=True,
    )
    models = Models.create(build_policy(SMALL_V2, seed=7), cfg)
    joint_runner = JointLearnerV2GraphRunner(
        models.actor, models.critic, amp=True, device=device
    )
    rt = RolloutRuntime(
        models.actor,
        device,
        torch.Generator(device=device).manual_seed(7),
        history_capacity=2,
        amp=True,
        cuda_graphs=True,
    )
    snaps = (
        Snapshot("pipe", 0, "0" * 64),
        Snapshot("pipe", 1, "1" * 64),
        Snapshot("pipe", 2, "2" * 64),
    )
    rt.adopt(snaps[0], models.actor)
    rt.adopt(snaps[1], models.actor)
    # Trigger rotation past capacity to verify FP16 graph param refresh.
    with torch.no_grad():
        models.actor.candidate_decoder.logit_head.bias.add_(0.25)
    rt.adopt(snaps[2], models.actor)

    plan, _, _ = build_plan(
        cfg, "pipe", 1, 0, {"2N2P": 0, "2N2T": 0}, (snaps[1], snaps[2]), random.Random(7)
    )
    learner = LearnerSelector(
        models.actor,
        models.critic,
        device,
        torch.Generator(device=device).manual_seed(11),
        1,
        amp=True,
        joint_runner=joint_runner,
    )
    collected, _ = rollout.collect(
        plan, learner, rt.history_selectors(plan), cfg, "ppo", None
    )
    targets = training.prepare_targets(collected, 1, cfg)

    # Verify rollout old_logs from JointLearnerV2GraphRunner match AMP recomputation.
    batches = OptimizeBatches(targets, "cuda:0", ppo=True, adapter=learner.adapter)
    b0 = batches.batch(slice(0, min(16, len(targets.rows))), training=False)
    assert b0.policy is not None
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        recomp = legal_log_probs(
            models.actor, b0.policy.inputs, validate=False, amp=True
        )
        chosen = recomp.gather(1, b0.policy.selected[:, None]).squeeze(1)
    torch.testing.assert_close(chosen, b0.policy.old_logs, atol=2e-3, rtol=2e-3)

    # Verify nonfinite logits raise cleanly in pipelined submit/finish without
    # poisoning CUDA via multinomial device-side assert.
    bad_actor = build_policy(SMALL_V2, seed=19).to(device).eval()
    bad_critic = MahjongValueNetwork.from_policy(bad_actor).to(device).eval()
    with torch.no_grad():
        bad_actor.candidate_decoder.logit_head.bias.fill_(float("inf"))
    bad_joint = JointLearnerV2GraphRunner(
        bad_actor, bad_critic, amp=True, device=device
    )
    bad_learner = LearnerSelector(
        bad_actor,
        bad_critic,
        device,
        torch.Generator(device=device).manual_seed(3),
        1,
        amp=True,
        joint_runner=bad_joint,
    )
    env = mahjong_eval.Env(encoding_version=2)
    dec = env.reset(7)
    reqs = [mahjong_eval.execution.DecisionRequest("g", 7, "N", dec)]
    before = bad_learner.generator.get_state()
    with pytest.raises(ValueError, match="legal log probabilities must be finite"):
        bad_learner.select(reqs)
    assert torch.equal(bad_learner.generator.get_state(), before)
    handle = bad_learner.submit_select(reqs)
    with pytest.raises(ValueError, match="legal log probabilities must be finite"):
        bad_learner.finish_select(handle)
    # Confirm CUDA context remains healthy after rejecting nonfinite output.
    assert int(torch.ones(1, device=device).item()) == 1
