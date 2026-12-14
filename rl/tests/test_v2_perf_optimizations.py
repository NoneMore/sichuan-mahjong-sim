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
from mahjong_bc.transformer import can_use_packed_attention
from mahjong_rl import profiling, rollout, run, training
from mahjong_rl._cuda_graphs import CUDAGraphV2Runner
from mahjong_rl._optimize_batches import OptimizeBatches, PolicyBatch
from mahjong_rl._optimize_runtime import OptimizeRuntime, can_use_inductor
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
from mahjong_rl.encoding import (
    PrepackedV2Table,
    V1Adapter,
    V2Adapter,
    shuffled_minibatches,
)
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
    cfg = TrainConfig(device="cpu", packed_attention=False)
    assert TrainConfig.from_dict(cfg.to_dict()).packed_attention is False
    with pytest.raises(ValueError, match="packed_attention"):
        replace(cfg, packed_attention=1)
    with pytest.raises(ValueError, match="CUDA"):
        TrainConfig(device="cpu", amp=True)
    with pytest.raises(ValueError, match="CUDA"):
        TrainConfig(device="cpu", cuda_graphs=True)
    with pytest.raises(ValueError, match="CUDA"):
        TrainConfig(device="cpu", torch_compile=True)
    with pytest.raises(ValueError, match="torch_compile"):
        replace(cfg, torch_compile=1)
    assert TrainConfig.from_dict(cfg.to_dict()).torch_compile is False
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

    learner = LearnerSelector(
        actor, critic, device, torch.Generator(device=device).manual_seed(7), 1,
        amp=True,
        joint_runner=CUDAGraphV2Runner(actor, critic=critic, amp=True, device=device),
    )
    requests = [
        mahjong_eval.execution.DecisionRequest(str(i), 7, "N", d)
        for i, d in enumerate(decisions)
    ]
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        logs_fp32 = legal_log_probs(actor, inp, validate=False)
        logs_fp16 = legal_log_probs(actor, inp, validate=False, amp=True)
        val_fp32 = critic_values(critic, inp, validate=False)
        val_fp16 = critic_values(critic, inp, validate=False, amp=True)
        torch.testing.assert_close(logs_fp16, logs_fp32, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(val_fp16, val_fp32, atol=1e-2, rtol=1e-2)

        # Reuse one graph with changing weights while the second readback
        # is still outstanding. Each result must belong to its own replay.
        first = learner.submit_select(requests)
        critic.value_head.out.bias.add_(1.0)
        learner.joint_runner.refresh_learner()
        second = learner.submit_select(requests)
        results = [learner.finish_select(first)]
        critic.value_head.out.bias.add_(1.0)
        learner.joint_runner.refresh_learner()
        third = learner.submit_select(requests)
        results.extend([learner.finish_select(second), learner.finish_select(third)])

    for offset, choices in enumerate(results):
        indices = torch.tensor([choice.index for choice in choices], device=device)
        logs = torch.tensor([choice.metadata.log_prob for choice in choices], device=device)
        values = torch.tensor([choice.metadata.value for choice in choices], device=device)
        expected = logs_fp16.gather(1, indices[:, None]).squeeze(1)
        assert torch.isfinite(expected).all()  # No padded candidate was sampled.
        torch.testing.assert_close(logs, expected, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(values, val_fp16 + offset, atol=2e-3, rtol=2e-3)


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
    learner = LearnerSelector(
        models.actor,
        models.critic,
        device,
        gen,
        1,
        amp=True,
        joint_runner=CUDAGraphV2Runner(
            models.actor, critic=models.critic, amp=True, device=device
        ),
    )
    out, _ = rollout.collect(
        plan, learner, rt.history_selectors(plan), cfg, "ppo", None
    )
    targets = training.prepare_targets(out, 1, cfg)
    opt_rt = OptimizeRuntime(models, cfg)
    eval_metrics = opt_rt._evaluate(
        OptimizeBatches(
            targets, cfg, ppo=True, adapter=opt_rt.adapter, packed=opt_rt.packed
        )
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


def test_v2_ppo_gathers_shuffled_targets_and_reuses_one_reference_pass() -> None:
    cfg = TrainConfig(
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        minibatch_size=16,
        epochs=2,
        kl_coef=0.05,
        max_history_len=8,
        length_bucketing=True,
        candidate_batch_capacity=32,
    )
    models = Models.create(build_policy(SMALL_V2, seed=7), cfg)
    plan, _, _ = build_plan(
        cfg, "prepack", 1, 0, {"2N2P": 0, "2N2T": 0}, (), random.Random(7)
    )
    learner = LearnerSelector(
        models.actor,
        models.critic,
        torch.device("cpu"),
        torch.Generator().manual_seed(7),
        1,
        max_history_len=cfg.max_history_len,
    )
    collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    targets = training.prepare_targets(collected, 1, cfg)
    opt = OptimizeRuntime(models, cfg)
    positions = torch.tensor([len(targets.rows) - 1, 0, 3, 1])
    rows = [targets.rows[i] for i in positions.tolist()]
    for ppo in (True, False):
        batches = OptimizeBatches(targets, cfg, ppo=ppo, adapter=opt.adapter)
        batch = batches.batch(positions, training=True)
        expected, _ = opt.adapter.collate_steps(
            rows, torch.device("cpu"), include_candidates=ppo
        )
        for field in fields(expected):
            assert torch.equal(
                getattr(batch.critic_inputs, field.name), getattr(expected, field.name)
            ), field.name
        critic_targets = targets.returns if ppo else targets.mc
        assert torch.equal(batch.critic_targets, critic_targets[positions])
        if ppo:
            assert torch.equal(batch.policy.selected, targets.indices[positions])
            assert torch.equal(batch.policy.old_logs, targets.old_logs[positions])
            assert torch.equal(batch.policy.advantages, targets.advantages[positions])
        else:
            assert batch.policy is None

    reference_rows = 0

    def count_reference(_model, args, _output):
        nonlocal reference_rows
        reference_rows += args[0].batch_size

    with models.reference.register_forward_hook(count_reference):
        diagnostics = opt.optimize(
            collected, 1, torch.Generator().manual_seed(13), ppo_step=0
        )
    assert reference_rows == len(targets.rows)

    # Re-evaluate the updated policy without cached logs or length sorting.
    plain = replace(cfg, length_bucketing=False)
    eager = opt._evaluate(OptimizeBatches(targets, plain, ppo=True, adapter=opt.adapter))
    for name, value in eager.items():
        assert diagnostics[name] == pytest.approx(value, abs=1e-5)


def test_cuda_rotating_snapshots_and_invalid_graph_outputs(cuda) -> None:
    device = torch.device("cuda:0")
    actor = build_policy(SMALL_V2, seed=7).to(device).eval()
    critic = MahjongValueNetwork.from_policy(actor).to(device).eval()
    generator = torch.Generator(device=device).manual_seed(7)
    runtime = RolloutRuntime(actor, device, generator, 2, amp=True, cuda_graphs=True)
    first, other, replacement = [Snapshot("pipe", i, str(i) * 64) for i in range(3)]
    runtime.adopt(first, actor)
    runtime.adopt(other, actor)
    decision = mahjong_eval.Env(encoding_version=2).reset(7)
    requests = [mahjong_eval.execution.DecisionRequest("g", 7, "N", decision)]
    runtime.history[first].select(requests)

    # Reload the currently bound slot. A stale template or stale FP16 copy
    # would incorrectly accept the replacement's nonfinite logits.
    with torch.no_grad():
        actor.candidate_decoder.logit_head.bias.fill_(float("inf"))
    runtime.adopt(replacement, actor)
    bad = runtime.history[replacement]
    good = runtime.history[other]
    rejected = bad.submit_select(requests)
    accepted = good.submit_select(requests)
    with pytest.raises(ValueError, match="legal log probabilities must be finite"):
        bad.finish_select(rejected)
    assert good.finish_select(accepted)[0] in range(decision.candidate_count)

    learner = LearnerSelector(
        actor, critic, device, generator, 1, amp=True,
        joint_runner=CUDAGraphV2Runner(actor, critic=critic, amp=True, device=device),
    )
    before = generator.get_state()
    with pytest.raises(ValueError, match="legal log probabilities must be finite"):
        learner.select(requests)
    assert torch.equal(generator.get_state(), before)
    with torch.no_grad():
        actor.candidate_decoder.logit_head.bias.zero_()
        critic.value_head.out.bias.fill_(float("nan"))
    learner.joint_runner.refresh_learner()
    pending = learner.submit_select(requests)
    with pytest.raises(ValueError, match="Critic values must be finite"):
        learner.finish_select(pending)


def test_cuda_packed_optimize_matches_padded_updates_and_diagnostics(cuda) -> None:
    cfg = TrainConfig(
        device="cuda:0",
        games_per_iteration=4,
        mode_weights=(100, 0, 0),
        concurrent_games=4,
        batch_size=16,
        epochs=2,
        minibatch_size=32,
        kl_coef=0.02,
        entropy_coef=0.002,
        max_history_len=None,
        amp=False,
        length_bucketing=True,
    )
    device = torch.device("cuda:0")
    actor_base = build_policy(SMALL_V2, seed=41)
    models_pack = Models.create(actor_base, cfg)
    models_pad = Models.create(build_policy(SMALL_V2, seed=41), cfg)

    plan, _, _ = build_plan(
        cfg, "packed-parity", 1, 0, {"2N2P": 0, "2N2T": 0}, (), random.Random(7)
    )
    learner = LearnerSelector(
        models_pack.actor,
        models_pack.critic,
        device,
        torch.Generator(device=device).manual_seed(7),
        1,
        amp=False,
    )
    collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)

    opt_pack = OptimizeRuntime(models_pack, cfg)
    if not opt_pack.packed:
        pytest.skip("requires CUTLASS variable-length attention")
    cfg_pad = replace(cfg, packed_attention=False)
    opt_pad = OptimizeRuntime(models_pad, cfg_pad)
    assert not opt_pad.packed

    diag_pack = opt_pack.optimize(
        collected, 1, torch.Generator().manual_seed(13), ppo_step=0
    )
    diag_pad = opt_pad.optimize(
        collected, 1, torch.Generator().manual_seed(13), ppo_step=0
    )

    for key in (
        "actor_loss",
        "critic_loss",
        "reference_kl",
        "entropy",
        "explained_variance",
        "approx_old_new_kl",
    ):
        assert diag_pack[key] == pytest.approx(diag_pad[key], abs=1e-4), key
    for (name, p_pack), (_, p_pad) in zip(
        models_pack.actor.named_parameters(),
        models_pad.actor.named_parameters(),
        strict=True,
    ):
        # logit_head.bias is shift-invariant under log_softmax (true grad = 0),
        # so AdamW's eps=1e-8 can amplify ~1e-8 floating-point sign noise by ~lr/2.
        tol = 1e-3 if name.endswith("logit_head.bias") else 1e-4
        torch.testing.assert_close(p_pack, p_pad, atol=tol, rtol=tol)
    for p_pack, p_pad in zip(
        models_pack.critic.parameters(),
        models_pad.critic.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(p_pack, p_pad, atol=1e-4, rtol=1e-4)


def test_cuda_packed_forward_gradients_and_partial_graph_replay(cuda) -> None:
    device = torch.device("cuda:0")
    env = mahjong_eval.Env(encoding_version=2)
    opening = env.reset(7)
    assert len(opening.history) == 0
    decisions = [opening]
    d = opening
    while not isinstance(d, mahjong_eval.Terminal) and len(decisions) < 6:
        d = env.step(d.decision_id, 0)
        if not isinstance(d, mahjong_eval.Terminal) and d.candidate_count > 1:
            decisions.append(d)

    actor = build_policy(SMALL_V2, seed=53).to(device).eval()
    critic = MahjongValueNetwork.from_policy(actor).to(device).eval()
    runner = CUDAGraphV2Runner(actor, critic=critic, amp=True, device=device)
    adapter = V2Adapter()
    gen = torch.Generator(device=device).manual_seed(9)

    if not can_use_packed_attention(device, SMALL_V2, torch.float32):
        pytest.skip("requires CUTLASS variable-length attention")
    # Compare the production table gathers on empty and shuffled mixed histories.
    table = PrepackedV2Table(decisions, adapter, device)
    for rows in ([0], [5, 0, 3, 1]):
        positions = torch.tensor(rows)
        padded, _, _ = table.gather(positions)
        packed, _, _ = table.gather_packed(positions)
        for model in (actor, critic):
            expected = model(padded, validate=False)
            actual = model(packed, validate=False)
            if model is actor:
                expected, actual = expected[padded.mask], actual[packed.mask]
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            params = tuple(model.parameters())
            grad = torch.autograd.grad(actual.square().mean(), params)
            reference = torch.autograd.grad(expected.square().mean(), params)
            for a, b in zip(grad, reference, strict=True):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    # Reuse a partial bucket with a different ordering and empty opening history.
    if not runner._supports_packed:
        pytest.skip("requires FP16 varlen attention")
    for subset in ([opening], decisions, decisions[::-1], decisions[:5]):
        pending = runner.submit(subset, adapter, gen, pipelined=True)
        assert pending is not None
        indices, pair = pending.finish()
        staged = pending.staging.inputs
        slots = staged.candidate_slot_indices
        assert slots.unique().numel() == slots.numel()
        end = int(staged.cu_seqlens_c[-1])
        assert (slots[end:] >= staged.mask.numel()).all()
        used = sum(len(d.history) for d in subset)
        assert not staged.history_pos[used:].any()
        assert not staged.history_recency[used:].any()
        assert not staged.history_lengths[len(subset) :].any()
        assert not staged.tiles[len(subset) :].any()
        assert not staged.global_features[len(subset) :].any()
        assert pair is not None
        log_probs, values = pair
        inp = adapter.pad_decisions(subset).to(device)
        with torch.no_grad():
            ref_logs = legal_log_probs(actor, inp, validate=False, amp=True)
            ref_vals = critic_values(critic, inp, validate=False, amp=True)
        chosen_t = torch.tensor(indices, device=device)
        expected_lp = ref_logs.gather(1, chosen_t[:, None]).squeeze(1)
        torch.testing.assert_close(
            torch.tensor(log_probs, device=device), expected_lp, atol=3e-3, rtol=3e-3
        )
        torch.testing.assert_close(
            torch.tensor(values, device=device), ref_vals, atol=3e-3, rtol=3e-3
        )


@pytest.mark.parametrize(
    "op", ["_efficient_attention_forward", "_efficient_attention_backward"]
)
def test_varlen_incompatible_abi_falls_back(cuda, monkeypatch, op):
    device = torch.device("cuda:0")
    cfg = TrainConfig(device=str(device), amp=True)
    models = Models.create(build_policy(SMALL_V2, seed=7), cfg)

    def incompatible(*args):
        raise TypeError("incompatible ABI")

    monkeypatch.setattr(torch.ops.aten, op, incompatible, raising=False)
    assert not OptimizeRuntime(models, cfg).packed
    runner = CUDAGraphV2Runner(models.actor, amp=True, device=device)
    assert not runner._supports_packed
    d = mahjong_eval.Env(encoding_version=2).reset(7)
    pending = runner.submit(
        [d], V2Adapter(), torch.Generator(device=device), pipelined=True
    )
    assert pending is not None
    assert pending.finish()[0][0] in range(d.candidate_count)


def test_packed_opt_out_and_deterministic_mode(cuda):
    device = torch.device("cuda:0")
    actor = build_policy(SMALL_V2, seed=7).to(device)
    runner = CUDAGraphV2Runner(actor, amp=True, device=device, packed_attention=False)
    assert not runner._supports_packed
    torch.use_deterministic_algorithms(True)
    assert not can_use_packed_attention(device, SMALL_V2, torch.float16)
    assert not can_use_inductor(device)


def test_torch_compile_safe_eager_fallback_and_finite_errors(
    cuda, monkeypatch, tmp_path: Path
):
    device = torch.device("cuda:0")
    cfg = TrainConfig(
        device=str(device),
        games_per_iteration=2,
        concurrent_games=2,
        batch_size=8,
        mode_weights=(100, 0, 0),
        warmup_iterations=1,
        ppo_iterations=1,
        epochs=1,
        minibatch_size=16,
        amp=True,
        length_bucketing=True,
        torch_compile=True,
    )
    assert TrainConfig.from_dict(cfg.to_dict()).torch_compile is True

    # 1) Unavailable Inductor/Triton falls back cleanly to eager with a warning.
    monkeypatch.setattr(
        "mahjong_rl._optimize_runtime.can_use_inductor", lambda _dev: False
    )
    models = Models.create(build_policy(SMALL_V2, seed=7), cfg)
    with pytest.warns(RuntimeWarning, match="falling back to eager"):
        rt = OptimizeRuntime(models, cfg)
    assert not rt.compiled
    res = run.train(None, tmp_path / "fallback-probe", config=cfg, model_config=SMALL_V2)
    assert res["progress"]["ppo"] == 1

    # 2) Runtime failure during first compiled call falls back cleanly to eager.
    monkeypatch.setattr(
        "mahjong_rl._optimize_runtime.can_use_inductor", lambda _dev: True
    )

    def broken_compile(fn, **kwargs):
        def _boom(*args, **kw):
            raise RuntimeError("synthetic inductor compile failure")

        return _boom

    monkeypatch.setattr(torch, "compile", broken_compile)
    models2 = Models.create(build_policy(SMALL_V2, seed=7), cfg)
    rt2 = OptimizeRuntime(models2, cfg)
    assert rt2.compiled
    plan, _, _ = build_plan(cfg, "fb", 1, 0, {}, (), random.Random(7))
    learner = LearnerSelector(
        models2.actor,
        models2.critic,
        device,
        torch.Generator(device=device).manual_seed(7),
        1,
        amp=True,
    )
    roll, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    with pytest.warns(RuntimeWarning, match="synthetic inductor compile failure"):
        diag = rt2.optimize(roll, 1, torch.Generator().manual_seed(7), ppo_step=0)
    assert not rt2.compiled
    assert diag["actor_loss"] is not None

    # 3) Nonfinite forward values still raise ValueError (never swallowed by fallback).
    def nan_compile(fn, **kwargs):
        if fn.__name__ != "actor_train":
            return fn

        def _nan_actor(*args, **kw):
            loss = torch.tensor(float("nan"), device=device, requires_grad=True)
            flags = torch.tensor([False, True, True, True, True], device=device)
            return loss, flags

        return _nan_actor

    monkeypatch.setattr(torch, "compile", nan_compile)
    models3 = Models.create(build_policy(SMALL_V2, seed=7), cfg)
    rt3 = OptimizeRuntime(models3, cfg)
    with pytest.raises(ValueError, match="legal log probabilities must be finite"):
        rt3.optimize(roll, 1, torch.Generator().manual_seed(7), ppo_step=0)


@pytest.mark.parametrize("packed", [True, False])
def test_cuda_inductor_optimize_parity_and_recovery(cuda, tmp_path: Path, packed: bool):
    device = torch.device("cuda:0")
    if not can_use_inductor(device):
        pytest.skip("requires CUDA Inductor + Triton")
    cfg_base = TrainConfig(
        device=str(device),
        games_per_iteration=4,
        concurrent_games=4,
        batch_size=16,
        mode_weights=(100, 0, 0),
        warmup_iterations=1,
        ppo_iterations=2,
        epochs=2,
        minibatch_size=16,
        kl_coef=0.02,
        amp=True,
        length_bucketing=True,
        cuda_graphs=True,
        packed_attention=packed,
        torch_compile=False,
    )
    cfg_comp = replace(cfg_base, torch_compile=True)
    actor0 = build_policy(SMALL_V2, seed=19)
    m_eager = Models.create(actor0, cfg_base)
    m_comp = Models.create(build_policy(SMALL_V2, seed=19), cfg_comp)
    rt_eager = OptimizeRuntime(m_eager, cfg_base)
    rt_comp = OptimizeRuntime(m_comp, cfg_comp)
    assert rt_comp.compiled
    if packed:
        assert rt_eager.packed and rt_comp.packed

    plan, _, _ = build_plan(cfg_base, "ind", 1, 0, {}, (), random.Random(7))
    learner = LearnerSelector(
        m_eager.actor,
        m_eager.critic,
        device,
        torch.Generator(device=device).manual_seed(7),
        1,
        amp=True,
    )
    roll, _ = rollout.collect(plan, learner, {}, cfg_base, "ppo", None)
    d_eager = rt_eager.optimize(roll, 1, torch.Generator().manual_seed(7), ppo_step=0)
    d_comp = rt_comp.optimize(roll, 1, torch.Generator().manual_seed(7), ppo_step=0)
    assert d_comp["actor_loss"] == pytest.approx(d_eager["actor_loss"], abs=5e-3)
    assert d_comp["critic_loss"] == pytest.approx(d_eager["critic_loss"], abs=5e-3)
    # Models are never wrapped in OptimizedModule, preserving checkpoint keys.
    assert not any(k.startswith("_orig_mod.") for k in m_comp.actor.state_dict())
    assert not any(k.startswith("_orig_mod.") for k in m_comp.critic.state_dict())

    if packed:
        # Full train + resume roundtrip with torch_compile enabled.
        run_dir = tmp_path / "inductor-run"
        run.train(
            None,
            run_dir,
            config=cfg_comp,
            model_config=SMALL_V2,
            iteration_limit=2,
        )
        res = run.resume(run_dir)
        assert res["progress"]["ppo"] == 2
        assert read_commit(run_dir)["config"]["torch_compile"] is True
