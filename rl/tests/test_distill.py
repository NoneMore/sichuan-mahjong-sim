"""Verification suite for Encoding v1 -> Encoding v2 Transformer policy distillation."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import mahjong_eval
import pytest
import torch
from mahjong_bc import (
    ROLE_POLICY,
    STAGE_NAMES,
    ModelConfig,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    save_checkpoint,
)
from mahjong_eval.inference import FrozenPolicy
from mahjong_rl import cli
from mahjong_rl.config import AdamWConfig, ScheduleConfig, TrainConfig
from mahjong_rl.distill import (
    DISTILL_DIAGNOSTICS_LOG,
    distill_evaluate_arena,
    distill_export,
    distill_resume,
    distill_status,
    distill_train,
    evaluate_student,
    train_distill_epochs,
)
from mahjong_rl.distill_collect import (
    PrepackedDistillDataset,
    collect_paired_dataset,
)
from mahjong_rl.distill_config import DistillConfig
from mahjong_rl.distill_loss import (
    masked_kl_terms,
    verify_paired_decision_alignment,
)
from mahjong_rl.encoding import V2Adapter
from mahjong_rl.run import export_policy as rl_export_policy
from mahjong_rl.run import train as rl_train

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_TRACE_FIXTURE = (
    REPO_ROOT / "crates" / "python" / "tests" / "fixtures" / "v2_trace_seed_61.json"
)
TINY_TRANSFORMER = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)


def _make_v1_resnet_checkpoint(path: Path, *, seed: int = 13) -> Path:
    cfg = ModelConfig(
        architecture="suit-rank-resnet",
        state_hidden=(64,),
        scorer_hidden=(32,),
        activation="relu",
    )
    model = build_policy(cfg, seed=seed).eval()
    save_checkpoint(path, model, role=ROLE_POLICY, metrics={"source": "test-resnet"})
    return path


def test_paired_semantic_candidate_alignment_all_stages() -> None:
    fixture = json.loads(V2_TRACE_FIXTURE.read_text(encoding="utf-8"))
    env = mahjong_eval.Env(decision_limit=fixture["decision_limit"], paired=True)
    decision = env.reset(fixture["seed"])

    stages_seen: set[int] = set()
    sample_multi = None
    for expected in fixture["decisions"]:
        assert isinstance(decision, mahjong_eval.PairedDecision)
        verify_paired_decision_alignment(decision.v1, decision.v2)
        stages_seen.add(decision.stage)
        if decision.candidate_count >= 2 and sample_multi is None:
            sample_multi = decision
        decision = env.step(decision.decision_id, expected["chosen_index"])

    assert stages_seen == set(range(len(STAGE_NAMES)))
    assert sample_multi is not None

    # Perturbing candidate order in v2 must trigger an alignment failure.
    swapped_v2 = type(
        "SwappedV2",
        (),
        {
            "decision_id": sample_multi.v2.decision_id,
            "actor_seat": sample_multi.v2.actor_seat,
            "stage": sample_multi.v2.stage,
            "candidate_count": sample_multi.v2.candidate_count,
            "candidates": sample_multi.v2.candidates[[1, 0, *range(2, sample_multi.candidate_count)]],
        },
    )()
    with pytest.raises(ValueError, match="canonical semantic candidates mismatch"):
        verify_paired_decision_alignment(sample_multi.v1, swapped_v2)


def test_masked_kl_identities_padding_invariance_and_analytical_gradients() -> None:
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    teacher_logits = torch.tensor(
        [
            [1.2, -0.4, 99.0, -99.0],
            [0.1, 0.7, -0.3, 50.0],
            [-0.5, 0.2, 0.9, -1.1],
        ],
        dtype=torch.float32,
    )
    teacher_log_probs = torch.log_softmax(
        teacher_logits.masked_fill(~mask, float("-inf")), dim=-1
    )

    # 1) Exact zero KL when student logits equal teacher log-probs + constant shift.
    shifted_student = teacher_log_probs.masked_fill(~mask, 0.0) + torch.tensor(
        [[3.5], [-2.0], [0.75]]
    )
    shifted_student = shifted_student.masked_fill(~mask, 12345.0)
    zero_terms = masked_kl_terms(shifted_student, teacher_log_probs, mask)
    torch.testing.assert_close(zero_terms.kl, torch.zeros(3), atol=1e-6, rtol=0.0)
    assert bool(zero_terms.top1_agreement.all())
    torch.testing.assert_close(
        zero_terms.cross_entropy,
        zero_terms.kl + zero_terms.teacher_entropy,
        atol=1e-6,
        rtol=1e-6,
    )

    # 2) Nonzero KL, padded logit invariance (including NaN/extreme values), and exact grad.
    base_student = torch.tensor(
        [
            [-0.8, 0.9, 0.0, 0.0],
            [0.4, -0.2, 0.5, 0.0],
            [0.3, -0.6, 0.1, 0.7],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    perturbed_student = base_student.detach().clone()
    perturbed_student[~mask] = torch.tensor([1e9, -1e9, float("nan")])
    perturbed_student.requires_grad_(True)

    t1 = masked_kl_terms(base_student, teacher_log_probs, mask)
    t2 = masked_kl_terms(perturbed_student, teacher_log_probs, mask)
    assert bool((t1.kl > 0).all())
    torch.testing.assert_close(t1.kl, t2.kl, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(t1.cross_entropy, t2.cross_entropy, atol=1e-6, rtol=1e-6)
    assert torch.equal(t1.top1_agreement, t2.top1_agreement)

    t1.kl.mean().backward()
    t2.kl.mean().backward()
    assert base_student.grad is not None and perturbed_student.grad is not None
    assert torch.isfinite(base_student.grad).all()
    assert torch.isfinite(perturbed_student.grad).all()
    torch.testing.assert_close(base_student.grad, perturbed_student.grad, atol=1e-6, rtol=1e-6)

    # Analytical gradient: d(mean KL)/d(z_i) = (p_S - p_T) / B on valid entries, 0 on padded.
    p_s = torch.softmax(base_student.detach().masked_fill(~mask, float("-inf")), dim=-1)
    p_t = teacher_log_probs.exp()
    expected_grad = torch.where(mask, (p_s - p_t) / 3.0, torch.zeros_like(p_s))
    torch.testing.assert_close(base_student.grad, expected_grad, atol=1e-6, rtol=1e-6)
    assert torch.equal(base_student.grad[~mask], torch.zeros_like(base_student.grad[~mask]))

    # A tie must pick the lowest legal index, not just any shared maximum.
    tie_mask = torch.tensor([[False, True, True]])
    tie_student = torch.tensor([[5.0, 1.0, 1.0]])
    tie_teacher = torch.log_softmax(torch.tensor([[-torch.inf, 1.0, 0.5]]), dim=-1)
    assert masked_kl_terms(tie_student, tie_teacher, tie_mask).top1_agreement.item()


def test_transformer_kl_and_gradients_invariant_to_history_and_candidate_padding(
    tmp_path: Path,
) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt")
    teacher = load_policy_checkpoint(teacher_ckpt).model.eval().requires_grad_(False)
    dataset = collect_paired_dataset(
        teacher,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(5),
        split="train",
        seed_cursor=0,
        num_games=1,
        concurrent_games=1,
        batch_size=8,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
    )
    batch = dataset.samples[:8]
    model_a = build_policy(TINY_TRANSFORMER, seed=19)
    model_b = copy.deepcopy(model_a)

    adapter_tight = V2Adapter()
    adapter_padded = V2Adapter(history_batch_capacity=256, candidate_batch_capacity=64)

    device = torch.device("cpu")
    positions = torch.arange(len(batch))
    inputs_a, t_logs_a, _ = PrepackedDistillDataset(batch, adapter_tight, device).batch(
        positions
    )
    inputs_b, t_logs_b, _ = PrepackedDistillDataset(batch, adapter_padded, device).batch(
        positions
    )
    assert inputs_b.history_capacity >= 256
    assert inputs_b.candidate_count >= 64

    loss_a = masked_kl_terms(model_a(inputs_a), t_logs_a, inputs_a.candidate_mask).kl.mean()
    loss_b = masked_kl_terms(model_b(inputs_b), t_logs_b, inputs_b.candidate_mask).kl.mean()
    torch.testing.assert_close(loss_a, loss_b, atol=1e-5, rtol=1e-5)

    loss_a.backward()
    loss_b.backward()
    for (name, pa), (_, pb) in zip(
        model_a.named_parameters(), model_b.named_parameters(), strict=True
    ):
        assert pa.grad is not None and pb.grad is not None, name
        torch.testing.assert_close(pa.grad, pb.grad, atol=1e-5, rtol=1e-5, msg=name)


def test_teacher_weights_remain_frozen_and_unchanged(tmp_path: Path) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt")
    before = {
        k: v.detach().clone()
        for k, v in load_policy_checkpoint(teacher_ckpt).model.state_dict().items()
    }
    raw_bytes_before = teacher_ckpt.read_bytes()

    teacher_model = load_policy_checkpoint(teacher_ckpt).model.eval().requires_grad_(False)
    dataset = collect_paired_dataset(
        teacher_model,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(7),
        split="train",
        seed_cursor=0,
        num_games=1,
        concurrent_games=1,
        batch_size=16,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
    )
    student = build_policy(TINY_TRANSFORMER, seed=7)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    train_distill_epochs(
        student,
        opt,
        dataset.samples,
        V2Adapter(),
        torch.device("cpu"),
        epochs=2,
        minibatch_size=32,
        max_grad_norm=1.0,
        shuffle_generator=torch.Generator(device="cpu").manual_seed(9),
    )

    assert teacher_model.training is False
    assert all(not p.requires_grad for p in teacher_model.parameters())
    for name, tensor in teacher_model.state_dict().items():
        assert torch.equal(tensor, before[name]), f"teacher parameter changed: {name}"
    assert teacher_ckpt.read_bytes() == raw_bytes_before


def test_train_val_seed_splits_disjoint_and_skip_single_candidates(tmp_path: Path) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt")
    teacher = load_policy_checkpoint(teacher_ckpt).model.eval().requires_grad_(False)
    train_ds = collect_paired_dataset(
        teacher,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(1),
        split="train",
        seed_cursor=0,
        num_games=3,
        concurrent_games=3,
        batch_size=16,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
        verify_candidate_alignment=True,
    )
    val_ds = collect_paired_dataset(
        teacher,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(2),
        split="validation",
        seed_cursor=0,
        num_games=3,
        concurrent_games=3,
        batch_size=16,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
        verify_candidate_alignment=True,
    )
    assert all(mahjong_eval.seed_split(s) == "train" for s in train_ds.seeds)
    assert all(mahjong_eval.seed_split(s) == "validation" for s in val_ds.seeds)
    assert set(train_ds.seeds).isdisjoint(val_ds.seeds)
    assert train_ds.forced_decisions > 0 and val_ds.forced_decisions > 0
    assert all(sample.candidate_count > 1 for sample in train_ds.samples)
    assert all(sample.candidate_count > 1 for sample in val_ds.samples)


def test_cpu_overfit_real_paired_decisions(tmp_path: Path) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt", seed=29)
    teacher = load_policy_checkpoint(teacher_ckpt).model.eval().requires_grad_(False)
    dataset = collect_paired_dataset(
        teacher,
        torch.device("cpu"),
        torch.Generator(device="cpu").manual_seed(29),
        split="train",
        seed_cursor=0,
        num_games=1,
        concurrent_games=1,
        batch_size=16,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
        verify_candidate_alignment=True,
    )
    subset = dataset.samples[:24]
    student = build_policy(TINY_TRANSFORMER, seed=11)
    adapter = V2Adapter()
    device = torch.device("cpu")

    before = evaluate_student(student, subset, adapter, device, minibatch_size=24)
    optimizer = torch.optim.AdamW(student.parameters(), lr=5e-3, weight_decay=0.0)
    train_distill_epochs(
        student,
        optimizer,
        subset,
        adapter,
        device,
        epochs=60,
        minibatch_size=24,
        max_grad_norm=5.0,
        shuffle_generator=torch.Generator(device="cpu").manual_seed(11),
    )
    after = evaluate_student(student, subset, adapter, device, minibatch_size=24)

    assert after["kl"] < before["kl"] * 0.15
    assert after["kl"] < 0.05
    assert after["top1_agreement"] >= 0.90


def test_distill_recovery_deterministic_resume_budget_extension_and_export(
    tmp_path: Path,
) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt")
    cfg = DistillConfig(
        run_seed=7,
        train_seed_start=0,
        val_seed_start=0,
        iterations=2,
        games_per_iteration=2,
        val_games=2,
        concurrent_games=2,
        batch_size=16,
        device="cpu",
        epochs=1,
        minibatch_size=32,
        optimizer=AdamWConfig(lr=1e-3),
        lr_schedule=ScheduleConfig(kind="linear", end_factor=0.5, horizon=4),
        max_history_len=64,
        verify_candidate_alignment=True,
    )

    student_config = replace(TINY_TRANSFORMER, dropout=0.15)
    full_dir = tmp_path / "full-run"
    split_dir = tmp_path / "split-run"

    full_result = distill_train(
        teacher_ckpt, full_dir, config=cfg, student_config=student_config
    )
    part1 = distill_train(
        teacher_ckpt,
        split_dir,
        config=cfg,
        student_config=student_config,
        iteration_limit=1,
    )
    assert part1["progress"]["iteration"] == 1

    diag_log = split_dir / DISTILL_DIAGNOSTICS_LOG
    with diag_log.open("ab") as handle:
        handle.write(b'{"iteration":2,"train":')
    assert distill_status(split_dir, include_diagnostics=True)["iterations"] == [
        part1["last_diagnostics"]
    ]
    part2 = distill_resume(split_dir)
    assert part2["progress"] == full_result["progress"]
    assert part2["last_diagnostics"]["validation"] == full_result["last_diagnostics"]["validation"]

    # Verify diagnostics contents (per-stage, throughput, timings, history distribution, provenance).
    diag = part2["last_diagnostics"]
    assert set(diag["validation"]["by_stage"]) == set(STAGE_NAMES)
    assert diag["timings"]["iteration_seconds"] > 0
    assert diag["throughput"]["collection_samples_per_second"] > 0
    assert diag["history_length_distribution"]["train"]["max_history_len"] == 64
    assert diag["history_length_distribution"]["validation"]["max_history_len"] == 64

    # Budget extension: 2 -> 3.
    extended = distill_resume(split_dir, iterations=3)
    assert extended["progress"]["iteration"] == 3
    assert len(extended["budget_extensions"]) == 1
    assert extended["budget_extensions"][0] == {
        "old_total": 2,
        "new_total": 3,
        "completed_iterations": 2,
    }
    status_full = distill_status(split_dir, include_diagnostics=True)
    assert len(status_full["iterations"]) == 3

    # Export both best and latest v3 Encoding v2 policy checkpoints.
    best_path = tmp_path / "student-best.pt"
    latest_path = tmp_path / "student-latest.pt"
    with pytest.raises(ValueError, match="source teacher"):
        distill_export(split_dir, teacher_ckpt)
    best_info = distill_export(split_dir, best_path, which="best")
    latest_info = distill_export(split_dir, latest_path, which="latest")
    assert best_info["iteration"] == extended["progress"]["best_iteration"]
    assert best_info["validation"]["kl"] == extended["progress"]["best_val_kl"]
    assert latest_info["iteration"] == 3

    loaded_best = load_policy_checkpoint(best_path)
    assert loaded_best.encoding_version == 2
    assert loaded_best.role == ROLE_POLICY
    assert loaded_best.max_history_len == 64
    assert loaded_best.metrics is not None
    assert loaded_best.metrics["source_teacher"]["sha256"] == (
        extended["teacher_checkpoint"]["sha256"]
    )
    assert loaded_best.metrics["distill_config"] == extended["config"]

    frozen = FrozenPolicy(best_path)
    assert frozen.encoding_version == 2
    assert frozen.max_history_len == 64

    # Only the uncommitted tail is expendable, not a committed partial record.
    diag_log.write_bytes(diag_log.read_bytes().rstrip()[:-1])
    with pytest.raises(ValueError, match="incomplete committed diagnostics"):
        distill_status(split_dir, include_diagnostics=True)


def test_exported_student_launches_v2_ppo_and_runs_arena_comparison(
    tmp_path: Path,
) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt")
    distill_dir = tmp_path / "distill"
    distill_train(
        teacher_ckpt,
        distill_dir,
        config=DistillConfig(
            iterations=1,
            games_per_iteration=2,
            val_games=1,
            concurrent_games=2,
            batch_size=16,
            epochs=1,
            minibatch_size=32,
            max_history_len=48,
        ),
        student_config=TINY_TRANSFORMER,
    )
    student_ckpt = tmp_path / "student-v2.pt"
    distill_export(distill_dir, student_ckpt, which="best")

    # 1) Directly launch existing Encoding v2 PPO from the exported Student checkpoint.
    ppo_dir = tmp_path / "ppo-from-distill"
    ppo_result = rl_train(
        student_ckpt,
        ppo_dir,
        config=TrainConfig(
            games_per_iteration=2,
            mode_weights=(50, 25, 25),
            concurrent_games=2,
            batch_size=16,
            warmup_iterations=1,
            ppo_iterations=1,
            epochs=1,
            minibatch_size=32,
            history_capacity=2,
            publication_interval=1,
            max_history_len=48,
        ),
    )
    assert ppo_result["progress"]["warmup"] == 1
    assert ppo_result["progress"]["ppo"] == 1
    ppo_export = tmp_path / "ppo-after-distill.pt"
    rl_export_policy(ppo_dir, ppo_export)
    assert FrozenPolicy(ppo_export).encoding_version == 2

    # 2) Run Arena comparing Student, source ResNet, and Native Teacher.
    arena_out = tmp_path / "arena"
    wrong_teacher = _make_v1_resnet_checkpoint(tmp_path / "other.pt", seed=17)
    with pytest.raises(ValueError, match="source Teacher"):
        distill_evaluate_arena(student_ckpt, wrong_teacher, arena_out, num_seeds=1)
    arena_result = distill_evaluate_arena(
        student_ckpt,
        teacher_ckpt,
        arena_out,
        num_seeds=1,
        split="validation",
        matchup="round_robin",
        device="cpu",
        batch_size=16,
        concurrent_games=2,
    )
    summary = arena_result["summary"]
    assert set(summary["policies"]) == {"student", "source_resnet", "native_teacher"}
    assert len(summary["pairwise"]) == 3


def test_distill_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    teacher_ckpt = _make_v1_resnet_checkpoint(tmp_path / "teacher.pt")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "iterations": 1,
                "games_per_iteration": 1,
                "val_games": 1,
                "concurrent_games": 1,
                "batch_size": 16,
                "epochs": 1,
                "minibatch_size": 32,
            }
        ),
        encoding="utf-8",
    )
    student_cfg_path = tmp_path / "student.json"
    student_cfg_path.write_text(
        json.dumps(TINY_TRANSFORMER.to_dict()), encoding="utf-8"
    )
    run_dir = tmp_path / "cli-distill"
    export_path = tmp_path / "cli-student.pt"
    arena_dir = tmp_path / "cli-arena"

    def run(command: str, *options: str | Path) -> dict:
        assert cli.main([command, *map(str, options)]) == 0
        return json.loads(capsys.readouterr().out)

    directory = ("--run-dir", run_dir)
    run(
        "distill-train", *directory, "--teacher", teacher_ckpt,
        "--config", cfg_path, "--student-config", student_cfg_path,
    )
    run("distill-resume", *directory, "--iterations", "2")
    status = run("distill-status", *directory, "--include-diagnostics")
    assert len(status["iterations"]) == 2
    run("distill-export", *directory, "--out", export_path)
    arena_out = run(
        "distill-arena", "--student", export_path, "--teacher", teacher_ckpt,
        "--out", arena_dir, "--num-seeds", "1", "--matchup", "2v2",
    )
    assert set(arena_out["summary"]["policies"]) == {"student", "source_resnet"}
