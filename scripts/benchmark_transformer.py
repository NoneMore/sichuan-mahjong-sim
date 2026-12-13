#!/usr/bin/env python3
"""Reproducible 3-tier performance benchmark for Encoding v2 Mahjong Transformer.

Tiers:
  - model:    Actor/Critic inference, Distill/PPO forward+backward, optimizer step.
  - pipeline: Native simulator/encoding, Teacher v1 inference, padding/collation, H2D.
  - distill:  End-to-end policy distillation iterations (warmup vs steady-state).
  - ppo:      End-to-end Critic warmup + PPO iterations (unprofiled vs profiled).

All workloads use default Transformer Small (d_model=96, layers=6, heads=4,
ffn_hidden=256, decoder_layers=1, dropout=0.0), full history (max_history_len=None),
fixed seeds, and real game-collected inputs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import statistics
import subprocess
from contextlib import nullcontext
from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import mahjong_eval
import numpy as np
import torch
from mahjong_bc import (
    MahjongValueNetwork,
    TransformerConfig,
    build_policy,
    pad_decision_inputs_v2,
)
from mahjong_eval.execution import GameSpec, execute_games
from mahjong_eval.records import load_checkpoint_with_identity
from mahjong_rl import run as rl_run
from mahjong_rl import training
from mahjong_rl._optimize_batches import PolicyBatch
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import AdamWConfig, TrainConfig
from mahjong_rl.distill import distill_train
from mahjong_rl.distill_collect import (
    collate_distill_batch,
    collect_paired_dataset,
    scan_split_seeds,
)
from mahjong_rl.distill_config import DistillConfig
from mahjong_rl.distill_loss import masked_kl_terms
from mahjong_rl.encoding import V2Adapter, shuffled_minibatches
from mahjong_rl.model import FiniteChecks, amp_context, critic_values, legal_log_probs
from mahjong_rl.profiling import ProfileOptions, gpu_memory_snapshot
from mahjong_rl.recovery import Models

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEACHER = REPO_ROOT / "artifacts" / "rl-baseline-v2" / "models" / "seed-7.pt"


def _git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        ).strip()
        return f"{out}{'-dirty' if dirty else ''}"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _system_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "git_rev": _git_rev(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "numpy": np.__version__,
        "device": str(device),
        "cpu_count": os.cpu_count(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = {
            "name": props.name,
            "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory_mib": round(props.total_memory / (1024**2), 1),
            "multi_processor_count": props.multi_processor_count,
        }
    actor = build_policy(TransformerConfig(), seed=7)
    critic = MahjongValueNetwork.from_policy(actor)
    info["model"] = {
        "config": TransformerConfig().to_dict(),
        "actor_params": sum(p.numel() for p in actor.parameters()),
        "critic_params": sum(p.numel() for p in critic.parameters()),
    }
    return info


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_mem_mib(device: torch.device) -> dict[str, float] | None:
    snap = gpu_memory_snapshot(device)
    if snap is None:
        return None
    return {
        "max_allocated_mib": round(snap["max_allocated_bytes"] / (1024**2), 2),
        "max_reserved_mib": round(snap["max_reserved_bytes"] / (1024**2), 2),
    }


def _time_cuda_op(
    device: torch.device,
    fn,
    *,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    _cuda_sync(device)
    w_start = perf_counter()
    for i in range(warmup):
        fn(i)
    _cuda_sync(device)
    warmup_s = perf_counter() - w_start

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times_ms: list[float] = []
    for i in range(iters):
        _cuda_sync(device)
        t0 = perf_counter()
        fn(warmup + i)
        _cuda_sync(device)
        times_ms.append((perf_counter() - t0) * 1000.0)
    return {
        "warmup_total_ms": round(warmup_s * 1000.0, 3),
        "steady_median_ms": round(statistics.median(times_ms), 3),
        "steady_mean_ms": round(statistics.mean(times_ms), 3),
        "steady_p90_ms": round(float(np.percentile(times_ms, 90)), 3),
        "memory": _peak_mem_mib(device),
    }


def bench_model(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    loaded, teacher = load_checkpoint_with_identity(args.teacher, device=device)
    dataset = collect_paired_dataset(
        loaded.model.eval().requires_grad_(False),
        device,
        torch.Generator(device=device).manual_seed(args.seed),
        split="train",
        seed_cursor=0,
        num_games=args.sample_games,
        concurrent_games=min(args.sample_games, 64),
        batch_size=64,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
    )
    lengths = [len(s.history) for s in dataset.samples] if args.bucketed else None
    optimizer = AdamWConfig(
        lr=3e-4,
        fused=args.optimizer == "fused" and device.type == "cuda",
        foreach=args.optimizer == "foreach" and device.type == "cuda",
    )
    cfg = TrainConfig(
        device=str(device),
        run_seed=args.seed,
        amp=args.amp,
        actor_optimizer=optimizer,
        critic_optimizer=optimizer,
    )
    results = [
        _bench_batch_size(args, cfg, dataset.samples, lengths, bs)
        for bs in map(int, args.batch_sizes.split(","))
    ]
    return {
        "suite": "model",
        "system": _system_info(device),
        "teacher_checkpoint": teacher,
        "sample_games": dataset.games_count,
        "sample_count": len(dataset.samples),
        "history_length_distribution": dataset.history_length_distribution,
        "results": results,
    }


def _bench_batch_size(args, cfg, samples, lengths, bs):
    device = torch.device(cfg.device)
    adapter = V2Adapter()
    if not 0 < bs <= len(samples):
        raise ValueError(f"cannot form a batch of {bs} from {len(samples)} samples")
    batches = shuffled_minibatches(
        len(samples),
        bs,
        torch.Generator().manual_seed(args.seed),
        history_lengths=lengths,
    )
    full_batches = [positions for positions in batches if len(positions) == bs]
    collated = [
        collate_distill_batch([samples[i] for i in positions.tolist()], adapter, device)
        for positions in full_batches[:32]
    ]
    valid_h = sum(int(inp.history_mask.sum().item()) for inp, _, _ in collated)
    padded_h = sum(inp.history_mask.numel() for inp, _, _ in collated)
    valid_c = sum(int(inp.candidate_mask.sum().item()) for inp, _, _ in collated)
    padded_c = sum(inp.candidate_mask.numel() for inp, _, _ in collated)
    mean_h_cap = statistics.mean(inp.history_capacity for inp, _, _ in collated)
    mean_c_cap = statistics.mean(inp.candidate_count for inp, _, _ in collated)

    models = Models.create(build_policy(TransformerConfig(), seed=args.seed), cfg)
    actor, critic = models.actor, models.critic
    actor_opt = models.actor_optimizer
    n_b = len(collated)
    # Fixed synthetic advantages and returns, with old logs from the initial actor.
    rng = torch.Generator(device=device).manual_seed(args.seed)
    policies, returns = [], []
    with torch.no_grad():
        for inp, _, _ in collated:
            logs = legal_log_probs(actor, inp, validate=False, amp=args.amp)
            policies.append(
                PolicyBatch(
                    inp,
                    torch.zeros(bs, dtype=torch.int64, device=device),
                    logs[:, 0],
                    torch.randn(bs, device=device, generator=rng),
                )
            )
            returns.append(torch.randn(bs, device=device, generator=rng))

    def measure(fn):
        timing = _time_cuda_op(device, fn, warmup=args.warmup, iters=args.iters)
        timing["rows_per_sec"] = round(bs * 1000 / timing["steady_median_ms"], 1)
        return timing

    @torch.no_grad()
    def actor_inf(i: int) -> None:
        legal_log_probs(actor, collated[i % n_b][0], validate=False, amp=args.amp)

    @torch.no_grad()
    def critic_inf(i: int) -> None:
        critic_values(critic, collated[i % n_b][0], validate=False, amp=args.amp)

    def distill_step(i: int) -> None:
        inp, teacher_logs, _ = collated[i % n_b]
        checks = FiniteChecks()
        with amp_context(device, args.amp):
            logits = actor(inp, validate=False)
        terms = masked_kl_terms(
            logits.float(), teacher_logs, inp.mask, checks=checks, validate=False
        )
        training.update(
            actor,
            actor_opt,
            terms.kl.mean(),
            1.0,
            checks=checks,
            scaler=models.actor_scaler,
        )

    def measure_actor(kl_coef: float):
        # Compare KL settings from the same weights, AdamW moments and loss scale.
        actor.load_state_dict(models.reference.state_dict())
        actor_opt.state.clear()
        models.actor_scaler = training.make_grad_scaler(args.amp)
        runtime = OptimizeRuntime(models, replace(cfg, kl_coef=kl_coef))

        def step(i: int) -> None:
            checks = FiniteChecks()
            loss = runtime._actor_loss(
                policies[i % n_b], checks, cfg.entropy_coef, nullcontext
            )
            training.update(
                actor,
                actor_opt,
                loss,
                cfg.actor_max_grad_norm,
                checks=checks,
                scaler=models.actor_scaler,
            )

        return measure(step)

    runtime = OptimizeRuntime(models, cfg)

    def critic_step(i: int) -> None:
        checks = FiniteChecks()
        loss = runtime._critic_loss(collated[i % n_b][0], returns[i % n_b], checks)
        training.update(
            critic,
            models.critic_optimizer,
            loss,
            cfg.critic_max_grad_norm,
            checks=checks,
            scaler=models.critic_scaler,
        )

    result = {
        "batch_size": bs,
        "amp": args.amp,
        "bucketed": args.bucketed,
        "optimizer": args.optimizer if device.type == "cuda" else "default",
        "mean_history_cap": round(mean_h_cap, 1),
        "mean_candidate_cap": round(mean_c_cap, 1),
        "history_fill_ratio": round(valid_h / max(1, padded_h), 4),
        "candidate_fill_ratio": round(valid_c / max(1, padded_c), 4),
        "actor_inference": measure(actor_inf),
        "critic_inference": measure(critic_inf),
    }
    actor.train()
    result["distill_step"] = measure(distill_step)
    actor.eval()
    result["ppo_actor_with_ref_step"] = measure_actor(0.02)
    result["ppo_actor_no_ref_step"] = measure_actor(0.0)
    result["critic_step"] = measure(critic_step)

    # Isolate AdamW without an extra full-precision backward on AMP workloads.
    for parameter in actor.parameters():
        parameter.grad = torch.ones_like(parameter)
    result["optimizer_step_only"] = _time_cuda_op(
        device, lambda _: actor_opt.step(), warmup=args.warmup, iters=args.iters
    )
    actor_opt.zero_grad(set_to_none=True)
    return result


def bench_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    num_games = args.games
    seeds, _ = scan_split_seeds("train", 0, num_games)

    # 1) Native simulator + Encoding v2 (dummy first-candidate selector)
    class _FirstV2Selector:
        encoding_version = 2

        def __init__(self) -> None:
            self.decisions: list[Any] = []

        def select(self, requests):
            self.decisions.extend(r.decision for r in requests)
            return [0] * len(requests)

    v2_sel = _FirstV2Selector()
    specs_v2 = [GameSpec(f"v2-{s:016x}", s, ("P",) * 4) for s in seeds]
    t0 = perf_counter()
    res_v2 = execute_games(
        specs_v2,
        policies={"P": v2_sel},
        batch_size=64,
        concurrent_games=min(64, num_games),
        diagnostics=True,
    )
    v2_sim_s = perf_counter() - t0

    # 2) Native simulator + Paired v1/v2 (dummy selector)
    class _FirstPairedSelector:
        paired_encoding = True

        def select(self, requests):
            return [0] * len(requests)

    specs_p = [GameSpec(f"p-{s:016x}", s, ("P",) * 4) for s in seeds]
    t0 = perf_counter()
    res_p = execute_games(
        specs_p,
        policies={"P": _FirstPairedSelector()},
        batch_size=64,
        concurrent_games=min(64, num_games),
        diagnostics=True,
    )
    paired_sim_s = perf_counter() - t0

    # 3) Teacher v1 collection sweep across (concurrent_games, batch_size)
    loaded, identity = load_checkpoint_with_identity(args.teacher, device=device)
    teacher = loaded.model.eval().requires_grad_(False)
    teacher_sweep = []
    for cg, bs in [(16, 32), (32, 64), (64, 64), (64, 128), (128, 128)]:
        if cg > num_games:
            continue
        gen = torch.Generator(device=device).manual_seed(args.seed)
        _cuda_sync(device)
        ds = collect_paired_dataset(
            teacher,
            device,
            gen,
            split="train",
            seed_cursor=0,
            num_games=num_games,
            concurrent_games=cg,
            batch_size=bs,
            decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
        )
        _cuda_sync(device)
        teacher_sweep.append(
            {
                "concurrent_games": cg,
                "batch_size": bs,
                "games": ds.games_count,
                "samples": len(ds.samples),
                "collection_seconds": round(ds.collection_seconds, 4),
                "games_per_sec": round(ds.games_count / ds.collection_seconds, 2),
                "samples_per_sec": round(len(ds.samples) / ds.collection_seconds, 1),
            }
        )

    # 4) Padding / Collation / H2D microbenchmarks on real decisions & samples
    adapter = V2Adapter(max_history_len=None)
    raw_decisions = v2_sel.decisions[:1024]
    sample_ds = collect_paired_dataset(
        teacher,
        device,
        torch.Generator(device=device).manual_seed(args.seed),
        split="train",
        seed_cursor=0,
        num_games=min(num_games, 16),
        concurrent_games=min(num_games, 16),
        batch_size=64,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
    )
    samples = sample_ds.samples
    batch_ops = {}
    for bs in (32, 64, 128, 256):
        dec_batches = [
            raw_decisions[i : i + bs] for i in range(0, len(raw_decisions) - bs + 1, bs)
        ]
        s_batches = [samples[i : i + bs] for i in range(0, len(samples) - bs + 1, bs)]
        if not dec_batches or not s_batches:
            continue
        t0 = perf_counter()
        cpu_batches = [pad_decision_inputs_v2(b) for b in dec_batches]
        pad_s = perf_counter() - t0
        t0 = perf_counter()
        for batch in dec_batches:
            adapter.pad_decisions(batch)
        native_pad_s = perf_counter() - t0

        # H2D blocking vs pinned non-blocking
        _cuda_sync(device)
        t0 = perf_counter()
        for cb in cpu_batches:
            _ = cb.to(device, non_blocking=False)
        _cuda_sync(device)
        h2d_sync_s = perf_counter() - t0

        h2d_nb_s = None
        if device.type == "cuda":
            pinned = [
                replace(
                    cb, **{f.name: getattr(cb, f.name).pin_memory() for f in fields(cb)}
                )
                for cb in cpu_batches
            ]
            _cuda_sync(device)
            t0 = perf_counter()
            for pb in pinned:
                _ = pb.to(device, non_blocking=True)
            _cuda_sync(device)
            h2d_nb_s = perf_counter() - t0

        # Collate samples (CPU + H2D)
        _cuda_sync(device)
        t0 = perf_counter()
        for sb in s_batches:
            _ = collate_distill_batch(sb, adapter, device)
        _cuda_sync(device)
        collate_s = perf_counter() - t0

        batch_ops[str(bs)] = {
            "num_batches": len(dec_batches),
            "native_pad_ms_per_batch": round(native_pad_s * 1000 / len(dec_batches), 3),
            "pad_decision_inputs_v2_ms_per_batch": round(
                pad_s * 1000.0 / len(dec_batches), 3
            ),
            "h2d_default_ms_per_batch": round(
                h2d_sync_s * 1000.0 / len(dec_batches), 3
            ),
            "h2d_pinned_nb_ms_per_batch": None
            if h2d_nb_s is None
            else round(h2d_nb_s * 1000.0 / len(dec_batches), 3),
            "collate_distill_ms_per_batch": round(
                collate_s * 1000.0 / len(s_batches), 3
            ),
        }

    return {
        "suite": "pipeline",
        "system": _system_info(device),
        "teacher_checkpoint": identity,
        "num_games": num_games,
        "native_v2_sim": {
            "total_seconds": round(v2_sim_s, 4),
            "games_per_sec": round(num_games / v2_sim_s, 2),
            "decisions": len(v2_sel.decisions),
            "decisions_per_sec": round(len(v2_sel.decisions) / v2_sim_s, 1),
            "env_reset_seconds": round(res_v2.diagnostics.env_reset_seconds, 4),
            "env_step_seconds": round(res_v2.diagnostics.env_step_seconds, 4),
        },
        "native_paired_sim": {
            "total_seconds": round(paired_sim_s, 4),
            "games_per_sec": round(num_games / paired_sim_s, 2),
            "env_reset_seconds": round(res_p.diagnostics.env_reset_seconds, 4),
            "env_step_seconds": round(res_p.diagnostics.env_step_seconds, 4),
        },
        "teacher_collection_sweep": teacher_sweep,
        "batch_ops": batch_ops,
    }


def _encoder_fwd_flops(h: np.ndarray, cfg: TransformerConfig) -> np.ndarray:
    """Exact forward FLOPs (2*MACs) of MahjongStateEncoder per row for valid lengths h."""
    d = cfg.d_model
    d_sem = max(8, d // 4)
    d_ff = cfg.ffn_hidden
    static_tok = 2.0 * (
        (13 * d_sem + 4) * d
        + 16 * (3 * d_sem) * d_sem
        + 4 * (6 * d_sem + 5) * d
        + 108 * (2 * d_sem) * d_sem
        + 27 * (9 * d_sem + 15) * d
    )
    hist_tok = 2.0 * h * ((16 * d_sem) * d + d * d)
    t_len = 32.0 + h
    layers = cfg.layers * (
        t_len * (8.0 * d * d + 6.0 * d * d_ff) + 4.0 * t_len * t_len * d
    )
    return static_tok + hist_tok + layers


def _decoder_fwd_flops(
    h: np.ndarray, c: np.ndarray, cfg: TransformerConfig
) -> np.ndarray:
    """Exact forward FLOPs of CandidateCrossAttentionDecoder per row for valid (h, c)."""
    d = cfg.d_model
    d_sem = max(8, d // 4)
    d_ff = cfg.ffn_hidden
    t_len = 32.0 + h
    enc_cand = 2.0 * c * (3.0 * d_sem * d_sem + 4.0 * d_sem * d)
    dec_layers = cfg.decoder_layers * (
        c * (4.0 * d * d + 6.0 * d * d_ff) + 4.0 * t_len * d * d + 4.0 * c * t_len * d
    )
    return enc_cand + dec_layers + 2.0 * c * d


def _kineto_gpu_busy_summary(trace_gz: Path) -> dict[str, Any]:
    with gzip.open(trace_gz, "rt", encoding="utf-8") as f:
        events = json.load(f).get("traceEvents", [])
    iter_span = None
    intervals: list[tuple[float, float]] = []
    kernel_count = 0
    kernel_dur_sum = 0.0
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat", "")
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        if cat == "user_annotation" and ev.get("name") == "rl.iteration":
            iter_span = (ts, ts + dur)
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            intervals.append((ts, ts + dur))
            if cat == "kernel":
                kernel_count += 1
                kernel_dur_sum += dur
    if iter_span is not None:
        i0, i1 = iter_span
        wall_us = i1 - i0
        intervals = [
            (max(s, i0), min(e, i1)) for s, e in intervals if e > i0 and s < i1
        ]
    else:
        wall_us = (
            max(e for _, e in intervals) - min(s for s, _ in intervals)
            if intervals
            else 0.0
        )
    intervals.sort()
    busy_us = 0.0
    if intervals:
        cs, ce = intervals[0]
        for s, e in intervals[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                busy_us += ce - cs
                cs, ce = s, e
        busy_us += ce - cs
    return {
        "trace_wall_ms": round(wall_us / 1000.0, 2),
        "gpu_busy_ms": round(busy_us / 1000.0, 2),
        "gpu_busy_pct": round(100.0 * busy_us / wall_us, 2) if wall_us > 0 else 0.0,
        "kernel_count": kernel_count,
        "avg_kernel_us": round(kernel_dur_sum / max(1, kernel_count), 2),
    }


def _steady_summary(
    iterations: list[dict],
    stages: tuple[str, ...],
    rates: dict[str, int],
    *,
    skip: int = 1,
):
    # Skip warmup iterations (and any pre-full-pool iterations) for steady-state.
    steady = iterations[skip:]
    if not steady:
        return None
    summary = {"count": len(steady)}
    for stage in stages:
        key = f"{stage}_seconds"
        summary[f"mean_{key}"] = round(
            statistics.mean(it.get("timings", it)[key] for it in steady), 3
        )
    for rate, digits in rates.items():
        summary[f"mean_{rate}_per_sec"] = round(
            statistics.mean(it["throughput"][f"{rate}_per_second"] for it in steady),
            digits,
        )
    for metric in ("max_allocated", "max_reserved"):
        summary[f"{metric}_mib"] = (
            round(
                max(it["gpu_memory"][f"{metric}_bytes"] for it in steady) / 1024**2, 2
            )
            if steady[0]["gpu_memory"] is not None
            else None
        )
    return summary


def bench_distill(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    out_dir = Path(args.work_dir).resolve()

    cfg_kwargs: dict[str, Any] = {
        "run_seed": args.seed,
        "train_seed_start": 0,
        "val_seed_start": 0,
        "iterations": args.iterations,
        "games_per_iteration": args.games_per_iter,
        "val_games": args.val_games,
        "concurrent_games": args.concurrent_games,
        "batch_size": args.batch_size,
        "device": str(device),
        "epochs": args.epochs,
        "minibatch_size": args.minibatch_size,
        "max_history_len": None,
        "verify_candidate_alignment": False,
    }
    if args.extra_config:
        cfg_kwargs.update(json.loads(args.extra_config))
    cfg = DistillConfig.from_dict(cfg_kwargs)

    t0 = perf_counter()
    res = distill_train(
        Path(args.teacher),
        out_dir / "distill-run",
        config=cfg,
        student_config=TransformerConfig(),
    )
    total_wall_s = perf_counter() - t0
    iters = res["completed_this_invocation"]
    return {
        "suite": "distill",
        "system": _system_info(torch.device(cfg.device)),
        "config": cfg.to_dict(),
        "total_wall_seconds": round(total_wall_s, 3),
        "validation_summary": res["validation_summary"],
        "teacher_checkpoint": res["teacher_checkpoint"],
        "warmup_iteration": iters[0],
        "steady_state_summary": _steady_summary(
            iters,
            ("collection", "train", "val", "iteration"),
            {"train_samples": 1, "iteration_games": 2},
        ),
        "iterations": [
            {
                "iteration": it["iteration"],
                "train_samples": it["train_samples"],
                "train_kl": round(it["train"]["kl"], 5),
                "val_kl": round(it["validation"]["kl"], 5),
                "val_top1": round(it["validation"]["top1_agreement"], 4),
                "timings": {k: round(v, 4) for k, v in it["timings"].items()},
                "throughput": {
                    k: (None if v is None else round(v, 2))
                    for k, v in it["throughput"].items()
                },
                "max_allocated_mib": None
                if it["gpu_memory"] is None
                else round(it["gpu_memory"]["max_allocated_bytes"] / (1024**2), 2),
            }
            for it in iters
        ],
    }


def bench_ppo(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    out_dir = Path(args.work_dir).resolve()
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else None
    model_cfg = None if checkpoint is not None else TransformerConfig()

    cfg_dict: dict[str, Any] = {
        "run_seed": args.seed,
        "train_seed_start": 0,
        "games_per_iteration": args.games_per_iter,
        "mode_weights": [50, 25, 25],
        "concurrent_games": args.concurrent_games,
        "batch_size": args.batch_size,
        "teacher_cache_bytes": args.teacher_cache_bytes,
        "device": str(device),
        "warmup_iterations": args.warmup_iters,
        "ppo_iterations": args.ppo_iters,
        "epochs": args.epochs,
        "minibatch_size": args.minibatch_size,
        "kl_coef": args.kl_coef,
        "entropy_coef": 0.002,
        "history_capacity": args.history_capacity,
        "publication_interval": args.publication_interval,
        "max_history_len": None,
    }
    if args.extra_config:
        cfg_dict.update(json.loads(args.extra_config))
    cfg = TrainConfig.from_dict(cfg_dict)
    # When --ensure-full-pool is requested, skip pre-full-pool PPO iterations
    # from the steady-state summary so all measured iterations run at full pool.
    full_pool_skip = 1
    if args.ensure_full_pool and cfg.history_capacity > 1:
        iters_to_fill = (cfg.history_capacity - 1) * cfg.publication_interval
        if cfg.ppo_iterations <= iters_to_fill:
            raise ValueError(
                f"--ensure-full-pool requires ppo_iterations > {iters_to_fill} "
                f"for history_capacity={cfg.history_capacity}, "
                f"publication_interval={cfg.publication_interval}"
            )
        full_pool_skip = max(1, iters_to_fill)

    # 1) Unprofiled run for clean steady-state wall-clock timing
    t0 = perf_counter()
    res_unprof = rl_run.train(
        checkpoint,
        out_dir / "ppo-unprofiled",
        config=cfg,
        model_config=model_cfg,
    )
    unprof_wall_s = perf_counter() - t0
    unprof_perf = res_unprof["performance"]
    ppo_unprof = [p for p in unprof_perf if p["phase"] == "ppo"]

    # 2) Profiled run (same config & seed, profiling the last PPO iteration)
    profile_data = None
    prof_overhead_pct = None
    kineto_summary = None
    if args.with_profile:
        prof_dir = out_dir / "profile"
        last_ord = cfg.warmup_iterations + cfg.ppo_iterations
        res_prof = rl_run.train(
            checkpoint,
            out_dir / "ppo-profiled",
            config=cfg,
            model_config=model_cfg,
            profiling=ProfileOptions(
                prof_dir, skip=last_ord - 1, iterations=1, trace=args.trace
            ),
        )
        profile_data = json.loads(
            (prof_dir / f"iteration-{last_ord:06d}.json").read_text(encoding="utf-8")
        )
        if args.trace and profile_data.get("trace"):
            kineto_summary = _kineto_gpu_busy_summary(prof_dir / profile_data["trace"])
        unprof_last_s = unprof_perf[-1]["iteration_seconds"]
        prof_last_s = res_prof["performance"][-1]["iteration_seconds"]
        prof_overhead_pct = round(
            (prof_last_s - unprof_last_s) / unprof_last_s * 100.0, 2
        )

    return {
        "suite": "ppo",
        "system": _system_info(torch.device(cfg.device)),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "pool_size_at_end": len(res_unprof["pool"]),
        "steady_skip_ppo_iters": full_pool_skip,
        "config": cfg.to_dict(),
        "unprofiled_wall_seconds": round(unprof_wall_s, 3),
        "profiling_overhead_pct": prof_overhead_pct,
        "steady_ppo_summary": _steady_summary(
            ppo_unprof,
            ("rollout", "optimize", "iteration"),
            {
                "rollout_games": 2,
                "rollout_decisions": 1,
                "optimize_decisions": 1,
                "iteration_games": 2,
            },
            skip=full_pool_skip,
        ),
        "unprofiled_iterations": unprof_perf,
        "profile_last_ppo": profile_data,
        "kineto_summary": kineto_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transformer 3-tier performance benchmark"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--teacher", default=str(DEFAULT_TEACHER))
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    sub = parser.add_subparsers(dest="suite", required=True)

    p_model = sub.add_parser("model")
    p_model.add_argument("--sample-games", type=int, default=24)
    p_model.add_argument("--batch-sizes", default="64,128,256,512")
    p_model.add_argument("--amp", action="store_true")
    p_model.add_argument("--bucketed", action="store_true")
    p_model.add_argument(
        "--optimizer", choices=("fused", "foreach", "default"), default="fused"
    )
    p_model.add_argument("--warmup", type=int, default=5)
    p_model.add_argument("--iters", type=int, default=20)

    p_pipe = sub.add_parser("pipeline")
    p_pipe.add_argument("--games", type=int, default=32)

    p_distill = sub.add_parser("distill")
    p_ppo = sub.add_parser("ppo")
    for command in (p_distill, p_ppo):
        command.add_argument("--work-dir", required=True, help="New or empty directory")
        command.add_argument("--games-per-iter", type=int, default=32)
        command.add_argument("--concurrent-games", type=int, default=64)
        command.add_argument("--batch-size", type=int, default=64)
        command.add_argument("--minibatch-size", type=int, default=128)
        command.add_argument("--epochs", type=int, default=2)
        command.add_argument("--extra-config", default="")
    p_distill.add_argument("--iterations", type=int, default=3)
    p_distill.add_argument("--val-games", type=int, default=8)
    p_ppo.add_argument("--checkpoint", default=None, help="Optional v2 policy checkpoint")
    p_ppo.add_argument("--warmup-iters", type=int, default=1)
    p_ppo.add_argument("--ppo-iters", type=int, default=3)
    p_ppo.add_argument("--kl-coef", type=float, default=0.02)
    p_ppo.add_argument("--history-capacity", type=int, default=4)
    p_ppo.add_argument("--publication-interval", type=int, default=1)
    p_ppo.add_argument(
        "--ensure-full-pool",
        action="store_true",
        help="Skip pre-full-pool PPO iterations in steady_ppo_summary",
    )
    p_ppo.add_argument("--teacher-cache-bytes", type=int, default=0)
    p_ppo.add_argument("--with-profile", action="store_true")
    p_ppo.add_argument(
        "--trace",
        action="store_true",
        help="Export Kineto trace and GPU-busy summary with --with-profile",
    )

    args = parser.parse_args(argv)
    if args.suite == "model" and (args.warmup < 0 or args.iters < 1):
        parser.error("model requires nonnegative warmup and positive iterations")
    if args.out is not None and args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    if args.suite in ("ppo", "distill"):
        directory = Path(args.work_dir)
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            parser.error(f"use a new or empty work directory: {directory}")
    torch.set_num_threads(1)

    handlers = {
        "model": bench_model,
        "pipeline": bench_pipeline,
        "distill": bench_distill,
        "ppo": bench_ppo,
    }
    report = handlers[args.suite](args)
    report["arguments"] = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    }
    encoded = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
