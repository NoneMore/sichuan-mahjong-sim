#!/usr/bin/env python3
"""Encoding v2 microbenchmarks (model, pipeline) and training runs (distill, ppo).

Workloads default to Transformer Small (d_model=96, layers=6, heads=4,
ffn_hidden=256, decoder_layers=1, dropout=0.0), full history (max_history_len=None),
fixed seeds, and real game-collected inputs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import random
import statistics
import subprocess
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from itertools import cycle
from pathlib import Path
from time import perf_counter
from typing import Any

import mahjong_eval
import numpy as np
import torch
from mahjong_bc import TransformerConfig, build_policy
from mahjong_bc.config import AnyModelConfig, model_config_from_dict
from mahjong_eval.execution import GameSpec, execute_games
from mahjong_eval.records import load_checkpoint_with_identity
from mahjong_rl import run as rl_run
from mahjong_rl import training
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import AdamWConfig, TrainConfig
from mahjong_rl.distill import _distill_step, distill_train
from mahjong_rl.distill_collect import (
    PrepackedDistillDataset,
    collect_paired_dataset,
    scan_split_seeds,
)
from mahjong_rl.distill_config import DistillConfig
from mahjong_rl.encoding import PrepackedV2Table, V2Adapter, shuffled_minibatches
from mahjong_rl.model import FiniteChecks, build_critic, rl_model_config
from mahjong_rl.planning import build_plan
from mahjong_rl.profiling import ProfileOptions, gpu_memory_snapshot
from mahjong_rl.recovery import Models
from mahjong_rl.rollout import LearnerSelector, collect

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


def _system_info(
    device: torch.device,
    model_config: AnyModelConfig | None = None,
    train_config: TrainConfig | None = None,
) -> dict[str, Any]:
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
    model_config = model_config or TransformerConfig()
    actor = build_policy(model_config, seed=7)
    train_config = train_config or TrainConfig()
    critic = build_critic(actor, train_config)
    info["model"] = {
        "config": model_config.to_dict(),
        "actor_params": sum(p.numel() for p in actor.parameters()),
        "critic_architecture": train_config.critic_architecture,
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


def _time_op(
    args: argparse.Namespace,
    device: torch.device,
    fn,
    batches=(None,),
    *,
    rows: int | None = None,
) -> dict[str, Any]:
    inputs = cycle(batches)
    _cuda_sync(device)
    w_start = perf_counter()
    for _ in range(args.warmup):
        fn(next(inputs))
    _cuda_sync(device)
    warmup_s = perf_counter() - w_start

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times_ms: list[float] = []
    for _ in range(args.iters):
        t0 = perf_counter()
        fn(next(inputs))
        _cuda_sync(device)
        times_ms.append((perf_counter() - t0) * 1000.0)
    median = statistics.median(times_ms)
    result = {
        "warmup_total_ms": round(warmup_s * 1000.0, 3),
        "steady_median_ms": round(median, 4),
        "steady_mean_ms": round(statistics.mean(times_ms), 3),
        "steady_p90_ms": round(float(np.percentile(times_ms, 90)), 3),
        "memory": _peak_mem_mib(device),
    }
    if rows is not None:
        result["rows_per_sec"] = round(rows * 1000 / median, 1)
    return result


def _collect(teacher, device, seed, games, concurrent, batch_size):
    return collect_paired_dataset(
        teacher,
        device,
        torch.Generator(device=device).manual_seed(seed),
        split="train",
        seed_cursor=0,
        num_games=games,
        concurrent_games=concurrent,
        batch_size=batch_size,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
    )


def _full_batches(size, bs, seed, lengths=None):
    if not 0 < bs <= size:
        raise ValueError(f"cannot form a batch of {bs} from {size} samples")
    batches = shuffled_minibatches(
        size, bs, torch.Generator().manual_seed(seed), history_lengths=lengths
    )
    return [pos for pos in batches if len(pos) == bs][:32]


def bench_model(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    loaded, teacher = load_checkpoint_with_identity(args.teacher, device=device)
    games = args.sample_games
    dataset = _collect(
        loaded.model.eval().requires_grad_(False),
        device,
        args.seed,
        games,
        min(games, 64),
        64,
    )
    del loaded
    distill = PrepackedDistillDataset(dataset.samples, V2Adapter(), device)
    optimizer = AdamWConfig(
        lr=3e-4,
        fused=args.optimizer == "fused" and device.type == "cuda",
        foreach=args.optimizer == "foreach" and device.type == "cuda",
    )
    cfg = TrainConfig(
        device=str(device),
        run_seed=args.seed,
        games_per_iteration=games,
        mode_weights=(100, 0, 0),
        amp=args.amp,
        packed_attention=not args.padded,
        length_bucketing=args.bucketed,
        actor_optimizer=optimizer,
        critic_optimizer=optimizer,
    )
    # Collect once outside the timers. PPO targets and cached reference logs
    # must come from the same initial policy for every batch size and KL setting.
    plan, _, _ = build_plan(
        cfg, "bench", 1, 0, {"2N2P": 0, "2N2T": 0}, (), random.Random(args.seed)
    )
    learner = LearnerSelector(
        build_policy(TransformerConfig(), seed=args.seed).to(device).eval(),
        device,
        torch.Generator(device=device).manual_seed(args.seed),
        1,
        amp=cfg.amp,
    )
    rollout, _ = collect(plan, learner, {}, cfg, "ppo", None)
    del learner
    results = [
        _bench_batch_size(args, replace(cfg, minibatch_size=bs), distill, rollout)
        for bs in map(int, args.batch_sizes.split(","))
    ]
    return {
        "suite": "model",
        "system": _system_info(device),
        "teacher_checkpoint": teacher,
        "sample_games": games,
        "sample_count": distill.size,
        "history_length_distribution": dataset.history_length_distribution,
        "results": results,
    }


def _bench_batch_size(args, cfg, distill, rollout):
    device = torch.device(cfg.device)
    bs = cfg.minibatch_size
    models = Models.create(build_policy(TransformerConfig(), seed=args.seed), cfg)
    actor, critic = models.actor, models.critic
    actor_opt = models.actor_optimizer
    runtime = OptimizeRuntime(models, cfg)
    batches, targets, _ = runtime._prepare_batches(rollout, 1, ppo=True)
    runtime._precompute_reference_logs(batches)
    ppo = [
        batches.batch(pos, training=True)
        for pos in _full_batches(len(targets.rows), bs, args.seed, batches.history_lengths)
    ]
    lengths = distill.history_counts if args.bucketed else None
    student_batches = [
        distill.batch(pos) for pos in _full_batches(distill.size, bs, args.seed, lengths)
    ]

    measure = partial(_time_op, args, device, rows=bs)

    @torch.no_grad()
    def actor_inf(batch):
        checks = FiniteChecks()
        runtime._eval_policy_logs(actor, batch.policy.inputs, checks)
        checks.validate()

    @torch.no_grad()
    def critic_inf(batch):
        checks = FiniteChecks()
        runtime._eval_critic_values(batch.critic_inputs, checks)
        checks.validate()

    def distill_step(batch):
        inputs, teacher_logs, _ = batch
        _distill_step(actor, actor_opt, inputs, teacher_logs, 1.0, models.actor_scaler)

    def measure_actor(kl_coef: float):
        actor.load_state_dict(models.reference.state_dict())
        actor_opt.state.clear()
        models.actor_scaler = training.make_grad_scaler(args.amp)
        opt = OptimizeRuntime(models, replace(cfg, kl_coef=kl_coef))
        policies = [
            b.policy if kl_coef else replace(b.policy, reference_logs=None) for b in ppo
        ]

        def step(policy):
            checks = FiniteChecks()
            loss = opt._actor_loss(policy, checks, cfg.entropy_coef, nullcontext)
            training.update(
                actor, actor_opt, loss, cfg.actor_max_grad_norm,
                checks=checks, scaler=models.actor_scaler,
            )

        return measure(step, policies)

    def critic_step(batch):
        checks = FiniteChecks()
        loss = runtime._critic_loss(batch.critic_inputs, batch.critic_targets, checks)
        training.update(
            critic, models.critic_optimizer, loss, cfg.critic_max_grad_norm,
            checks=checks, scaler=models.critic_scaler,
        )

    result = {
        "batch_size": bs,
        "amp": cfg.amp,
        "bucketed": cfg.length_bucketing,
        "ppo_layout": "packed" if runtime.packed else "padded",
        "ppo_sample_count": len(targets.rows),
        "optimizer": args.optimizer if device.type == "cuda" else "default",
        "actor_inference": measure(actor_inf, ppo),
        "critic_inference": measure(critic_inf, ppo),
    }
    # Fill ratios describe the padded Student workload, not packed PPO tokens.
    for name in ("history", "candidate"):
        masks = [getattr(inputs, f"{name}_mask") for inputs, _, _ in student_batches]
        slots = sum(mask.numel() for mask in masks)
        valid = sum(mask.sum() for mask in masks).item()
        result[f"mean_{name}_cap"] = round(slots / (bs * len(masks)), 1)
        result[f"{name}_fill_ratio"] = round(valid / max(slots, 1), 4)

    actor.train()
    result["distill_step"] = measure(distill_step, student_batches)
    actor.eval()
    result["ppo_actor_cached_ref_step"] = measure_actor(cfg.kl_coef)
    result["ppo_actor_no_ref_step"] = measure_actor(0.0)
    result["critic_step"] = measure(critic_step, ppo)

    # Isolate AdamW without an extra full-precision backward on AMP workloads.
    for parameter in actor.parameters():
        parameter.grad = torch.ones_like(parameter)
    result["optimizer_step_only"] = _time_op(
        args, device, lambda _: actor_opt.step()
    )
    actor_opt.zero_grad(set_to_none=True)
    return result


def _simulate(seeds, *, paired):
    decisions = []
    count = 0

    class First:
        paired_encoding = paired
        encoding_version = 2

        def select(self, requests):
            nonlocal count
            count += len(requests)
            if not paired and len(decisions) < 1024:
                decisions.extend(r.decision for r in requests)
            return [0] * len(requests)

    specs = [GameSpec(f"bench-{s:016x}", s, ("P",) * 4) for s in seeds]
    start = perf_counter()
    result = execute_games(
        specs,
        policies={"P": First()},
        batch_size=64,
        concurrent_games=min(64, len(seeds)),
        diagnostics=True,
    )
    elapsed = perf_counter() - start
    return {
        "total_seconds": round(elapsed, 4),
        "games_per_sec": round(len(seeds) / elapsed, 2),
        "decisions": count,
        "decisions_per_sec": round(count / elapsed, 1),
        "env_reset_seconds": round(result.diagnostics.env_reset_seconds, 4),
        "env_step_seconds": round(result.diagnostics.env_step_seconds, 4),
    }, decisions


def bench_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    seeds, _ = scan_split_seeds("train", 0, args.games)
    native, decisions = _simulate(seeds, paired=False)
    paired, _ = _simulate(seeds, paired=True)
    loaded, identity = load_checkpoint_with_identity(args.teacher, device=device)
    teacher = loaded.model.eval().requires_grad_(False)
    teacher_sweep = []
    samples = ()
    for cg, bs in [(min(16, args.games), 32), (32, 64), (64, 64), (64, 128), (128, 128)]:
        if cg > args.games:
            continue
        _cuda_sync(device)
        ds = _collect(teacher, device, args.seed, args.games, cg, bs)
        if not samples:
            samples = ds.samples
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

    adapter = V2Adapter()
    cpu = torch.device("cpu")
    # Production constructors upload as they pack. Time them once per dataset,
    # not per minibatch; the CPU-only control is not a subtraction estimate.
    prepack = {}
    for name, constructor in (
        ("v2", PrepackedV2Table),
        ("distill", PrepackedDistillDataset),
    ):
        pack = partial(constructor, samples, adapter)
        for target in ([cpu, device] if device.type == "cuda" else [cpu]):
            prepack[f"{name}_{target.type}"] = _time_op(
                args, target, pack, [target], rows=len(samples)
            )
    table = PrepackedV2Table(samples, adapter, device)
    distill = PrepackedDistillDataset(samples, adapter, device)
    batch_ops = {}
    for bs in (32, 64, 128, 256):
        if bs > min(len(samples), len(decisions)):
            continue
        positions = _full_batches(len(samples), bs, args.seed)
        raw = [decisions[i : i + bs] for i in range(0, len(decisions) - bs + 1, bs)]
        measure = partial(_time_op, args, device, rows=bs)
        ops = {
            "rollout_pad": _time_op(args, cpu, adapter.pad_decisions, raw, rows=bs),
            "ppo_gather_padded": measure(table.gather, positions),
            "ppo_gather_packed": measure(table.gather_packed, positions),
            "distill_gather": measure(distill.batch, positions),
        }
        if device.type == "cuda":
            padded = [adapter.pad_decisions(batch) for batch in raw]
            ops["rollout_h2d"] = measure(lambda b: b.to(device), padded)
        batch_ops[str(bs)] = ops

    return {
        "suite": "pipeline",
        "system": _system_info(device),
        "teacher_checkpoint": identity,
        "num_games": args.games,
        "native_v2_sim": native,
        "native_paired_sim": paired,
        "teacher_collection_sweep": teacher_sweep,
        "prepack_samples": len(samples),
        "prepack": prepack,
        "batch_ops": batch_ops,
    }


def _kineto_gpu_busy_summary(trace_gz: Path) -> dict[str, Any]:
    with gzip.open(trace_gz, "rt", encoding="utf-8") as f:
        events = json.load(f).get("traceEvents", [])
    # Use the same iteration window for GPU busy time and kernel statistics.
    iteration = next(
        ev
        for ev in events
        if ev.get("ph") == "X"
        and ev.get("cat") == "user_annotation"
        and ev.get("name") == "rl.iteration"
    )
    start = iteration["ts"]
    wall_us = iteration["dur"]
    end = start + wall_us
    intervals = []
    kernel_count = 0
    kernel_dur_sum = 0.0
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") not in (
            "kernel",
            "gpu_memcpy",
            "gpu_memset",
        ):
            continue
        left = max(start, ev["ts"])
        right = min(end, ev["ts"] + ev["dur"])
        if left >= right:
            continue
        intervals.append((left, right))
        if ev["cat"] == "kernel":
            kernel_count += 1
            kernel_dur_sum += right - left

    busy_us = 0.0
    covered = start
    for left, right in sorted(intervals):
        busy_us += max(0.0, right - max(covered, left))
        covered = max(covered, right)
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
    # P0 is published before training; subsequent snapshots appear at the end
    # of each publication iteration, so only the next rollout can use them.
    full_pool_skip = 1
    if args.ensure_full_pool:
        full_pool_skip = max(1, (cfg.history_capacity - 1) * cfg.publication_interval)
        if cfg.ppo_iterations <= full_pool_skip:
            raise ValueError(
                f"--ensure-full-pool requires ppo_iterations > {full_pool_skip} "
                f"for history_capacity={cfg.history_capacity}, "
                f"publication_interval={cfg.publication_interval}"
            )

    # 1) Unprofiled run for clean steady-state wall-clock timing
    t0 = perf_counter()
    res_unprof = rl_run.train(
        checkpoint,
        out_dir / "ppo-unprofiled",
        config=cfg,
        model_config=model_cfg,
    )
    unprof_wall_s = perf_counter() - t0
    initial = res_unprof["initial_checkpoint"]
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
        if res_prof["initial_checkpoint"]["sha256"] != initial["sha256"]:
            raise ValueError(
                "profiled and unprofiled runs used different initial weights"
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
        "system": _system_info(
            torch.device(cfg.device),
            rl_model_config(model_config_from_dict(initial["model_config"])),
            cfg,
        ),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": initial["sha256"],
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
        description="Transformer performance benchmark"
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
    p_model.add_argument("--padded", action="store_true", help="Disable packed PPO")

    p_pipe = sub.add_parser("pipeline")
    p_pipe.add_argument("--games", type=int, default=32)
    for command in (p_model, p_pipe):
        command.add_argument("--warmup", type=int, default=5)
        command.add_argument("--iters", type=int, default=20)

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
    p_ppo.add_argument(
        "--checkpoint", default=None, help="Optional v2 policy checkpoint"
    )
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
    if args.suite == "ppo" and args.trace and not args.with_profile:
        parser.error("--trace requires --with-profile")
    if args.suite in ("model", "pipeline") and (args.warmup < 0 or args.iters < 1):
        parser.error("microbenchmarks require nonnegative warmup and positive iterations")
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
