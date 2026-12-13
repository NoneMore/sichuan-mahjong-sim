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
import copy
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import mahjong_eval
import numpy as np
import torch
from mahjong_bc import (
    MahjongTransformerPolicy,
    MahjongValueNetwork,
    TransformerConfig,
    build_policy,
    load_policy_checkpoint,
    pad_decision_inputs_v2,
)
from mahjong_eval.execution import GameSpec, NativeTeacher, execute_games
from mahjong_rl import run as rl_run
from mahjong_rl import training
from mahjong_rl.config import AdamWConfig, TrainConfig
from mahjong_rl.distill import distill_train
from mahjong_rl.distill_collect import (
    CollectedDataset,
    DistillSample,
    collate_distill_batch,
    collect_paired_dataset,
    scan_split_seeds,
)
from mahjong_rl.distill_config import DistillConfig
from mahjong_rl.distill_loss import masked_kl_terms
from mahjong_rl.encoding import V2Adapter
from mahjong_rl.model import FiniteChecks, critic_values, legal_log_probs
from mahjong_rl.profiling import ProfileOptions, gpu_memory_snapshot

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
    except Exception:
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


def _collect_real_samples(
    teacher_path: Path,
    device: torch.device,
    *,
    num_games: int = 24,
    seed: int = 7,
) -> CollectedDataset:
    loaded = load_policy_checkpoint(teacher_path, device=device)
    teacher = loaded.model.eval().requires_grad_(False)
    gen = torch.Generator(device=device).manual_seed(seed)
    return collect_paired_dataset(
        teacher,
        device,
        gen,
        split="train",
        seed_cursor=0,
        num_games=num_games,
        concurrent_games=min(num_games, 64),
        batch_size=64,
        decision_limit=mahjong_eval.DEFAULT_DECISION_LIMIT,
        max_history_len=None,
    )


def _build_batches(
    samples: tuple[DistillSample, ...],
    batch_size: int,
    *,
    bucketed: bool,
    seed: int = 7,
    max_batches: int = 24,
) -> list[list[DistillSample]]:
    rng = np.random.default_rng(seed)
    n = len(samples)
    if bucketed:
        order = sorted(range(n), key=lambda i: len(samples[i].history))
        buckets = 3
        chunks = []
        for b in range(buckets):
            lo = (b * n) // buckets
            hi = ((b + 1) * n) // buckets
            sub = order[lo:hi]
            rng.shuffle(sub)
            for i in range(0, len(sub), batch_size):
                if i + batch_size <= len(sub):
                    chunks.append(sub[i : i + batch_size])
        rng.shuffle(chunks)
        selected = chunks[:max_batches]
    else:
        order = rng.permutation(n).tolist()
        chunks = [order[i : i + batch_size] for i in range(0, n, batch_size)]
        selected = [c for c in chunks if len(c) == batch_size][:max_batches]
    return [[samples[i] for i in idx] for idx in selected]


def _time_cuda_op(
    device: torch.device,
    fn,
    *,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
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
    dataset = _collect_real_samples(
        Path(args.teacher), device, num_games=args.sample_games, seed=args.seed
    )
    adapter = V2Adapter(max_history_len=None)
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    use_amp = args.amp and device.type == "cuda"
    autocast_ctx = (
        (lambda: torch.autocast("cuda", dtype=torch.float16))
        if use_amp
        else (lambda: torch.autocast(device.type, enabled=False))
    )

    results: list[dict[str, Any]] = []
    for bs in batch_sizes:
        raw_batches = _build_batches(
            dataset.samples, bs, bucketed=args.bucketed, seed=args.seed, max_batches=32
        )
        if not raw_batches:
            continue
        collated = [collate_distill_batch(b, adapter, device) for b in raw_batches]
        valid_h = sum(int(inp.history_mask.sum().item()) for inp, _, _ in collated)
        padded_h = sum(inp.history_mask.numel() for inp, _, _ in collated)
        valid_c = sum(int(inp.candidate_mask.sum().item()) for inp, _, _ in collated)
        padded_c = sum(inp.candidate_mask.numel() for inp, _, _ in collated)
        mean_h_cap = statistics.mean(inp.history_capacity for inp, _, _ in collated)
        mean_c_cap = statistics.mean(inp.candidate_count for inp, _, _ in collated)

        actor = build_policy(TransformerConfig(), seed=args.seed).to(device)
        reference = copy.deepcopy(actor).eval().requires_grad_(False)
        critic = MahjongValueNetwork.from_policy(actor).to(device)

        opt_kwargs: dict[str, Any] = {"lr": 3e-4}
        if args.optimizer == "fused" and device.type == "cuda":
            opt_kwargs["fused"] = True
        elif args.optimizer == "foreach" and device.type == "cuda":
            opt_kwargs["foreach"] = True
            opt_kwargs["fused"] = False
        else:
            opt_kwargs["fused"] = False
            opt_kwargs["foreach"] = False
        actor_opt = torch.optim.AdamW(actor.parameters(), **opt_kwargs)
        critic_opt = torch.optim.AdamW(critic.parameters(), **opt_kwargs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Synthetic PPO targets matching real batch shapes
        ppo_meta = []
        with torch.no_grad(), autocast_ctx():
            for inp, _, _ in collated:
                logits = actor(inp, validate=False).float()
                logs = torch.log_softmax(logits.masked_fill(~inp.mask, float("-inf")), dim=-1)
                sel = torch.zeros(bs, dtype=torch.int64, device=device)
                old_l = logs.gather(1, sel[:, None]).squeeze(1).detach()
                adv = torch.randn(bs, device=device)
                ret = torch.randn(bs, device=device)
                ppo_meta.append((sel, old_l, adv, ret))

        n_b = len(collated)

        # 1) Actor inference
        actor.eval()
        def actor_inf(i: int) -> None:
            inp, _, _ = collated[i % n_b]
            with torch.no_grad(), autocast_ctx():
                logits = actor(inp, validate=False)
            _ = torch.log_softmax(logits.float().masked_fill(~inp.mask, float("-inf")), dim=-1)

        t_actor_inf = _time_cuda_op(device, actor_inf, warmup=args.warmup, iters=args.iters)

        # 2) Critic inference
        critic.eval()
        def critic_inf(i: int) -> None:
            inp, _, _ = collated[i % n_b]
            with torch.no_grad(), autocast_ctx():
                _ = critic(inp, validate=False).float()

        t_critic_inf = _time_cuda_op(device, critic_inf, warmup=args.warmup, iters=args.iters)

        # 3) Distill fwd+bwd+step
        actor.train()
        def distill_step(i: int) -> None:
            inp, t_logs, _ = collated[i % n_b]
            actor_opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                logits = actor(inp, validate=False)
            terms = masked_kl_terms(logits.float(), t_logs, inp.candidate_mask, validate=False)
            loss = terms.kl.mean()
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(actor_opt)
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                scaler.step(actor_opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                actor_opt.step()

        t_distill = _time_cuda_op(device, distill_step, warmup=args.warmup, iters=args.iters)

        # 4) PPO Actor fwd (+ ref) + bwd + step
        actor.eval()
        def ppo_actor_step(i: int, with_ref: bool) -> None:
            inp, _, _ = collated[i % n_b]
            sel, old_l, adv, _ = ppo_meta[i % n_b]
            actor_opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                logits = actor(inp, validate=False)
                ref_logits = None
                if with_ref:
                    with torch.no_grad():
                        ref_logits = reference(inp, validate=False)
            logs = torch.log_softmax(logits.float().masked_fill(~inp.mask, float("-inf")), dim=-1)
            new_l = logs.gather(1, sel[:, None]).squeeze(1)
            ratio = (new_l - old_l).exp()
            surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            probs = logs.exp()
            z_logs = logs.masked_fill(~inp.mask, 0.0)
            ent = -(probs * z_logs).sum(dim=1)
            if with_ref and ref_logits is not None:
                ref_logs = torch.log_softmax(
                    ref_logits.float().masked_fill(~inp.mask, float("-inf")), dim=-1
                ).masked_fill(~inp.mask, 0.0)
                kl = (probs * (z_logs - ref_logs)).sum(dim=1)
                loss = (-surr + 0.02 * kl - 0.01 * ent).mean()
            else:
                loss = (-surr - 0.01 * ent).mean()
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(actor_opt)
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                scaler.step(actor_opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
                actor_opt.step()

        t_ppo_actor_ref = _time_cuda_op(
            device, lambda i: ppo_actor_step(i, True), warmup=args.warmup, iters=args.iters
        )
        t_ppo_actor_noref = _time_cuda_op(
            device, lambda i: ppo_actor_step(i, False), warmup=args.warmup, iters=args.iters
        )

        # 5) Critic fwd + bwd + step
        def critic_step(i: int) -> None:
            inp, _, _ = collated[i % n_b]
            _, _, _, ret = ppo_meta[i % n_b]
            critic_opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                vals = critic(inp, validate=False)
            loss = torch.nn.functional.huber_loss(vals.float(), ret, delta=1.0)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(critic_opt)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                scaler.step(critic_opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5, error_if_nonfinite=True)
                critic_opt.step()

        t_critic_step = _time_cuda_op(device, critic_step, warmup=args.warmup, iters=args.iters)

        # 6) Isolated optimizer step (gradients already populated)
        inp0, t_logs0, _ = collated[0]
        actor_opt.zero_grad(set_to_none=True)
        loss0 = masked_kl_terms(actor(inp0, validate=False).float(), t_logs0, inp0.candidate_mask, validate=False).kl.mean()
        loss0.backward()
        _cuda_sync(device)
        t_opt_only = _time_cuda_op(
            device, lambda _: actor_opt.step(), warmup=args.warmup, iters=args.iters
        )
        actor_opt.zero_grad(set_to_none=True)

        results.append(
            {
                "batch_size": bs,
                "amp": use_amp,
                "bucketed": args.bucketed,
                "optimizer": args.optimizer,
                "mean_history_cap": round(mean_h_cap, 1),
                "mean_candidate_cap": round(mean_c_cap, 1),
                "history_fill_ratio": round(valid_h / max(1, padded_h), 4),
                "candidate_fill_ratio": round(valid_c / max(1, padded_c), 4),
                "actor_inference": {
                    **t_actor_inf,
                    "rows_per_sec": round(bs * 1000.0 / t_actor_inf["steady_median_ms"], 1),
                },
                "critic_inference": {
                    **t_critic_inf,
                    "rows_per_sec": round(bs * 1000.0 / t_critic_inf["steady_median_ms"], 1),
                },
                "distill_step": {
                    **t_distill,
                    "rows_per_sec": round(bs * 1000.0 / t_distill["steady_median_ms"], 1),
                },
                "ppo_actor_with_ref_step": {
                    **t_ppo_actor_ref,
                    "rows_per_sec": round(bs * 1000.0 / t_ppo_actor_ref["steady_median_ms"], 1),
                },
                "ppo_actor_no_ref_step": {
                    **t_ppo_actor_noref,
                    "rows_per_sec": round(bs * 1000.0 / t_ppo_actor_noref["steady_median_ms"], 1),
                },
                "critic_step": {
                    **t_critic_step,
                    "rows_per_sec": round(bs * 1000.0 / t_critic_step["steady_median_ms"], 1),
                },
                "optimizer_step_only": t_opt_only,
            }
        )

    return {
        "suite": "model",
        "system": _system_info(device),
        "sample_games": dataset.games_count,
        "sample_count": len(dataset.samples),
        "history_length_distribution": dataset.history_length_distribution,
        "results": results,
    }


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
    loaded = load_policy_checkpoint(Path(args.teacher), device=device)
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
            raw_decisions[i : i + bs]
            for i in range(0, len(raw_decisions) - bs + 1, bs)
        ]
        t0 = perf_counter()
        cpu_batches = [pad_decision_inputs_v2(b) for b in dec_batches]
        pad_s = perf_counter() - t0

        # H2D blocking vs pinned non-blocking
        _cuda_sync(device)
        t0 = perf_counter()
        for cb in cpu_batches:
            _ = cb.to(device, non_blocking=False)
        _cuda_sync(device)
        h2d_sync_s = perf_counter() - t0

        h2d_nb_s = None
        if device.type == "cuda":
            from dataclasses import fields
            from mahjong_bc.encoding_v2 import DecisionInputsV2

            pinned = [
                DecisionInputsV2(
                    **{f.name: getattr(cb, f.name).pin_memory() for f in fields(cb)}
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
        s_batches = [
            samples[i : i + bs] for i in range(0, min(len(samples), 2048) - bs + 1, bs)
        ]
        _cuda_sync(device)
        t0 = perf_counter()
        for sb in s_batches:
            _ = collate_distill_batch(sb, adapter, device)
        _cuda_sync(device)
        collate_s = perf_counter() - t0

        batch_ops[str(bs)] = {
            "num_batches": len(dec_batches),
            "pad_decision_inputs_v2_ms_per_batch": round(pad_s * 1000.0 / len(dec_batches), 3),
            "h2d_default_ms_per_batch": round(h2d_sync_s * 1000.0 / len(dec_batches), 3),
            "h2d_pinned_nb_ms_per_batch": None
            if h2d_nb_s is None
            else round(h2d_nb_s * 1000.0 / len(dec_batches), 3),
            "collate_distill_ms_per_batch": round(collate_s * 1000.0 / len(s_batches), 3),
        }

    return {
        "suite": "pipeline",
        "system": _system_info(device),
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


def bench_distill(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    out_dir = Path(args.work_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
        "optimizer": AdamWConfig(lr=3e-4),
        "max_history_len": None,
        "verify_candidate_alignment": False,
    }
    if args.extra_config:
        cfg_kwargs.update(json.loads(args.extra_config))
    cfg = DistillConfig.from_dict(
        {
            **cfg_kwargs,
            "optimizer": asdict(cfg_kwargs["optimizer"])
            if isinstance(cfg_kwargs["optimizer"], AdamWConfig)
            else cfg_kwargs["optimizer"],
        }
    )

    t0 = perf_counter()
    res = distill_train(
        Path(args.teacher),
        out_dir / "distill-run",
        config=cfg,
        student_config=TransformerConfig(),
    )
    total_wall_s = perf_counter() - t0
    iters = res["completed_this_invocation"]
    steady = iters[1:] if len(iters) > 1 else iters
    return {
        "suite": "distill",
        "system": _system_info(device),
        "config": cfg.to_dict(),
        "total_wall_seconds": round(total_wall_s, 3),
        "validation_summary": res["validation_summary"],
        "warmup_iteration": iters[0] if iters else None,
        "steady_state_summary": {
            "count": len(steady),
            "mean_collection_seconds": round(
                statistics.mean(it["timings"]["collection_seconds"] for it in steady), 3
            ),
            "mean_train_seconds": round(
                statistics.mean(it["timings"]["train_seconds"] for it in steady), 3
            ),
            "mean_val_seconds": round(
                statistics.mean(it["timings"]["val_seconds"] for it in steady), 3
            ),
            "mean_iteration_seconds": round(
                statistics.mean(it["timings"]["iteration_seconds"] for it in steady), 3
            ),
            "mean_train_samples_per_sec": round(
                statistics.mean(
                    it["throughput"]["train_samples_per_second"] for it in steady
                ),
                1,
            ),
            "mean_iteration_games_per_sec": round(
                statistics.mean(
                    it["throughput"]["iteration_games_per_second"] for it in steady
                ),
                2,
            ),
            "max_allocated_mib": round(
                max(it["gpu_memory"]["max_allocated_bytes"] for it in steady) / (1024**2), 2
            )
            if device.type == "cuda"
            else None,
            "max_reserved_mib": round(
                max(it["gpu_memory"]["max_reserved_bytes"] for it in steady) / (1024**2), 2
            )
            if device.type == "cuda"
            else None,
        },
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
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
        "history_capacity": 4,
        "publication_interval": 1,
        "max_history_len": None,
    }
    if args.extra_config:
        cfg_dict.update(json.loads(args.extra_config))
    cfg = TrainConfig.from_dict(cfg_dict)

    # 1) Unprofiled run for clean steady-state wall-clock timing
    t0 = perf_counter()
    res_unprof = rl_run.train(
        None,
        out_dir / "ppo-unprofiled",
        config=cfg,
        model_config=TransformerConfig(),
    )
    unprof_wall_s = perf_counter() - t0
    unprof_perf = res_unprof["performance"]
    ppo_unprof = [p for p in unprof_perf if p["phase"] == "ppo"]
    steady_ppo = ppo_unprof[1:] if len(ppo_unprof) > 1 else ppo_unprof

    # 2) Profiled run (same config & seed, profiling the last PPO iteration)
    profile_data = None
    prof_overhead_pct = None
    if args.with_profile:
        prof_dir = out_dir / "profile"
        skip_iters = args.warmup_iters + max(0, args.ppo_iters - 1)
        t0 = perf_counter()
        res_prof = rl_run.train(
            None,
            out_dir / "ppo-profiled",
            config=cfg,
            model_config=TransformerConfig(),
            profiling=ProfileOptions(prof_dir, skip=skip_iters, iterations=1, trace=False),
        )
        _ = perf_counter() - t0
        last_ord = args.warmup_iters + args.ppo_iters
        profile_data = json.loads(
            (prof_dir / f"iteration-{last_ord:06d}.json").read_text(encoding="utf-8")
        )
        unprof_last_s = unprof_perf[-1]["iteration_seconds"]
        prof_last_s = res_prof["performance"][-1]["iteration_seconds"]
        prof_overhead_pct = round((prof_last_s - unprof_last_s) / unprof_last_s * 100.0, 2)

    return {
        "suite": "ppo",
        "system": _system_info(device),
        "config": cfg.to_dict(),
        "unprofiled_wall_seconds": round(unprof_wall_s, 3),
        "profiling_overhead_pct": prof_overhead_pct,
        "steady_ppo_summary": {
            "count": len(steady_ppo),
            "mean_rollout_seconds": round(
                statistics.mean(p["rollout_seconds"] for p in steady_ppo), 3
            ),
            "mean_optimize_seconds": round(
                statistics.mean(p["optimize_seconds"] for p in steady_ppo), 3
            ),
            "mean_iteration_seconds": round(
                statistics.mean(p["iteration_seconds"] for p in steady_ppo), 3
            ),
            "mean_rollout_games_per_sec": round(
                statistics.mean(p["throughput"]["rollout_games_per_second"] for p in steady_ppo), 2
            ),
            "mean_rollout_decisions_per_sec": round(
                statistics.mean(
                    p["throughput"]["rollout_decisions_per_second"] for p in steady_ppo
                ),
                1,
            ),
            "mean_optimize_decisions_per_sec": round(
                statistics.mean(
                    p["throughput"]["optimize_decisions_per_second"] for p in steady_ppo
                ),
                1,
            ),
            "mean_iteration_games_per_sec": round(
                statistics.mean(
                    p["throughput"]["iteration_games_per_second"] for p in steady_ppo
                ),
                2,
            ),
            "max_allocated_mib": round(
                max(p["gpu_memory"]["max_allocated_bytes"] for p in steady_ppo) / (1024**2), 2
            )
            if device.type == "cuda"
            else None,
            "max_reserved_mib": round(
                max(p["gpu_memory"]["max_reserved_bytes"] for p in steady_ppo) / (1024**2), 2
            )
            if device.type == "cuda"
            else None,
        },
        "unprofiled_iterations": unprof_perf,
        "profile_last_ppo": profile_data,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transformer 3-tier performance benchmark")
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
    p_model.add_argument("--optimizer", choices=("fused", "foreach", "default"), default="fused")
    p_model.add_argument("--warmup", type=int, default=5)
    p_model.add_argument("--iters", type=int, default=20)

    p_pipe = sub.add_parser("pipeline")
    p_pipe.add_argument("--games", type=int, default=32)

    p_distill = sub.add_parser("distill")
    p_distill.add_argument("--work-dir", required=True)
    p_distill.add_argument("--iterations", type=int, default=3)
    p_distill.add_argument("--games-per-iter", type=int, default=32)
    p_distill.add_argument("--val-games", type=int, default=8)
    p_distill.add_argument("--concurrent-games", type=int, default=64)
    p_distill.add_argument("--batch-size", type=int, default=64)
    p_distill.add_argument("--minibatch-size", type=int, default=128)
    p_distill.add_argument("--epochs", type=int, default=2)
    p_distill.add_argument("--extra-config", default="")

    p_ppo = sub.add_parser("ppo")
    p_ppo.add_argument("--work-dir", required=True)
    p_ppo.add_argument("--warmup-iters", type=int, default=1)
    p_ppo.add_argument("--ppo-iters", type=int, default=3)
    p_ppo.add_argument("--games-per-iter", type=int, default=32)
    p_ppo.add_argument("--concurrent-games", type=int, default=64)
    p_ppo.add_argument("--batch-size", type=int, default=64)
    p_ppo.add_argument("--minibatch-size", type=int, default=128)
    p_ppo.add_argument("--epochs", type=int, default=2)
    p_ppo.add_argument("--kl-coef", type=float, default=0.02)
    p_ppo.add_argument("--teacher-cache-bytes", type=int, default=0)
    p_ppo.add_argument("--with-profile", action="store_true")
    p_ppo.add_argument("--extra-config", default="")

    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    handlers = {
        "model": bench_model,
        "pipeline": bench_pipeline,
        "distill": bench_distill,
        "ppo": bench_ppo,
    }
    report = handlers[args.suite](args)
    encoded = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
