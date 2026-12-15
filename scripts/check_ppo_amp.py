"""Paired v2 AMP checks and fixed-rollout Optimize timing from a PPO run."""

import argparse
import json
import random
import statistics
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
from mahjong_bc.transformer import _INITIAL_TEMPORAL_CACHE, RMSNorm
from mahjong_rl import rollout, training
from mahjong_rl._cuda_graphs import CUDAGraphV2Runner
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import TrainConfig
from mahjong_rl.encoding import shuffled_minibatches
from mahjong_rl.model import FiniteChecks, critic_values, legal_log_probs
from mahjong_rl.planning import build_plan
from mahjong_rl.profiling import gpu_memory_snapshot
from mahjong_rl.recovery import Models, build_actor, read_commit
from torch.nn.utils import parameters_to_vector


def vector(model):
    return parameters_to_vector(model.parameters()).detach()


def compare(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {
        "max_abs": (a - b).abs().max().item(),
        "cosine": torch.cosine_similarity(a, b, dim=0).item(),
    }


def padded_attention(q, k, v, layout):
    """Change only attention dispatch, keeping all packed projections intact."""

    def indices(cu, width):
        pos = torch.arange(width, device=q.device)
        valid = pos < cu.diff()[:, None]
        return (cu[:-1, None] + pos).masked_fill(~valid, 0), valid

    qi, queries = indices(layout.cu_q, layout.max_q)
    ki, keys = indices(layout.cu_k, layout.max_k)
    out = F.scaled_dot_product_attention(
        q[0, qi].transpose(1, 2),
        k[0, ki].transpose(1, 2),
        v[0, ki].transpose(1, 2),
        attn_mask=keys[:, None, None, :],
    )
    return out.transpose(1, 2)[queries].unsqueeze(0)


class OptimizeTimer:
    """Lightweight production-compatible profiler section timer."""

    def __init__(self):
        self.sections = {}
        self.valid_history_events = 0
        self.padded_history_events = 0
        self.valid_candidates = 0
        self.padded_candidates = 0

    def optimize_section(self, name, *, prefix=""):
        @contextmanager
        def measure():
            start = perf_counter()
            yield
            key = f"{prefix}{name}"
            self.sections[key] = self.sections.get(key, 0.0) + (
                perf_counter() - start
            )

        return measure()


def check_rows(rt, runner, batches, targets, positions, rollout_values):
    models = rt.models
    privileged = rt.config.critic_architecture == "privileged"
    behavior = torch.stack((targets.old_logs, rollout_values), 1)
    half_critic = deepcopy(models.critic).eval().requires_grad_(False).half()

    def predict(public, selected, critic_inputs, *, half=False, grad=False):
        actor = runner.actor if half else models.actor
        critic = half_critic if half else models.critic
        with torch.set_grad_enabled(grad):
            logs = legal_log_probs(actor, public, validate=False, amp=not half)
            values = critic_values(critic, critic_inputs, validate=False, amp=not half)
            return (
                torch.stack((logs.gather(1, selected[:, None]).flatten(), values), 1)
                .detach()
                .cpu()
            )

    def promoted(norm, x):
        return F.rms_norm(x.float(), (x.size(-1),), norm.weight.float(), norm.eps)

    diffs = []
    for pos in positions:
        batch = batches.batch(pos, training=True)
        policy = batch.policy
        public, chosen = policy.inputs, policy.selected
        critic_inputs = batch.critic_inputs
        train = predict(public, chosen, critic_inputs, grad=True)
        inference = predict(public, chosen, critic_inputs)
        template = predict(public, chosen, critic_inputs, half=True)
        if batches.table is not None:
            padded_public, padded_idx, _ = batches.table.gather(pos)
            if privileged:
                padded_critic = batches.table.gather_privileged(
                    padded_idx, padded_public
                )
            else:
                padded_critic = padded_public
        else:
            padded_public = public
            padded_critic = critic_inputs
        padded = predict(padded_public, chosen, padded_critic, grad=True)
        with patch("mahjong_bc.transformer._varlen_attention", padded_attention):
            sdpa = predict(public, chosen, critic_inputs, grad=True)
        with patch.object(RMSNorm, "forward", promoted):
            fp32_norm = predict(public, chosen, critic_inputs, grad=True)
        diffs.append(
            torch.stack(
                (
                    train - behavior[pos],
                    template - inference,
                    inference - train,
                    train - padded,
                    train - sdpa,
                    train - fp32_norm,
                    # Only the Actor uses the half template during rollout.
                    torch.stack((template[:, 0], inference[:, 1]), 1) - behavior[pos],
                )
            )
        )
    errors = torch.cat(diffs, dim=1)
    assert torch.isfinite(errors).all()
    ratio = errors[0, :, 0].exp()
    names = [
        "recompute_behavior",
        "half_amp",
        "temporal",
        "packed_padded",
        "attention_only",
        "native_promoted",
        "rebatch",
    ]
    return {
        "ratio": [ratio.min().item(), ratio.max().item()],
        "clipped": int(((ratio - 1).abs() > rt.config.clip_epsilon).sum()),
        "abs_p99_max": {
            k: v.abs().quantile(torch.tensor([0.99, 1.0]), dim=0).tolist()
            for k, v in zip(names, errors, strict=True)
        },
    }


def gradients(rt, targets, pos, ppo_step):
    batches = OptimizeBatches(
        targets.rows,
        rt.config,
        ppo=True,
        adapter=rt.adapter,
        packed=rt.packed,
    )
    batches.bind_targets(targets)
    checks = FiniteChecks()
    if rt.config.kl_coef:
        # Match the production no-grad reference pass (including batch size).
        rt._precompute_reference_logs(batches)
    batch = batches.batch(pos, training=True)
    entropy = rt.config.entropy_schedule.value(rt.config.entropy_coef, ppo_step)
    actor = rt._actor_loss(batch.policy, checks, entropy, nullcontext)
    critic = rt._critic_loss(batch.critic_inputs, batch.critic_targets, checks)
    checks.validate()
    return [
        parameters_to_vector(
            torch.autograd.grad(loss * scale, tuple(model.parameters()))
        )
        / scale
        for loss, model, scale in [
            (actor, rt.models.actor, rt.models.actor_scaler.get_scale()),
            (critic, rt.models.critic, rt.models.critic_scaler.get_scale()),
        ]
    ]


def _snapshot(models):
    return {
        "models": {
            name: {
                key: value.detach().cpu().clone()
                for key, value in getattr(models, name).state_dict().items()
            }
            for name in ("actor", "critic", "reference")
        },
        "optimizers": {
            name: deepcopy(getattr(models, name + "_optimizer").state_dict())
            for name in ("actor", "critic")
        },
        "scalers": {
            name: deepcopy(getattr(models, name + "_scaler").state_dict())
            for name in ("actor", "critic")
        },
    }


def _restore(models, snapshot):
    for name in ("actor", "critic", "reference"):
        getattr(models, name).load_state_dict(snapshot["models"][name])
    for name in ("actor", "critic"):
        getattr(models, name + "_optimizer").load_state_dict(
            deepcopy(snapshot["optimizers"][name])
        )
        getattr(models, name + "_scaler").load_state_dict(
            snapshot["scalers"][name]
        )


def _models_for_architecture(
    commit, trial, base_architecture, *, force_fresh_critic=False
):
    if not force_fresh_critic and trial.critic_architecture == base_architecture:
        return Models.restore(dict(commit, optimizers=deepcopy(commit["optimizers"])), trial)
    actor = build_actor(commit)
    models = Models.create(actor, trial)
    models.actor.load_state_dict(commit["models"]["actor"])
    models.reference.load_state_dict(commit["models"]["reference"])
    models.actor_optimizer.load_state_dict(deepcopy(commit["optimizers"]["actor"]))
    if trial.amp:
        models.actor_scaler.load_state_dict(
            deepcopy(commit["grad_scalers"]["actor"])
        )
    return models


def _validate_compiled_diagnostics(diag, architecture):
    report = diag.get("compile_execution")
    if not isinstance(report, dict):
        raise RuntimeError("missing compile_execution diagnostics")
    if not report.get("compiled_initialized"):
        raise RuntimeError("torch_compile requested but Optimize stayed eager")
    calls = report["calls"]
    if calls["actor_train"]["compiled"] <= 0 or calls["actor_train"]["eager"]:
        raise RuntimeError(
            "Actor training fell back or never compiled: "
            f"{report.get('eager_reasons', {})}"
        )
    if calls["actor_eval"]["eager"]:
        raise RuntimeError(
            "Actor evaluation fell back: "
            f"{report.get('eager_reasons', {})}"
        )
    if architecture == "full":
        if calls["critic_train"]["compiled"] <= 0 or calls["critic_train"]["eager"]:
            raise RuntimeError("full Critic did not stay on compiled path")
    else:
        if calls["critic_train"]["compiled"] != 0:
            raise RuntimeError("privileged Critic unexpectedly used compile")
        if not report.get("privileged_critic_eager"):
            raise RuntimeError("privileged Critic eager mode not recorded")


def _measure_probe(opt, batches, targets, ppo_step, device):
    # Warm once without state changes, then time with CUDA synchronization.
    opt._actor_gradient_probe(batches, targets, ppo_step)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    stats = opt._actor_gradient_probe(batches, targets, ppo_step)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    return elapsed, stats


def run_architecture_suite(
    args, commit, base_cfg, fixed, architecture, *, force_fresh_critic=False
):
    trial_base = replace(base_cfg, critic_architecture=architecture)
    models_check = _models_for_architecture(
        commit,
        trial_base,
        base_cfg.critic_architecture,
        force_fresh_critic=force_fresh_critic,
    )
    rt = OptimizeRuntime(models_check, trial_base)
    if not rt.packed:
        raise RuntimeError("requires packed CUDA support")
    batches, targets, rollout_values = rt._prepare_batches(fixed, 1, ppo=True)
    rows = targets.rows
    seed = trial_base.run_seed
    ppo_step = commit["progress"]["ppo"]
    positions = shuffled_minibatches(
        len(rows),
        trial_base.minibatch_size,
        torch.Generator().manual_seed(seed),
        history_lengths=[len(r.history) for r in rows]
        if trial_base.length_bucketing
        else None,
    )
    if args.torch_compile and any(
        len(row.history) > _INITIAL_TEMPORAL_CACHE for row in rows
    ):
        raise RuntimeError(
            "history exceeds the compiled cache; comparison would include eager batches"
        )
    runner = CUDAGraphV2Runner(models_check.actor, device=torch.device(trial_base.device), amp=True)
    consistency = check_rows(
        rt, runner, batches, targets, positions, rollout_values
    )
    probe_seconds, probe_stats = _measure_probe(
        rt, batches, targets, ppo_step, torch.device(trial_base.device)
    )

    layouts = ["packed"] if args.packed_only else ["packed", "padded"]
    modes = list(layouts)
    if args.torch_compile:
        modes.extend(layout + "_compiled" for layout in layouts)
    names = ["actor", "critic"]
    grads, updates, times, stage_times, memory_peaks = {}, {}, {}, {}, {}
    compile_first = {}
    skips = {}
    compile_execution = {}
    runtimes = {}
    snapshots = {}
    for mode in modes:
        trial = replace(
            trial_base,
            packed_attention=mode.startswith("packed"),
            torch_compile=mode.endswith("_compiled"),
        )
        m = _models_for_architecture(
            commit,
            trial,
            base_cfg.critic_architecture,
            force_fresh_critic=force_fresh_critic,
        )
        opt = OptimizeRuntime(m, trial)
        if opt.packed != trial.packed_attention:
            raise RuntimeError(f"{mode}: packed support did not match request")
        if trial.torch_compile and not opt.compiled:
            raise RuntimeError(f"{mode} requested torch_compile but Inductor is unavailable")
        runtimes[mode] = (trial, m, opt)
        snapshots[mode] = _snapshot(m)
        times[mode] = []
        stage_times[mode] = []
        memory_peaks[mode] = []

    def initial_vectors(mode):
        m = runtimes[mode][1]
        return [vector(m.actor), vector(m.critic)]

    for i in range(args.repeats + 1):
        order = list(times) if i % 2 else list(reversed(times))
        for mode in order:
            trial, m, opt = runtimes[mode]
            _restore(m, snapshots[mode])
            if i == 0:
                grads[mode] = gradients(opt, targets, positions[0], ppo_step)
            initial = initial_vectors(mode)
            base_steps = {
                n: training.optimizer_steps(getattr(m, n + "_optimizer"))
                for n in names
            }
            shuffle = torch.Generator().manual_seed(seed)
            timer = OptimizeTimer()
            device = torch.device(trial.device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                before_allocated = int(torch.cuda.memory_allocated(device))
                before_reserved = int(torch.cuda.memory_reserved(device))
                torch.cuda.reset_peak_memory_stats(device)
            else:
                before_allocated = before_reserved = 0
            start = perf_counter()
            diag = opt.optimize(
                fixed, 1, shuffle, profiler=timer, ppo_step=ppo_step
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            memory = gpu_memory_snapshot(device)
            memory_entry = (
                {
                    "before_allocated_bytes": before_allocated,
                    "before_reserved_bytes": before_reserved,
                    "peak_allocated_bytes": memory["max_allocated_bytes"],
                    "peak_reserved_bytes": memory["max_reserved_bytes"],
                    "optimize_peak_allocated_delta_bytes": max(
                        0, memory["max_allocated_bytes"] - before_allocated
                    ),
                    "optimize_peak_reserved_delta_bytes": max(
                        0, memory["max_reserved_bytes"] - before_reserved
                    ),
                }
                if memory is not None
                else None
            )
            if trial.torch_compile:
                _validate_compiled_diagnostics(diag, architecture)
            if trial.torch_compile:
                compile_execution[mode] = diag["compile_execution"]
            if i:
                times[mode].append(elapsed)
                stage_times[mode].append(dict(timer.sections))
                memory_peaks[mode].append(memory_entry)
            else:
                compile_first[mode] = elapsed
                updates[mode] = [
                    vector(m.actor) - initial[0],
                    vector(m.critic) - initial[1],
                ]
                skips[mode] = [
                    len(diag[n + "_grad_norms"])
                    - (diag[n + "_optimizer_steps"] - base_steps[n])
                    for n in names
                ]

    report = {
        "architecture": architecture,
        "critic_parameters": sum(
            p.numel() for p in runtimes[modes[0]][1].critic.parameters()
        ),
        "rows": len(rows),
        "kl": trial_base.kl_coef,
        "seed": seed,
        "consistency": consistency,
        "skips": skips,
        "compile_execution": compile_execution,
        "first_optimize_seconds_after_gradients": compile_first,
        "seconds": times,
        "seconds_median": {
            mode: statistics.median(values) for mode, values in times.items()
        },
        "optimize_rows_per_second": {
            mode: len(rows) / statistics.median(values)
            for mode, values in times.items()
        },
        "stage_seconds_median": {},
        "stage_seconds_mean": {},
        "memory_peak": {},
    }
    for mode in modes:
        keys = sorted({key for entry in stage_times[mode] for key in entry})
        report["stage_seconds_mean"][mode] = {
            key: statistics.fmean(entry.get(key, 0.0) for entry in stage_times[mode])
            for key in keys
        }
        report["stage_seconds_median"][mode] = {
            key: statistics.median(entry.get(key, 0.0) for entry in stage_times[mode])
            for key in keys
        }
        if memory_peaks[mode] and memory_peaks[mode][0] is not None:
            entries = memory_peaks[mode]
            report["memory_peak"][mode] = {
                "before_allocated_bytes": entries[-1]["before_allocated_bytes"],
                "before_reserved_bytes": entries[-1]["before_reserved_bytes"],
                "max_peak_allocated_bytes": max(
                    entry["peak_allocated_bytes"] for entry in entries
                ),
                "max_peak_reserved_bytes": max(
                    entry["peak_reserved_bytes"] for entry in entries
                ),
                "max_optimize_peak_allocated_delta_bytes": max(
                    entry["optimize_peak_allocated_delta_bytes"]
                    for entry in entries
                ),
                "max_optimize_peak_reserved_delta_bytes": max(
                    entry["optimize_peak_reserved_delta_bytes"]
                    for entry in entries
                ),
            }
        else:
            report["memory_peak"][mode] = None
    report["gradient_probe"] = {
        "seconds": probe_seconds,
        "stats": {
            key: value
            for key, value in probe_stats.items()
            if key
            in (
                "actor_gradient_groups",
                "actor_gradient_rows_per_group",
                "actor_gradient_variance",
                "actor_gradient_mean_norm_sq",
                "actor_gradient_noise_ratio",
            )
        },
        "fraction_of_packed_eager_optimize": probe_seconds
        / report["seconds_median"]["packed"]
        if "packed" in report["seconds_median"]
        else None,
    }
    for label, pair in [("grad", grads), ("update", updates)]:
        if not args.packed_only:
            report[label] = {
                n: compare(a, b)
                for n, a, b in zip(names, pair["packed"], pair["padded"], strict=True)
            }
        if args.torch_compile:
            report[f"{label}_compiled_vs_eager"] = {}
            for layout in layouts:
                report[f"{label}_{layout}_compiled_vs_eager"] = {
                    n: compare(a, b)
                    for n, a, b in zip(
                        names, pair[layout + "_compiled"], pair[layout], strict=True
                    )
                }
    return report


def parse_architectures(value):
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts or any(part not in ("full", "privileged") for part in parts):
        raise ValueError("critic architectures must be 'full', 'privileged', or 'full,privileged'")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Also compare Inductor-compiled packed/padded Optimize against eager",
    )
    parser.add_argument(
        "--packed-only",
        action="store_true",
        help="With --torch-compile, skip both padded Optimize trials",
    )
    parser.add_argument(
        "--critic-architectures",
        help="comma-separated critic architectures to compare on the same fixed rollout",
    )
    args = parser.parse_args()
    if args.packed_only and not args.torch_compile:
        parser.error("--packed-only requires --torch-compile")
    try:
        architectures = parse_architectures(args.critic_architectures)
    except ValueError as exc:
        parser.error(str(exc))
    commit = read_commit(args.run)
    saved_cfg = TrainConfig.from_dict(commit["config"])
    base_architecture = saved_cfg.critic_architecture
    cfg = replace(
        saved_cfg,
        mode_weights=(100, 0, 0),
        games_per_iteration=args.games,
        concurrent_games=args.games,
        packed_attention=True,
        torch_compile=False,
    )
    if not cfg.amp or cfg.max_history_len is not None or args.repeats < 1:
        parser.error("requires CUDA AMP, full history and positive repeats")
    device = torch.device(cfg.device)
    requested = architectures or [base_architecture]
    collection_cfg = replace(
        cfg,
        critic_architecture="privileged" if "privileged" in requested else cfg.critic_architecture,
    )
    actor = build_actor(commit).to(device).eval()
    runner = CUDAGraphV2Runner(actor, amp=True, device=device)
    if not runner._supports_packed:
        raise RuntimeError("requires packed CUDA support")
    seed = cfg.run_seed
    plan, _, _ = build_plan(cfg, "fixed", 1, 0, {}, (), random.Random(seed))
    learner = rollout.LearnerSelector(
        actor,
        device,
        torch.Generator(device=device).manual_seed(seed),
        1,
        amp=True,
        graph_runner=runner,
    )
    fixed, _ = rollout.collect(plan, learner, {}, collection_cfg, "ppo", None)
    del actor, runner, learner

    if len(requested) == 1:
        report = run_architecture_suite(args, commit, cfg, fixed, requested[0])
    else:
        suites = {}
        for architecture in requested:
            suites[architecture] = run_architecture_suite(
                args, commit, cfg, fixed, architecture, force_fresh_critic=True
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report = {
            "rows": next(iter(suites.values()))["rows"],
            "seed": seed,
            "kl": cfg.kl_coef,
            "architectures": suites,
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
