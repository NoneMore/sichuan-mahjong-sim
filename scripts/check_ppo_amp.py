"""Paired v2 AMP checks and fixed-rollout Optimize timing from a PPO run."""

import argparse
import json
import random
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
from mahjong_bc.encoding_v2 import MAX_ACTION_TILES, MELD_SLOT_COUNT
from mahjong_bc.transformer import RMSNorm, _INITIAL_TEMPORAL_CACHE
from mahjong_rl import rollout, training
from mahjong_rl._cuda_graphs import CUDAGraphV2Runner
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import TrainConfig
from mahjong_rl.encoding import shuffled_minibatches
from mahjong_rl.model import FiniteChecks, critic_values, legal_log_probs
from mahjong_rl.planning import build_plan
from mahjong_rl.recovery import Models, read_commit
from torch.nn.utils import parameters_to_vector


def optimize_flops(actor, rows, epochs):
    """Canonical valid-token MACs: full Critic, one reference even at KL=0."""
    cfg = actor.config
    enc = actor.state_encoder
    d, f, s = cfg.d_model, cfg.ffn_hidden, enc.d_sem
    static = (
        27 * (4 * 2 * s * s + enc.tile_encoder.proj.in_features * d)
        + 4 * (MELD_SLOT_COUNT * 3 * s * s + enc.player_encoder.proj.in_features * d)
        + enc.global_encoder.proj.in_features * d
    )
    total = 0
    for row in rows:
        h, c = len(row.history), row.candidate_count
        t = 32 + h
        state = static + h * (enc.history_encoder.proj.in_features + d) * d
        state += cfg.layers * (t * (4 * d * d + 3 * d * f) + 2 * t * t * d)
        policy = state + c * (MAX_ACTION_TILES * s * s + 4 * s * d + d)
        policy += cfg.decoder_layers * (
            2 * (t + c) * d * d + 2 * c * t * d + 3 * c * d * f
        )
        critic = state + d * d + d
        total += (3 * epochs + 1) * (policy + critic) + policy
    return 2 * total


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


def check_rows(rt, runner, targets, positions):
    cfg, models = rt.config, rt.models
    batches = OptimizeBatches(targets, cfg, ppo=True, adapter=rt.adapter, packed=True)
    behavior = torch.stack(
        (targets.old_logs, torch.tensor([r.behavior.value for r in targets.rows])), 1
    )

    def predict(inputs, selected, *, half=False, grad=False):
        source = runner if half else models
        with torch.set_grad_enabled(grad):
            logs = legal_log_probs(source.actor, inputs, validate=False, amp=not half)
            values = critic_values(source.critic, inputs, validate=False, amp=not half)
            return (
                torch.stack((logs.gather(1, selected[:, None]).flatten(), values), 1)
                .detach()
                .cpu()
            )

    def promoted(norm, x):
        return F.rms_norm(x.float(), (x.size(-1),), norm.weight.float(), norm.eps)

    diffs = []
    for pos in positions:
        policy = batches.batch(pos, training=True).policy
        inputs, chosen = policy.inputs, policy.selected
        train = predict(inputs, chosen, grad=True)
        inference = predict(inputs, chosen)
        template = predict(inputs, chosen, half=True)
        padded = predict(batches.table.gather(pos)[0], chosen, grad=True)
        with patch("mahjong_bc.transformer._varlen_attention", padded_attention):
            sdpa = predict(inputs, chosen, grad=True)
        with patch.object(RMSNorm, "forward", promoted):
            fp32_norm = predict(inputs, chosen, grad=True)
        diffs.append(
            torch.stack(
                (
                    train - behavior[pos],
                    template - inference,
                    inference - train,
                    train - padded,
                    train - sdpa,
                    train - fp32_norm,
                    template - behavior[pos],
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
        "clipped": int(((ratio - 1).abs() > cfg.clip_epsilon).sum()),
        "abs_p99_max": {
            k: v.abs().quantile(torch.tensor([0.99, 1.0]), dim=0).tolist()
            for k, v in zip(names, errors, strict=True)
        },
    }


def gradients(rt, targets, pos, ppo_step):
    batches = OptimizeBatches(
        targets, rt.config, ppo=True, adapter=rt.adapter, packed=rt.packed
    )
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
    args = parser.parse_args()
    commit = read_commit(args.run)
    cfg = replace(
        TrainConfig.from_dict(commit["config"]),
        mode_weights=(100, 0, 0),
        games_per_iteration=args.games,
        concurrent_games=args.games,
        packed_attention=True,
        torch_compile=False,
    )
    if not cfg.amp or cfg.max_history_len is not None or args.repeats < 1:
        parser.error("requires CUDA AMP, full history and positive repeats")
    device = torch.device(cfg.device)
    models = Models.restore(commit, cfg)
    runner = CUDAGraphV2Runner(
        models.actor, critic=models.critic, device=device, amp=True
    )
    rt = OptimizeRuntime(models, cfg)
    if not runner._supports_packed or not rt.packed:
        raise RuntimeError("requires packed CUDA support")
    seed = cfg.run_seed
    plan, _, _ = build_plan(cfg, "fixed", 1, 0, {}, (), random.Random(seed))
    learner = rollout.LearnerSelector(
        models.actor,
        models.critic,
        device,
        torch.Generator(device=device).manual_seed(seed),
        1,
        amp=True,
        joint_runner=runner,
    )
    fixed, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    targets = training.prepare_targets(fixed, 1, cfg)
    rows = targets.rows
    if args.torch_compile and any(
        len(row.history) > _INITIAL_TEMPORAL_CACHE for row in rows
    ):
        parser.error("history exceeds the compiled cache; comparison would include eager batches")
    positions = shuffled_minibatches(
        len(rows),
        cfg.minibatch_size,
        torch.Generator().manual_seed(seed),
        history_lengths=[len(r.history) for r in rows]
        if cfg.length_bucketing
        else None,
    )
    flops = optimize_flops(models.actor, rows, cfg.epochs)
    report = {
        "rows": len(rows),
        "kl": cfg.kl_coef,
        "seed": seed,
        "flops": flops,
        "consistency": check_rows(rt, runner, targets, positions),
    }
    names = ["actor", "critic"]
    initial = [vector(models.actor), vector(models.critic)]
    modes = ["packed", "padded"]
    if args.torch_compile:
        modes.extend(["packed_compiled", "padded_compiled"])
    grads, updates = {}, {}
    times = {mode: [] for mode in modes}
    ppo_step = commit["progress"]["ppo"]
    compile_first = {}
    runtimes = {}
    for mode in modes:
        trial = replace(
            cfg,
            packed_attention=mode.startswith("packed"),
            torch_compile=mode.endswith("_compiled"),
        )
        # Unfused AdamW can retain the checkpoint's CPU step tensors by reference.
        m = Models.restore(dict(commit, optimizers=deepcopy(commit["optimizers"])), trial)
        opt = OptimizeRuntime(m, trial)
        assert opt.packed == trial.packed_attention
        if trial.torch_compile and not opt.compiled:
            raise RuntimeError(f"{mode} requested torch_compile but Inductor is unavailable")
        runtimes[mode] = (trial, m, opt)

    for i in range(args.repeats + 1):
        for mode in list(times) if i % 2 else reversed(times):
            trial, m, opt = runtimes[mode]
            if i:
                # Keep compiled model identities. The frozen reference does not change.
                for name in names:
                    getattr(m, name).load_state_dict(commit["models"][name])
                    getattr(m, name + "_optimizer").load_state_dict(
                        deepcopy(commit["optimizers"][name])
                    )
                    getattr(m, name + "_scaler").load_state_dict(commit["grad_scalers"][name])
            else:
                grads[mode] = gradients(opt, targets, positions[0], ppo_step)
            shuffle = torch.Generator().manual_seed(seed)
            torch.cuda.synchronize(device)
            start = perf_counter()
            diag = opt.optimize(fixed, 1, shuffle, ppo_step=ppo_step)
            torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            if trial.torch_compile and not opt.compiled:
                raise RuntimeError(f"{mode} fell back to eager during verification")
            if i:
                times[mode].append(elapsed)
            else:
                compile_first[mode] = elapsed
                updates[mode] = [
                    vector(m.actor) - initial[0],
                    vector(m.critic) - initial[1],
                ]
                report[mode + "_skips"] = [
                    len(diag[n + "_grad_norms"])
                    - diag[n + "_optimizer_steps"]
                    + commit["last_diagnostics"][n + "_optimizer_steps"]
                    for n in names
                ]
    for label, pair in [("grad", grads), ("update", updates)]:
        report[label] = {
            n: compare(a, b)
            for n, a, b in zip(names, pair["packed"], pair["padded"], strict=True)
        }
        if args.torch_compile:
            for layout in ("packed", "padded"):
                report[f"{label}_{layout}_compiled_vs_eager"] = {
                    n: compare(a, b)
                    for n, a, b in zip(
                        names, pair[layout + "_compiled"], pair[layout], strict=True
                    )
                }
    report["first_optimize_seconds_after_gradients"] = compile_first
    report["seconds"] = times
    report["mfu"] = {k: flops / median(v) / 34.56e12 for k, v in times.items()}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
