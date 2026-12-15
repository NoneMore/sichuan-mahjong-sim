"""Probe static PPO forward/backward on a fresh check_ppo_amp-style rollout.

No optimizer steps. Run from a scratch directory for Kineto trace output.
"""

import argparse
import random
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from mahjong_rl import rollout, training
from mahjong_rl._cuda_graphs import CUDAGraphV2Runner
from mahjong_rl._optimize_batches import OptimizeBatches
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.config import TrainConfig
from mahjong_rl.encoding import shuffled_minibatches
from mahjong_rl.model import FiniteChecks
from mahjong_rl.planning import build_plan
from mahjong_rl.recovery import Models, read_commit


def fixture(path, *, compile_override=None):
    commit = read_commit(path)
    cfg = replace(
        TrainConfig.from_dict(commit["config"]),
        mode_weights=(100, 0, 0),
        games_per_iteration=32,
        concurrent_games=32,
    )
    if compile_override is not None:
        cfg = replace(cfg, torch_compile=compile_override)
    models = Models.restore(commit, cfg)
    rt = OptimizeRuntime(models, cfg)
    assert rt.packed and cfg.amp and cfg.kl_coef > 0
    if rt.compiled != cfg.torch_compile:
        raise RuntimeError("requested Inductor, but Optimize is eager")
    device = torch.device(cfg.device)
    runner = CUDAGraphV2Runner(models.actor, device=device, amp=True)
    assert runner._supports_packed
    seed = cfg.run_seed
    plan, _, _ = build_plan(cfg, "fixed", 1, 0, {}, (), random.Random(seed))
    learner = rollout.LearnerSelector(
        models.actor,
        device,
        torch.Generator(device=device).manual_seed(seed),
        1,
        amp=True,
        joint_runner=runner,
        requires_training_hidden=getattr(rt, "privileged", False),
    )
    fixed, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    rollout_values = rt._rollout_values(fixed, 1)
    targets = training.prepare_targets(fixed, 1, cfg, rollout_values)
    batches = OptimizeBatches(
        targets,
        cfg,
        ppo=True,
        adapter=rt.adapter,
        packed=True,
        privileged=getattr(rt, "privileged", False),
    )
    rt._precompute_reference_logs(batches)
    positions = shuffled_minibatches(
        len(targets.rows),
        cfg.minibatch_size,
        torch.Generator().manual_seed(seed),
        history_lengths=batches.history_lengths,
    )
    ordered = sorted(
        (p for p in positions if len(p) == cfg.minibatch_size),
        key=lambda p: sum(len(targets.rows[i].history) for i in p),
    )
    print(
        "rows",
        len(targets.rows),
        "events",
        [sum(len(targets.rows[i].history) for i in p) for p in ordered],
    )
    print("compiled", rt.compiled)
    return rt, batches, ordered, commit["progress"]["ppo"]


def probe(rt, batch, step, name, mode):
    model = getattr(rt.models, name)
    scaler = getattr(rt.models, name + "_scaler")
    cfg = rt.config
    entropy = cfg.entropy_schedule.value(cfg.entropy_coef, step)

    def forward():
        checks = FiniteChecks()
        if name == "actor":
            loss = rt._actor_loss(batch.policy, checks, entropy, nullcontext)
        else:
            loss = rt._critic_loss(batch.critic_inputs, batch.critic_targets, checks)
        checks.add(loss, "loss")
        # Same reduction as FiniteChecks.validate; keep the host decision
        # outside capture and before every backward, including graph replay.
        return loss, torch.stack([flag for flag, _ in checks._checks]).all()

    def validate(valid):
        if not bool(valid):
            raise ValueError("non-finite forward in diagnostic batch")

    def direct():
        model.zero_grad(set_to_none=True)
        loss, valid = forward()
        validate(valid)
        scaler.scale(loss).backward()
        return loss.detach()

    for _ in range(4):
        expected = direct()
    if cfg.torch_compile and (
        not rt.compiled
        or rt._prepare_compiled_inputs(
            batch.policy.inputs if name == "actor" else batch.critic_inputs,
            critic=name == "critic",
        )
        is None
    ):
        raise RuntimeError("batch would include eager fallback")
    grad = torch.nn.utils.parameters_to_vector(p.grad for p in model.parameters())
    model.zero_grad(set_to_none=True)
    fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(fwd, stream=stream):
        loss, valid = forward()
    fwd.replay()
    validate(valid)
    with torch.cuda.graph(bwd, stream=stream):
        scaler.scale(loss).backward()
    refs = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)

    def replay():
        fwd.replay()
        validate(valid)
        bwd.replay()
        return loss.detach()

    for _ in range(3):
        actual = replay()
    torch.testing.assert_close(actual, expected)
    other = torch.nn.utils.parameters_to_vector(refs)
    cosine = torch.cosine_similarity(grad, other, dim=0).item()
    if not cosine > 0.99999:
        raise ValueError(f"replay gradient mismatch: {cosine}")
    print(name, "loss", actual.item(), "grad cosine", cosine)
    if mode == "trace":
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            direct()
            torch.cuda.synchronize()
        output = Path(f"{name}.json")
        if output.exists():
            raise FileExistsError(output)
        prof.export_chrome_trace(str(output))
        return
    if mode in ("ncu", "nodes"):
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        (replay if mode == "ncu" else direct)()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    times = []
    variants = [("inductor" if rt.compiled else "eager", direct), ("graph", replay)]
    for i in range(7):
        row = {}
        for label, fn in variants[:: 1 if i % 2 else -1]:
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(6):
                fn()
            torch.cuda.synchronize()
            row[label] = round((perf_counter() - start) * 1000 / 6, 3)
        times.append(row)
    print("ms", {k: median(t[k] for t in times) for k in times[0]}, times, flush=True)


def calibrate():
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    y = torch.randn_like(x)
    z = torch.empty_like(x)
    for title, fn, amount in [
        ("copy GB/s", lambda: z.copy_(x), 2 * x.nbytes / 1e6),
        ("mm TF/s", lambda: torch.mm(x, y, out=z), 2 * 4096**3 / 1e9),
    ]:
        results = []
        for _ in range(9):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(40):
                fn()
            end.record()
            end.synchronize()
            results.append(round(amount * 40 / start.elapsed_time(end), 2))
        print(title, results[2:])


def main(path, mode, *indices, compile_override=None):
    if mode == "time":
        calibrate()
    rt, batches, ordered, step = fixture(path, compile_override=compile_override)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for i in indices:
            batch = batches.batch(ordered[i], training=True)
            print("index", i, flush=True)
            for name in ("actor", "critic"):
                probe(rt, batch, step, name, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("mode", choices=("time", "ncu", "nodes", "trace"))
    parser.add_argument(
        "indices",
        type=int,
        nargs="+",
        help="Full minibatch ranks by event count; one for trace",
    )
    parser.add_argument(
        "--inductor",
        action=argparse.BooleanOptionalAction,
        help="Override the saved torch_compile setting on identical fixed inputs",
    )
    args = parser.parse_args()
    if args.mode == "trace" and len(args.indices) != 1:
        parser.error("trace requires exactly one index")
    main(args.run, args.mode, *args.indices, compile_override=args.inductor)
