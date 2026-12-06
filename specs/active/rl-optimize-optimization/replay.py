"""Replay one real PPO rollout on CUDA without changing a training run."""

import argparse
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from mahjong_rl import run, training
from mahjong_rl.recovery import Models, read_commit


class Captured(Exception):
    pass


def capture(anchor):
    def stop(*args, **kwargs):
        # Stop after collection, before Optimize and before publishing a commit.
        raise Captured(args[5:9])

    with patch.object(run, "optimize", stop):
        try:
            run.resume(anchor, iteration_limit=1)
        except Captured as result:
            return result.args[0]
    raise ValueError("anchor has no next iteration")


def nchw_features(encoder, planes, global_features):
    local = encoder.ranks(planes.contiguous()).permute(0, 2, 3, 1).flatten(1)
    return encoder.fuse(torch.cat((local, global_features), dim=1))


def replay(arm, commit, rollout, version, phase, config):
    # AdamW can retain loaded CPU step tensors by reference.
    models = Models.restore(deepcopy(commit), config)
    shuffle = torch.Generator().set_state(commit["rng"]["shuffle"])
    optimizers = (models.actor_optimizer, models.critic_optimizer)
    evaluate = training.evaluate_rollout

    def evaluate_512(actor, critic, reference, targets, batches, config):
        return evaluate(
            actor,
            critic,
            reference,
            targets,
            batches,
            replace(config, minibatch_size=512),
        )

    if arm == "nchw":
        for model in (models.actor, models.critic, models.reference):
            model.state_encoder.ranks.to(memory_format=torch.contiguous_format)
        for optimizer in optimizers:
            for slot in optimizer.state.values():
                for key, value in slot.items():
                    if value.ndim == 4:
                        slot[key] = value.contiguous()
    if arm in ("foreach", "fused"):
        for optimizer in optimizers:
            optimizer.param_groups[0][arm] = True
            if arm == "fused":
                for slot in optimizer.state.values():
                    slot["step"] = slot["step"].to(config.device)

    layout = (
        patch.object(
            type(models.actor.state_encoder), "_encode_features", nchw_features
        )
        if arm == "nchw"
        else nullcontext()
    )
    evaluation = (
        patch.object(training, "evaluate_rollout", evaluate_512)
        if arm == "eval512"
        else nullcontext()
    )
    with (
        layout,
        evaluation,
        torch.enable_grad(),
        torch.device("cpu"),
        torch.autocast("cuda", enabled=False),
    ):
        torch.cuda.synchronize()
        start = perf_counter()
        metrics = training.optimize(
            models.actor,
            models.critic,
            models.reference,
            *optimizers,
            rollout,
            version,
            phase,
            config,
            shuffle,
        )
        torch.cuda.synchronize()
        seconds = perf_counter() - start
    state = {"metrics": metrics, "shuffle": shuffle.get_state()}
    models.capture(state)
    return seconds, state


def deltas(base, candidate):
    def tensor_delta(a, b):
        return (a.detach().cpu() - b.detach().cpu()).abs().max().item()

    base_metrics = base["metrics"]
    return {
        "model_max_abs": {
            name: max(
                tensor_delta(t, candidate["models"][name][key])
                for key, t in model.items()
            )
            for name, model in base["models"].items()
        },
        "optimizer_slot_max_abs": {
            name: {
                key: max(
                    tensor_delta(slot[key], other[i][key]) for i, slot in slots.items()
                )
                for key in next(iter(slots.values()))
            }
            for name, opt in base["optimizers"].items()
            for slots, other in [(opt["state"], candidate["optimizers"][name]["state"])]
        },
        "scalar_deltas": {
            key: abs(value - candidate["metrics"][key])
            for key, value in base_metrics.items()
            if not isinstance(value, list) and value is not None
        },
        "diagnostics_exact": base_metrics == candidate["metrics"],
        "shuffle_exact": torch.equal(base["shuffle"], candidate["shuffle"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument(
        "--det-false",
        action="store_true",
        help="disable determinism after capturing the rollout",
    )
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    torch.use_deterministic_algorithms(True)
    commit = read_commit(args.anchor)
    rollout, version, phase, config = capture(args.anchor)
    if (
        phase != "ppo"
        or not config.device.startswith("cuda")
        or not commit["progress"]["ppo"]
    ):
        parser.error("expected a trained CUDA PPO anchor")
    if args.det_false:
        torch.use_deterministic_algorithms(False)
    arms = ("baseline", "nchw", "eval512", "foreach", "fused")
    timings = {arm: [] for arm in arms}
    states = {}
    for trial in range(-1, args.trials):  # One untimed warmup per arm.
        for arm in reversed(arms) if trial % 2 else arms:
            seconds, state = replay(arm, commit, rollout, version, phase, config)
            if trial >= 0:
                timings[arm].append(seconds * 1000)
                states.setdefault(arm, state)
    print(
        json.dumps(
            {
                "seed": config.run_seed,
                "version": version,
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                "rows": sum(
                    len(trajectory.steps) for trajectory in rollout.trajectories
                ),
                "arms": {
                    arm: {
                        "samples_ms": timings[arm],
                        "median_ms": median(timings[arm]),
                        **deltas(states["baseline"], states[arm]),
                    }
                    for arm in arms
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
