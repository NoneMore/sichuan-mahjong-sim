"""Compare candidates on identical iteration-7 rollouts and AdamW states."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from benchmark import rebind
from mahjong_rl import run, training
from mahjong_rl._optimize_runtime import OptimizeRuntime
from mahjong_rl.profiling import ProfileOptions
from mahjong_rl.recovery import Models, read_commit
from replay import capture, deltas


def verify(source, out):
    directories = {}
    for arm in ("exact", "eager", "foreach", "graphs"):
        directories[arm] = out / arm
        shutil.copytree(source, directories[arm])
    rollout, version, phase, _ = capture_after_rebind(directories["exact"])
    counts = sum(len(trajectory.steps) for trajectory in rollout.trajectories)
    states = {}
    for arm in ("baseline", "exact", "eager", "foreach", "graphs"):
        directory = directories["exact" if arm == "baseline" else arm]
        commit, config = rebind(directory, "exact" if arm == "baseline" else arm)
        models = Models.restore(commit, config)
        shuffle = torch.Generator().set_state(commit["rng"]["shuffle"])
        with torch.device("cpu"), torch.autocast("cuda", enabled=False):
            runtime = OptimizeRuntime(models, config) if arm != "baseline" else None
            metrics = training.optimize(
                models.actor,
                models.critic,
                models.reference,
                models.actor_optimizer,
                models.critic_optimizer,
                rollout,
                version,
                phase,
                config,
                shuffle,
                runtime=runtime,
            )
        state = {"metrics": metrics, "shuffle": shuffle.get_state()}
        models.capture(state)
        states[arm] = state
    return {
        "rows": counts,
        "version": version,
        "versus_baseline": {
            arm: deltas(states["baseline"], states[arm]) for arm in directories
        },
        "graphs_versus_eager": deltas(states["eager"], states["graphs"]),
    }


def capture_after_rebind(directory):
    rebind(directory, "exact")
    return capture(directory)


def _exact_equal(left, right):
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _exact_equal(value, right[k]) for k, value in left.items()
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            _exact_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def verify_recovery(source, out, mode):
    continuous, split = out / "continuous", out / "split"
    shutil.copytree(source, continuous)
    rebind(continuous, mode)
    shutil.copytree(continuous, split)
    run.resume(continuous, iteration_limit=3)
    run.resume(split, iteration_limit=1)
    run.resume(
        split, iteration_limit=2, profiling=ProfileOptions(out / "trace", trace=True)
    )
    actual, expected = read_commit(split), read_commit(continuous)
    changed = [
        key for key, value in actual.items() if not _exact_equal(value, expected[key])
    ]
    if changed:
        raise AssertionError(f"{mode} recovery mismatch: {changed}")
    return True


def check_gates(seed, result):
    versus_baseline = result["versus_baseline"]
    exact = versus_baseline["exact"]
    assert exact["diagnostics_exact"] and exact["shuffle_exact"], (seed, exact)
    assert not any(exact["model_max_abs"].values()), (seed, exact)
    assert not any(
        value
        for slot in exact["optimizer_slot_max_abs"].values()
        for value in slot.values()
    ), (seed, exact)
    for arm, tolerance in (("eager", 1e-3), ("foreach", 2e-4)):
        diffs = versus_baseline[arm]
        assert max(diffs["model_max_abs"].values()) <= tolerance, (seed, arm, diffs)
        assert all(
            diffs["scalar_deltas"][key] <= 1e-6 for key in ("actor_loss", "critic_loss")
        ), (seed, arm, diffs)
        assert diffs["shuffle_exact"], (seed, arm, diffs)
    graph = result["graphs_versus_eager"]
    assert graph["model_max_abs"]["actor"] <= 1e-4, (seed, graph)
    assert graph["model_max_abs"]["critic"] == 0 and graph["shuffle_exact"], (
        seed,
        graph,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--recovery", action="store_true", help="also compare traced split resumes"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    results = {}
    for seed in (7, 17):
        anchor = args.anchors / f"det-anchor-{seed}"
        results[seed] = verify(anchor, args.out / str(seed))
        if args.recovery:
            results[seed]["exact_recovery"] = {
                mode: verify_recovery(
                    anchor, args.out / str(seed) / f"recovery-{mode}", mode
                )
                for mode in ("eager", "graphs")
            }
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    for seed, result in results.items():
        check_gates(seed, result)
    print(args.out / "results.json")


if __name__ == "__main__":
    main()
