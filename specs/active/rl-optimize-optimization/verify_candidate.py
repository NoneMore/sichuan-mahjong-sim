"""Compare candidates on identical iteration-7 rollouts and AdamW states."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from benchmark import rebind, worker_env
from mahjong_rl import run
from mahjong_rl.profiling import ProfileOptions
from mahjong_rl.recovery import Models, read_commit
from replay import capture, deltas, replay


def baseline_worker(source, out):
    directory = out / "baseline"
    shutil.copytree(source, directory)
    commit, config = rebind(directory, "baseline")
    rollout, version, phase, _ = capture(directory)
    _, state = replay("baseline", commit, rollout, version, phase, config)
    torch.save((rollout, version, phase, state), out / "baseline.pt")


def verify(source, out, baseline_root):
    out.mkdir()
    subprocess.run(
        [sys.executable, __file__, "--baseline-worker", str(source), str(out)],
        env=worker_env(baseline_root),
        check=True,
    )
    # The private worker ran main and wrote this local benchmark input, not a
    # recovery artifact. Rollout contains the copied NumPy encoding rows.
    rollout, version, phase, baseline = torch.load(
        out / "baseline.pt", map_location="cpu", weights_only=False
    )
    from mahjong_rl._optimize_runtime import OptimizeRuntime

    states = {"baseline": baseline}
    for arm in ("exact", "eager", "foreach", "graphs"):
        directory = out / arm
        shutil.copytree(source, directory)
        commit, config = rebind(directory, arm)
        models = Models.restore(commit, config)
        shuffle = torch.Generator().set_state(commit["rng"]["shuffle"])
        with (
            torch.device("cpu"),
            torch.cuda.device(config.device),
            torch.autocast("cuda", enabled=False),
        ):
            metrics = OptimizeRuntime(models, config).optimize(
                rollout, version, phase, shuffle
            )
        state = {"metrics": metrics, "shuffle": shuffle.get_state()}
        models.capture(state)
        states[arm] = state
    return {
        "rows": sum(len(trajectory.steps) for trajectory in rollout.trajectories),
        "version": version,
        "versus_baseline": {
            arm: deltas(baseline, state)
            for arm, state in states.items()
            if arm != "baseline"
        },
        "graphs_versus_eager": deltas(states["eager"], states["graphs"]),
    }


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
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path, help="target-branch checkout")
    parser.add_argument("--baseline-worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--recovery", action="store_true", help="also compare traced split resumes"
    )
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.baseline_worker:
        baseline_worker(*args.baseline_worker)
        return
    if not (args.anchors and args.out and args.baseline):
        parser.error("provide --anchors, --out and --baseline")
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for seed in (7, 17):
        anchor = args.anchors / f"det-anchor-{seed}"
        results[seed] = verify(anchor, args.out / str(seed), args.baseline)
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
