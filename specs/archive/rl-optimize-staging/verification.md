# Verify CUDA Optimize staging

Before timing, freeze the implementation source and baseline `cbcb7fc`.
On the local RTX 2070, run with one CPU thread, deterministic algorithms and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Use the Baseline v1 BC checkpoint and
64-game training configuration at run/deal seed pairs `(7, 5000000)` and
`(17, 5100000)`. Each run uses two normal Critic warmup iterations. Time the
next two complete PPO iterations together without a profiler, outside resume
validation and with CUDA synchronized at the boundaries. Run serially in
fresh processes with independent run directories.

For each seed, calibrate with a baseline/baseline pair and collect three
alternating baseline/candidate pairs. Require all three pairs to improve and
the median reduction for each seed to exceed 10% and its baseline pair's
fractional drift. Compare game records and PPO diagnostics, model and
optimizer tensors, and RNG against baseline, ignoring run/snapshot byte
identity. Use separate stage profiles for attribution, not timing acceptance.
The comparison covers early PPO on one GPU; it does not measure learning
quality or later-iteration, cross-device throughput.

## Results

On Windows WDDM with driver 591.74 and PyTorch 2.14.1+cu126, the staged
implementation passed the time gate for both seeds. The timed unit was
`_run_iterations` on resume, including scheduling, rollout, Optimize,
snapshot publication and recovery commits.

| Seed | Median baseline (2 PPO iterations) | Median candidate | Median paired reduction | B/B drift |
| --- | ---: | ---: | ---: | ---: |
| 7 | 7.254 s | 5.308 s | 26.8% (3/3) | 5.7% |
| 17 | 8.690 s | 5.404 s | 28.7% (3/3) | 2.6% |

Across all runs the RNG, game records, diagnostics, model and optimizer
state matched exactly after normalizing snapshot byte hashes. In a separate
seed-7 profile, Optimize took 2.204–2.244 s before and 1.216–1.375 s after;
the staged payload was 26–27 MiB. PPO candidate counts matched.

The RL suite passed 60 tests with CUDA enabled, including exact local
batch-layout parity, over-budget fallback, and unchanged recovery commits
and continuation after injecting a nonfinite Adam moment. Raw benchmark
pairs and stage reports are local under `artifacts/rl-optimize-production/ab/`.
