# Recheck on `main` after Optimize profiling (#53)

## Setup

Source: `251b8e6`. The BC checkpoint matches the Baseline v1 manifest. We
used the repository packages and the local release native binding on Windows
10 (build 19045, WDDM), RTX 2070 (driver 591.74), PyTorch `2.14.1+cu126`, and
cuDNN `9.10.2`. The run used the [64-game workload](roadmap.md#workload-and-bottleneck)
with fast-forward Rollout, two
warmup iterations, one OMP/MKL thread, deterministic algorithms explicitly
enabled, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The run/deal-start seed pairs
were `(7, 5000000)` and `(17, 5100000)`.

## Baseline

Iterations 8–9 were profiled without a trace, after the first resumed
iteration rebuilt the CUDA Rollout graphs. Times are per iteration. The
profile synchronizes at stage boundaries; this is not unprofiled throughput.

| Seed | Iteration | Rows / minibatches | Total | Rollout | Optimize | Commit + publish | Padded Actor slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 2094 / 34 | 1,468 ms | 326 ms | 1,092 ms (74.4%) | 50 ms | 77.0% |
| 7 | 9 | 2235 / 36 | 1,527 ms | 300 ms | 1,178 ms (77.1%) | 48 ms | 76.3% |
| 17 | 8 | 2148 / 34 | 1,460 ms | 325 ms | 1,087 ms (74.4%) | 48 ms | 79.2% |
| 17 | 9 | 1980 / 32 | 1,308 ms | 262 ms | 996 ms (76.2%) | 49 ms | 78.5% |

Optimize is still the bottleneck. The seed-7 iteration 3 had the historical
2,124 rows and 34 minibatches, but Optimize took 1,183 ms. In that profile,
Actor/Critic clipping accounted for 268 ms combined, compared with 181 ms
for backward, 160 ms for AdamW steps, and 142 ms for state checks. The
historical sub-stage ranking and point timings are not stable enough to use
as gates.

A separate trace of seed 7, iteration 7 recorded 36,593 CUDA kernel events and
423 `cudaStreamSynchronize` calls within `rl.optimize`. GPU kernel intervals
covered 462 ms of the 2,213 ms host scope (21% in this trace). The top kernel
by summed GPU duration was `wgrad2d_grouped_direct_kernel`, not candidate
concatenation. A second fixed-rollout trace still showed 292 calls to that
symbol with NCHW, but their summed duration dropped from 256 to 42 ms;
`wgrad_alg1_engine_NHWC` disappeared. NCHW mitigates the slow path without
necessarily eliminating the grouped kernel symbol.

All **78 RL tests** passed with CUDA available. Both seeds matched across
uninterrupted, split-resumed and stage-profiled runs through iteration 9 on
game records, diagnostics, models, optimizer state and RNG, after
normalizing the fresh runs' identities. Seed 7 also matched the full recovery
payload for traced and untraced resumes of iteration 7. These are `main`
checks, not acceptance of the proposed fast paths.

## Fixed-rollout probes

The [replay harness](replay.py) intercepts iteration 7 before Optimize and
restores the same starting weights, Adam slots and shuffle RNG per trial.
Replay rows were 2,234 / 2,258 (36 minibatches each), not the original
2,126-row snapshot. Times are unprofiled Optimize medians of five trials,
after one warmup per arm, in alternating order in the same process. Each arm
changes **one** thing relative to `main`.

| Arm | Seed 7 | Seed 17 | Max parameter difference (`dA` / `dC`, across seeds) |
| --- | ---: | ---: | ---: |
| `main` | 1,162 ms | 1,132 ms | Reference |
| NCHW only | 964 ms (1.21×) | 910 ms (1.24×) | `9.2e-5` / `1.2e-7` |
| 512-row evaluation chunks only | 1,064 ms | 1,036 ms | `0.0` / `0.0` |
| Foreach AdamW only | 1,022 ms | 979 ms | `1.1e-4` / `6.0e-8` |
| Fused AdamW only | 936 ms | 907 ms | `9.3e-5` / `4.0e-4` |

- **Phase 1:** Changing only evaluation chunking kept weights, Adam slots
  and shuffle RNG exact but changed diagnostics on both seeds (e.g. maximum
  entropy change `1.64e-8`). Keep evaluation shapes for the bit-exact path.
  Moving the forward finite check after `backward()` would also change the
  pre-backward abort contract, even if it leaves the commit untouched.
- **Phase 2:** NCHW helped both deterministic replays but not the seed-7
  `Det=False` replay on the same captured rows (`916 → 934 ms`). Each
  isolated AdamW arm was within its proposed parameter and loss bounds;
  no combined parity, resume, BC throughput or fresh-process A/B gate was
  tested. The optimizer probes bypass recovery config changes.
- **Phase 3:** A standalone captured FP32 fused AdamW step held parameters,
  moments and step counters unchanged when `found_inf=1` and incremented
  steps again when cleared. This only checks the low-level skip primitive.
  The joint runtime, failure injection at recovery boundaries, and the
  `≤160 ms` Optimize / `≤0.55 s` iteration gates remain unverified.

The original T1–T3 implementations and fixed input were not available on
this branch. Their tier speedups and the packed / AMP / cuDNN benchmark
comparisons were not reproduced by this recheck.

## Reproduce

Use an unused output directory and the repository Python environment. Run
against `251b8e6` so the baseline is not replaced by a later Optimize mode.
The example uses Windows Git Bash and the local release native binding.

```sh
base="$(pwd -W)/artifacts/rl-optimize-implementation/main"
git worktree add --detach "$base" 251b8e6
cp online/mahjong_eval/_native.pyd "$base/online/mahjong_eval/_native.pyd"
export PYTHONPATH="$base/online;$base/python;$base/rl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=.venv/Scripts/python.exe
cli='import torch; from mahjong_rl.cli import main; torch.use_deterministic_algorithms(True); raise SystemExit(main())'
bc=artifacts/rl-baseline-v1/models/bc.pt
out=artifacts/rl-optimize-roadmap-replay
mkdir -p "$out"

for seed in 7 17; do
  deal=5000000
  if [ "$seed" = 17 ]; then deal=5100000; fi
  printf '{"device":"cuda:0","run_seed":%s,"train_seed_start":%s,"games_per_iteration":64,"teacher_cache_bytes":27787264,"warmup_iterations":2,"ppo_iterations":128}\n' \
    "$seed" "$deal" > "$out/config-$seed.json"
  "$py" -c "$cli" train --checkpoint "$bc" --config "$out/config-$seed.json" \
    --run-dir "$out/det-anchor-$seed" --iteration-limit 6 --profile-out "$out/early-$seed" \
    --profile-skip 2 --profile-iterations 1
  cp -r "$out/det-anchor-$seed" "$out/profile-run-$seed"
  "$py" -c "$cli" resume --run-dir "$out/profile-run-$seed" --iteration-limit 3 \
    --profile-out "$out/profile-$seed" --profile-iterations 3
  "$py" specs/active/rl-optimize-optimization/replay.py "$out/det-anchor-$seed" \
    > "$out/replay-$seed.json"
done
cp -r "$out/det-anchor-7" "$out/trace-run-7"
"$py" -c "$cli" resume --run-dir "$out/trace-run-7" --iteration-limit 1 \
  --profile-out "$out/trace-7" --profile-trace
"$py" -m pytest "$base/rl/tests" --basetemp "$out/pytest-rl"
```

Raw profiles, traces and replay JSONs from this recheck are local under
`artifacts/rl-optimize-roadmap-251b8e6/`.
