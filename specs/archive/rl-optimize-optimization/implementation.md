# CUDA Optimize implementation verification

PR #54 introduced three CUDA modes: `exact` keeps the original
training arithmetic and evaluation shapes; `eager` enables the NCHW encoder,
cached reference, split scorer and vectorized AdamW; `graphs` adds joint PPO
and Critic-only warmup replay. `graphs` is the default on CUDA. None of these
settings changes the v3 policy format or BC training layout. See the
[configuration](../../../rl/README.md#configuration) for how to select a mode.

## Method

The device, deterministic settings, BC input and seed pairs match the
[recheck on `251b8e6`](verification.md). Every timed subprocess copied the
same seed-specific anchor after two warmup and four PPO iterations. Only the
benchmark copy rebinds source identity and optimizer settings; normal resume
still rejects a different source or configuration. We discarded the first
resumed iteration, which rebuilds graph and history buffers. The time unit
is the mean of two complete unprofiled PPO iterations, including collection,
publication and recovery commit, with Optimize also measured separately.

We first timed `main`, `exact`, `eager` and `graphs` in three alternating
blocks per seed. After replacing persistent `.grad` accumulation with
capture-local gradients and reading sequential evaluation rows directly, we
repeated the `eager`–`graphs` comparison in three alternating pairs per seed.
Each comparison uses a baseline repeat to estimate B/B drift. Use pair means
for the latency targets and check each individual pair for a speedup beyond
drift; do not treat a wall-time sample as a GPU kernel measurement.

## Timing results

Each cell is **Optimize / full iteration** in ms, the median of three
same-seed pair means. These are pre-review measurements; the first screen
preceded the final graph tuning.

| Screen | Arm | Seed 7 | Seed 17 |
| --- | --- | ---: | ---: |
| First | `251b8e6` | 1,097 / 1,428 | 1,036 / 1,376 |
| First | `exact` | 839 / 1,179 | 791 / 1,121 |
| First | Fused `eager` | 383 / 740 | 367 / 719 |
| First | `graphs` | 162 / 539 | 138 / 477 |
| Final | Fused `eager` | 364 / 719 | 340 / 677 |
| Final | `graphs` | **154 / 511** | **152 / 496** |

In the first screen, `exact` reduced Optimize time 21.2–26.0% and `eager`
reduced it 63.9–65.4% versus `251b8e6`, exceeding B/B Optimize drift
(5.8% / 1.4%) on every pair. The final Graphs reduced paired Optimize time
by a median **57.5% / 55.9%** and whole-iteration time by **29.0% / 28.1%**
against the retimed eager backend. All six final pair means met both gates
(Optimize ≤160 ms and iteration ≤550 ms) and beat the eager B/B drift on
both metrics. Individual iterations can exceed the gates on this WDDM
system. Relative to the earlier `main` medians, final Graphs are roughly
**6.8–7.1× faster in Optimize** and **2.8× faster end to end**; the exact
final-eager and final-Graph comparisons are the paired ones above, not
cross-screen ratios.

## Fixed-rollout parity

Each mode used the same iteration-7 rollout, starting weights, Adam slots
and shuffle RNG. Seed 7 had 2,234 rows and seed 17 had 2,258 rows. The
original fixed-rollout results below used the baseline code path retained
in the PR; the reproduction command compares against the target-branch
implementation in a separate process.

| Comparison | Max Actor parameter delta | Max Critic parameter delta | Max Actor / Critic mean-loss delta |
| --- | ---: | ---: | ---: |
| `exact` vs. baseline | 0 | 0 | 0 / 0 |
| Fused `eager` vs. baseline | `8.4e-5` | `4.0e-4` | `1.1e-7` / `5.3e-8` |
| Foreach `eager` vs. baseline | `8.4e-5` | `6.0e-8` | `7.7e-9` / `2.6e-10` |
| `graphs` vs. fused `eager` | `6.9e-5` | 0 | `1.5e-9` / 0 |

The exact mode also matched optimizer tensors, all diagnostics and shuffle
RNG. The faster modes meet the fixed-rollout numerical bounds; they do not
promise identical sampled trajectories across modes or a learning-quality
result. CUDA Graph padding can change FP32 Actor math even when it leaves the
Critic bit-exact.

## Recovery and regressions

- `exact` matched `main` through iteration 9 in both seeds' timing runs on
  game records, diagnostics, model and optimizer tensors, RNG and snapshot
  hashes, starting from the same iteration-6 commit.
- Fused `eager` and `graphs` each matched their uninterrupted three-iteration
  recovery payload when split after iteration 7 and resumed with a CUDA
  trace. This was checked on both full 64-game workloads. Candidate config,
  snapshot hashes, diagnostics, models, optimizer states and RNG matched
  exactly within each mode.
- GPU fault injection covers non-finite forward outputs, losses, gradients
  and AdamW moments. Failed Graph forward/loss/gradient replays skip both
  optimizer updates, including step counters. For all four failures the
  previous commit and snapshot set survive and clean resume matches control.
- Combined BC, online and RL suite with the rebuilt release binding:
  **844 passed**, one external corpus probe skipped, one opt-in scheduling
  diagnostic deselected. The RL suite covers short and oversized batches,
  the residency-budget fallback, trace attribution and CPU execution.

During review, the verifier reproduced exact CUDA parity against the actual
`251b8e6` code and same-mode traced recovery for both seeds. A short paired
check of the original and reviewed Graph implementations did not show a
consistent regression, but both exceeded the original latency gates in some
pairs; it does not establish that the merged revision meets those gates.
The final RL suite passed 90 tests. A real CUDA capture invalidation left the
previous commit unchanged, and a fresh `resume --no-cuda-graphs` completed
the interrupted iteration.

## Reproduce

Make a release native extension from the current checkout for regression
checks. Use the `det-anchor-7` and `det-anchor-17` directories produced by the
[baseline procedure](verification.md#reproduce) and the matching `251b8e6`
worktree. Set `anchors` to the parent containing the two anchors.

```sh
repo=$(pwd -W)
export PYTHONPATH="$repo/online;$repo/python;$repo/rl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=.venv/Scripts/python.exe
spec=specs/archive/rl-optimize-optimization
anchors=artifacts/rl-optimize-roadmap-replay
base=artifacts/rl-optimize-implementation/main

"$py" "$spec/benchmark.py" --baseline "$base" --anchors "$anchors" \
  --out artifacts/rl-optimize-repro-paired
"$py" "$spec/verify_candidate.py" --baseline "$base" --anchors "$anchors" --recovery \
  --out artifacts/rl-optimize-repro-parity
"$py" -m pytest python/tests online/tests rl/tests -m 'not cuda_diagnostic' \
  --basetemp artifacts/rl-optimize-repro-pytest
```

The local result manifests and logs, when retained, are under
`artifacts/rl-optimize-implementation/`. The commands regenerate the benchmark
inputs and do not need the disposable worker copies.
