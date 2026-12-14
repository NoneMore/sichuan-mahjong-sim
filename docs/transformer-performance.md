# Transformer Training Performance Benchmark & Optimization

The three tiers separate model execution, simulation and data movement, and
end-to-end training. The first measurements are historical RTX 2070 results
from PR #68 (`119ce33`) relative to `38a3779`. They predate the single-tail
minibatch planner and pre-backward AMP checks. The packed PPO comparison and
cross-hardware RTX 2070 / Colab T4 / Colab L4 Inductor measurements below use
the PR #71 (`30423c9`) full-pool distilled checkpoint workload.

## Environment & Model

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2070 (Turing, SM 7.5, 36 SMs, 8,192 MiB VRAM, 115 W cap, Windows WDDM) |
| CPU / RAM | AMD Ryzen 7 3700X (8C / 16T), 32 GiB RAM |
| Software | Python 3.12.10, PyTorch 2.14.1+cu126, CUDA 12.6, NumPy 2.5.4 |
| Baseline Revision | `38a3779` (PR #63–#67) |
| Model | Default Small `TransformerConfig` (`d_model=96, layers=6, heads=4, ffn_hidden=256, decoder_layers=1, dropout=0.0`) |
| Parameters | Actor: `905,857`; Critic: `794,041`; v1 Teacher (`seed-7.pt`): `285,025` |
| History Setting | Full player-visible history (`max_history_len=null`, `truncated_decisions=0`) |
| Real History Length (`H`) | Distillation: `min=0, p50=38–40, p90=90, p99=118, max=132, mean=41.6`; PPO: `min=0, p50=52, p90=108, p99=122, max=137, mean=53.7` |
| SDPA Backend (SM 7.5) | `EFFICIENT_ATTENTION` supported for FP32 & FP16 (including odd lengths and boolean broadcast masks); `FLASH_ATTENTION` unsupported on Turing |

## Reproducible Benchmark Commands

All tiers run through [benchmark_transformer.py](../scripts/benchmark_transformer.py)
with seed 7 by default. Install the [RL dependencies](../rl/README.md) first.
Model, pipeline and distillation need a local Encoding v1 policy checkpoint.
The default `artifacts/rl-baseline-v2/models/seed-7.pt` is not in Git; pass
`--teacher PATH` **before** the subcommand to use another. Reports include
the checkpoint hash, arguments and revision. PPO starts from random weights
unless given `--checkpoint` after the `ppo` subcommand.
Use a new or empty `--work-dir` and a fresh `--out FILE` for each run.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Tier 1: Model microbenchmarks (inference, forward/backward, optimizer step)
python scripts/benchmark_transformer.py model --batch-sizes 32,64,128,256,512
python scripts/benchmark_transformer.py model --batch-sizes 64,128,256,512 --amp --bucketed
python scripts/benchmark_transformer.py model --batch-sizes 128 --optimizer default
python scripts/benchmark_transformer.py model --batch-sizes 128 --optimizer foreach

# Tier 2: Pipeline microbenchmarks (simulator, encoding, Teacher collection, padding, H2D)
python scripts/benchmark_transformer.py pipeline --games 128

# Tier 3: End-to-end Distillation (warmup iter 1 vs steady-state iters 2-3)
python scripts/benchmark_transformer.py distill --work-dir runs/bench-distill \
  --iterations 3 --games-per-iter 128 --val-games 16 \
  --concurrent-games 128 --batch-size 128 --minibatch-size 256 --epochs 2 \
  --extra-config '{"amp":true,"length_bucketing":true}'

# Tier 3: End-to-end PPO (real checkpoint, 8-snapshot full pool, unprofiled + Kineto trace)
python scripts/benchmark_transformer.py ppo --work-dir runs/bench-ppo \
  --checkpoint artifacts/distill-v2-p704-100k/models/student-v2-best.pt \
  --warmup-iters 1 --ppo-iters 10 --games-per-iter 128 \
  --concurrent-games 128 --batch-size 128 --minibatch-size 256 --epochs 2 \
  --history-capacity 8 --publication-interval 1 --ensure-full-pool \
  --kl-coef 0.02 --with-profile --trace \
  --extra-config '{"amp":true,"length_bucketing":true,"cuda_graphs":true}'
```

For a paired comparison, fix the checkpoint, seed, game and minibatch counts,
KL coefficient, optimizer and profiling settings. Toggle only the option under
study. Model timings use synchronized, full batches and synthetic PPO targets;
the pipeline skips batch sizes and concurrency levels larger than the workload.
Training summaries omit the first distillation or PPO iteration, in addition to
any critic-only warmup. A single iteration has no steady-state summary.
With `--ensure-full-pool`, only rollouts starting with a full snapshot pool
count. P0 occupies the first slot before training. For capacity 8 and publication
every iteration, the first eligible rollout is PPO iteration 8. This filters
the summary; it does not resume a run or force every snapshot to be sampled.
Distillation iteration timing covers collection, training and validation, not
checkpoint writes. PPO iteration timing includes its commit. Use the reported
wall time for the full invocation. `--with-profile` runs PPO twice.

## Baseline Findings & Bottleneck Analysis

### Tier 1 — Model Microbenchmarks (Real Full-History Inputs)

| Variant | Batch | Mean `H` Cap (Fill) | Mean `C` Cap (Fill) | Actor Inf (rows/s) | Distill Step (rows/s) | PPO Actor w/Ref (rows/s) | PPO Actor No-Ref (rows/s) | Critic Step (rows/s) | Peak Alloc (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline FP32 random (fused AdamW) | 32 | 110.3 (36.8%) | 27.8 (26.7%) | 2,874 | 976 | 725 | 950 | 1,105 | 332 |
| Baseline FP32 random (fused AdamW) | 64 | 115.6 (35.1%) | 33.9 (22.0%) | 3,900 | 1,172 | 934 | 1,292 | 1,399 | 646 |
| Baseline FP32 random (fused AdamW) | 128 | 118.2 (34.4%) | 42.1 (17.7%) | 4,676 | 1,411 | 1,287 | 1,638 | 1,779 | 1,222 |
| Baseline FP32 random (fused AdamW) | 256 | 121.8 (33.4%) | 51.2 (14.5%) | 6,051 | 1,710 | 1,096 | 1,412 | 1,555 | 2,461 |
| Baseline FP32 random (fused AdamW) | 512 | 122.5 (33.2%) | 65.5 (11.4%) | 4,925 | 1,464 | 897 | 994 | 1,667 | 4,893 |
| AMP FP16 random (fused AdamW) | 128 | 118.2 (34.4%) | 42.1 (17.7%) | 8,834 | 2,520 | 2,045 | 2,620 | 2,964 | 653 |
| AMP FP16 random (fused AdamW) | 256 | 121.8 (33.4%) | 51.2 (14.5%) | 10,336 | 3,203 | 2,524 | 3,258 | 3,576 | 1,288 |
| FP32 + Length Bucketing | 128 | 44.2 (84.0%) | 19.8 (37.9%) | 9,547 | 3,003 | 2,454 | 3,059 | 3,417 | 932 |
| AMP FP16 + Length Bucketing | 256 | 51.2 (72.5%) | 27.2 (27.4%) | 16,167 | 5,191 | 4,122 | 5,427 | 5,929 | 1,043 |

Optimizer step isolation (`B=128`, Actor 906K params):
- Unfused `AdamW(fused=False, foreach=False)`: `9.82 ms/step`
- Foreach `AdamW(foreach=True)`: `1.57 ms/step` (`6.25x`)
- Fused `AdamW(fused=True)` (existing CUDA default): **`0.48 ms/step` (`20.5x`)**

Small-batch rollout inference (`MahjongTransformerPolicy`, eager vs CUDA Graph):

| Shape `(B, H, C)` | Eager FP32 (ms) | Eager FP16 (ms) | CUDA Graph FP16 (ms) | Speedup vs FP32 |
| --- | ---: | ---: | ---: | ---: |
| `(4, 64, 39)` | 8.51 | 10.67 | **2.11** | **4.04x** |
| `(4, 136, 39)` | 8.45 | 10.47 | **2.27** | **3.73x** |
| `(8, 136, 40)` | 11.73 | 10.71 | **2.55** | **4.60x** |
| `(32, 64, 71)` | 12.59 | 10.66 | **3.27** | **3.85x** |
| `(64, 64, 71)` | 13.29 | 10.82 | **4.01** | **3.32x** |
| `(64, 136, 71)` | 15.14 | 16.62 | **6.74** | **2.25x** |
| `(128, 136, 71)` | 25.24 | 15.69 | **12.95** | **1.95x** |

`torch.compile` evaluation on Windows RTX 2070 (`B=128, H=27, C=39`, FP16):
- `backend="inductor"`: unavailable on Windows without Triton (`TritonMissing`); available on Linux Colab T4.
- `backend="cudagraphs"`: `2,516.5 ms` first-compile cost, `6.99 ms` steady-state (vs `11.03 ms` eager), but dynamic `(B, H, C)` shapes trigger repeated recompilations/recaptures.
- `backend="aot_eager"`: `2,704.3 ms` compile cost, `19.47 ms` steady-state (slower than eager).
These exploratory timings used separate probes, not the current model command.
The rollout path uses explicit CUDA graphs, not `torch.compile`.

### Tier 2 — Pipeline Microbenchmarks (Full History)

- Native Rust v2 simulator + encoding: **1,549 games/s** (`85,115 decisions/s`, `0.021 s` total) — not a bottleneck.
- Native Rust paired v1/v2 simulator: **1,284 games/s** (`0.025 s` total).
- Teacher v1 (`seed-7.pt`) paired collection: `42.6 games/s` at `cg=16, bs=32` → `119.1 games/s` at `cg=32, bs=64` → `~144–164 games/s` at `cg=64..128, bs=64..128`.
- Baseline Python padding vs collation: `pad_decision_inputs_v2` took `4.49 ms/batch` (`B=64`) and `9.74 ms/batch` (`B=128`), vs `0.94 ms` / `2.06 ms` for `V2Adapter.collate_steps`. Adding a trusted native `DecisionV2` NumPy fast path to `V2Adapter.pad_decisions` reduced PPO rollout `learner_pad` from `0.501 s` (64g) to `0.050 s` (128g, `~20x` faster per row).
- H2D transfer (`B=64..256`): `0.44–0.50 ms/batch` default vs `0.13–0.20 ms/batch` pre-pinned `non_blocking=True` (minor relative to compute).

## Training options and tradeoffs

- **`amp`**: CUDA FP16 autocast is limited to forward passes. Sampling,
  masked distributions, loss arithmetic, trainable weights and AdamW state stay FP32.
  The distillation teacher stays FP32. A nonfinite forward term aborts before
  backward; gradient overflow instead skips that update and reduces the loss
  scale. Each optimizer has an independent saved scaler. Skipped norms are
  logged as zero; use the cumulative `optimizer_steps` (PPO: `actor_optimizer_steps`,
  `critic_optimizer_steps`) to distinguish successful updates from attempts.
- **`length_bucketing`**: group by stored history length in up to three
  quantiles, shuffle within and across them, then form and shuffle minibatches.
  Splitting once preserves the usual number of updates and at most one partial
  batch. Every row is used once per epoch. Only `max_history_len` truncates
  history. Sorting evaluation rows does not change their target alignment.
- **`cuda_graphs`**: capture the learner Actor and Critic together. With AMP,
  graphs use FP16 copies, refreshed once per learner rollout. Historical
  snapshots share a template; external opponents can have different architectures.
  Oversized batches and new shapes during Kineto tracing run eagerly.
- **Packed execution**: set `"packed_attention":false` in TrainConfig to disable it
  for both rollout graphs and Optimize. The default permits it without explicit
  batch capacities on NVIDIA CUDA. Each runner probes private ATen varlen
  inference, training and backward before capture. An incompatible probe or
  PyTorch deterministic mode selects padded execution, as does distillation.
  Set deterministic mode before construction; a probe is not a guarantee for
  every shape. Runtime failures after selection are not silently retried.
  Optimization packs valid events and candidates exactly; graph replay uses
  buckets of total counts. PPO log probabilities still align with each row's
  original candidate slots.
- With positive `kl_coef`, PPO computes the frozen reference once per rollout
  and reuses its log probabilities across epochs and evaluation. On CUDA these
  no-grad passes use up to `max(minibatch_size, 1024)` rows when packed (`512`
  when padded). Lowering the training minibatch below that cap does not reduce
  this memory requirement.
- With `kl_coef=0` PPO skips the frozen reference only during training and
  still evaluates `reference_kl`. Changing the coefficient **changes the
  objective**; it is not a transparent performance option.
- **`torch_compile`**: opt-in (`false` by default) CUDA `torch.compile(backend="inductor", dynamic=True)`
  compilation for Encoding v2 PPO Optimize (Actor/Critic forward, loss and
  backward plus no-grad reference and rollout evaluation). Rollout continues to
  use explicit CUDA Graphs (`cuda_graphs`). Packed varlen attention and token
  packing are exposed via `torch.library.custom_op` so Dynamo traces a single
  graph per compiled callable with zero graph breaks and zero steady-state
  recompiles across variable history/candidate lengths, warmup-to-PPO phase
  transitions, and entropy schedules. Models themselves are not wrapped in
  `OptimizedModule`, preserving checkpoint and recovery keys. Unavailable
  Triton/Inductor (e.g., Windows without Triton), deterministic mode, oversized
  histories (`>256`), or first-compile backend errors safely fall back to eager
  execution while keeping `FiniteChecks` nonfinite `ValueError` checks strict.
  Recommended for Linux CUDA runs above ~100–150 PPO iterations (cold compile)
  or resumed runs with a warm Inductor cache; keep `false` for short runs.

## End-to-End Results (RTX 2070, Full History, Seed 7)

### Distillation (`seed-7.pt` → Small Transformer, `epochs=2`, `val_games=16`)

| Configuration | Games/Iter | Steady Iter (s) | Collection (s) | Train (s) | Val (s) | Train Throughput | E2E Throughput | Peak Alloc (MiB) | Iter 1–3 `val_kl` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Baseline** (FP32, random, B=128) | 64 | 4.57 | 0.44 | 4.00 | 0.11 | 1,500.6 s/s (1.00x) | 14.02 g/s (1.00x) | 1,170 | `1.352 → 1.329 → 1.335` |
| + Sync reduction only (FP32, B=128) | 64 | 4.51 | 0.46 | 3.93 | 0.10 | 1,527.7 s/s (1.02x) | 14.20 g/s (1.01x) | 1,170 | `1.352 → 1.329 → 1.335` |
| + AMP FP16 (random, B=128) | 64 | 2.96 | 0.54 | 2.31 | 0.10 | 2,599.0 s/s (1.73x) | 21.60 g/s (1.54x) | 670 | `1.352 → 1.330 → 1.337` |
| + AMP + 3-Quantile Bucketing (B=128) | 64 | 2.75 | 0.46 | 2.18 | 0.10 | 2,754.7 s/s (1.84x) | 23.30 g/s (1.66x) | **664** | `1.345 → 1.336 → 1.330` |
| **+ AMP + Bucketing (B=256)** | 64 | **2.01** | 0.48 | **1.46** | **0.07** | **4,113.1 s/s (2.74x)** | **31.84 g/s (2.27x)** | 1,293 | `1.353 → 1.332 → 1.324` |
| **+ Prod 128g (`cg=128, bs=128, B=256`)** | 128 | **3.67** | 0.82 | **2.77** | **0.07** | **4,236.2 s/s (2.82x)** | **34.87 g/s (2.49x)** | 1,246 | `1.343 → 1.328 → 1.319` |

### PPO (Small Transformer, `mode_weights=[50,25,25]`, `epochs=2`, Unprofiled Steady-State)

| Configuration | Games/Iter | Steady Iter (s) | Rollout (s) | Optimize (s) | Rollout Throughput | Optimize Throughput | E2E Throughput | Peak Alloc (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (FP32, random, B=128, `kl=0.02`) | 64 | 14.75 | 4.59 | 9.95 | 14.01 g/s (1.00x) | 288.6 d/s (1.00x) | 4.34 g/s (1.00x) | 1,265 |
| + Fast Pad + Single Sync + `kl=0.0` (FP32, B=128) | 64 | 14.22 | 3.73 | 10.30 | 17.36 g/s (1.24x) | 279.7 d/s (0.97x) | 4.50 g/s (1.04x) | 1,153 |
| + AMP FP16 (`kl=0.0`, B=128, no CG) | 64 | 10.56 | 4.62 | 5.74 | 13.89 g/s (0.99x) | 499.5 d/s (1.73x) | 6.06 g/s (1.40x) | 672 |
| + AMP + Bucketing + CG (`kl=0.0`, B=128) | 64 | 6.96 | 1.49 | 5.28 | 43.07 g/s (3.07x) | 548.1 d/s (1.90x) | 9.19 g/s (2.12x) | **918** |
| **+ AMP + Bucketing + CG (`kl=0.02`, B=256)** | 64 | **5.51** | **1.40** | **3.91** | **45.88 g/s (3.27x)** | **731.1 d/s (2.53x)** | **11.62 g/s (2.68x)** | 1,604 |
| **+ AMP + Bucketing + CG (`kl=0.0`, B=256)** | 64 | **4.92** | **1.42** | **3.30** | **45.06 g/s (3.22x)** | **864.8 d/s (3.00x)** | **13.02 g/s (3.00x)** | 1,550 |
| **+ Prod 128g (`cg=128, bs=128, B=256, hist=8, kl=0.0`)** | 128 | **9.68** | **2.53** | **6.94** | **50.80 g/s (3.63x)** | **824.5 d/s (2.86x)** | **13.24 g/s (3.05x)** | 1,568 |

The ratios compare against the first row of each table, not isolated effects.
The 128-game runs also change concurrency, minibatch size or pool settings.
The original three-quantile code could make multiple short batches per epoch,
so equal minibatch sizes did not guarantee equal optimizer step counts.

### Short-run observations (one seed, not a convergence test)

- In 12 distillation iterations (64 games, B=128), FP32 reached validation
  KL 1.2298 and top-1 agreement 0.4622. AMP with coarse bucketing reached
  1.2476 and 0.4818; strict sorting reached 1.3006 and 0.3906. Strict sorting
  can isolate opening stages into homogeneous minibatches.
- In 1 warmup + 8 PPO iterations (64 games, zero KL coefficient), FP32 reached
  explained variance 0.1066 and entropy 1.6476; optimized B=128 reached
  0.1845 and 1.6213. These diagnostics do not measure playing strength.

See [optimization tests](../rl/tests/test_v2_perf_optimizations.py) for padding,
packed varlen parity, rollout/recomputation parity, overflow and recovery checks.

## Packed PPO measurements (RTX 2070)

These historical PR #71 measurements compare `04a8f27` with the original
optimized implementation, not subsequent review changes. They use the distilled checkpoint
`artifacts/distill-v2-p704-100k/models/student-v2-best.pt` (Small Transformer,
`d_model=96, layers=6, heads=4, ffn_hidden=256, decoder_layers=1`), full history
(`max_history_len=null`), `128` games/iter, `concurrent_games=128`, rollout
`batch_size=128`, **8-snapshot full pool** (`history_capacity=8`, resumed after
filling all 8 pool slots), `AMP + Length Bucketing + CUDA Graphs`, `B=256`,
`epochs=2`, seed 7, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

### Historical comparison (not isolated kernel effects)

| Metric | KL 0 baseline → optimized | KL 0.02 baseline → optimized |
| --- | ---: | ---: |
| Fixed-rollout Optimize median (s) | 3.655 → 2.368 | 3.458 → 2.502 |
| Full-pool iteration mean (s) | 5.734 → 4.302 | 5.504 → 4.184 |
| Rollout mean (s) | 1.669 → 1.080 | 1.558 → 1.064 |
| Optimize mean (s) | 3.873 → 2.973 | 3.750 → 2.906 |
| Peak allocated (MiB) | 1,454.6 → 1,106.2 | 1,395.5 → 1,085.7 |

The E2E series used three baseline and five optimized iterations. Multiple
changes landed together. Neither the timings nor Kineto's union of kernel,
copy and memset intervals establishes a bandwidth bottleneck, occupancy or
per-kernel speedup. No hardware counters were collected.

### Reproducing the review

For each KL coefficient, use the Tier 3 PPO command above with a fresh work
folder, `--ppo-iters 12` and **without** `--with-profile --trace`. Set
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. The initial student SHA-256 was
`0ca583579e0169197ddda2e6749811bb1a7a5cf23001b7817311406442084d01`.
The review compares the mean of PPO iterations 8–12 (full pool) against
`35cceab` on the same machine, flagging increases above 10%. These short,
sequential runs include thermal and workload variation, not confidence bounds.

For the fixed-rollout check we used the two **trained** `35cceab` runs above
(one Critic warmup, twelve PPO iterations; PyTorch 2.14.1+cu126). Run the
following from the reviewed tree on each local run folder:

```sh
python scripts/check_ppo_amp.py runs/bench-ppo/ppo-unprofiled --games 32 --repeats 3
```

This reads model, optimizer and scaler tensors for analysis, **not** a
cross-revision resume. Each KL uses its own checkpoint and new 4N rollout
(seed 7, 32 concurrent games). The packed and padded trials within each KL
reuse identical rows, weights and shuffle order. Timings are synchronized
Optimize medians after one untimed run per layout, alternating order. They
include the different evaluation/reference batch caps, not just Attention.

| Fixed rollout | KL 0 | KL 0.02 |
| --- | ---: | ---: |
| Eligible rows | 1,550 | 1,544 |
| Pre-update ratio range | 0.98992–1.01663 | 0.98809–1.01379 |
| Outside [0.8, 1.2] | 0 | 0 |
| Max absolute selected log-prob / value error | 0.01649 / 0.000977 | 0.01370 / 0.000611 |
| Skipped Actor / Critic steps of 14 each (both layouts) | 0 / 0 | 1 / 0 |
| Optimize s (padded → packed) | 1.092 → 0.846 | 1.111 → 0.860 |
| Canonical TFLOP per Optimize | 2.856 | 2.902 |
| Optimize MFU (padded → packed) | 7.57% → 9.76% | 7.56% → 9.76% |

Every chosen action and value was recomputed with gradients enabled before
updates. On identical minibatches, p99 absolute chosen log-prob differences
(KL 0 / 0.02) were:

- FP16 graph template vs FP32 weights under AMP, both no-grad: 0.00511 / 0.00543.
- No-grad split temporal projection vs training projection: 0.00461 / 0.00531.
- Native vs promoted FP32 RMSNorm during recomputation: 0.00799 / 0.00708.
  Both production paths use native RMSNorm; this is sensitivity, not a mismatch.
- Packed vs padded training layout: 0.00062 / 0.00065. Substituting only
  masked SDPA on padded Q/K/V while keeping packed projections gave zero
  observed difference in both selected log-probs and values.
- FP16 template rebatched vs captured behavior: 0.00323 / 0.00356.

These contrasts are not additive. Across both KL settings, packed vs padded
first-minibatch gradients (scaled backward, then unscaled) had cosine >0.99999
and maximum absolute component difference 0.000245. After two epochs, parameter
**deltas** had cosine >0.99996 and max component differences up to 0.000375
(Actor) and 0.000053 (Critic). Skip counts use attempts minus AdamW step
increments, not zero gradient norms. This is not bitwise replay, evidence of
long-run convergence or validation of other GPUs, ABIs or BF16.

**MFU** here means canonical valid-row FLOPs divided by elapsed seconds and
one fixed RTX 2070 FP16/FP32-accumulation reference (34.56 TFLOP/s at 1,875 MHz).
Count two FLOPs per linear or attention MAC, full Critic and temporal projections,
three forwards per training pass, one Actor and Critic evaluation and one
reference forward even at zero KL. Exclude padding, embeddings, elementwise
ops and optimizer math. This is a model-work estimate, not executed instructions.
No E2E MFU is inferred from learner rows alone; opponent work is not covered.

## Cross-Hardware Baseline & Inductor Optimization (RTX 2070, Colab T4, Colab L4)

All measurements below use the PR #71 (`30423c9`) native build (`prebuilt-30423c976580`
on Colab Linux, matching local native build on Windows), the same distilled Small
Transformer checkpoint (`student-v2-best.pt`, SHA-256
`0ca583579e0169197ddda2e6749811bb1a7a5cf23001b7817311406442084d01`), full history
(`max_history_len=null`), `128` games/iter, `concurrent_games=128`, `batch_size=128`,
`minibatch_size=256`, `epochs=2`, `history_capacity=8`, `publication_interval=1`,
`amp=true`, `length_bucketing=true`, `cuda_graphs=true`, seed 7,
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, averaging steady-state full-pool PPO
iterations 8–12 (`--warmup-iters 1 --ppo-iters 12 --ensure-full-pool`).

### Hardware, runtime environment & Packed Attention status

| Item | Local RTX 2070 | Colab T4 | Colab L4 |
| --- | --- | --- | --- |
| GPU / Arch / SMs | RTX 2070 (SM 7.5, 36 SMs) | Tesla T4 (SM 7.5, 40 SMs) | NVIDIA L4 (SM 8.9, 58 SMs) |
| VRAM / Power / Max SM Clock | 8 GiB / 115 W / WDDM | 15 GiB / 70 W / 1,590 MHz | 22.5 GiB / 72 W / 2,040 MHz |
| Host CPU / RAM | Ryzen 7 3700X (16T) / 32 GiB | Xeon 2.0 GHz (2 vCPU) / 12.7 GiB | Xeon 2.2 GHz (12 vCPU) / 53.0 GiB |
| OS / Python / PyTorch | Win 10 / 3.12.10 / 2.14.1+cu126 | Linux 6.6 / 3.13.18 / 2.14.1+cu130 | Linux 6.6 / 3.13.18 / 2.14.1+cu130 |
| Triton / `can_use_inductor` | Unavailable (`false`) | Triton 3.8.0 (`true`) | Triton 3.8.0 (`true`) |
| `can_use_packed_attention` (FP16 / FP32) | `true` / `true` | `true` / `true` | `true` / `true` |
| Live Colab CU rate (`colab usage`) | — | `1.32 CU/hr` | `2.73 CU/hr` |

### End-to-End PPO Throughput (Steady Full-Pool Iters 8–12)

| Hardware | KL | Variant | Steady Iter (s) | E2E (games/s) | Rollout (s) | Optimize (s) | Peak Alloc (MiB) | Compile Cost (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 2070 | 0.02 | Padded Eager | 4.726 | 27.09 | 1.263 | 3.264 | 1,364.2 | 0 |
| RTX 2070 | 0.02 | Packed Eager | 3.965 | 32.29 | 1.003 | 2.763 | 1,114.0 | 0 |
| RTX 2070 | 0.0 | Packed Eager | 3.944 | 32.48 | 0.957 | 2.785 | 1,110.2 | 0 |
| Colab T4 | 0.02 | Padded Eager | 5.901 | 21.73 | 1.396 | 4.184 | 1,364.9 | 0 |
| Colab T4 | 0.02 | Packed Eager | 4.917 | 26.16 | 0.993 | 3.639 | 1,111.1 | 0 |
| **Colab T4** | **0.02** | **Packed + Inductor** | **3.293** | **39.07 (1.49x)** | **0.972** | **2.059 (1.77x)** | **1,020.2** | ~334\* / ~157\*\* |
| Colab T4 | 0.0 | Packed Eager | 4.622 | 27.81 | 0.933 | 3.419 | 1,109.4 | 0 |
| **Colab T4** | **0.0** | **Packed + Inductor** | **3.541** | **36.31 (1.31x)** | **1.001** | **2.247 (1.52x)** | **1,021.2** | **156.7** |
| Colab L4 | 0.02 | Padded Eager | 4.142 | 30.94 | 0.759 | 3.150 | 1,366.4 | 0 |
| Colab L4 | 0.02 | Packed Eager | 3.979 | 32.18 | 0.765 | 2.980 | 1,110.4 | 0 |
| **Colab L4** | **0.02** | **Packed + Inductor** | **2.668** | **48.03 (1.49x)** | **0.754** | **1.678 (1.78x)** | **1,022.4** | **186.8** |
| Colab L4 | 0.0 | Packed Eager | 3.974 | 32.23 | 0.748 | 2.997 | 1,104.0 | 0 |
| **Colab L4** | **0.0** | **Packed + Inductor** | **2.721** | **47.07 (1.46x)** | **0.754** | **1.735 (1.73x)** | **1,025.4** | **118.9** (warm) |

\* T4 KL=0.02 was measured prior to stripping unused Critic candidate tensors between warmup and PPO (`333.9 s` cold compile across warmup + PPO iter 1). \*\* With the warmup→PPO Critic fix enabled (verified in T4 KL=0 and L4 KL=0.02), cold compile drops to `~157 s` on T4 and `~187 s` on L4 (and `12–24 s` on a warm disk cache).

Key cross-hardware observations:

- **Linux Rollout vs Windows WDDM**: T4 Linux Rollout (`0.993 s`) matches RTX 2070 Windows (`1.003 s`), while L4 Rollout reaches `0.754 s` (`170 games/s`).
- **Why L4 Eager underperformed**: in Eager mode on L4, `actor_check` / `critic_check` sync waits were only `8.8 ms` / `9.6 ms` across 36 updates (`<0.3 ms/step`), showing that the 58-SM L4 GPU finished work faster than the 2.2 GHz Xeon could launch eager ops. That left L4 Eager (`32.18 g/s`) no faster than RTX 2070 (`32.29 g/s`) and Packed only `1.06x` faster than Padded. Inductor kernel fusion eliminates most eager launches and unlocks `48.03 g/s` (`1.49x` E2E, `1.78x` Optimize).
- **Peak memory**: Inductor reduces peak allocated VRAM by `~88–91 MiB` vs Packed Eager (`1,111 → 1,020 MiB`) and `~345 MiB` vs Padded Eager by fusing intermediate activations.

### Fixed Real-Rollout Ablation & AMP Numerical Verification (`check_ppo_amp.py --torch-compile`, KL=0.02)

Run on the trained KL=0.02 checkpoint with 32 concurrent 4N games and 3 alternating timed repeats after 1 warmup/compile repeat:

```sh
python scripts/check_ppo_amp.py runs/ppo_packed_inductor_kl002/ppo-unprofiled \
  --games 32 --repeats 3 --torch-compile
```

| Metric (KL=0.02, 32g) | Colab T4 (`1,563` rows) | Colab L4 (`1,484` rows) |
| --- | ---: | ---: |
| Padded Eager median (s) | 1.344 (1.00x) | 0.845 (1.00x) |
| Packed Eager median (s) | 1.078 (1.25x) | 0.787 (1.07x) |
| Padded + Inductor median (s) | 0.972 (1.38x) | 0.523 (1.62x) |
| **Packed + Inductor median (s)** | **0.661 (2.03x vs Padded, 1.63x vs Packed)** | **0.445 (1.90x vs Padded, 1.77x vs Packed)** |
| Packed + Inductor warm first-call (s) | 12.64 | 23.74 |
| Skipped steps (all 4 modes, Actor / Critic) | `0 / 0` | `0 / 0` |
| 1st-MB grad cosine (`packed_compiled` vs `packed`, Actor / Critic) | `0.999991` / `0.9999995` | `0.999992` / `0.9999998` |
| 2-epoch update delta cosine (`packed_compiled` vs `packed`, Actor / Critic) | `0.999189` / `0.999998` | `0.999552` / `0.999998` |
| 2-epoch update max abs diff (Actor / Critic) | `0.000911` / `0.000027` | `0.002928` / `0.000015` |

On a separate 128-game fixed rollout (`~5,922–5,968` rows, 48 minibatches), compiling Actor/Critic training only gave `1.50x` (T4: `4.336 → 2.889 s`, 2 frames) and `1.63x` (L4: `3.300 → 2.027 s`, 2 frames), while adding Eval/Reference compilation improved Optimize further to `1.61x` (T4: `2.699 s`, 5 frames) and `1.75x` (L4: `1.888 s`, 5 frames) with zero steady-state recompiles.

### Compilation Diagnostics & Falsified Hypotheses

- **Graph breaks & custom ops**: passing `_PackedAttention` (`NamedTuple` containing `cu_q`/`cu_k` tensors) into a `torch.autograd.Function` failed Dynamo tracing (`lift_tracked_freevar_to_input`). Registering `_varlen_efficient_attention_fwd/bwd` and `_pack_tokens_fwd` via `torch.library.custom_op` with exact fake/autograd kernels achieved `graph_count=1, graph_break_count=0`.
- **Recompilation elimination**: passing raw Python `int` fields (`max_history_len`, `max_seqlen_c`) triggered 19–22 recompiles per epoch; passing a standalone `max_history_len + 2` `mark_dynamic` token (avoiding Dynamo `0/1` specialization on opening decisions and avoiding duck-shaping against a fixed base buffer), deriving `max_seqlen_c` from `candidate_mask.shape[1]`, using an in-place 0-D GPU tensor for `entropy_coef`, and replacing unused Critic candidate tensors with constant dummies reduced total compiled frames to **5** (`actor_train`, `critic_train`, `ref_eval`, `actor_eval`, `critic_eval`) with **0** steady-state recompiles.
- **Training-time CUDA Graphs (`mode="reduce-overhead"`) — NOT retained**:
  - On **T4**, a static-shape 16× repeat ceiling test (`B=256`, identical packed minibatch) measured `19.79 ms/mb` (`inductor dynamic=True`) vs `20.01 ms/mb` (`static`) vs `19.96 ms/mb` (`reduce-overhead`): **0% speedup** because fused Triton kernels already saturate the 70 W Turing GPU.
  - On **L4**, the same static-shape ceiling test showed `28.94 ms/mb` (Eager) → `13.00 ms/mb` (`inductor dynamic=True`) → `4.53 ms/mb` (`reduce-overhead static`), confirming remaining host-launch headroom on Ada Lovelace. However, combining `mode="reduce-overhead"` with `dynamic=True` across multi-bucket training caused native kernel restarts on both T4 (padded) and L4 (packed), while static per-bucket compilation (`dynamic=False`) would multiply cold compile time across every `(H, C, C_max)` bucket and add CUDA graph pool/tail-gradient complexity. Training-time CUDA Graphs were therefore not retained.

### Realistic Training Scale: Cumulative Wall Time & `games/CU`

Cumulative time includes measured cold/warm compile overhead (`comp_s + iters × steady_iter_s`). Colab CU rates below are live account measurements from `colab usage` (`T4 = 1.32 CU/hr`, `L4 = 2.73 CU/hr`; Colab burn rates are dynamic and may vary by tier/time).

| Scale (128g/iter) | Hardware & Config | Wall Time | Compute Units | Effective `games/CU` | Steady `games/CU` |
| --- | --- | ---: | ---: | ---: | ---: |
| **Baseline-v2** (`2W+320P`, 41,216g) | T4 Packed Eager (KL=0.02) | 26.4 min (0.44 h) | 0.58 CU | 71,000 | 71,000 |
| Baseline-v2 (41,216g) | **T4 Packed + Inductor (KL=0.02, 334s\* / 157s\*\*)** | **23.2 / 20.3 min** | **0.51 / 0.45 CU** | **80,600 / 92,300** | **106,000** |
| Baseline-v2 (41,216g) | T4 Packed Eager (KL=0) | 24.8 min (0.41 h) | 0.55 CU | 75,500 | 75,500 |
| Baseline-v2 (41,216g) | **T4 Packed + Inductor (KL=0, 157s cold)** | **21.6 min (0.36 h)** | **0.48 CU** | **86,700** | **98,600** |
| Baseline-v2 (41,216g) | L4 Packed Eager (KL=0.02) | 21.4 min (0.36 h) | 0.97 CU | 42,400 | 42,400 |
| Baseline-v2 (41,216g) | **L4 Packed + Inductor (KL=0.02, 187s cold)** | **17.4 min (0.29 h)** | **0.79 CU** | **52,000** | **63,300** |
| Baseline-v2 (41,216g) | **L4 Packed + Inductor (KL=0, 119s warm)** | **16.6 min (0.28 h)** | **0.75 CU** | **54,600** | **62,000** |
| **Extended** (`2W+768P`, 98,560g) | T4 Packed Eager (KL=0.02) | 63.1 min (1.05 h) | 1.39 CU | 71,000 | 71,000 |
| Extended (98,560g) | **T4 Packed + Inductor (KL=0.02, 334s\* / 157s\*\*)** | **47.8 / 44.9 min** | **1.05 / 0.99 CU** | **93,700 / 99,800** | **106,000** |
| Extended (98,560g) | **T4 Packed + Inductor (KL=0, 157s cold)** | **48.1 min (0.80 h)** | **1.06 CU** | **93,200** | **98,600** |
| Extended (98,560g) | L4 Packed Eager (KL=0.02) | 51.1 min (0.85 h) | 2.32 CU | 42,400 | 42,400 |
| Extended (98,560g) | **L4 Packed + Inductor (KL=0.02, 187s cold)** | **37.4 min (0.62 h)** | **1.70 CU** | **58,000** | **63,300** |
| Extended (98,560g) | **L4 Packed + Inductor (KL=0, 119s warm)** | **36.9 min (0.62 h)** | **1.68 CU** | **58,700** | **62,000** |

**Hardware selection**:

- **Lowest cost (`games/CU`)**: **Colab T4 + Packed + Inductor** delivers **1.5–1.7× more games per Compute Unit** than L4 + Inductor (`93K–106K` vs `58K–63K games/CU`) because L4 burns `2.07×` more CU/hr for `1.23–1.30×` higher E2E throughput.
- **Fastest wall-clock**: **Colab L4 + Packed + Inductor** cuts wall time by `~22–25%` vs T4 + Inductor (`17.4 min` vs `23.2 min` at Baseline-v2; `37.4 min` vs `47.8 min` at Extended) and saves `27%` CU compared to L4 Eager.
- **Break-even**: cold compile breaks even around `~100–150` PPO iterations (`~15–40` iterations on a warm disk cache); leave `torch_compile=false` for short smoke tests or Windows runs.

## Example configuration fragments

### Distillation

```json
{
  "device": "cuda:0",
  "games_per_iteration": 128,
  "val_games": 16,
  "concurrent_games": 128,
  "batch_size": 128,
  "epochs": 2,
  "minibatch_size": 256,
  "optimizer": { "lr": 0.0003, "fused": true },
  "max_history_len": null,
  "amp": true,
  "length_bucketing": true
}
```

### PPO (zero KL experiment)

```json
{
  "device": "cuda:0",
  "games_per_iteration": 128,
  "mode_weights": [50, 25, 25],
  "concurrent_games": 128,
  "batch_size": 128,
  "epochs": 2,
  "minibatch_size": 256,
  "kl_coef": 0.0,
  "entropy_coef": 0.002,
  "history_capacity": 8,
  "publication_interval": 8,
  "max_history_len": null,
  "amp": true,
  "length_bucketing": true,
  "cuda_graphs": true,
  "torch_compile": true
}
```

### GPU-hour estimates and migration

For planning, divide games by measured games/s and 3,600. The table uses the
historical 64-game baselines and optimized 128-game throughput above (34.87
games/s distillation, 13.24 games/s PPO at zero KL). It excludes startup,
interruptions and any external evaluation. The last column is a sensitivity
range (1–1.25× the optimized time), **not** a T4 prediction. On Colab, verify
PyTorch/CUDA compatibility and measure the same workload locally on the VM;
SDPA backend, CPU availability and GPU power limits can differ.

| Workload | Total Games | Baseline RTX 2070 | Optimized RTX 2070 | 1–1.25× scenario |
| --- | ---: | ---: | ---: | ---: |
| Distillation small (78 iters × 128g, ~465K samples) | 10,000 | 0.20 h | **0.08 h** (~5 min) | 0.08–0.10 h |
| Distillation formal (781 iters × 128g, ~4.65M samples) | 100,000 | 1.98 h | **0.80 h** (~48 min) | 0.80–1.00 h |
| Distillation large (1,953 iters × 128g, ~11.6M samples) | 250,000 | 4.95 h | **1.99 h** | 2.0–2.5 h |
| PPO Baseline-v2 scale (2W + 320P × 128g, 1 seed) | 41,216 | 2.64 h | **0.86 h** (~52 min) | 0.86–1.08 h |
| PPO Baseline-v2 panel (3 seeds × (2W + 320P) × 128g) | 123,648 | 7.91 h | **2.59 h** | 2.6–3.2 h |
| PPO Extended scaling (2W + 768P × 128g, 1 seed) | 98,560 | 6.31 h | **2.07 h** | 2.1–2.6 h |
| PPO Extended panel (3 seeds × (2W + 768P) × 128g) | 295,680 | 18.93 h | **6.20 h** | 6.2–7.8 h |
