# Transformer Training Performance Benchmark & Optimization

The three tiers separate model execution, simulation and data movement, and
end-to-end training. The measurements below are **historical RTX 2070 results**
reported in PR #68 (`119ce33`), relative to `38a3779`. They predate the
single-tail minibatch planner, pre-backward AMP checks and benchmark changes
below. Re-measure before using them to size a run; no T4 timings were collected.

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
the checkpoint hash, arguments and revision. PPO starts from random weights.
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
- **`cuda_graphs`**: capture the learner Actor and Critic together for native
  v2 rollout using pre-cast FP16 templates (refreshed once per iteration when
  `amp=true`) and packed varlen CUTLASS FMHA buckets when no explicit batch
  capacities are set. Oversized batches run eagerly, and active Kineto tracing
  falls back to eager rather than capturing a new graph mid-trace. Historical
  snapshots share one FP16 inference template; external opponents can have
  different architectures. A round can queue several batches with contiguous
  pinned readbacks before reading back their choices.
- PPO gathers unpadded packed v2 minibatches from flat device tables on CUDA
  (when no explicit batch capacities are set), running variable-length CUTLASS
  FMHA (`aten._efficient_attention_forward/backward`) with zero history or
  candidate padding. Distillation gathers padded v2 minibatches from the same
  device tables. With positive `kl_coef`, PPO computes the frozen reference once
  per rollout and reuses its candidate-aligned log probabilities across epochs
  and evaluation. On CUDA those no-grad PPO passes batch up to
  `max(minibatch_size, 1024)` rows when packed (`512` when padded); reducing the
  training minibatch below that cap does not reduce that memory requirement.
- **Model execution**: `RMSNorm` executes native FP16/BF16 `F.rms_norm` under
  CUDA AMP (variance accumulation remains FP32 internally), avoiding FP16↔FP32
  activation casts. `MahjongValueNetwork` computes only token 0 (the pooled
  Global token) in its final encoder layer (`pooled_only=True`). Cross-attention
  fuses K/V projections, `_HistoryTemporalEncoding` caches sinusoidal basis
  tables, and token/candidate encoders batch categorical lookups into one
  unified FP32 embedding lookup per encoder without changing checkpoint keys.
- With `kl_coef=0` PPO skips the frozen reference only during training and
  still evaluates `reference_kl`. Changing the coefficient **changes the
  objective**; it is not a transparent performance option.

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

## Post-PR-#70 PPO Roofline, MFU & Packed Varlen Optimization (RTX 2070)

All measurements below use the real distilled checkpoint
`artifacts/distill-v2-p704-100k/models/student-v2-best.pt` (Small Transformer,
`d_model=96, layers=6, heads=4, ffn_hidden=256, decoder_layers=1`), full history
(`max_history_len=null`), `128` games/iter, `concurrent_games=128`, rollout
`batch_size=128`, **8-snapshot full pool** (`history_capacity=8`, resumed after
filling all 8 pool slots), `AMP + Length Bucketing + CUDA Graphs`, `B=256`,
`epochs=2`, seed 7, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

### Hardware Peaks & Roofline Context (RTX 2070 Mobile, 115 W, TU106, SM 7.5)

- **Sustained clocks under load**: `1,875–1,905 MHz` SM, `5,500 MHz` GDDR6
  (`11 Gbps`, 256-bit bus → `352 GB/s` theoretical; **`301.5 GB/s`** measured
  256 MiB D2D copy).
- **Compute peaks**:
  - Theoretical FP16 Tensor Core (FP32 accumulate, 512 FLOPs/SM/clk × 36 SMs @ 1,875 MHz): **`34.56 TFLOPS`** (FP16-accum architectural peak: `69.12 TFLOPS`).
  - Measured achievable dense FP16 GEMM (`4096³`, FP32 accum, 115 W cap): **`26.68 TFLOPS`** (`6.00 TFLOPS` in FP32).
  - Measured model-shape FP16 GEMMs (`d_model=96`, `M=21,760`): `22.9 TFLOPS` (`w_gate_up`), `16.6–16.8 TFLOPS` (`w_down`, `QKV`), `10.4 TFLOPS` (`out_proj`).
- **Roofline ridge point**: `88.5 FLOPs/byte` achievable (`98.2 FLOPs/byte` theoretical). All `d_model=96` FP16 GEMMs have arithmetic intensity `48–81 FLOPs/byte`, placing the Small Transformer strictly in the **memory-bandwidth and kernel-launch-bound** regime.
- **MFU accounting**: Effective FLOPs are computed from actual valid `(H_i, C_i)` per row using the fixed canonical baseline model math (`2*MACs` for all Linear/MatMul/SDPA ops, `3×` forward for train, `1×` forward for inference/eval/ref), so eliminating padding or Critic final-layer redundancy never deflates the fixed workload denominator. Hardware counters (`ncu`/`nsys`) are not installed on this Windows host; GPU busy time is measured from Kineto trace kernel-interval unions.

### Before vs After (Baseline `04a8f27` vs Optimized, Unprofiled Steady-State)

| Metric | Baseline `04a8f27` (`kl=0.0`) | **Optimized (`kl=0.0`)** | Baseline `04a8f27` (`kl=0.02`) | **Optimized (`kl=0.02`)** |
| --- | ---: | ---: | ---: | ---: |
| Fixed-rollout Optimize median (s, paired) | 3.655 | **2.368 (1.54×)** | 3.458 | **2.502 (1.38×)** |
| Fixed-rollout Optimize rows/s | 1,190.6 | **1,837.5** | 1,285.3 | **1,776.7** |
| Fixed-rollout Optimize Eff TFLOPS / MFU (theo / ach) | 2.11 / 6.12% / 7.92% | **3.26 / 9.44% / 12.23%** | 2.32 / 6.70% / 8.68% | **3.20 / 9.27% / 12.00%** |
| Fixed-rollout Optimize Peak Alloc (MiB) | 1,159.4 | **767.7 (-33.8%)** | 1,136.2 | **771.7 (-32.1%)** |
| E2E 8-Snap PPO steady iter mean (s, `n=5` opt / `n=3` base) | 5.734 | **4.302** (`3.826` cool) | 5.504 | **4.184** (`3.725` cool) |
| E2E Throughput (games/s) | 22.32 | **29.75** (`33.46` cool) | 23.26 | **30.59** (`34.36` cool) |
| E2E Throughput (rows/s) | 786.4 | **1,061.4** (`1,188.5` cool) | 803.1 | **1,062.5** (`1,175.9` cool) |
| Rollout mean (s / games/s) | 1.669 / 76.7 | **1.080 / 118.5 (1.55×)** | 1.558 / 82.2 | **1.064 / 120.3 (1.46×)** |
| Optimize E2E mean (s / rows/s) | 3.873 / 1,164 | **2.973 / 1,536 (1.30×)** | 3.750 / 1,179 | **2.906 / 1,530 (1.29×)** |
| Commit / Publish / Other (s) | 0.193 | **0.249** | 0.196 | **0.214** |
| One-time warmup iter (graph capture, s) | 6.723 | **5.134** | 6.679 | **5.235** |
| E2E Eff TFLOPS / MFU (theo 34.56 / ach 26.68) | 1.53 / 4.4% / 5.7% | **2.15 / 6.23% / 8.08%** | 1.40 / 4.1% / 5.3% | **2.19 / 6.35% / 8.22%** |
| Padding Fill: Rollout Learner (`H` / `C`) | 34.1% / 26.2% | **76.8% / 64.5%** | 33.6% / 26.5% | **75.1% / 65.1%** |
| Padding Fill: Optimize (`H` / `C`) | 64.6% / 27.2% | **100.0% / 100.0%** | 61.5% / 28.5% | **100.0% / 100.0%** |
| Kineto GPU Busy (ms) / Kernel Count | 4,382 / 251,037 | **2,549 (-41.8%) / 166,318** | 4,772 / 242,486 | **2,409 (-49.5%) / 161,237** |
| E2E Peak Alloc VRAM (MiB) | 1,454.6 | **1,106.2 (-24.0%)** | 1,395.5 | **1,085.7 (-22.2%)** |

### Cumulative Paired Ablation Summary & Falsified Hypotheses

- **Kept optimizations** (cumulative on fixed-rollout Optimize `kl=0.0` / `kl=0.02`, plus E2E rollout gains):
  1. **Native FP16 `RMSNorm` under CUDA AMP**: `3.655s → 3.100s` (`kl=0.0`), `3.458s → 3.244s` (`kl=0.02`), `-125 MiB` VRAM. Eliminated FP16↔FP32 activation casts and `ToCopyBackward0`.
  2. **Critic Pooled-Only Final Layer + Cross-Attention KV Fusion + Cached Sinusoidal Temporal Basis**: cuts ~14% of Critic GPU work and eliminates sinusoidal recomputation (masked in CPU-bound eager Optimize until packed execution, full GPU benefit realized in CUDA graphs and packed passes).
  3. **Packed Unpadded Execution via Varlen CUTLASS FMHA** (`Optimize`): `3.099s → 2.417s` (`kl=0.0`), `3.313s → 2.556s` (`kl=0.02`), `-390 MiB` VRAM, `100%` history & candidate fill, zero attention `transpose`/`contiguous` copies.
  4. **Unified FP32 Embedding Lookups** (34 → 5 lookups/fwd): `2.417s → 2.281s` (`kl=0.0`), `2.556s → 2.480s` (`kl=0.02`), collapsing ~15k CUB radix-sort backward kernels/iter with zero precision loss.
  5. **No-grad Pre-projected Temporal Lookup + Packed Eval/Ref `B=1024`**: `2.480s → 2.409s` (`kl=0.02`).
  6. **Contiguous `(b, 2)` Pinned Readback + Learner FP16 Graph Template + Packed Varlen Rollout CUDA Graphs**: cuts Rollout from `1.67s → 1.03–1.08s` (`kl=0.0`) and `1.56s → 0.94–1.06s` (`kl=0.02`), lifting Rollout learner fill from `34%/26% → 76%/65%` and cutting Rollout GPU busy by `-47%`.
- **Falsified / rejected hypotheses** (reverted after paired ablation):
  - *Train-time pre-projected temporal table* (`F.embedding` on `requires_grad=True` projected table): added 2 CUB radix-sort backward calls (`3.091s → 3.137s`). Kept only under `not torch.is_grad_enabled()`.
  - *`F.embedding_bag` pre-projected history encoder*: L2 atomic contention on shared padding tokens during backward (`1.01×` neutral).
  - *Pinned-event async `FiniteChecks` & per-table pinned H2D ring*: Windows WDDM `cudaHostAlloc` / `cudaEventSynchronize` latency regressed Optimize (`2.417s → 2.660s`).
  - *`torch.jit.script` SwiGLU fusion*: `1.42×` faster on fixed shapes, but regressed `+316 ms` (`+295 MiB` VRAM) on dynamic packed shapes due to TorchScript profiling/guard overhead.
  - *Dedicated per-slot CUDA graph runners for 8 rotating snapshots*: eliminated `118 ms` of `_foreach_copy_` switching in isolation, but caused 8× more bucket recaptures and regressed E2E rollout (`1.03s → 1.16s`) and warmup (`+0.5–0.9s`).

### Remaining Gap to Hardware Ceiling & ROI Assessment

With Optimize padding eliminated (`100%` fill) and total GPU busy cut by `42–50%` (`4.38–4.77s → 2.41–2.55s`), the remaining gap to RTX 2070's `26.68 TFLOPS` dense peak (`8.1–8.2%` E2E achievable MFU, `12.0–12.2%` Optimize achievable MFU) comes from three structural limits on Windows WDDM:

1. **Small `d_model=96` Roofline limit** (~48–81 FLOPs/byte vs `88.5` ridge point): even idealized zero-overhead `d_model=96` FP16 GEMMs average only `~16–18 TFLOPS`, and unfused `SwiGLU`, `RMSNorm`, residual adds, and unified embedding scatter/gather read/write HBM separately (~1.1 s of the remaining ~2.5 s GPU time). Without Triton / `torch.compile(inductor)` on Windows, fusing `RMSNorm + residual` or `SwiGLU` requires custom CUDA/C++ extensions (high maintenance cost; on Linux/Colab with Triton, `inductor` is the natural next lever).
2. **Windows WDDM CPU launch & sync gap** (~1.5–1.7 s of `4.2–4.3 s` E2E wall time, ~58–59% estimated unprofiled GPU busy): `65k` eager `cudaLaunchKernel` calls in Optimize (~550 ms CPU) plus `72` per-minibatch `FiniteChecks` syncs (~115 ms). Closing this further requires either training CUDA graphs (high complexity with dynamic packed shapes) or Linux/Inductor CUDAGraphs.
3. **8-snapshot opponent fragmentation & durable commits**: 350 tiny opponent batches (`avg B=2.2`, ~320 ms GPU + ~200 ms launch) and atomic disk commit (`~0.20 s`) form a ~0.7 s floor that is largely fixed by the 8-snapshot self-play protocol and recovery contract.

Continuing micro-optimizations in eager PyTorch on Windows has low expected ROI (< 5% E2E per high-complexity change); the highest-ROI future path is Linux `torch.compile(inductor)` (Triton pointwise/norm fusion + CUDAGraphs) or larger `d_model` when scaling model capacity.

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
  "cuda_graphs": true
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
