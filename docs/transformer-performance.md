# Transformer Training Performance Benchmark & Optimization

Reproducible 3-tier performance baseline, optimization ablations, correctness
verification, and GPU-hour projections for Encoding v2 `MahjongTransformerPolicy`
Distillation and PPO training on Turing-architecture GPUs (RTX 2070 / Colab T4).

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
with fixed seed (`--seed 7`), full history, and real game-collected inputs
(`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`):

```sh
# Tier 1: Model microbenchmarks (inference, forward/backward, optimizer step)
python scripts/benchmark_transformer.py model --batch-sizes 32,64,128,256,512
python scripts/benchmark_transformer.py model --batch-sizes 64,128,256,512 --amp --bucketed
python scripts/benchmark_transformer.py model --batch-sizes 128 --optimizer default
python scripts/benchmark_transformer.py model --batch-sizes 128 --optimizer foreach

# Tier 2: Pipeline microbenchmarks (simulator, encoding, Teacher collection, padding, H2D)
python scripts/benchmark_transformer.py pipeline --games 32

# Tier 3: End-to-end Distillation (warmup iter 1 vs steady-state iters 2-3)
python scripts/benchmark_transformer.py distill --work-dir runs/bench-distill \
  --iterations 3 --games-per-iter 128 --val-games 16 \
  --concurrent-games 128 --batch-size 128 --minibatch-size 256 --epochs 2 \
  --extra-config '{"amp":true,"length_bucketing":true}'

# Tier 3: End-to-end PPO (unprofiled steady-state + last-iteration profiling overhead)
python scripts/benchmark_transformer.py ppo --work-dir runs/bench-ppo \
  --warmup-iters 1 --ppo-iters 3 --games-per-iter 128 \
  --concurrent-games 128 --batch-size 128 --minibatch-size 256 --epochs 2 \
  --kl-coef 0.0 --with-profile \
  --extra-config '{"amp":true,"length_bucketing":true,"cuda_graphs":true,"history_capacity":8}'
```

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
- **Decision**: Do not enable `torch.compile` by default; use a lightweight bucketed static-shape CUDA Graph runner (`cuda_graphs=True`) for rollout inference, which works cleanly on both Windows and Linux with negligible capture overhead and a single shared memory pool.

### Tier 2 — Pipeline Microbenchmarks (32 Games, Full History)

- Native Rust v2 simulator + encoding: **1,549 games/s** (`85,115 decisions/s`, `0.021 s` total) — not a bottleneck.
- Native Rust paired v1/v2 simulator: **1,284 games/s** (`0.025 s` total).
- Teacher v1 (`seed-7.pt`) paired collection: `42.6 games/s` at `cg=16, bs=32` → `119.1 games/s` at `cg=32, bs=64` → `~144–164 games/s` at `cg=64..128, bs=64..128`.
- Baseline Python padding vs collation: `pad_decision_inputs_v2` took `4.49 ms/batch` (`B=64`) and `9.74 ms/batch` (`B=128`), vs `0.94 ms` / `2.06 ms` for `V2Adapter.collate_steps`. Adding a trusted native `DecisionV2` NumPy fast path to `V2Adapter.pad_decisions` reduced PPO rollout `learner_pad` from `0.501 s` (64g) to `0.050 s` (128g, `~20x` faster per row).
- H2D transfer (`B=64..256`): `0.44–0.50 ms/batch` default vs `0.13–0.20 ms/batch` pre-pinned `non_blocking=True` (minor relative to compute).

## Implemented Optimizations & Tradeoffs

1. **AMP FP16 + `GradScaler` (`amp=True`)**: Runs forward/backward GEMMs and SDPA in FP16 while keeping masked log-softmax, KL, entropy, PPO ratios, Huber loss, sampling, `FiniteChecks`, and master weights/AdamW states in FP32. Uses `cache_enabled=False` and drops the outer `autocast(enabled=False)` guard when `amp=True` so FP16 weight caches never go stale across optimizer steps. Persists `GradScaler` state in both PPO and Distillation recovery commits.
2. **Coarse 3-Quantile History Length Bucketing (`length_bucketing=True`)**: Partitions each epoch into 3 equal-size length-quantile buckets, shuffles uniformly within each bucket, splits into minibatches, and shuffles minibatch execution order. Preserves **100% full history** (`truncated_decisions=0`) and visits every sample exactly once. Crucially, unlike strict length sorting (which isolated `H=0` Exchange and `H=1` MissingSuit into pure single-stage batches and degraded 12-iteration Distillation `val_kl` from `1.230` to `1.301`), 3-quantile intra-bucket shuffling maintains stage mixing and matches FP32 learning curves while raising PPO Optimize history fill from `43.8% → 68.7%` and candidate fill from `18.8% → 26.6%`. Evaluation passes also sort by history length when enabled (exact, permutation-invariant).
3. **Skip Reference Forward when `kl_coef == 0` (always enabled)**: Avoids redundant frozen Reference forward passes inside PPO `_actor_loss` while retaining exact `reference_kl` reporting in `_evaluate`.
4. **Reduced GPU/CPU Synchronization & Fast Native v2 Padding (always enabled)**:
   - Native `DecisionV2` fast path in `V2Adapter.pad_decisions`.
   - Distillation batches `grad_norm` and per-decision metric tensors on GPU and transfers once after the epoch instead of twice per minibatch.
   - Rollout selectors (`LearnerSelector`, `_HistorySelector`, `TeacherDistillSelector`) combine finiteness guard and readback into a single D2H sync per batch.
   - Under `amp=True`, `FiniteChecks` are accumulated across minibatches and validated once per epoch while `GradScaler` protects every optimizer step without per-step host syncs.
5. **Bucketed Static-Shape CUDA Graph Rollout Inference (`cuda_graphs=True`)**: Lazily captures `(B, H, C)` static-shape graphs over a shared memory pool for Learner Actor/Critic and a single shared template model for historical v2 snapshots (`torch._foreach_copy_` weight swap in ~0.01 ms). Directly eliminates the `2.81 s` (52% of rollout) small-batch `history_select` dispatch bottleneck.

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

Profiling overhead (without trace): `+11.3%` on baseline PPO (`15.26 s → 16.98 s`), `+4–10%` on optimized PPO (`9.68 s → 10.11 s` at 128g). Warmup/CUDA Graph capture cost occurs once in iteration 1 (`~0.5–1.0 s` extra across bucket captures) and amortizes to zero in steady-state iterations.

## Speedup Summary

| Stage | Baseline | Optimized (Same 64g) | Optimized (Prod 128g) |
| --- | ---: | ---: | ---: |
| **Distillation Train** | 1,500.6 samples/s | 4,113.1 samples/s (**2.74x**) | 4,236.2 samples/s (**2.82x**) |
| **Distillation End-to-End** | 14.02 games/s | 31.84 games/s (**2.27x**) | 34.87 games/s (**2.49x**) |
| **PPO Rollout** | 14.01 games/s | 45.06 games/s (**3.22x**) | 50.80 games/s (**3.63x**) |
| **PPO Optimize** | 288.6 dec/s | 864.8 dec/s (**3.00x**) | 824.5 dec/s (**2.86x**) |
| **PPO End-to-End (`kl=0.02`)** | 4.34 games/s | 11.62 games/s (**2.68x**) | — |
| **PPO End-to-End (`kl=0.0`)** | 4.34 games/s | 13.02 games/s (**3.00x**) | 13.24 games/s (**3.05x**) |

## Correctness & Learning Curve Verification

All invariants are enforced by automated tests in
[test_v2_perf_optimizations.py](../rl/tests/test_v2_perf_optimizations.py) and
the existing Python/RL suites:

- **Legal action distribution & padding mask**: Padded entries remain `-inf` in log-probs (`0` probability mass) and receive zero gradient; CUDA Graph FP16 outputs match eager FP16 (`atol=2e-3`) and eager FP32 (`atol=1e-2`). Fast native `V2Adapter.pad_decisions` matches `pad_decision_inputs_v2` bit-for-bit across `H=0`, full-history, windowed, and static-capacity batches.
- **FP16 numerical stability**: Real full-history Distillation and PPO runs remain finite with zero unexpected scale collapse; synthetic gradient overflow is caught by `GradScaler` without modifying weights while decreasing loss scale; regression test verifies `cache_enabled=False` prevents stale FP16 weight caching even inside outer `autocast(enabled=False)`.
- **Rollout vs PPO recomputation parity**: Before update under `amp=True, cuda_graphs=True, length_bucketing=True`, `clipping_fraction == 0.0` and `|approx_old_new_kl| < 1e-4`.
- **Update semantics**: `kl_coef == 0.0` invokes `models.reference` zero times during `_actor_loss`, reports exact `reference_kl` in `_evaluate`, and produces bit-for-bit identical weights and losses. Bucketed evaluation matches unbucketed metrics (`atol=1e-5`).
- **Checkpoint recovery**: Both Distillation (`amp=True, length_bucketing=True`) and PPO (`amp=True, length_bucketing=True, cuda_graphs=True`) persist and restore `GradScaler` state across interrupt/resume, budget extension, `verify-history`, and v3 policy export.
- **Encoding v1 non-regression**: `TrainConfig` rejects v2-only `length_bucketing` / `cuda_graphs` on v1; all existing v1 and mixed v1/v2 tests pass unchanged.
- **Short-run learning curves (seed 7, full history)**:
  - *12-iter Distillation (64g/iter, `lr=3e-4`, `B=128` equal step count)*: Baseline FP32 reaches `val_kl=1.2298, top1=0.4622` (`67.2 s`); `amp + 3-quantile bucketing` reaches `val_kl=1.2476, top1=0.4818` (`38.4 s`) — no degradation (contrast strict length sorting which degraded to `val_kl=1.3006, top1=0.3906`).
  - *1+8-iter PPO (64g/iter, `kl_coef=0.0`)*: Baseline FP32 reaches `ev=0.1066, ent=1.6476` (`141.6 s`); optimized `B=128` reaches `ev=0.1845, ent=1.6213` (`65.0 s`), and optimized `B=256` reaches `ent=1.6303, clip=0.0479, ref_kl=0.0078` (`48.5 s`; note doubling `minibatch_size` halves gradient steps per iteration unless `lr` or `epochs` is adjusted).

## Recommended Training Configurations & Colab T4 Migration

### Recommended RTX 2070 Distillation Config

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

### Recommended RTX 2070 PPO Config (RL Baseline v2 Scale)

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

> [!TIP]
> If matching exact per-iteration optimizer step counts of `minibatch_size=128` matters during early convergence, keep `minibatch_size=128` (still `1.66x` Distillation / `2.12x` PPO speedup at `<1 GiB` VRAM) or scale `lr` mildly (`~1.2–1.4x`) / use `games_per_iteration=128` with `minibatch_size=256`.

### Colab T4 Migration Notes

1. **Architecture parity**: Both RTX 2070 and Tesla T4 are Turing SM 7.5 (`FP16` Tensor Cores + `EFFICIENT_ATTENTION`, no BF16/TF32/FlashAttention-2). Peak VRAM (`~1.25–1.6 GiB` allocated, `<3 GiB` reserved) fits effortlessly inside T4's `15 GiB` VRAM.
2. **TDP vs Driver tradeoff**: T4 has `40 SMs` (vs `36` on RTX 2070) but a `70 W` TDP cap and `320 GB/s` bandwidth (vs `115 W` / `448 GB/s`), whereas Linux native CUDA drivers avoid Windows WDDM kernel-launch latency. Expect T4 wall-clock times within `~0.9–1.25x` of the local RTX 2070 measurements.
3. **PyTorch version on Colab**: Verify `SDPA EFFICIENT_ATTENTION` is active on Colab's preinstalled PyTorch version (older PyTorch 2.4–2.5 builds can fall back to `MATH` attention for FP16 odd `kv_len`; our CUDA Graph history buckets are multiples of 32 so inference stays aligned, and training lengths can be checked with a quick smoke run).
4. **CPU threads & concurrency**: Colab T4 VMs typically expose 2 vCPUs. Keep `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `concurrent_games=128, batch_size=128` — Rust simulation takes `<0.06 s` per 128 games even on 1 CPU core.
5. **Recovery portability**: Because `amp`, `length_bucketing`, and `cuda_graphs` are part of the resolved config (and `GradScaler` states are committed when `amp=True`), keep these flags consistent across `train`/`resume` invocations.

## Formal Training GPU-Hour Estimates

Projected from steady-state RTX 2070 throughput (`Distillation: 34.87 games/s`; `PPO 128g kl=0.0: 13.24 games/s`), with a conservative `1.0x–1.25x` range for Colab T4:

| Workload | Total Games | Baseline RTX 2070 | Optimized RTX 2070 | Estimated Colab T4 |
| --- | ---: | ---: | ---: | ---: |
| Distillation small (78 iters × 128g, ~465K samples) | 10,000 | 0.20 h | **0.08 h** (~5 min) | 0.08–0.10 h |
| Distillation formal (781 iters × 128g, ~4.65M samples) | 100,000 | 1.98 h | **0.80 h** (~48 min) | 0.80–1.00 h |
| Distillation large (1,953 iters × 128g, ~11.6M samples) | 250,000 | 4.95 h | **1.99 h** | 2.0–2.5 h |
| PPO Baseline-v2 scale (2W + 320P × 128g, 1 seed) | 41,216 | 2.64 h | **0.86 h** (~52 min) | 0.86–1.08 h |
| PPO Baseline-v2 panel (3 seeds × 320P × 128g) | 123,648 | 7.91 h | **2.59 h** | 2.6–3.2 h |
| PPO Extended scaling (2W + 768P × 128g, 1 seed) | 98,560 | 6.31 h | **2.07 h** | 2.1–2.6 h |
| PPO Extended panel (3 seeds × 768P × 128g) | 295,680 | 18.93 h | **6.20 h** | 6.2–7.8 h |
