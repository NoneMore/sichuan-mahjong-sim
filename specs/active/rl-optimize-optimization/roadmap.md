# RL Optimize Phase — Optimization Roadmap

This roadmap captures the post-[#52](https://github.com/NoneMore/sichuan-mahjong-sim/pull/52)
measurement baseline, prototype findings, rejected alternatives, and phased
implementation plan for accelerating the RL Optimize stage on CUDA.

## Measurement baseline

Measurements use `main` commit `93371c9` plus Optimize sub-stage profiling
(`b57c9dc`, PR #53) on Windows 11 with an RTX 2070 (driver 591.74), PyTorch
`2.14.1+cu126`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. The workload matches RL Baseline v1 with
fast-forward Rollout (`games_per_iteration=64`, `mode_weights=[50, 25, 25]`,
`concurrent_games=64`, `batch_size=64`, `epochs=2`, `minibatch_size=128`,
`history_capacity=4`, `teacher_cache_bytes=27787264`, `device=cuda:0`,
`run_seed=7`, `train_seed_start=5000000`).

After Rollout optimization (#52), steady-state PPO iterations take
**1.24–1.42 s**: Rollout is **248–369 ms (18–26%)**, Commit/Publish is
**~50 ms (4%)**, and **Optimize is 872–1,097 ms (70–78%)**.

### Sub-stage breakdown (profiled Iter 3, `rows=2124`, `minibatches=34`)

| Sub-stage | Time | Share | Primary cost driver |
| --- | ---: | ---: | --- |
| `actor_step` + `critic_step` | 195.3 ms | 18.5% | Single-tensor Python `AdamW(foreach=False, fused=False)` loop |
| `actor_validate` + `critic_validate` | 169.4 ms | 16.0% | Per-minibatch `torch.cat` state copies, 30 CPU `step` checks, sync |
| `actor_forward` + `critic_forward` | 147.6 ms | 14.0% | `_suit_rank_features` repeated 9x/row; `_validate_policy_inputs` sync |
| `actor_backward` + `critic_backward` | 136.9 ms | 13.0% | 78% padded candidates; slow deterministic NHWC `wgrad` under `Det=True` |
| `evaluate_rollout` | 133.4 ms | 12.6% | 17 minibatches, 87 stream syncs, redundant `reference` forward |
| `actor_reference` | 78.2 ms | 7.4% | Frozen BC `reference` re-evaluated 3x per rollout (2 epochs + eval) |
| `actor_clip` + `critic_clip` | 72.4 ms | 6.9% | Per-minibatch `clip_grad_norm_(error_if_nonfinite=True)` sync |
| `actor_terms` | 56.0 ms | 5.3% | Masked log-softmax/KL/entropy over padded `[128, C]` |
| `actor_check` + `critic_check` | 27.5 ms | 2.6% | Separate pre-backward `FiniteChecks.validate()` sync |
| `stage_rollout` + `collate` + `prepare_targets` | 36.0 ms | 3.4% | Pageable H2D staging and 34 per-minibatch `positions.to(cuda)` transfers |

### Trace and kernel root causes

1. **Launch- and sync-bound execution:** traced `rl.optimize` launches
   **27,337 CUDA kernels** and **400 `cudaStreamSynchronize`** calls while GPU
   active time is only **227.3 ms** (~22% effective utilization).
2. **Deterministic NHWC `wgrad` pathology (`+195 ms` under `Det=True`):**
   `_SuitRankEncoder` forces `channels_last` (NHWC) for its five `(1, 3)`
   `Conv2d` layers. Under `torch.use_deterministic_algorithms(True)`, cuDNN
   dispatches `wgrad2d_grouped_direct_kernel` at **615 µs/call** (179.7 ms
   across 292 calls, plus 15.3 ms in `wgrad_alg1_engine_NHWC` — 69.6% of all
   GPU time inside a captured FP32 graph). Contiguous NCHW avoids this kernel
   completely (`303.2 ms -> 103.8 ms` on 68 encoder fwd+bwd passes) with zero
   forward discrepancy (`0.0`) and parity-level rollout inference speed
   (0.91x–1.12x across `bs=1,16,32,64`).
3. **Redundant work:** frozen `reference` runs `epochs + 1` times per rollout;
   `_suit_rank_features` runs `3 * (epochs + 1)` times per row; candidate
   padding wastes **78%–79%** of `candidate_scorer` rows and `CatArrayBatched`
   (`torch.cat((expanded, candidates))`) is the #1 GPU kernel in baseline
   (`31.7 ms`).

## Prototype benchmarks

Warm 5-trial medians on the fixed steady-state Iter 7 rollout (`rows=2126`,
34 minibatches, same initial weights, optimizer state, and shuffle RNG).
`dA`/`dC` are max absolute Actor/Critic parameter differences vs. baseline;
`dAL`/`dCL` are mean Actor/Critic loss differences.

| Tier | `Det=True` | Speedup | `Det=False` | Speedup | Parity vs. baseline (`Det=True`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **0. Baseline** (`main`) | 941.1 ms | 1.00x | 705.5 ms | 1.00x | Reference |
| **S1. NCHW Conv2d only** | 725.2 ms | 1.30x | 681.7 ms | 1.03x | `dA=7.1e-5`, `dC=1.7e-4` |
| **T1a. Bit-exact Eager** (per-mb `_foreach_norm` val + cached features + fast eval/collate, NHWC) | 728.0 ms | 1.29x | 530.2 ms | 1.33x | **`dA=0.0`, `dC=0.0`** |
| **T1b. Bit-exact Eager** (T1a + iteration-end `_validate_states`, NHWC) | 626.0 ms | 1.50x | 470.3 ms | 1.50x | **`dA=0.0`, `dC=0.0`** |
| **T2a. Eager FP32** (`foreach` AdamW + NCHW + cached ref + Split-Linear + T1b) | 378.6 ms | 2.49x | 339.9 ms | 2.08x | `dA=7.8e-5`, `dC=1.7e-4`, `dAL=4.8e-9` |
| **T2b. Eager FP32** (`fused` AdamW + NCHW + cached ref + Split-Linear + T1b) | 355.8 ms | 2.64x | 325.5 ms | 2.17x | `dA=7.1e-4`, `dC=1.1e-4`, `dAL=4.0e-8` |
| **T3a. Joint CUDA Graphs + NCHW (FP32)** (3 buckets, `cap=116 ms`) | 147.3 ms | 6.39x | 120.2 ms | 5.87x | `dA=7.1e-4`, `dC=1.1e-4`, `dAL=4.4e-8` |
| **T3b. T3a + Persistent Pinned Staging** | **133.8 ms** | **7.03x** | **103.5 ms** | **6.82x** | `dA=7.1e-4`, `dC=1.1e-4`, `dAL=4.4e-8` |

Against T2b eager, T3a/T3b Joint CUDA Graphs match Critic parameters and
explained variance bit-for-bit (`0.0`) and Actor parameters within `4.58e-5`
(bucketed `C_bucket` FP32 GEMM reassociation). End-to-end steady-state PPO
iteration time drops from **~1.35–1.65 s** to an estimated **~0.48–0.52 s**
(~2.8–3.2x overall).

## Rejected alternatives

- **Packed valid-candidate scoring (`packed=True` and `packed + split-linear`):**
  despite 78% candidate padding waste, per-minibatch host index construction,
  H2D transfer, `_ExpandDecisionRows`, and `index_copy_` make stacked packed
  scoring **48–77 ms slower** than padded Split-Linear (`808.5 ms` vs.
  `731.8 ms` on stacked NHWC eager). Mirrors the negative finding in Rollout.
- **FP16 AMP (`torch.autocast("cuda", dtype=torch.float16)`):** once NCHW
  removes the slow deterministic NHWC `wgrad` kernel, FP16 Graphs gain only
  **~5–9 ms** over FP32 NCHW Graphs (`142.4 vs. 147.3 ms` `Det=True`;
  `122.5 vs. 131.4 ms` `Det=False`) while enlarging parameter drift to `4e-3`
  and requiring mixed-precision scaling semantics.
- **`torch.backends.cudnn.benchmark = True`:** non-deterministic and saves only
  **~6 ms** under FP32 Graphs (`131.4 -> 125.6 ms`).

## Phased implementation plan

### Prerequisite — Optimize sub-stage profiling (PR #53, `feat/rl-optimize-profiling`)

- **Status:** PR #53 opened against `main`.
- **Purpose:** expose `actor_*_seconds` and `critic_*_seconds` sub-stages in
  profile JSONs and Chrome traces for attribution without touching recovery.

### Phase 1 — Bit-exact Eager fast path (~1.3–1.5x Optimize)

**Scope and code seams:**
- [rl/mahjong_rl/_optimize_batches.py](../../../rl/mahjong_rl/_optimize_batches.py):
  - Reuse a persistent pinned host staging buffer across iterations (growing
    lazily up to `MAX_STAGED_BYTES`, retaining over-budget per-minibatch
    fallback).
  - Precompute `_suit_rank_features(states)` once during `stage_rollout`.
    While NHWC is retained in Phase 1, store planes as contiguous
    `[N, 3, 9, 54]` and view via `.permute(0, 3, 1, 2)` after `index_select`
    (plain `index_select` on a `channels_last` tensor silently converts back
    to NCHW).
  - Transfer shuffled `order` to CUDA once per epoch (`order.to(device,
    non_blocking=True)`) instead of 34 per-minibatch transfers.
- [rl/mahjong_rl/training.py](../../../rl/mahjong_rl/training.py) and
  [rl/mahjong_rl/model.py](../../../rl/mahjong_rl/model.py):
  - On pre-validated staged batches, bypass `_validate_policy_inputs`'s
    `bool(mask.any(dim=1).all())` GPU sync and redundant
    `masked_candidate_inputs` zeroing (public `CandidatePolicy.score` keeps
    strict validation).
  - Coalesce forward `FiniteChecks` and gradient-norm finiteness into a single
    pre-step sync: run `backward()`, compute `total_norm` via
    `torch._foreach_norm`, check all flags together, and clear `.grad` before
    raising on error so weights and optimizer state remain untouched. Remove
    the duplicate pre-backward `zero_grad`.
  - Replace `_validate_states`'s `torch.cat` copies with zero-copy
    `torch._foreach_norm(cuda_tensors, ord=float("inf"))`, falling back to the
    detailed validator only on failure to preserve exact error messages.
  - Speed up `evaluate_rollout` using staged features, larger chunks (e.g.
    512), a single `FiniteChecks.validate()`, and one `.cpu()` transfer.

**Acceptance:**
- Bit-exact (`0.0`) parity against `main` on games, diagnostics, models,
  optimizers, and RNG across seeds `(7, 5000000)` and `(17, 5100000)` under
  `Det=True`.
- Preserves all non-finite abort tests (`test_invalid_policy_terms_abort_before_backward`,
  `test_nonfinite_gradients_do_not_step_adam`,
  `test_nonfinite_adam_state_preserves_ppo_boundary`).

### Phase 2 — FP32-equivalent Eager + NCHW + Vectorized AdamW (~2.5–2.6x Optimize)

**Scope and code seams:**
- **NCHW layout for `_SuitRankEncoder`:** eliminate the 195 ms `Det=True`
  NHWC `wgrad` penalty. Decide whether to switch `_SuitRankEncoder` to NCHW
  in [python/mahjong_bc/policy.py](../../../python/mahjong_bc/policy.py)
  (after confirming BC offline training throughput) or keep it scoped to RL.
- **Cached frozen `reference_logs`** in `_optimize_batches.py` / `training.py`:
  compute `legal_log_probs(reference, ...)` once per staged PPO rollout (in
  chunked `no_grad` passes), validate finiteness, zero masked entries, and
  index-select per minibatch and during `evaluate_rollout`.
- **Split-Linear candidate scorer:** factor `candidate_scorer[0]`
  (`Linear(295, 128)`) into `F.linear(h, W[:, :256], b).unsqueeze(1) +
  F.linear(c, W[:, 256:])` on pre-validated RL batches, keeping the existing
  module parameter layout and checkpoint v3 format unchanged.
- **Vectorized CUDA `AdamW`:** update
  [rl/mahjong_rl/config.py](../../../rl/mahjong_rl/config.py) and
  [rl/mahjong_rl/recovery.py](../../../rl/mahjong_rl/recovery.py) to permit
  `fused=True` (or `foreach=True`) on CUDA while keeping CPU on
  `foreach=False, fused=False`. Update `validate_optimizer` to accept CUDA
  0-d `step` tensors when `fused=True` and enforce strict config matching on
  resume.

**Acceptance:**
- Single-iteration numerical parity on fixed Iter 7 rollout: `dAL <= 1e-6`,
  `dCL <= 1e-6`, `dA/dC <= 1e-3` (`fused=True`) or `<= 2e-4` (`foreach=True`).
- Bit-exact self-consistency: `train(N) == train(k) + resume(N-k)` and
  profiled == unprofiled.
- Paired 2-seed fresh-process A/B timing gate beating B/B drift on both seeds.

### Phase 3 — Optimize Joint CUDA Graphs (~6.4–7.0x Optimize)

**Scope and code seams:**
- Add `TrainConfig.optimize_cuda_graphs: bool = True` in
  [rl/mahjong_rl/config.py](../../../rl/mahjong_rl/config.py) (parallel to
  `rollout_cuda_graphs`; resolved in recovery config; no-op on CPU).
- Create `rl/mahjong_rl/_optimize_runtime.py` owned by `_run_iterations` in
  [rl/mahjong_rl/run.py](../../../rl/mahjong_rl/run.py):
  - **Bucket grid:** 3 PPO Joint Actor+Critic graphs at `(B=minibatch_size,
    C_bucket)` for `C_bucket in (32, 64, 128)`, plus 1 Warmup Critic-only
    graph at `B=minibatch_size`. Share one `torch.cuda.graph_pool_handle()`,
    keeping static I/O buffers outside the pool.
  - **Pointer-stable parameters, grads, and optimizer slots:** pre-allocate
    persistent `.grad` tensors and CUDA `AdamW(fused=True, capturable=True)`
    state slots before capture; zero grads via `torch._foreach_zero_(grads)`
    inside capture instead of `set_to_none=True`. Restore parameters and
    optimizer state **in-place** (`load_state_dict(..., assign=False)` and
    per-slot `.copy_()`) after warmup/capture so captured addresses remain
    valid.
  - **Zero-sync on-device finiteness guard:** inside each graph, compute a
    device scalar `found_inf` from finite checks on logits/log-probs/ratios/
    KL/entropy/loss/values/grad-norm, advance steps capturably via
    `torch._foreach_add_(steps, [1.0 - found_inf] * len(steps))`, and invoke
    `torch._fused_adamw_(..., found_inf=found_inf)` so any non-finite value
    skips parameter and moment updates on-device. Accumulate `found_inf` into
    a device counter checked once after the epoch loop, followed by zero-copy
    `_foreach_norm(ord=inf)` state validation before recovery commit.
  - **Clean fallbacks:** final short minibatches (`size < minibatch_size`),
    candidate widths `> 128`, over-budget unstaged rollouts, and CPU execute
    the Phase 2 eager path.
  - **Profiler integration:** pre-capture Optimize graphs outside
    `measured.measure()` before any `--profile-trace` iteration, matching
    `RolloutRuntime.ensure_captured()`.

**Acceptance:**
- Fixed-rollout parity vs. Phase 2 eager: `0.0` Critic diff, `<= 1e-4` Actor
  diff.
- Bit-exact recovery replay (`train(N) == train(k) + resume(N-k)`), bit-exact
  traced vs. untraced replay, and failure-injection tests confirming
  unmodified recovery commits when NaN/Inf is injected into forward, loss,
  gradient, or optimizer moments.
- Paired 2-seed fresh-process A/B timing gate under `Det=True`: Optimize
  `<= 160 ms` and full PPO iteration `<= 0.55 s`, beating B/B drift on all
  alternating pairs for both seeds.

## Open decisions to freeze before implementation

1. **NCHW scope:** change `_SuitRankEncoder` globally in `mahjong_bc` (also
   benefiting deterministic BC training, after verifying BC tests/parity) vs.
   keeping NCHW local to RL.
2. **State validation cadence:** retain per-minibatch zero-copy
   `_foreach_norm(ord=inf)` (costs ~18 ms with `fused` eager, not compatible
   with zero-sync graphs) vs. iteration-end validation + on-device `found_inf`
   guarding.
3. **AdamW default on CUDA:** `fused=True` (enables Phase 3 graphs,
   `dA ~ 7e-4` vs. single-tensor AdamW) vs. `foreach=True` (`dA ~ 7e-5`,
   eager-only).
4. **Validation protocol:** confirm whether paired timing follows the same
   2-seed (`(7, 5000000)` and `(17, 5100000)`), 3-alternating-pair fresh
   process protocol as
   [rl-rollout-optimization/verification.md](../../archive/rl-rollout-optimization/verification.md).
