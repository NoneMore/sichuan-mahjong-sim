# RL Rollout Optimization — Design

[spec.md](spec.md) defines the observable contracts, configuration changes, and
acceptance gates. This document records the measurement baseline, evaluated
alternatives, cross-package architecture, and internal mechanisms that support
those contracts.

## Measurement baseline and root causes

Measurements use commit `1ded45e` with rollout sub-stage profiling (merged to
`main` as `c070b5b`, bit-exact with `1ded45e`) on Windows 11
with an RTX 2070, PyTorch `2.14.1+cu126`, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and
`torch.use_deterministic_algorithms(True)`. The workload matches RL Baseline v1
(`games_per_iteration=64`, `mode_weights=[50, 25, 25]`, `concurrent_games=32`,
`batch_size=64`, `history_capacity=4`, `teacher_cache_bytes=27787264`,
`device=cuda:0`, `run_seed=7`, `train_seed_start=5000000`).

Steady-state PPO iterations (`iteration 6–7`, full 4-snapshot opponent pool)
take **2.70–2.73 s/iteration**: **Rollout is 1.43–1.46 s (53%)**, **History
snapshot loading is 0.074–0.082 s (3%)**, and Optimize is **1.14 s (42%)**.

### Steady-state Rollout breakdown (`iteration-000006/000007.json`)

| Component | Time (iter 6 / 7) | Share of Rollout | Calls / Volume |
| --- | ---: | ---: | --- |
| Historical opponents (`P*`, 4 policies) | 620 / 532 ms | 42.5% / 37.2% | 234 / 199 batches, 361 / 363 rows (mean bs **1.5–1.8**) |
| Learner Actor (`legal_log_probs`) | 298 / 329 ms | 20.4% / 23.0% | 133 / 148 batches, 2,101 / 2,151 rows (mean bs **14.5–15.8**) |
| Learner Critic (`critic(states)`) | 168 / 185 ms | 11.5% / 12.9% | 133 / 148 batches |
| Learner host padding (`pad_decision_inputs`) | 138 / 140 ms | 9.4% / 9.8% | 2,101 / 2,151 rows (50–54% candidate padding waste) |
| `Collector.accept` | 64 / 65 ms | 4.4% / 4.6% | ~2,850 learner decisions (2,150 eligible + 700 forced) |
| Learner H2D transfer | 35 / 38 ms | 2.4% / 2.6% | 3 pageable transfers/batch |
| Learner sampling (`multinomial` + gather) | 29 / 32 ms | 2.0% / 2.3% | 133 / 148 batches |
| Learner D2H readback (`tolist` + `Choice`) | 25 / 27 ms | 1.7% / 1.9% | 3 separate `.tolist()` syncs/batch |
| Native `env.step` + `env.reset` | 24 / 24 ms | 1.6% / 1.7% | ~3,800 steps, 64 resets |
| Native Teacher (`T`) | 9 / 11 ms | 0.6% / 0.8% | ~350 queries (warm cache) |
| Execution kernel loop overhead | ~22 / ~20 ms | ~1.5% | `execute_games` dispatch |

### PyTorch trace root causes (`iteration-000008.trace.json.gz`)

Total CUDA kernel execution time across the traced rollout is only **139.9 ms
across 38,262 kernels (4.5% GPU active)**. Rollout is overwhelmingly
**host-dispatch, CUDA-synchronization, and small-batch bound**:

1. **3,279 `cudaStreamSynchronize` calls per iteration** across 381 selector
   batches (153 Learner + 228 Historical):
   - **1,449 `item()` / `is_nonzero` syncs**: `CandidatePolicy.score` checks
     `bool(mask.any(dim=1).all())` (381x), `masked_log_probs` repeats the mask
     check (381x) and runs `_require_finite_valid` (381x), `legal_log_probs`
     checks finite log-probs (153x), and `Critic.forward` checks finite values
     (153x).
   - **687 D2H readback syncs**: 3 separate `.tolist()` calls per Learner batch
     (459x) plus 1 per Historical batch (228x).
   - **1,143 pageable H2D copies**: 3 per batch (381x3).
2. **Severe historical batch fragmentation**: 16 `2N2P` games split across 4
   snapshots at `concurrent_games=32` yield ~200–234 batches with mean batch
   size **1.5–1.8** (>50% are `bs=1`).
3. **Host Python/PyTorch dispatch waste**: `_suit_rank_features` runs twice per
   Learner batch (Actor and Critic on identical `states`); `pad_decision_inputs`
   double-copies every NumPy array (`torch.tensor()` + `.copy_()`);
   `FrozenPolicy._select_indices` re-filters forced rows via `index_select`
   even though `execute_games` never passes forced decisions to selectors.
4. **Redundant disk reload of immutable snapshots**: `run.py` reloads, SHA-256
   hashes, `torch.load`s, and deep-copies all 4 active historical snapshots
   every iteration (`74–82 ms`), and `resume()` discards the validated
   checkpoints it just loaded before entering `_run_iterations`.

---

## Evaluated alternatives and rationale

All prototypes were measured on the same steady-state iteration 7 checkpoint
(`run_seed=7`, 4 active historical policies, warm GPU and warm `TeacherCache`,
3-trial median). Warm baseline rollout (`cg=32`) is **1,100 ms** (cold/unwarmed
profile: ~1,450 ms). End-to-end estimates add fixed Optimize + Commit/Plan
(~1,240 ms) and assume History cache eliminates ~75 ms/iter.

| Prototype | Rollout median | Speedup vs baseline | Est. full iter | Parity / Semantics |
| --- | ---: | ---: | ---: | --- |
| 0. Baseline (`cg=32`) | 1,100 ms | 1.00x | ~2.42 s (warm) | Reference |
| 1. Lean sync + pinned pad + shared feat + fast Collector (`cg=32`) | 719 ms | 1.53x | ~1.96 s | **Bit-exact** (`max_diff=0.0`) |
| 2a. Baseline + `cg=64` only | 1,087 ms | 1.01x | ~2.33 s | Different RNG batching order |
| 2b. Lean GPU + `cg=64` | 651 ms | 1.69x | ~1.89 s | Different RNG batching order |
| 3. Lean Learner (GPU) + Hist on CPU (1T), `cg=32` / `64` | 658 / 491 ms | 1.67x / 2.24x | ~1.73 s | Breaks single-device RNG schema |
| 4a. CUDA Graph (Learner + Hist, bucketed, `cg=32`) | 358 ms | 3.16x | ~1.60 s | `max_lp_diff=1.3e-5` (bucketed `B`) |
| 4b. CUDA Graph (Learner + Hist, bucketed, `cg=64`) | 301 ms | 3.77x | ~1.54 s | Bucketed `B` + `cg=64` order |
| 5. FF-Lockstep + Lean GPU (`cg=32` / `64`) | 606 / 549 ms | 1.82x / 2.00x | ~1.79 s | Different RNG batching order |
| 6. FF-Lockstep + Lean GPU + Stacked 4-policy Hist (`cg=64`) | 380 ms | 2.90x | ~1.62 s | Grouped-conv mirror + multi-policy seam |
| 7. **FF-Lockstep + Persistent-Slot CUDA Graph (`cg=32` / `64`)** | **298 / 251 ms** | **3.69x / 4.37x** | **~1.49 s** | Bucketed `B` + FF scheduling (**adopted**) |
| 8. FF-Lockstep + CG(Learner) + Hist(CPU 1T) (`cg=64`) | 305 ms | 3.61x | ~1.55 s | Breaks single-device RNG schema |

### Why Prototype 7 (FF-Lockstep + Persistent-Slot CUDA Graph) over alternatives

- **vs. Eager + FF-Lockstep (Prototype 5, 549 ms)**: leaves ~300 ms/iter
  (~17% end-to-end) unrealized because historical opponents still launch ~160
  tiny `bs=2.2` batches.
- **vs. Stacked 4-policy Hist + FF-Lockstep (Prototype 6, 380 ms)**:
  Prototype 7 is ~130 ms/iter faster AND executes the **unmodified
  `CandidatePolicy` and `Critic` modules**. Stacked Hist requires maintaining a
  custom `groups=K` `Conv2d` + `bmm` mirror of `_SuitRankEncoder` and
  `CandidatePolicy`, padding every active slot to `max_k(b_k)`, and adding a
  cross-`policy_id` batching seam to `execute_games`.
- **Why not exact-`B` CUDA Graphs for `1ded45e` parity**: `~1.3e-5` FP32 GEMM
  rounding from padded `B_bucket` is the same order of magnitude as the batch-
  size difference that already exists between Rollout (`bs=15`) and Optimize
  (`bs=128`), and Phase 3 intentionally changes RNG batching order anyway.

### Negative findings and deferred work

1. **Packed valid-candidate scoring (`packed=True`) during Rollout**: 23%
   slower for Learner rollout (`406 ms` vs `330 ms` at `cg=32`; total `807 ms`
   vs `719 ms`). Host index construction and GPU `div`/`index_select`/`index_copy_`
   launches outweigh saved scorer FLOPs at rollout batch sizes (`bs=15..32`).
2. **Naive largest-queue ("policy-greedy") scheduling**: in an isolated `cg=32`
   Lean-GPU scheduling comparison, dispatching the single largest policy queue
   performed worse than FF-Lockstep (`724 ms` vs `487 ms` in that comparison,
   separate from the full-rollout median in row 5) because `N` stays largest
   while shrinking (`bs=10..4`) instead of letting `P*` unblock parked `2N2P`
   games, increasing `N` batches from 87 to 193.
3. **Historical CPU offload (Prototypes 3 & 8)**: slower than GPU CUDA Graphs
   (`134–152 ms` vs `~100 ms` for Hist) and conflicts with `Streams.sample`
   (`rl/mahjong_rl/recovery.py`), which is a single `torch.Generator` bound to
   `config.device`.
4. **`torch.compile` on Windows**: unavailable due to missing Triton
   (`TritonMissing`); CUDA Graphs are portable across Windows and Linux.
5. **FP16 autocast during Rollout**: rollout kernels are launch-bound (4.5% GPU
   active), not FLOP-bound; autocast adds dispatch overhead and breaks FP32
   log-prob parity with Optimize.
6. **Deferred — Native Rust binding (`crates/python/src/env.rs`)**:
   `Env::teacher_index` currently re-runs `encode(&decision)` instead of using
   cached `pending.candidate_actions`, and `Env::step` encodes full states even
   for forced/Teacher turns that RL discards. At ~24 ms/iter (1.6% of baseline),
   this is deferred out of this Change to avoid wheel/contract churn until
   Python/CUDA rollout reaches ~250 ms. Note that `online/tests/test_environment.py`
   requires `Decision` arrays to remain `WRITEABLE` and `OWNDATA`.

---

## Architecture and module seams

```mermaid
flowchart TD
    Run["mahjong_rl/run.py<br/>_run_iterations"]
    RT["mahjong_rl/_rollout_runtime.py<br/>RolloutRuntime (invocation-scoped)"]
    Pad["Shared Pinned Host Padder"]
    Pool["HistoryPool<br/>(in-memory cache + persistent GPU slots)"]
    CG["Bucketed CUDAGraph Cache<br/>(shared graph_pool_handle)"]
    Exec["mahjong_eval/execution.py<br/>execute_games(schedule=...)"]
    Col["mahjong_rl/rollout.py<br/>Collector.accept / complete"]
    BC["mahjong_bc/policy.py<br/>internal validated / shared-feature seams"]

    Run -->|"owns lifecycle"| RT
    Run -->|"passes schedule & selectors"| Exec
    RT --> Pad
    RT --> Pool
    RT --> CG
    Exec -->|"Learner & P* select()"| RT
    Exec -->|"on_decision"| Col
    RT --> BC
```

### Cross-package boundaries

- **`mahjong_bc` (`python/mahjong_bc/policy.py`)**: follow the existing pattern
  of internal validated primitives (`_masked_log_softmax`,
  `_decision_nll_validated`, `_greedy_indices_validated`):
  - Add an internal encoding method on `_SuitRankEncoder` accepting pre-split
    `(planes_cl, global_features)` (consumed by both Actor and an internal
    `Critic` helper) so `mahjong_rl` computes `_suit_rank_features(states)` once
    per Learner batch without accessing private `.ranks` / `.fuse` attributes.
  - Add an internal pre-validated scoring path on `CandidatePolicy` (accepting
    pre-encoded state representations or pre-split features alongside validated
    `candidates` and `mask`) that skips both duplicate feature splitting and the
    device-side `bool(mask.any(dim=1).all())` sync when host padding has already
    validated every row.
- **`mahjong_eval` (`online/mahjong_eval/execution.py`)**:
  - Keep `FrozenPolicy` and `SamplingSelector` immutable and unchanged; RL's
    `HistoryPool` executes its persistent GPU slots directly instead of wrapping
    them in `FrozenPolicy`, eliminating `FrozenPolicy._select_indices` from RL's
    rollout path without touching `mahjong-eval compare`.
  - Add `schedule` to `execute_games` rather than duplicating the ~250-line
    execution loop (validation, error context, settlement verification,
    `decision_limit`, `ExecutionDiagnostics`, `env_factory`) inside `mahjong_rl`.
- **`mahjong_rl` (`rl/mahjong_rl/_rollout_runtime.py`, `rollout.py`, `run.py`)**:
  - Encapsulate rollout host staging, active historical slots, and optional
    CUDA Graphs in one invocation-scoped `RolloutRuntime` owned by
    `_run_iterations`, while preserving `IterationProfile` rollout sub-stage
    counters and sections when profiling is enabled. Phase 1 uses
    `RolloutRuntime`'s shared pinned padder and `HistoryPool` slots eagerly;
    Phase 2 attaches CUDA Graphs to the exact same slots without changing
    `run.py` or selector wiring.

---

## Internal mechanisms

### Phase 1: Host staging, coalesced syncs, and HistoryPool

- **Shared pinned host padder**: preallocates pinned CPU buffers for `states`,
  `candidates`, and `mask` (growing lazily if a batch exceeds initial capacity),
  copies each `decision.state` and `decision.candidate_features` directly via
  `.numpy()` views, clears only used padding slices, validates non-empty
  candidate counts on host, and copies to CUDA with `non_blocking=True`. One
  padder serves Learner and all Historical slots safely because `execute_games`
  is synchronous.
- **Coalesced finiteness checks and readbacks**: compute Actor logits and Critic
  values using shared `_suit_rank_features(states)`, then evaluate valid-slice
  finiteness flags on device (`(torch.isfinite(logits) | ~mask).all()`,
  `torch.isfinite(values).all()`) without synchronizing yet. Before calling
  `torch.multinomial`, guard `probs = torch.where(logits_ok, logs.exp(), mask.to(logs.dtype))`
  so valid batches remain bit-exact while non-finite logits never trigger a raw
  `multinomial` `RuntimeError` or CUDA device-side assert. Pack the finiteness
  flags with the output readback so each Learner batch takes at most two D2H
  syncs (`indices` + packed `[selected, values, actor_ok, critic_ok]`) and each
  Historical batch takes one (packed `[indices, hist_ok]`). On the host, check
  Actor finiteness before Critic finiteness and raise `ValueError` with the
  existing `"valid candidate logits must be finite"` / `"Critic values must be
  finite"` messages (do not reuse `legal_log_probs(..., checks=checks)`'s
  `"legal log probabilities"` message on the rollout path).
- **Fast `Collector.accept`**: replace generic `derive_target_kind` and
  `np.any(features[:, HU] == 1)` array allocations with direct float32 slice
  checks while preserving copied read-only arrays and all validation errors.
- **HistoryPool**: `resume()` passes its already-validated `LoadedCheckpoint`
  objects into `_run_iterations`; `train()` and PPO `publish_snapshot()` copy
  `models.actor` weights into the assigned persistent slot via `param.copy_()`
  under `torch.no_grad()` after disk publication succeeds.

### Phase 2: Persistent-slot CUDA Graphs

- **Bucket grids**:
  - Learner (Actor + Critic): `B in (8, 16, 32, 64)`, `C in (16, 32, 64, 128)`.
  - Historical slots: `B in (1, 2, 4, 8, 16)`, `C in (16, 32, 64, 128)` (sized
    for `2N2P` historical queues, avoiding unused large-`B` graphs).
  - Pure bucket lookup: smallest `(B_bucket, C_bucket)` covering `(b, max_c)`,
    falling back to Phase 1 eager when outside bounds, on CPU, or (for
    historical slots) when `history_capacity` exceeds `RolloutRuntime`'s
    internal graph-slot cap (default `8`, not a `TrainConfig` field).
- **Shared memory pool**: pass one `torch.cuda.graph_pool_handle()` to all
  captured graphs in `RolloutRuntime` so activation memory is bounded by a
  single peak bucket rather than scaling with `slots * buckets`.
- **Padding-row isolation**: zero `states[b:B_bucket]` and
  `candidates[b:B_bucket]` and set `mask[b:B_bucket, 0] = True` before replay
  (preventing `log_softmax` over all `-inf` rows from generating `NaN`), while
  running the guarded finiteness checks and `torch.multinomial` exclusively on
  `[:b, :max_c]` outside the graph for both Learner and Historical slots.
- **Capture mode & pointer stability**: allocate static graph I/O tensors
  outside `torch.inference_mode()` and capture under `torch.no_grad()` so
  `requires_grad=True` parameters on `Actor`/`Critic` never encounter
  `InferenceMode` tensor restrictions. `AdamW(foreach=False, fused=False)` and
  `param.copy_()` preserve parameter `data_ptr()` across iterations; assert
  pointer stability when binding slots.
- **Profiler capture strategy**: `HistoryPool` binds persistent slots lazily as
  active pool entries are populated (`len(pool) <= history_capacity`), and
  normal runs capture buckets lazily on first hit so short invocations only pay
  for encountered shapes. Right before entering any traced iteration
  (`measured.trace is not None`), call `RolloutRuntime.ensure_captured()`
  *outside* `measured.measure()` to pre-capture any uncaptured buckets in the
  fixed grid for the Learner and currently bound active historical slots (the
  active pool never grows mid-rollout). Because bucket selection is unchanged
  and only capture timing shifts, traced runs avoid CUPTI capture conflicts
  while remaining bit-exact identical to untraced runs.

### Phase 3: Fast-Forward Lockstep loop

[spec.md](spec.md) defines the observable `"fast_forward"` semantics. Inside
`execute_games`, factor out `_advance_fast_forward(game, ...)` to advance forced
and `NativeTeacher` decisions, reuse `_select_round` for the neural round, and
drop references to any `Env` that terminates during fast-forward before
refilling the freed concurrency slot.

---

## Remaining implementation-time tuning uncertainties

- **`C`-bucket granularity vs. cold-capture latency (Phase 2):** measure cold
  capture time and VRAM for 4 `C` buckets `(16, 32, 64, 128)` vs coarser 2–3
  `C` buckets (e.g. `(32, 128)`) on RTX 2070 before freezing the bucket table,
  especially for traced invocations that pre-capture the full grid.
- **Graph-slot cap (`history_capacity`):** confirm whether a default cap of `8`
  persistent graph slots leaves comfortable VRAM headroom alongside Optimize's
  `128 MiB` staging cap on 8 GB GPUs.
