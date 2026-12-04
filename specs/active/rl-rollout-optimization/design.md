# RL Rollout Optimization Directions

## Measurement baseline

Measurements use commit `1ded45e` (after CUDA Optimize staging) on Windows 11
with an RTX 2070, PyTorch `2.14.1+cu126`, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and
`torch.use_deterministic_algorithms(True)`. The workload matches RL Baseline v1
(`games_per_iteration=64`, `mode_weights=[50, 25, 25]`, `concurrent_games=32`,
`batch_size=64`, `history_capacity=4`, `teacher_cache_bytes=27787264`,
`device=cuda:0`, `run_seed=7`, `train_seed_start=5000000`).

Steady-state PPO iterations (`iteration 6–7`, full 4-snapshot opponent pool)
take **2.70–2.73 s/iteration**, of which **Rollout is 1.43–1.46 s (53%)** and
**History snapshot loading is 0.074–0.082 s (3%)**, while Optimize is 1.14 s
(42%).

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

Across the entire traced rollout (`3,114 ms` traced wall time), total CUDA
kernel execution time is only **139.9 ms across 38,262 kernels (4.5% GPU
active)**. Rollout is overwhelmingly **host-dispatch, CUDA-synchronization, and
small-batch bound**:

1. **3,279 `cudaStreamSynchronize` calls per iteration** across 381 selector
   batches (153 Learner + 228 Historical):
   - **1,449 `item()` / `is_nonzero` syncs**: `CandidatePolicy.score` checks
     `bool(mask.any(dim=1).all())` (381x), `masked_log_probs` repeats the same
     mask check (381x) and runs `_require_finite_valid` (381x),
     `legal_log_probs` checks finite log-probs (153x), and `Critic.forward`
     checks finite values (153x). Sum: `381*3 + 153*2 = 1,449`.
   - **687 D2H readback syncs**: 3 separate `.tolist()` calls per Learner batch
     (`153*3 = 459`) plus 1 per Historical batch (`228`).
   - **1,143 pageable H2D copies**: 3 per batch (`381*3`).
2. **Severe historical batch fragmentation**: 16 `2N2P` games split across 4
   historical snapshots at `concurrent_games=32` yield ~200–234 batches with
   mean batch size **1.5–1.8** (more than half are `bs=1`). Historical inference
   handles 6x fewer rows than the Learner yet spends almost as much wall time.
3. **Host Python/PyTorch dispatch overhead**: `_suit_rank_features` runs twice
   per Learner batch (once in Actor, once in Critic on identical `states`);
   `pad_decision_inputs` double-copies every NumPy array (`torch.tensor()` +
   `.copy_()`); `FrozenPolicy._select_indices` re-filters forced rows via
   `index_select` even though `execute_games` never passes forced decisions to
   selectors.

## Evaluated optimization directions

All prototypes below were measured on the same steady-state iteration 7
checkpoint (`run_seed=7`, 4 active historical policies, warm GPU and warm
`TeacherCache`, 3-trial median). Warm baseline rollout (`concurrent_games=32`)
is **1,100 ms** (cold/unwarmed iteration profile: ~1,450 ms).

| Direction | Rollout median | Speedup vs baseline | Parity / Semantics |
| --- | ---: | ---: | --- |
| 0. Baseline (`cg=32`) | 1,100 ms | 1.00x | Reference |
| 1. **Lean sync + pinned pad + shared features + fast Collector (`cg=32`)** | **719 ms** | **1.53x** | **Bit-exact** (`games`, `diag`, `rng`, `max_diff=0.0`) |
| 2a. Baseline + `cg=64` only | 1,087 ms | 1.01x | Different RNG batching order |
| 2b. Lean GPU + `cg=64` | 651 ms | 1.69x | Different RNG batching order |
| 3. Lean Learner (GPU) + Historical on CPU (1T), `cg=32` / `64` | 658 / 491 ms | 1.67x / 2.24x | Different CPU/GPU float rounding & RNG stream |
| 4a. **CUDA Graph (Learner + Hist, bucketed, `cg=32`)** | **358 ms** | **3.16x** | Same games/RNG on tested iter; `max_lp_diff=1.3e-5` from padded `B` |
| 4b. CUDA Graph (Learner + Hist, bucketed, `cg=64`) | 301 ms | 3.77x | Bucketed `B` rounding + `cg=64` batch order |
| 5. **FF-Lockstep scheduler** (fast-forward forced + Teacher) + Lean GPU (`cg=32` / `64`) | 606 / 549 ms | 1.82x / 2.00x | Different RNG batching order (same game rules) |
| 6. FF-Lockstep + Lean GPU + **Stacked 4-policy Hist** (`cg=64`) | 380 ms | 2.90x | Different batching + grouped-conv rounding |
| 7. **FF-Lockstep + CUDA Graph (`cg=32` / `64`)** | **298 / 251 ms** | **3.69x / 4.37x** | Bucketed `B` rounding + FF scheduling |
| 8. FF-Lockstep + CG(Learner) + Hist(CPU 1T) (`cg=64`) | 305 ms | 3.61x | Separate CPU/GPU RNG & rounding |

### Direction details

#### 1. Bit-exact Rollout fast path (1.53x, zero semantic change)

- **Reusable pinned-memory host padder + `non_blocking=True` H2D**: write
  `decision.state` and `decision.candidate_features` directly into preallocated
  pinned buffers via `.numpy()` views, removing `pad_decision_inputs`'s double
  copy (`~140 ms -> ~25 ms`) and pageable staging copies.
- **Coalesced `FiniteChecks` and single D2H readback**: validate non-empty masks
  on host during padding, share `_suit_rank_features(states)` between Actor and
  Critic (`planes_cl` computed once), compute `actor` and `critic` inside
  `torch.inference_mode()`, pack finite flags + indices into one small int64
  transfer and `(selected, values)` into one float32 transfer. Reduces syncs
  from 7+ per Learner batch to 2 (multinomial + readback) and eliminates
  `FrozenPolicy`'s redundant active-row `index_select` when all requests are
  eligible.
- **Fast `Collector.accept`**: replace generic `derive_target_kind` and
  `np.any(features[:, HU] == 1)` overhead with direct float32 slice checks
  (`~65 ms -> ~40 ms`, preserving all validation errors and read-only copies).

#### 2. In-memory historical snapshot cache (~60–75 ms/iteration saved outside Rollout)

`run.py` currently reloads, SHA-256 hashes, `torch.load`s, and deep-copies all 4
active historical snapshots from disk every iteration (`74–82 ms`), even though
at most 1 snapshot rotates in per iteration. Caching active immutable pool
entries in memory across iterations (verifying on resume and evicting when a
snapshot leaves `pool`) cuts `stage("history")` by ~75–100%.

#### 3. Persistent-slot CUDA Graphs (3.16x at `cg=32`, 3.77x at `cg=64`)

Because rollout spends 95.5% of wall time in Python/ATen/CUDA launch and sync
overhead rather than GPU math, capturing the `SuitRankResNet` forward pass in
bucketed `torch.cuda.CUDAGraph`s (e.g., `B in (8, 16, 32, 64)`,
`C in (16, 32, 64, 128)`, keeping `torch.multinomial` outside the graph on the
sliced `[:b, :max_c]` view) speeds up Actor+Critic from `3.00 ms` to `0.53 ms`
(5.7x) per batch and cuts full rollout from `1,100 ms` to `358 ms` at `cg=32`.

Key constraint and enabler:
- **Zero re-capture across iterations**: AdamW updates `Actor`/`Critic`
  parameters in-place at fixed GPU addresses. For historical opponents, keeping
  `history_capacity` persistent GPU model slots and updating evicted slots via
  in-place `param.copy_()` preserves all captured graph addresses across all 128
  iterations (verified `max_diff = 0.0` against eager after in-place weight
  mutation).
- **Numerical nuance**: padding batch dimension `b -> B_bucket` introduces up to
  `~1.3e-5` float32 GEMM rounding differences relative to unpadded eager shapes
  even under deterministic algorithms. If strict bit-exact replay against eager
  is required, either keep eager Lean sync or capture per-exact-`B` graphs for
  hot batch sizes.

#### 4. Fast-Forward Lockstep scheduling & Concurrency (`cg=64`)

Forced single-candidate decisions (~25% of all decisions) and native Teacher
queries (`~30 µs/query`) currently stall neural batching: in lockstep
`execute_games`, ~25% of running games sit on forced/Teacher turns every round.
Fast-forwarding forced and Teacher decisions immediately after each step until
every active game rests on a neural policy (or terminates), combined with
`concurrent_games=64`:
- Cuts Learner batches from `140` (`bs=15.6`) to `60` (`bs=36.9`),
- Cuts Historical batches from `184` (`bs=1.8`) to `160` (`bs=2.2`),
- Brings Lean GPU rollout to **549 ms (2.00x)** without CUDA Graphs, and
  **251 ms (4.37x)** with CUDA Graphs.

Contract note: `online/tests/test_execution.py` asserts exact round/refill
ordering for `execute_games`. Fast-forward scheduling should either be an opt-in
execution mode or an RL-local loop rather than silently altering the online
evaluator's default schedule.

#### 5. Historical opponent alternatives (CPU offload & Stacked 4-policy GPU)

- **CPU offload (`OMP_NUM_THREADS=1`)**: microbenchmarks show single-threaded
  CPU forward latency for `SuitRankResNet` is `0.67–1.06 ms` at `bs=1..4` vs
  `2.4–2.8 ms` on current GPU eager (`1.5–1.9 ms` on Lean GPU). Offloading
  historical policies to CPU drops `cg=64` Lean rollout to `491 ms` (2.24x)
  with very low complexity, though CUDA Graphs on GPU (`100 ms` total for Hist)
  ultimately beat CPU (`134–152 ms`).
- **Stacked 4-policy GPU forward** (`groups=K` `Conv2d` + `torch.bmm` linear
  layers): merges all active historical policies into 1 forward call per round
  (`160 -> 59` batches, `bs 2.2 -> 6.6`), cutting Lean GPU historical time in
  half (`291 ms -> 149 ms`, total rollout `380 ms`). Combining Stacked Hist with
  CUDA Graphs can reduce historical syncs even further (~59 replays vs ~160).

#### 6. Native Rust binding (`crates/python/src/env.rs`, `snapshot.rs`)

Currently only ~24 ms (~1.6% of baseline rollout), but rises to ~10% once neural
inference is reduced to ~200–250 ms:
- `Env::teacher_index` (`env.rs:223`) re-runs `encode(&decision)` even though
  `pending.candidate_actions` is already cached on `PendingDecision`.
- `PendingDecision` retains unused `Vec<f32>` buffers after `to_python` copies
  them into NumPy arrays, and `Env::step` encodes full 1013-float states even
  for forced (`count == 1`) and Teacher turns that RL discards.
- Note: `online/tests/test_environment.py` requires `Decision.state` and
  `Decision.candidate_features` to remain `WRITEABLE` and `OWNDATA`, so
  zero-copy read-only views from Rust would break that public contract.

## Negative findings (do not prioritize)

1. **Packed valid-candidate scoring (`packed=True`) during Rollout**: despite
   49–54% candidate padding waste, packed scoring is **23% slower** for Learner
   rollout (`406 ms` vs `330 ms` for `N` at `cg=32`; total `807 ms` vs `719 ms`).
   At rollout batch sizes (`bs=15..32`), host index construction plus extra GPU
   `div`/`index_select`/`index_copy_` launches outweigh saved scorer FLOPs.
2. **Naive largest-queue ("policy-greedy") scheduling**: always dispatching the
   single largest policy queue performed **worse** than FF-Lockstep (`724 ms` vs
   `487 ms` on Lean GPU at `cg=32`) because `N` stayed the largest queue while
   shrinking (`bs=10..4`) instead of letting `P*` unblock parked `2N2P` games,
   increasing `N` batches from `87` to `193`.
3. **`torch.compile` on Windows**: fails on this environment due to missing
   Triton (`TritonMissing`), making CUDA Graphs the portable Windows/Linux path.
4. **FP16 autocast during Rollout**: total GPU kernel time is only 140 ms (4.5%
   of rollout) and kernels are launch/latency-bound rather than FLOP-bound;
   autocast adds dispatch overhead and breaks FP32 log-prob parity with Optimize.

## Recommended implementation roadmap

1. **Phase 1 — Bit-exact fast path + History cache** (lowest risk, zero
   algorithm/RNG change, ~1.53x rollout speedup + ~75 ms/iter history load
   savings, ~20–25% end-to-end iteration reduction):
   - Pinned host padding, shared `_suit_rank_features`, coalesced `FiniteChecks`
     and D2H readback in `LearnerSelector` and historical sampling,
     `torch.inference_mode()`, faster `Collector.accept`, and in-memory active
     snapshot caching in `run.py`.
   - Gate with the same strict bit-exact paired A/B protocol used in
     `specs/archive/rl-optimize-staging/verification.md`.
2. **Phase 2 — Persistent-slot CUDA Graphs** (3.1–3.8x rollout speedup,
   ~38–42% end-to-end iteration reduction, keeps existing scheduler):
   - Persistent GPU model slots updated via in-place `copy_()` so graphs are
     captured once per run and reused across iterations.
   - Verify whether bucketed `B` rounding (`~1.3e-5`) is acceptable for RL
     determinism or whether exact-`B` caching for hot sizes is preferred.
3. **Phase 3 — Fast-forward scheduling + `concurrent_games=64`** (up to 4.4x
   rollout speedup, bringing steady-state rollout to ~250 ms and total
   iteration time from ~2.75 s down to ~1.45 s):
   - Add an opt-in fast-forward scheduler (forced + Teacher) and raise default
     RL `concurrent_games` (e.g., matching `games_per_iteration=64` as online
     eval already does), validating recovery replay and learning stability.
