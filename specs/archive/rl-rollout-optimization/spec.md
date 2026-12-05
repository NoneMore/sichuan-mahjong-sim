# RL Rollout Optimization — Specification

[design.md](design.md) records the measurement baseline, evaluated alternatives,
internal architecture, and negative findings. This specification defines the
intended observable behavior, boundaries, compatibility contracts, and
acceptance gates for the three implementation phases.

## Scope and non-goals

### In scope

1. **Phase 1 — Bit-exact Rollout fast path & invocation History cache:**
   eliminate redundant host copies, CUDA synchronizations, duplicate feature
   preprocessing, and per-iteration disk reloads of active historical snapshots
   without changing numerical results, RNG streams, or training trajectories.
2. **Phase 2 — Persistent-slot bucketed CUDA Graphs:** accelerate CUDA rollout
   inference for the Learner (Actor + Critic) and active historical opponent
   slots using bucketed CUDA Graphs with in-place weight updates and clean eager
   fallback.
3. **Phase 3 — Fast-Forward Lockstep scheduling & `concurrent_games=64`:**
   add an opt-in `"fast_forward"` schedule to `mahjong_eval.execution.execute_games`,
   expose it as a configurable `TrainConfig.rollout_schedule` setting enabled by
   default, and raise `TrainConfig.concurrent_games`'s default from `6` to `64`.

### Non-goals

- **No Rust/PyO3 changes:** `crates/python` (`Env`, `TeacherCache`,
  `PendingDecision`), Rust `Game`, Encoding v1, and prebuilt wheels remain
  unchanged in this Change.
- **No PPO algorithm or Optimize changes:** `rl/mahjong_rl/training.py`,
  `_optimize_batches.py`, PPO loss/GAE math, checkpoint v3 format, and
  `rl_last.pt` `SCHEMA_VERSION` (`1`) / `COMMIT_FIELDS` remain unchanged.
- **No CPU offload for historical opponents and no FP16 autocast during
  rollout:** both are rejected in [design.md](design.md).
- **No breaking change to `mahjong-eval compare` or `FrozenPolicy`:** online
  comparison defaults, records, and `FrozenPolicy`'s immutable contract remain
  preserved.

---

## Contracts by phase

### 1. Phase 1 — Bit-exact Rollout fast path & invocation History cache

#### Inference and collection behavior

- **Bit-exact baseline equivalence:** on the same device, seeds, configuration,
  and deterministic runtime settings, Phase 1 produces bit-exact identical
  sampled actions, recorded `Behavior` values (`log_prob`, `value`), game
  records, iteration diagnostics, updated Actor/Critic/optimizer states, and
  RNG states as `main` baseline `c070b5b` (bit-exact with `1ded45e`).
- **Public package boundaries preserved:**
  - Public `mahjong_bc.policy` entry points (`CandidatePolicy.score`,
    `CandidatePolicy.forward`, `masked_log_probs`, `greedy_indices`,
    `sample_indices`) retain their existing input and finiteness validation.
  - `mahjong_eval.inference.FrozenPolicy` and `SamplingSelector` remain
    immutable and unchanged in this Change.
  - Direct construction and invocation of `LearnerSelector` (outside
    `_run_iterations`) continues to work on CPU and CUDA.
- **Error precedence and `Collector.accept` contract:**
  - Non-finite valid Actor logits, non-finite Critic values, and non-finite
    valid Historical opponent logits must raise `ValueError` before returning
    choices (never failing inside `torch.multinomial` with a raw `RuntimeError`
    or CUDA device-side assert). When both Actor and Critic are non-finite on
    the same batch, the Actor error takes precedence (matching existing
    `"candidate logits"` / `"Critic values"` error contracts).
  - `Collector.accept` preserves every existing shape, stage, dtype, finiteness,
    metadata-alignment, one-hot action-kind, and Hu-opportunity/decline check,
    and continues storing copied read-only NumPy arrays (`WRITEABLE == False`).

#### Invocation-scoped History cache

- **Authoritative source of truth:** `snapshots/*.pt` on disk and the SHA-256
  hashes in `rl_last.pt["pool"]` remain authoritative across invocations.
- **Startup verification:** `resume()` continues verifying every active pool
  snapshot's file contents, SHA-256, checkpoint format, model config, and
  metadata before collection starts. Tampered or missing snapshots on disk fail
  `resume()` before any game executes.
- **In-invocation reuse and eviction:** within a single `train()` or `resume()`
  invocation, verified active pool snapshots are reused in memory across
  iterations without reloading from disk. When a new snapshot is published,
  `publish_snapshot()` writes the snapshot file atomically on disk as before
  (checking byte equality if it already exists), then the in-memory cache
  adopts the published weights and evicts any snapshot leaving `pool`.
- **Transient lifetime:** the cache is never persisted to `rl_last.pt`. Any
  exception or interruption before `write_commit()` discards the in-memory cache;
  a subsequent `resume()` re-validates all active snapshots from disk.

### 2. Phase 2 — Persistent-slot bucketed CUDA Graphs

#### Numerical and replay invariants

- **Fixed-input numerical parity vs. eager:** on identical CUDA inputs and
  weights, bucketed CUDA Graph outputs (`legal_log_probs` at valid candidate
  positions and Critic values) match **padded eager** on the same bucket shape
  bit-for-bit (`max_abs_diff == 0`), and agree with unpadded Phase 1 eager
  within `max_abs_diff <= 1e-4` (reflecting shape-dependent FP32 GEMM reduction
  order from padding to `(B_bucket, C_bucket)`).
- **Deterministic bucket selection:** mapping an eligible batch shape
  `(b, max_c)` to a captured bucket `(B_bucket, C_bucket)` is a pure
  deterministic function of `(b, max_c)` and the fixed bucket grid; it never
  depends on wall-clock timing, allocation history, or previous batches.
- **No RNG inside captured graphs:** stochastic sampling (`torch.multinomial`
  with `streams.sample`) executes outside the captured graph on the valid slice
  `[:b, :max_c]`, preserving exact `Streams` state semantics.
- **Immediate visibility of weight updates:** `Actor`/`Critic` updates during
  `optimize()` and newly added or evicted historical pool snapshots take effect
  immediately on the next rollout without stale weights or graph re-capture.
- **Self-consistent recovery and profiling replay (mandatory):**
  - `train(N)` matches `train(k) + resume(N - k)` bit-for-bit across models,
    optimizers, RNG, games, and diagnostics.
  - Runs with `--profile-out` (with or without `--profile-trace`) match
    unprofiled runs bit-for-bit.
  - No CUDA Graph capture occurs inside an active
    `torch.profiler.profile(CUDA)` context.

#### Safety, masking, and fallback boundaries

- **Valid-slice finiteness and padding isolation:** for both Learner and
  Historical slots, padded batch rows `[b:B_bucket]` and padded candidate
  columns `[max_c:C_bucket]` must neither trigger spurious `NaN`s (e.g.,
  all-`False` mask rows in `log_softmax`) nor suppress real non-finite errors in
  valid rows `[:b, :max_c]`. Valid-slice non-finite logits or Critic values must
  still raise `ValueError` before sampling fails, with Actor-before-Critic
  precedence preserved on the Learner path.
- **Eager fallback:** rollout transparently falls back to the Phase 1 lean eager
  path without error whenever any of the following holds:
  - `device.type != "cuda"` (entire rollout; covers all CPU runs and CPU CI),
  - `b > max_B` or `max_c > max_C` for the active bucket grid (per batch), or
  - `config.history_capacity` exceeds `RolloutRuntime`'s internal graph-slot cap
    (not a `TrainConfig` field; historical slots fall back to eager while the
    Learner remains graph-eligible).

### 3. Phase 3 — Fast-Forward Lockstep scheduling & `concurrent_games=64`

#### Public `execute_games` scheduling contract (`mahjong_eval.execution`)

- **API and default:** `execute_games(...)` adds keyword argument
  `schedule: Literal["lockstep", "fast_forward"] = "lockstep"`.
  - `"lockstep"` preserves exact existing round/chunk/refill/callback ordering.
  - Any value other than `"lockstep"` or `"fast_forward"` (including non-`str`
    values) raises `ExecutionError` during input validation before any `Env`
    handle is created.
- **Observable `"fast_forward"` behavior:**
  - **Refill and fast-forward:** while `len(running) < concurrent_games` and
    unstarted games remain in `plan`, start the next game in plan order and
    immediately fast-forward it.
  - **Fast-forward rule for one game:** while the game is not terminal and
    either `candidate_count == 1` (forced) or its pending seat policy is a
    `NativeTeacher`:
    1. Enforce `decision_limit` identically to `"lockstep"`.
    2. Select index `0` (forced, no selector/teacher call, no RNG draw) or query
       `Env.teacher_index` with the run's shared `TeacherCache`.
    3. Call `env.step`, then fire `on_decision` after acceptance.
    4. If the step returns a terminal outcome, validate settlement, fire
       `on_terminal`, record the `GameResult`, release the `Env`, and stop
       fast-forwarding that game (freeing its concurrency slot for immediate
       refill before the next neural round).
  - **All-forced / all-Teacher edge case:** if every game in a plan consists
    solely of `NativeTeacher` and/or forced decisions, `"fast_forward"` runs all
    games to validated completion with zero ordinary selector calls and returns
    all `GameResult`s in plan order.
  - **Neural round:** once refill and fast-forward stabilize, every game in
    `running` rests on a non-forced decision belonging to an ordinary `Selector`.
    1. Enforce `decision_limit` on every game in `running` before calling any
       selector (identical to `"lockstep"`).
    2. Group and chunk ordinary selector requests in `"lockstep"` order
       (first-seen policy order in `running`, chunked by `batch_size`) and
       validate all neural selections for the round before stepping any game
       (preserving round prevalidation).
    3. Step all games in `running` order, firing `on_decision` (and
       `on_terminal` + releasing `Env` on terminal) for every game in the round
       first, **then** fast-forward all surviving games in `running` order
       before the next refill.
  - **Determinism, diagnostics, traces, and errors:** execution order is
    deterministic for fixed `plan`, policies, and `concurrent_games`.
    `ExecutionResult.games` is returned in plan order. `ExecutionDiagnostics`
    (`env_resets`, `env_steps`, `teacher_queries`, `selector_rows`,
    `selector_batches`) and `DecisionTrace` remain exact. Any failure during
    fast-forward, selection, stepping, or callbacks raises contextual
    `ExecutionError` immediately with no synthetic terminal or retry (already
    accepted steps and callback side effects remain in effect).

#### `TrainConfig`, recovery, and documentation (`mahjong_rl`)

- **`TrainConfig.rollout_schedule`:** new field accepting `"fast_forward"` or
  `"lockstep"`, defaulting to `"fast_forward"`. Non-string or unsupported values
  raise `ValueError`. Passed to `execute_games(..., schedule=config.rollout_schedule)`.
- **`TrainConfig.concurrent_games`:** default raised from `6` to `64`.
- **Recovery pinning:** `TrainConfig.to_dict()` includes `rollout_schedule` and
  `concurrent_games`. `rl_last.pt` `SCHEMA_VERSION` stays `1` and `COMMIT_FIELDS`
  stays unchanged; `validate_commit` requires the resolved configuration to
  match `commit["config"]`, pinning `rollout_schedule` across `resume`.
  `compatibility.source` continues rejecting cross-revision resumes.
- **Documentation updates:** update [rl/README.md](../../../rl/README.md),
  [online/README.md](../../../online/README.md), and
  [docs/architecture/neural.md](../../../docs/architecture/neural.md) when the
  corresponding phase lands.

---

## Acceptance criteria

### Mandatory automated tests (CPU-capable CI + conditional CUDA)

- **Phase 1:**
  - Existing `python`, `online`, and `rl` test suites pass on CPU and CUDA.
  - Unit tests verify: Actor-before-Critic non-finite error precedence,
    historical opponent non-finite valid-logit rejection, `Collector.accept`
    validation and read-only array preservation, standalone `LearnerSelector`
    compatibility, `resume()` disk snapshot-tampering rejection before
    collection, in-invocation History cache reuse (no reload on unchanged pool
    entries) and eviction on pool rotation, and cache discard on uncommitted
    failure.
- **Phase 2:**
  - CUDA tests verify: bit-exact Graph parity vs padded eager and unpadded
    eager log-prob / Critic value parity (`max_abs_diff <= 1e-4`), immediate
    reflection of `Actor`/`Critic` updates
    and newly added/evicted historical slot updates, valid-slice non-finite
    detection for both Learner and Historical slots (no spurious `NaN` from
    padding rows; real `NaN` in valid rows raises `ValueError` with
    Actor-before-Critic order before sampling fails), eager fallback
    (`device="cpu"`, `b > max_B`, `max_c > max_C`, `history_capacity > cap`),
    and bit-exact self-replay across `train`/`resume` interruption and
    `--profile-trace`.
- **Phase 3:**
  - `online` tests verify: `"lockstep"` remains unchanged, invalid `schedule`
    fails before `Env` creation, `"fast_forward"` covers initial refill +
    fast-forward, mid-fast-forward termination and immediate refill, all-Teacher
    / all-forced plans, `decision_limit` enforcement both during fast-forward
    and before neural rounds, two-pass callback ordering, neural round
    grouping/chunking/prevalidation, error context, `DecisionTrace`, and exact
    `ExecutionDiagnostics`.
  - `rl` tests verify: `TrainConfig` defaults (`rollout_schedule="fast_forward"`,
    `concurrent_games=64`), validation of invalid `rollout_schedule`, recovery
    pinning across `resume`, and bit-exact self-replay under both schedules.

### Performance and parity gates (RTX 2070, RL Baseline v1 workload)

Use the fixed measurement environment from [design.md](design.md)
(`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
`torch.use_deterministic_algorithms(True)`, 64-game PPO config, seeds
`(7, 5000000)` and `(17, 5100000)`). Apply the alternating paired B/C protocol
and B/B drift calibration from
[rl-optimize-staging verification](../rl-optimize-staging/verification.md),
but anchor all timing runs to a **steady-state full-pool checkpoint** per seed
(2 warmup + 4 PPO iterations already committed, full 4-snapshot active pool,
resuming at iteration 7 in fresh serial processes without a profiler, with CUDA
synchronized at timing boundaries; use separate stage profiles for attribution):

| Phase | Parity / Quality Gate | Performance Gate |
| --- | --- | --- |
| **Phase 1** | **Bit-exact** vs `main` (`c070b5b`) on games, diagnostics, models, optimizers, and RNG (ignoring snapshot/run byte identity). | Time 2 steady-state PPO iterations together: 3/3 alternating B/C pairs improve per seed with median reduction exceeding B/B drift; steady-state `stage("history")` drops by ≥75%. |
| **Phase 2** | **Bit-exact self-replay** across interrupt/resume and `--profile-trace`; fixed-input Graph outputs match padded eager bit-for-bit (`0.0`) and stay within `<= 1e-4` of unpadded Phase 1 eager. | Run 1 untimed warmup/capture iteration on resume, then time the next 2 steady-state PPO iterations: 3/3 alternating pairs improve per seed over Phase 1. Separately record first-iteration cold-capture latency and peak CUDA VRAM delta (with shared graph pool). |
| **Phase 3** | **Bit-exact self-replay**; 2-seed PPO diagnostic sanity check (KL, entropy, explained variance, return curve show no pathology vs Phase 2). | Using the same 1-warmup + 2-timed steady-state PPO protocol, 3/3 alternating pairs improve per seed over Phase 2 and over `c070b5b` (exceeding B/B drift), and unprofiled steady-state Rollout reaches `<= 300 ms`. |
