# RL self-play foundation on Encoding v1 — Tasks

[spec.md](spec.md) owns acceptance; [design.md](design.md) owns architecture. Use the documented public interfaces delivered by the online evaluation refactor (PR #46), not archived Change internals.

## M0 — Foundation and interoperability

- [ ] **M0.1 · Package and initialization.** Add independent `rl/`, validated resolved config and bounded defaults (including effective optimizer settings and gradient clipping); load and hash the same compatible BC bytes, initialize independent Actor/Critic/reference, Actor/Critic optimizers, explicit RNGs and a separate frozen P0 model. Test topology/configuration, tensor/storage independence, freezing and invalid inputs.
- [ ] **M0.2 · Interoperability preflight.** Exercise the documented execution API and ordinary v3 policy writer from loaded BC weights; verify FrozenPolicy round-trip. No changes to BC/eval contracts. **Depends: M0.1.**

## M1 — Rollout and targets

- [ ] **M1.1 · Learner selector and 2N2T slice.** Implement no-gradient T=1 masked selection with detached old log probability/value/collection-version metadata; use `execute_games`, `NativeTeacher`, accepted and terminal callbacks to complete a seeded game. Test metadata/index alignment, learner routing, finite logits/values and failure propagation. **Depends: M0.1.**
- [ ] **M1.2 · Trajectories and targets.** Retain full owned state/canonical candidate features in order, reconstruct padding masks, count forced/opponent decisions, finalize rewards only after complete Terminal and reject incomplete or all-empty rollouts. Implement fixed per-seat GAE, MC and lambda-return targets and rollout-wide Actor advantage normalization. Test early Hu/refunds, empty seats, forced exclusion, distinct features with identical masks, numeric targets, singleton/constant normalization and seat/game isolation. **Depends: M1.1.**
- [ ] **M1.3 · Mixed plans and history.** Add native train split cursor with explicit exhaustion, run-unique replay-stable game IDs, configurable 4N/2N2P/2N2T allocation and fixed plan order, cyclic pairs and mode/step counts; register the frozen P0 in the logical pool; implement bounded history membership, logical snapshot identities, uniform insertion-order snapshot sampling and frozen opponent routing. Test rounding, split separation/exhaustion, replay, seat balance, same snapshot per game and eviction. Durable history publication belongs to M2.1. **Depends: M1.1.**

## M2 — Iteration lifecycle and recovery

- [ ] **M2.1 · Transaction and durable artifacts.** Establish the common iteration transaction before integrating training updates. **Depends: M1.2, M1.3.**
  - Transaction state: initial and completed-iteration recovery schema, counters/collection version, config, identities, cursors, optimizers, independent embedded reference, used RNG state and authoritative diagnostics/game records.
  - Durable publication: immutable v3 artifacts including P0, separate logical identity and byte hash, publication interval keyed to completed PPO count, artifact-before-state commit, bounded active pool and retention per spec.
  - Restore and verify: same-bytes loading, compatibility, finite-state and integrity checks before collection; restore RNG/cursors. With controlled iteration fixtures test initial commit, publication interval/ordering, failure/orphans, missing/corrupt artifacts, incompatible source/runtime and nonfinite state rejection, recovery without input path, per-game record retention and commit-only seed/counter advancement.
- [ ] **M2.2 · Budget extension and invocation controls.** Implement the explicit atomic extension of total PPO iterations, including after exhaustion, and invocation-only limits. Test rejection of decreases/other config changes, no warmup reentry, unchanged optimizer/pool/cursors/RNG, and budget history persistence. **Depends: M2.1.**

## M3 — Training and entry points

- [ ] **M3.1 · Critic warmup.** Fit independent Critic on complete mixed rollouts with MC/Huber targets and frozen Actor through the common transaction. Implement shared epoch/minibatch settings, bounded warmup transition, gradient clipping/finite checks and post-update EV reporting (zero variance undefined); test no Actor changes or cross-model gradients and collection-version advancement during warmup. **Depends: M2.2.**
- [ ] **M3.2 · PPO updates.** Use fixed collection identity, GAE/lambda targets and rollout-normalized advantages; shuffle eligible rows and apply spec-defined PPO/KL/entropy and Huber losses with separate optimizers. Commit via the common transaction, including scheduled snapshot publication. Test old/new log-prob parity, stale/mixed version rejection, padding, objective/gradient correctness, fixed data, short minibatches, finite optimizer state and reference/opponent isolation including P0 eviction. Emit training and post-update diagnostics. With real optimizer updates, inject pre-commit failure and verify deterministic CPU uninterrupted/resumed/extended training equivalence per spec, including artifact integrity and committed record retention. **Depends: M3.1.**
- [ ] **M3.3 · Train/resume/export interface.** Expose documented train/resume/export entry points, existing invocation-limit and budget-extension controls, resolved config and committed diagnostics/game records; export only committed Actor weights via ordinary v3 `policy` writer. Test identity, tensor/greedy action parity, role/training fields and rejection of non-recovery input for resume. **Depends: M3.2.**

## M4 — Integration and handoff

- [ ] **M4.1 · End-to-end smoke and contracts.** Run the spec acceptance chain on CPU with real Env and a small suit-rank-resnet fixture: all three modes, warmup, completion of the initial PPO budget, snapshot/commit, resume with exhausted-budget extension and further PPO, export/FrozenPolicy and complete official six-placement compare on one validation seed. Verify finite updates, frozen warmup Actor, committed counts/game records and actual policy provenance. Run focused RL tests and relevant existing BC/online/Rust checks; no strength gate. **Depends: M3.3, M0.2.**
- [ ] **M4.2 · CI and documentation.** Include focused/native RL tests in existing Python CPU CI (native smoke after online wheel installation); document install, config, train/resume/export, budget extension, recovery and diagnostics in the owning package guide and update architecture/data contracts. Record smoke evidence and any limitations, run documentation checks and archive per governance. **Depends: M4.1.**
