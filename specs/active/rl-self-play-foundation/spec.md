# RL self-play foundation on Encoding v1 — Specification

[design.md](design.md) records design choices; [tasks.md](tasks.md) defines implementation slices. This Change delivers training infrastructure, not a strategy-strength experiment.

## Scope

- Add independent `rl/` (`mahjong-rl`) depending on `mahjong-bc` and `mahjong-eval`, without reverse dependencies. The online evaluation refactor (PR #46, merged into `main` as `a10b5b2`) is the prerequisite: use its documented `mahjong_eval.execution` and `inference` APIs, not a second game execution loop.
- Preserve Rust Game, Encoding v1 (1013 state / 39 candidate features), PyO3 Env, prepared BC data, BC model/checkpoint/recovery contracts and the existing compare protocol. Exclude DAgger, Encoding v2, inference search and asynchronous actor-learner training.
- Provide complete-game mixed self-play, independent Critic warmup, PPO fine-tuning, a bounded historical opponent pool, iteration-boundary recovery and ordinary v3 policy exports. No pilot, formal training runs, validation selection, strength/safety thresholds or statistical acceptance experiment is required.

## Initialization and configuration

Accept a caller-supplied compatible BC `best` or `policy` checkpoint with the `suit-rank-resnet` CandidatePolicy topology; derive its dimensions and activation from the loaded model configuration. Hash and load the same input bytes; record their SHA-256, model/encoding configuration and run identity. Initialize Actor from those weights, Critic from an independent copy of the Actor state encoder plus a scalar head, a permanently frozen BC reference and a frozen historical policy P0. Actor, Critic, reference and opponents must not share mutable parameter storage. Only Actor and Critic have optimizers.

Expose validated configuration for the run seed, train seed start, games per iteration, game mix, concurrency, batch and decision limits, teacher cache, device, warmup/PPO budgets, optimizer learning rates/settings and max gradient norms, shared warmup/PPO epochs/minibatch size, GAE lambda, clip epsilon, KL/entropy coefficients, Huber delta and history capacity/publication interval. Use the defaults in [design.md](design.md#configuration-defaults); resolve and record all effective optimizer settings.

Reject invalid, nonfinite or incompatible configuration before collection. Games per iteration, concurrency, batch/decision limits, iteration budgets, epochs, minibatch size, history capacity and publication interval are positive integers within supported ranges; train seed start is u64. Mode weights are nonnegative with positive total; cache budget is a nonnegative integer. Require lambda in [0,1], epsilon in (0,1), positive learning rates, Huber delta and max gradient norms, nonnegative KL/entropy coefficients and valid AdamW settings. The resolved training protocol is immutable on resume except for the [PPO budget extension](#budget-extension).

## Rollout collection

### Plans and opponents

Use the native `seed_split()` contract (`seed-sha256-80-10-10-v1`). Consume distinct train seeds in increasing order from a configured u64 cursor, skipping non-train seeds; represent exhaustion explicitly (including after consuming the maximum u64 seed) and fail rather than wrap if another seed is required. No validation/test games enter training. Game IDs uniquely identify each planned game within the run, including across resume, and are stable under replay. Record seed, game mode, four-seat assignment and policy identity. The cursor advances durably only with committed iterations.

Support these modes, where N is the current learner, P an immutable historical Actor and T the native teacher:

| Mode | Learner seats | Opponents |
| --- | --- | --- |
| 4N | All four | None |
| 2N2P | Two | One sampled historical snapshot shared by both remaining seats |
| 2N2T | Two | Native teacher in both remaining seats |

Allocate complete games using configured weights, largest-remainder rounding with ties in the listed mode order (use exact arithmetic on the resolved numeric weights). Construct the plan in that mode order, assigning seeds in increasing order. Cycle through the six lexicographically ordered unordered learner seat pairs separately for each 2N mode across iterations; persist placement cursors. Use the recorded pool and caller-owned RNG to sample one snapshot uniformly per 2N2P game. Initialize P0 before the first collection. History and learner sampling use T=1; the native teacher retains its own selection semantics. Record actual game counts and eligible learner-step counts by mode, including zero counts. Pool membership and all behavior weights stay fixed throughout collection. Do not apply extra sample weights by game, seat or mode; this is parameter-sharing independent PPO, not a joint four-seat return objective.

### Accepted trajectories and rewards

Use `execute_games` with a finite plan, ordinary learner selector, `NativeTeacher` and frozen `SamplingSelector` opponents. The learner selector runs without gradients and returns a local canonical index and detached metadata containing old masked log probability, old Critic value and collection version. Collect only accepted learner decisions via `on_decision`; use `on_terminal` to finish the corresponding game. Retain ordered `(game_id, seat)` eligible trajectories with the owned pre-action player-visible state and all canonical legal candidate features in original order, index, stage and metadata. Retain snapshots without mutation; reconstruct padding and its mask at minibatch collation. Validate shape, alignment, index range and finite eligible values. No hidden opponent information or policy state may enter model inputs.

Forced decisions execute index zero and contribute to counters, not samples, targets, KL or entropy. Opponent decisions are not learner samples. An empty seat trajectory contributes no loss. Only a complete validated Terminal supplies rewards; early Hu is not a seat-terminal event. Assign `scores[seat]/16` to that seat's last eligible step, zero to all preceding eligible steps. Discard the whole uncommitted rollout if execution or any callback fails; terminate the invocation and do not optimize partial games or a partial plan. A completed rollout with no eligible learner steps fails before optimization or commit.

## Training

### Returns and warmup

Use per-seat eligible decision sequences, gamma = 1 and terminal bootstrap zero. Let `r_t`, `v_t` be the recorded reward and old value; `v_L = 0` at the end of a trajectory of length L. Compute backwards:

```text
delta_t = r_t + v_(t+1) - v_t
A_t = delta_t + lambda * A_(t+1), A_L = 0
R_t = A_t + v_t
MC_t = sum(r_j for j >= t)
```

Never mix seats/games or insert forced/opponent steps into the recursion. During warmup collect with the frozen initial Actor under the configured game mix and fit only Critic using Huber loss against MC targets, using the shared epoch/minibatch settings and visiting every eligible row once per shuffled epoch. After the configured number of committed warmup iterations, begin PPO; no EV threshold or other performance gate applies. Record finite losses and the diagnostics below.

### PPO iteration

Collect with fixed Actor, Critic and opponent pool before any optimizer step. Assign a run-scoped collection version equal to the next committed iteration ordinal (one-based, including warmup); it identifies the fixed collection context, not merely the Actor weights. Reject stale or mixed-version samples outside that rollout. A failed uncommitted iteration reuses its ordinal only after discarding all transient data and restoring the previous commit. Compute GAE advantages and lambda-return Critic targets once from recorded old values; keep those targets, old log probabilities and rollout data unchanged across all PPO epochs. Use each eligible sample once per shuffled epoch, retaining the final short minibatch.

Recompute Actor probabilities with the same T=1 legal-mask distribution used for rollout. Normalize advantages once over all eligible learner rows in the complete rollout using population standard deviation `(A - mean(A))/(std(A) + 1e-8)`. Keep normalized advantages fixed for every PPO epoch; constant or singleton rollouts have zero normalized advantages. Normalize for Actor only, not Critic targets. Actor and Critic updates (including warmup) use the mean loss over the actual eligible rows in each minibatch, including the final short minibatch. The Actor minimizes the mean of:

```text
ratio = exp(new_log_prob - old_log_prob)
L_actor = -min(ratio * normalized_A,
               clip(ratio, 1-epsilon, 1+epsilon) * normalized_A)
          + kl_coef * KL(actor || reference) - entropy_coef * H(actor)
```

KL and entropy use the full legal distribution for each row; padded entries have zero probability and contribute nothing, including when their masked log probability is negative infinity. Critic minimizes mean Huber loss against fixed `R_t` (MC during warmup), with configured scaled-score delta. No gradients flow into reference, historical opponents, rollout metadata or the other model's parameters. Reject nonfinite valid logits, probabilities/selected log probabilities, values, targets, ratios, loss, gradients, gradient norms, updated parameters or floating optimizer state instead of committing a damaged iteration. Clip each model’s gradient norm separately to its configured positive finite maximum before stepping; record pre-clipping norms. Optimizer updates use separate optimizers; do not perform Actor updates during warmup.

Record per-iteration phase/collection version, complete games and eligible/forced learner counts by mode, losses, EV, reference KL, entropy, clipping fraction, old/new policy divergence and gradient norms where applicable. Aggregate training losses by eligible row occurrences across minibatches/epochs; retain pre-clipping gradient norms in optimizer-step order for each model.

After updates, evaluate `EV = 1 - Var(MC - V_updated)/Var(MC)` against fixed MC returns (undefined for zero return variance). Compute reference KL, entropy, clipping fraction (`abs(ratio - 1) > epsilon`) and sampled approximate old/new KL (`mean(expm1(x) - x)`, where `x = new_log_prob - old_log_prob`) over the entire fixed rollout with the final Actor, without gradients or sampling. PPO-specific metrics may be null during warmup. Count learner stages and selected action kinds separately for eligible and forced decisions; count Hu opportunities only at eligible learner decisions with a legal Hu candidate (Encoding v1 kind index 7), and declines when the selected candidate is not Hu. Count wall-exhausted games; rates with zero denominator are undefined.

## Persistence and recovery

### Historical pool and iteration commit

Publish P0 and an initial committed `rl_last.pt` before collection. After each configured number of completed PPO iterations publish a frozen snapshot of the updated Actor as an ordinary v3 `policy`. Snapshots are immutable. Their logical identity is `(run_id, publication_index)` (P0 has index zero); record a separate SHA-256 of the exact artifact bytes for integrity. The bounded active pool retains the newest entries in insertion order (P0 may be evicted); sample in that order, independent of file hashes. Record the chosen opponent logical identity and artifact hash in each rollout plan. Do not automatically delete committed snapshot files, including evicted ones; automatic garbage collection is out of scope. Orphan files may remain on disk and are never active merely because they exist.

Use a versioned, RL-private `rl_last.pt` that is never a BC checkpoint. Atomically publish it at initial and completed iteration boundaries (and for explicit budget extensions), capturing Actor/Critic/reference state (reference independent of P0 and the original input path), both optimizers, phase and iteration counters, collection version, seed and placement cursors, resolved configuration, initial checkpoint identity, pool manifest/hashes and all RNG states used by collection and optimization. Record imported RL/BC/eval source identities, native compiled source, dependency versions, resolved device and deterministic runtime settings.

The committed recovery state is authoritative for iteration diagnostics and ordered lightweight per-game records: iteration/phase/collection version, game ID, seed (16 lowercase hexadecimal digits), mode, four seat policy identities, opponent snapshot identity/hash if applicable, terminal scores/end reason and non-forced/forced decision counts for all four seats. Learner membership follows the seat assignment. Retain records across eviction and resume; no full trajectories or rollout tensors are persisted. Derived reports must be reproducible from committed state. Interrupted iterations do not count as completed.

Write snapshots before any committed state references them; reuse the existing atomic checkpoint writer (same-directory temporary file, flush/fsync, atomic replacement and best-effort directory sync). Do not overwrite committed snapshot bytes. The run directory has a single writer; concurrent writers are unsupported. The guarantee covers process interruption on a supported local filesystem, not arbitrary power loss or filesystem failure.

Before collection, resume validates schema, resolved configuration, finite model/optimizer state and active artifact integrity. Require matching imported source content identities (RL/BC/eval and native compiled source), dependency versions, resolved device and deterministic runtime settings; reject missing or incompatible required identities. Source paths and Git metadata alone are provenance, not compatibility keys. For every verified opponent artifact, hash the same bytes that are loaded; reject missing or corrupt active artifacts. Use safe tensor/primitive-only loading (`weights_only=True`). Restore all used RNG and cursor state after reconstruction and before collecting.

Any pre-commit failure (including after partial optimization or failed publication) terminates the invocation; no in-memory retry or rollback is required. Resume from the authoritative last commit without skipping or double-counting committed seeds. No in-progress Env, rollout or half-updated optimizer state is saved.

Under deterministic CPU test conditions, fixed-protocol replay equivalence means equal logical plans/opponent identities, actions, model/optimizer state, RNG, counters and numerical diagnostics. For budget extension, compare the training-affecting state and behavior against an uninterrupted run with the longer budget, excluding budget-change audit history and invocation records. In both cases exclude timings and independently serialized artifact bytes/hashes; each actual artifact must pass its own hash check. Nondeterministic replay equivalence is not promised.

### Budget extension

The PPO budget is a positive total count, not an additional count. Resume defaults to the committed total; explicitly increasing that total is allowed, even after the original budget is exhausted. Reject decreases and changes to any other resolved training setting. Persist an accepted extension atomically at the current committed boundary before collecting, recording old/new totals and completed iteration counts without incrementing collection/iteration counters or consuming RNG/seeds. Derive the next phase from completed counts and the current budget; never reenter completed warmup or reset optimizer, pool, cursors or RNG. An invocation-only iteration limit remains independent of the total budget and counts only iterations committed by that invocation.

### Policy export

Export the committed Actor as an ordinary BC checkpoint v3 with `role="policy"` and `training=None`, using the existing writer and model/encoding metadata. Include run/iteration and initialization identity in metrics where applicable; no special marker or `best` role is introduced. A frozen export must round-trip tensors and greedy legal indices through `FrozenPolicy` and be accepted by the existing compare CLI. RL recovery files are not inference exports.

## Acceptance and handoff

Focused unit/contract tests cover the following; do not duplicate execution-kernel tests except for RL-specific behavior:

- Configuration and planning: validity, split/cursor/exhaustion, deterministic game allocation and placement cycling, history sampling and eviction.
- Collection and rewards: metadata alignment, learner ownership, identical masks with distinct candidate features, complete Terminal after early Hu/refunds, and empty/forced trajectories.
- Training mathematics: numeric GAE/MC/lambda targets, rollout-wide normalization including singleton/constant advantages, short minibatches, legal-mask sampling, PPO, KL and entropy; pre-update selected log-probability parity within a tolerance declared by the contract test for its dtype and runtime.
- Training isolation: fixed targets/advantages/old probabilities, collection version advancement during warmup and stale/mixed version rejection, finite checks, gradient/parameter isolation, and permanent reference after P0 eviction.
- Persistence and recovery: snapshot publication interval and ordering, artifact corruption and same-bytes integrity, incompatible source/runtime rejection, nonfinite model/optimizer rejection, recovery without original BC path, interruption including failure after optimizer mutation, authoritative game records across eviction/resume, and deterministic CPU replay equivalence.
- Budget extension: after exhaustion, verify unchanged training state at extension, audit history and equivalence to uninterrupted training with the longer budget; reject decreases and unrelated configuration changes.

A CPU-capable end-to-end smoke test uses a small compatible suit-rank-resnet BC fixture and real execution kernel: initialize P0/reference/Critic; collect all three modes; complete finite Critic warmup and the initial positive PPO budget with eligible samples; publish a history snapshot and recovery state; resume by extending an exhausted PPO budget and complete a further PPO iteration; export standard v3 policy; load it through FrozenPolicy and complete one legal validation seed in all six existing compare placements. Verify complete records and actual policy role, matching exported tensors/greedy actions, and finite updates with Actor unchanged during warmup. No strength improvement, convergence, minimum EV or behavioral rate is required.

Provide documented train/resume/export entry points, bounded configuration and useful diagnostics. Include RL focused and native smoke tests in existing Python CPU CI (native smoke in the online job after wheel installation) and run relevant existing BC/online/Rust checks per [development](../../../docs/development.md). Update the RL package guide, [neural architecture](../../../docs/architecture/neural.md) and [data contracts](../../../docs/reference/data-contracts.md); archive this Change after verification per [governance](../../../docs/governance.md).
