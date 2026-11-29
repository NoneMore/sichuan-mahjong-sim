# RL self-play foundation on Encoding v1 — Design

[spec.md](spec.md) owns behavior and acceptance; [tasks.md](tasks.md) owns implementation slices. The design builds on the public online execution API delivered by PR #46 (merged as `a10b5b2a3561345e9c59a29a71a0490a951eab03`).

## Direction and boundaries

Terminal net score provides a learning objective distinct from the heuristic teacher's shanten/ukeire/fan ranking: defense, speed/fan trade-offs and refunds are part of final settlement. The goal here is to make BC fine-tuning possible and verifiable, not to establish that it improves strength. Reuse the existing Encoding v1 BC architecture rather than introduce new inputs, search or training data formats.

`mahjong-rl` owns training semantics and depends on `mahjong-bc` for CandidatePolicy, input padding/masked probabilities and checkpoint I/O, and `mahjong-eval` for game execution and frozen opponents. Rust remains the rule and settlement authority. The online refactor already provides four-seat policy assignment, native teacher queries, batching, forced bypass and complete-game callbacks; duplicating these in RL would create two sources of execution semantics.

```text
mahjong-rl: plan/pool -> collector -> targets -> warmup/PPO -> recovery/export
                   |                                  |
       mahjong-eval.execution/inference       mahjong-bc model/checkpoint
                   |
               PyO3 Env / Rust Game
```

## Collection and opponents

Use one finite plan per iteration; the kernel bounds active environments and batches by policy ID. An RL collector owns only trajectories and rollout bookkeeping. Its learner selector batches `DecisionRequest.decision` using BC padding, computes masked Actor probabilities and independent state-only Critic values under no gradients, samples with an explicit generator and returns detached scalar `Choice` metadata. No optimizer steps occur until execution returns successfully. This avoids copying an entire behavior model each iteration: the current weights themselves remain fixed during collection.

The following sketch uses the existing public interfaces; RL names are illustrative:

```python
from mahjong_eval.execution import NativeTeacher, execute_games

# LearnerSelector.select(requests) returns Choice(index, rollout_metadata).
result = execute_games(
    plan,  # GameSpec(game_id, seed, seat_policies)
    policies={"N": learner_selector, "T": NativeTeacher(), **history_selectors},
    teacher_cache=shared_cache,
    batch_size=config.batch_size,
    concurrent_games=config.concurrent_games,
    decision_limit=config.decision_limit,
    on_decision=collector.accept,
    on_terminal=collector.finish,
)
```

Accepted events carry the same owned pre-action Decision seen by the selector, with metadata aligned by request position. Key trajectories by game ID and seat because native decision IDs can collide across handles. Retain the full state and canonical candidate arrays: a mask alone cannot reconstruct candidate features. The kernel bounds active environments, not rollout memory, which grows with eligible decisions and candidate counts across the plan. Accepted events also supply stage/action-kind telemetry without changing Env.

The default 4N/2N2P/2N2T mix combines current self-play, historical opponents and teacher anchoring. Before differences in trajectory length, its learner-seat shares are roughly 2/3, 1/6 and 1/6; equal-weight eligible rows do not imply equal mode weights. Per-seat parameter-sharing PPO avoids summing the four returns into a zero-sum joint reward. Largest-remainder rounding and separate cyclic pair cursors provide reproducible allocation and avoid repeatedly favoring the same pair in short iterations. One historical snapshot per 2N2P game avoids another opponent-selection dimension; uniform sampling and insertion-order eviction suffice for the initial pool. P0 is replaceable, unlike the permanent BC reference.

## Training design

**Per-seat returns.** A global decision stream mixes players with different information and irregular decision intervals. Use each learner seat's eligible decision sequence as its own GAE sequence; gamma = 1 gives no artificial penalty for turns taken by others. Complete Terminal is essential because settlement can change after Hu. Forced actions have no policy choice and do not create value/advantage samples. The exact targets and objective are defined in [spec.md](spec.md#training).

**Actor/Critic and warmup.** Limit initial RL interoperability to the existing suit-rank-resnet BC baseline to focus implementation and verification. Reuse the loaded CandidatePolicy topology; copy its public state encoder rather than import a private encoder class, deriving the scalar head width from `model.config.state_hidden[-1]`. A separate Critic and separate optimizers prevent value learning from directly modifying Actor features; an independent frozen copy supplies the reference. Warmup uses the configured game mix and MC returns to avoid a random initial bootstrap. Its finite budget is an execution control, not evidence of value quality. Huber loss limits the influence of large scaled-score errors.

**PPO.** Fixed old probabilities and GAE/lambda-return targets preserve the on-policy iteration across repeated updates. Rollout-wide advantage normalization preserves relative scale across shuffled minibatches while leaving Critic targets in scaled-score units. Reuse BC legal-mask probability and sampling primitives for rollout/update parity, handling padding without multiplying zeros by negative infinity. Reference KL restrains deviation from BC; entropy encourages exploration. Sampled approximate old/new KL measures a different divergence without storing the old full distribution. Post-update diagnostics describe the final policy rather than a mixture of intermediate minibatch states; training losses and gradient norms describe the optimization process.

## Configuration defaults

These small, overrideable engineering defaults make the initial workflow bounded and CPU-testable; they are not experimentally calibrated settings. Configuration validity and resume rules belong to the [specification](spec.md#initialization-and-configuration).

| Setting | Initial default |
| --- | --- |
| Run seed / train seed start | 7 / 0 |
| Device / concurrent games / batch size | CPU / 6 / 64 |
| Decision limit / teacher cache | Native default limit / disabled shared cache |
| Games per iteration / mode weights | 8 / 50:25:25 |
| Warmup iterations / PPO iterations | 1 / 2 |
| Warmup and PPO minibatch size / epochs per iteration | 128 / 2 |
| Optimizers / Actor and Critic learning rates | AdamW / 1e-4 and 3e-4 (betas 0.9/0.999, eps 1e-8, weight decay 0.01) |
| Actor / Critic max gradient norm | 0.5 / 0.5 |
| GAE lambda / PPO epsilon | 0.95 / 0.2 |
| Reference KL / entropy coefficients | 0.02 / 0.01 |
| Huber delta | 1 |
| History capacity / publication interval | 4 / every PPO iteration |

Reuse native split membership to avoid duplicating its hash algorithm. Separate RNG streams for plan/opponent selection, policy sampling and minibatch order make consumption explicit. A separate invocation-only limit allows bounded runs without changing the training protocol. Extending the total PPO budget at a committed boundary allows continued training without restarting the Critic, optimizers or pool; earlier iterations do not depend on the total budget.

## Recovery and export

**Whole-iteration transaction.** An initial commit and subsequent whole-iteration commits avoid serializing in-progress environments, partial targets or partially applied optimizer steps. The collection version includes warmup because Critic changes even when Actor does not. A failed invocation is reconstructed from its last commit rather than rolled back in memory. Embed the reference independently of P0 and the original input path; restore RNG after model reconstruction so initialization cannot consume the resumed stream.

**Snapshot identity and publication.** Logical run/publication identities separate replay and sampling order from potentially different serialized bytes. Use immutable content-identified filenames and verify/load the same bytes (following `mahjong_eval.records.load_checkpoint_with_identity`). Publish snapshot bytes before replacing `rl_last.pt` with existing BC atomic I/O: a crash before replacement leaves the old state valid and may leave an orphan. Reuse verified content-identical files or leave them unused. Load frozen opponents as needed, avoiding retained model copies for unreferenced policies. Pool capacity bounds active membership, not disk use; [the recovery contract](spec.md#historical-pool-and-iteration-commit) defines retention and interruption guarantees.

**Authoritative history.** Keep committed diagnostics and lightweight game plans/results in recovery state rather than an independent append-only log. This avoids a cross-file consistency protocol and permits derived reports to be regenerated, at the cost of linear growth in lightweight history without retaining rollout tensors.

The existing BC writer already represents frozen inference weights as v3 `policy`, and compare now accepts this role. Keep training state separate instead of encoding RL recovery or model-selection evidence in a BC `best` checkpoint. A public export reflects a committed Actor, not a claim that it is the strongest checkpoint.

## Verification rationale

Numeric fixtures isolate reward/GAE, masked objectives and gradient ownership from stochastic training outcomes. Use an early-Hu fixture or equivalent scripted trajectory for delayed settlement. Deterministic CPU recovery comparisons verify restored training behavior, not merely readable files or identical serialization. Native smoke with a small suit-rank-resnet BC fixture (rather than the default MLP fixture) tests the public execution and inference boundaries. The existing compare protocol checks interchange, not strategy quality. See [acceptance](spec.md#acceptance-and-handoff) for the required cases.
