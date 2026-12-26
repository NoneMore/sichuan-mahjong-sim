# Architecture

The [fixed gameplay rules](baseline-rules.md) define intended game semantics.
The dependency-free Rust core owns rules and game state; neural and Python
components consume its public API rather than the reverse.

## Simulator core

[Tile, shape and scoring helpers](../src/rules.rs) compute pure facts.
The [observation contract](../src/observation.rs) defines the simulator- and
client-agnostic player-visible interface (`PlayerObservation`,
`DecisionObservation`, borrowed views and v1 compatibility types) using only
core domain types. Missing information is not a negative observation: v1
cannot report a passed-Hu lock or distinguish post-kong discards.

`Game::with_history(seed)` records one public timeline. Join the actor's
`own_draws()` to `public_events()` by event index to recover their normal and
replacement draws, including tiles no longer held. Their completed exchange
is available separately via `own_exchange()`. `Game::new` skips history storage;
its history slices are unavailable (`None`), not empty.

[Game](../src/game.rs) alone decides when facts apply, advances turns and
commits settlement. Its player-scoped decisions expose legal actions, actor-
private visible state, and public table information—never concealed opponent
tiles, wall order, RNG state, or staged simultaneous choices. Training-only
hidden state is separated into [`TrainingHiddenView`](../src/game/hidden.rs),
reachable only from `&Game` and never from player observations.
Pending decisions are stable, rejected submissions leave state unchanged,
and choices collected for joint resolution do not change later seats' offers.
Physical tiles have single ownership; multiple Hu claims can share a virtual
winning tile without duplicating a physical copy. Settlement is zero-sum.

[Policy](../src/policy.rs) selects from the offered actions. Exact target
deficit analysis is separate from winning-shape evaluation. Derived cache
state affects cost, not decisions; a logical checkpoint includes Game and
any advanced policy RNG state, not heuristic cache contents.
[Runner](../src/runner.rs) drives Game → Decision → Policy → Action → Game
without interpreting rules.

## Cross-language boundaries

The [neural crate](../crates/neural/README.md) encodes decisions and defines
seed splits and wire actions. The [PyO3 workspace](../crates/python/) exposes
owned snapshots, not Game internals. Decision IDs reject stale submissions
within a handle. The [inference package](../infer/README.md) owns batched
CPU/CUDA policy execution (fast native padding, packed variable-length
attention, AMP, CUDA Graph replay, and submit/finish pipelining) shared by
both evaluation and RL without depending on either. [Online execution](../online/README.md)
schedules selectors; Arena owns balanced seating, durable results and paired
analysis.

[RL](../rl/README.md) uses final settlement even for early winners. Only the
learner's training observer receives privileged pre-action state. During joint
responses a declined Hu locks the responder's follow-up immediately, but the
new lock stays hidden from later responders until arbitration. [Policy checkpoints](../python/README.md) carry
the Actor, never the Critic or training-only inputs.
