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

## Neural, evaluation and RL stack

The [neural crate](../crates/neural/README.md) consumes the core to encode
player-visible decisions (frozen v1 flat `f32` and structured v2 integer-ID;
see the [Encoding v2 contract](encoding-v2.md)) and provide seed-split and
wire-action helpers.
The [shared policy package](../python/README.md) defines candidate-scoring
policies, masked selection primitives, and v3 checkpoint I/O.

The [separate PyO3 workspace](../crates/python/) exposes owned encoded
snapshots and semantic action submission, not Game internals.
[Online execution](../online/README.md) coordinates fast-forward policy
requests by assigned seat; forced and native Teacher turns execute in Rust
when full per-decision observation is not requested. Arena evaluation owns
balanced seating plans, crash-safe terminal records, summaries, and cross-run
deal-paired analysis.

[RL](../rl/README.md) uses policy checkpoints and online execution to collect
player-scoped learner trajectories from complete games. Final settlement
supplies returns, including changes after early Hu. An independent Critic warms
up before PPO; a frozen reference policy regularizes the Actor. The optional
asymmetric Critic consumes a separate training-only snapshot of
`TrainingHiddenView` (concealed hands, passed-Hu locks, completed exchanges,
never ordered wall tiles), delivered directly to a learner-only training observer;
player-visible Encoding v2 and inference interfaces stay unchanged. Critic
values are computed in batched pre-optimization passes rather than during
rollout. Each committed iteration is a recovery boundary, and exported policies
use the same v3 checkpoint contract consumed by Arena.

## Cross-language handoffs

| Boundary | Owner / consumer | Compatibility constraint |
| --- | --- | --- |
| Decision encoding (v1) | [Rust schema](../crates/neural/src/encoding/schema.rs) → Python model, native binding | Feature meanings, scales and canonical candidate order, not just dimensions |
| Decision encoding (v2) | [Rust schema v2](../crates/neural/src/encoding_v2/schema.rs) → future Transformer consumers | Frozen integer ID vocabularies, sentinel semantics, seat relativization, and untruncated history |
| Policy checkpoint | [Checkpoint I/O](../python/mahjong_bc/checkpoint.py) → online and RL | Model/encoding compatibility; v3 frozen policy payload |
| Native snapshot | [PyO3](../crates/python/src/lib.rs) → online execution | Owned player-visible snapshot; decision IDs reject stale actions within a handle |
| Arena records | [Arena](../online/mahjong_eval/arena.py) → finalize/analyze | Loaded policy identities, seating plan, terminal records and completion state |
| Iteration recovery | [RL recovery](../rl/mahjong_rl/recovery.py) → resume/export | Resolved config, device, immutable opponent snapshot identities |

Contract tests live with producers and consumers. See
[development checks](development.md) for verification.
