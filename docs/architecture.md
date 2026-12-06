# Architecture

The [fixed gameplay rules](baseline-rules.md) define intended game semantics.
The dependency-free Rust core owns rules and game state; neural and Python
components consume its public API rather than the reverse.

## Simulator core

[Tile, shape and scoring helpers](../src/rules.rs) compute pure facts.
[Game](../src/game.rs) alone decides when facts apply, advances turns and
commits settlement. Its player-scoped Decision exposes legal actions, own
hand and public information, never concealed opponent tiles or wall order.
Pending decisions are stable, rejected submissions leave state unchanged,
and choices collected for joint resolution do not change later seats' offers.
Physical tiles have single ownership; multiple Hu claims can share a virtual
winning tile without duplicating a physical copy. Settlement is zero-sum.

[Policy](../src/policy.rs) selects from the offered actions. Exact target
deficit analysis is separate from winning-shape evaluation. Derived cache
state affects cost, not decisions; a logical checkpoint includes Game and
any advanced policy RNG state, not heuristic cache contents.
[Runner](../src/runner.rs) drives Game → Decision → Policy → Action → Game
without interpreting rules. [Experiment tools](../examples/README.md) own
seed plans, balanced seat placements, cache lifecycles and reporting.

## Neural pipeline

The [neural crate](../crates/neural/README.md) consumes the core to encode
player-visible decisions, collect teacher episodes and prepare immutable
NumPy snapshots. Collection commits complete episodes and includes forced
choices and losing trajectories; preparation pins the committed corpus
snapshot, so later appends cannot change the prepared dataset.

[Offline BC](../python/README.md) consumes prepared caches without needing
Rust bindings or the original corpus. The model embeds state and scores
legal candidates; validation selects a frozen checkpoint, while recovery
captures the last complete epoch.

The [separate PyO3 workspace](../crates/python/) exposes owned encoded
snapshots and semantic action submission, not Game internals.
[Online execution](../online/README.md) coordinates synchronous policy
requests by assigned seat; the kernel alone queries the native teacher on
the originating handle. The comparison adapter owns paired terminal records
and publication, not rules or policy selection.

[RL](../rl/README.md) uses BC models/checkpoints and online execution to
collect player-scoped learner trajectories from complete games. Final
settlement supplies returns, including changes after early Hu. An independent
Critic warms up before PPO; a frozen BC policy regularizes the Actor. Each
committed iteration is a recovery boundary; invocation-local execution buffers
and profiling artifacts are not recovery state. Frozen exports use the same
inference checkpoint contract as BC.

## Cross-language handoffs

| Boundary | Owner / consumer | Compatibility constraint |
| --- | --- | --- |
| Decision encoding | [Rust schema](../crates/neural/src/encoding/schema.rs) → collector, Python model, native binding | Feature meanings, scales and canonical candidate order, not just dimensions |
| Teacher corpus | [Collection](../crates/neural/src/collection/mod.rs) → preparation | Source and encoding identity, stable seed split, committed immutable shards |
| Prepared cache | [Preparation](../crates/neural/src/prepare/mod.rs) → [BC loader](../python/mahjong_bc/cache.py) | Snapshot identity, split membership, array and checksum contracts |
| Policy checkpoint | [BC checkpoint I/O](../python/mahjong_bc/checkpoint.py) → online and RL | Model/encoding compatibility; frozen inference roles distinct from training recovery |
| Native snapshot | [PyO3](../crates/python/src/lib.rs) → online execution | Owned player-visible snapshot; decision IDs reject stale actions within a handle |
| Comparison records | [Online records](../online/mahjong_eval/records.py) → review/summary | Loaded policy identity, plan, terminal records and completion state |
| Iteration recovery | [RL recovery](../rl/mahjong_rl/recovery.py) → resume/export | Source, dependencies, device and deterministic settings; immutable opponent identity |

Contract tests live with producers and consumers. See the
[BC pipeline](bc-pipeline.md) for runnable handoffs and
[development checks](development.md) for verification.
