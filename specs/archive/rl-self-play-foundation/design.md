# RL self-play foundation on Encoding v1 — Design

[Specification](spec.md) · [Current architecture](../../../docs/architecture/neural.md#rl-self-play-and-ppo) ·
[Training guide](../../../rl/README.md)

## Learning objective

Terminal net score captures defense, speed/fan trade-offs and refunds that the
heuristic teacher's shanten/ukeire/fan ranking only approximates. A global
decision stream mixes seats with different information and irregular decision
intervals. Use each learner seat's eligible decisions as its own GAE sequence.
Gamma = 1 avoids an artificial penalty for turns taken by other seats. Wait for
settlement because scores can change after Hu. Forced decisions supply no
policy choice and generate no training rows.

A separate Critic prevents value training from changing Actor features. Copy
the BC state encoder to reuse its representation and fit the Critic to complete
returns before bootstrapping. The current Actor stays fixed during collection,
so collection can store old probabilities directly. Post-update diagnostics
describe the final policy. Averaged losses and gradient norms describe the
optimization process.

## Opponents and execution

Current self-play supplies coverage, historical Actors vary the opposition,
and the native teacher anchors the game mix. Each mode receives weight
proportional to its eligible learner rows. Even before trajectory length
varies, the default mix allocates two thirds of learner seats to 4N because
the learner plays only two seats in either mixed mode. Cycle seat pairs
independently for each mixed mode so short collections do not favor one pair.

Use the online execution kernel for routing, batching, forced steps and
validated settlement. Native decision IDs are handle-local, so the accepted
decision key includes the game ID and seat. Preserve canonical candidate
features because a padding mask cannot reconstruct them.

## Recovery

Commit at iteration boundaries to avoid serializing active environments,
rollout tensors and partially applied optimizer updates. Keep lightweight
game records in the same atomic commit to avoid coordinating recovery with
a separate log. Keep the BC reference inside the commit so it survives P0
eviction and removal of the original checkpoint.

Publish snapshots before atomically updating recovery. Logical publication
indices determine pool order and replay. Byte hashes identify the immutable
files. An interruption can leave an unreferenced file outside the active
pool. Verify active opponents on CPU and move selected policies to the
configured device for collection. Export the committed Actor using the
BC policy format so evaluation needs only the exported weights.
