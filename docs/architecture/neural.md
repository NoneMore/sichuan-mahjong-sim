# Neural adapters

The core Game owns rules, legal actions, hidden state and settlement.
Neural tooling consumes player-visible decisions through separate Rust and
Python packages. The dependencies are one-way: the core builds without the
neural crate or Python extension.

[Run the complete BC workflow](../guides/bc-pipeline.md) ·
[Cross-language contracts](../reference/data-contracts.md)

## Decision encoding

The Rust [encoder](../../crates/neural/src/encoding/mod.rs) converts a
player-scoped Decision into deterministic state features and canonically
ordered legal candidates. Feature meanings, scales, enumeration and
tie-breaks are versioned together; changing tensor width alone does not
define compatibility. The encoder neither simulates transitions nor exposes
teacher analysis or concealed opponent information.

## Teacher collection

The collector drives Game and HeuristicPolicy directly, capturing the
original decision and accepted teacher action. It records every seat,
stage, forced choice and losing trajectory.

An immutable corpus commits complete JSONL episode shards through an
OS-locked writer and atomic manifest updates. The manifest fixes source and
encoding identities; a seed-only split remains stable as the corpus grows.
Append resumes at the first uncommitted seed, and strict readers verify
shards while streaming episodes.

[Collection operations](../../crates/neural/README.md#teacher-data-collection)

## NumPy preparation

Preparation pins exact committed manifest bytes and shard membership in a
CorpusSnapshot. A later append cannot silently change an existing prepared
dataset. Streaming verification precedes atomic publication of bounded
episode-aligned NumPy shards. dataset.json binds the array inventory,
split membership, checksums and distinct collection/preparation provenance.
Prepared caches can be verified without retaining the source corpus.

[Preparation operations](../../crates/neural/README.md#dataset-preparation)

## Offline Python data and training

The independent [mahjong-bc package](../../python/README.md) validates the
Rust-produced cache and preserves its opaque cache_id. Packed candidates
remain in canonical order; batch collation pads each batch and marks
padding with a mask. The prepared-cache layer owns multi-split loading contexts
and preflights their combined RAM budget. Mmap retains shards; RAM copies them
into exact built-in packed datasets so columnar gathering and valid-candidate
scoring remain available. Both preserve row order, metadata and split identity;
the older loading API retains its ownership and mutability behavior.

Public samples, `DecisionBatch`, collation, `iter_batches()` and batch device
moves retain their padded layouts and complete contracts. Internal training
batches gather model inputs and targets; evaluation adds stages and target
kinds. Neither path gathers provenance or an eligible flag. Host gathering
checks targets and current-offset training eligibility before loss computation.

With `num_workers=0`, exact built-in packed datasets with target-kind metadata
and the built-in `CandidatePolicy` use flat valid-candidate rows. Only those
rows reach the scorer; host-derived position mappings restore padded logits
without device-side mask indexing. Packed state gradients remain deterministic
on CUDA.

Custom datasets, dataset subclasses, missing target-kind metadata and workers
retain full batches. Policy subclasses retain padded scoring. Both layouts
use the normal model call, so packed scoring does not bypass `forward` or
module hooks. Evaluation retains full traversal when current offsets no longer
match cached counts; all-forced built-in splits use metadata without scoring,
staging or a producer.

The shared `_input_pipeline.py` owns device-batch consumption contexts. Sync
retains the fallbacks above; explicit CUDA prefetch requires their read-only,
consistent packed layout and rejects unsupported inputs before production.
Storage and transfer are independent execution options; their configuration
and budget contracts belong to the [Python guide](../../python/README.md#loading-and-batching).

One host producer stages consumed fields in two fixed-capacity pinned slots.
With contiguous RAM training data, it reserves a slot before gathering and
writes state rows directly into it. Other fields stage from ordinary host
batches. The main thread submits ready batches on a
separate copy stream, records completion events and makes the caller's compute
stream wait only for its own batch. Tensor stream recording protects device
lifetimes; H2D completion gates host-slot reuse. A ready next batch can copy
while the current batch computes, without blocking compute for an unready
producer. Exhaustion, early exit and errors join the producer and finish pending
copies before releasing staging or closing input datasets. Host errors arrive
in batch order; device errors terminate the epoch without retry or fallback.

The policy embeds the state once and scores each legal candidate with a
shared nonlinear network. The default state encoder is a flat MLP.
The suit/rank ResNet arranges the same v1 state into tile planes and global
features. It shares rank convolution weights across suits and fuses the three
suit maps in canonical order with the global features before candidate scoring.
Training visits every eligible decision each seeded epoch, uses
equal-weight imitation loss and reports forced decisions separately.

Validation NLL selects best.pt. Fixed-shape metric reductions support
deterministic CUDA execution; totals accumulate on the host in batch order.

last.pt captures the last completed epoch, optimizer, traversal and RNG states
for recovery; partial epochs replay after interruption. Resume checks dataset,
configuration, device and dependency identities. Checkpoints publish atomically
and carry model, encoding and source provenance. Transfer contexts exit before
checkpoint publication; loading contexts outlive their consumers. Queues, slots
and events are transient, while storage/transfer choices and loading records
belong to invocation metadata, not checkpoint identity or schema.

[Training and checkpoint contract](../../python/README.md#training-metrics-and-checkpoints)

## Online environment and comparison

A separate [PyO3 workspace](../../crates/python/) provides an Env per
Game. Reset/step expose owned, player-scoped encoded snapshots; cached
canonical actions and generation-aware decision IDs reject stale choices.
Teacher projection uses the original Rust Decision and submits semantic
actions through Game.

The [synchronous execution API](../../online/README.md#execution-api) owns the
active handles and batches player-visible requests by the policy assigned to
each seat. Only the kernel queries the teacher on the originating handle.

The 2N2T adapter projects kernel results into comparison accounting and terminal
records. The CLI owns checkpoint identity, run persistence and summary publication.

## RL self-play and PPO

[mahjong-rl](../../rl/README.md) depends on BC for models, collation and checkpoint
I/O, and on online evaluation for synchronous execution.
It assigns complete train-split games to the current Actor, historical Actors
and the native teacher. The learner keeps only accepted, multi-candidate
decisions, grouped into player-scoped trajectories. The final game settlement
supplies each seat's return, including changes after an early Hu. RL defaults
to fast-forward scheduling so forced and native Teacher turns do not occupy
inference rounds; online comparison retains lockstep.

An independent Critic starts from a copy of the Actor's state encoder and
warms up against Monte Carlo returns. PPO updates the two models with
separate optimizers, using targets fixed for the complete collection and a
permanent BC reference to regularize the Actor.
Rollout shares host staging and suit/rank feature preparation. Its
invocation-local runtime binds verified v3 historical snapshots to reusable
slots. CUDA Graphs replay bucketed inference for the learner and eligible
historical slots against live parameter storage, leaving sampling outside
capture. CPU and out-of-grid batches use eager inference, as do historical
opponents when the configured pool exceeds the graph-slot cap. Rollout and
Optimize capture on first use, including under a trace.

[Optimize](../../rl/README.md#recovery-and-diagnostics) uses one shuffle,
minibatch and diagnostics flow across CPU and CUDA. CPU and CUDA `exact`
retain the original batch shapes and check forward results before backward.
CUDA staging and graph buffers are invocation-local; feature and frozen
reference caches belong to one rollout. The fast path uses contiguous
convolutions and a factored scorer for Optimize without changing the BC
checkpoint layout. Joint PPO graphs bind persistent parameters and AdamW slots;
gradients stay inside each replay. A device flag skips both steps on a non-finite
forward result, loss or gradient norm. The iteration validates updated parameters
and moments before publishing a snapshot or committing recovery.

One recovery file commits each completed iteration, including the lightweight
game records and RNG state. Snapshot publication precedes the commit, so resume
can replay an interrupted iteration from the previous complete boundary.
The committed Actor exports through the same v3 policy contract as BC.
[Iteration profiling](../../rl/README.md#profile-training-iterations) reuses
online execution diagnostics and writes separate reports after the recovery
commit, so timing and trace artifacts are not recovery inputs.

## Contract tests

Rust [encoding](../../crates/neural/tests/encoding_contract.rs),
[collection](../../crates/neural/tests/collection_contract.rs) and
[preparation](../../crates/neural/tests/prepare_contract.rs) tests cover
legality, isolation, versioned handoffs, immutable publication and recovery.
The [Python tests](../../python/tests/) and
[online tests](../../online/tests/) cover loading, checkpoints, binding,
neutral execution, replay, and comparison records. The [RL tests](../../rl/tests/)
cover targets, optimizer isolation, iteration recovery and native export
interoperability.
