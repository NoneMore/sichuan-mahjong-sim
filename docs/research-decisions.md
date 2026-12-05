# Unimplemented research decisions

Keep research methods only for choices that remain unimplemented. Each entry
records the hypothesis, comparison, measurement method, acceptance rule, and
decision. Current contracts are in [code and tests](../src/) and
[architecture](architecture/overview.md).

## Common performance protocol

For the four DP candidates below:

1. Freeze baseline B and single-change candidate C; build both with the same
   toolchain, inputs and uninstrumented Release settings.
2. Check exact costs and optimal masks against an independent target oracle,
   followed by fixed-seed action-by-action replay, settlement and checkpoint
   continuation. Count actual coverage of special stages.
3. Run four-seat `heuristic_bench` serially, away from builds and profiling.
   Preserve warmup, cache lifecycle and game count across B and C.
4. For each seed, obtain three B/B pairs to set the noise bound
   `n = max |1 - B2/B1|`. Alternate the order of five B/C pairs; set each
   paired improvement to `r = 1 - C/B`. Standard acceptance: at least four
   positive pairs and `median(r) > n` **for each seed**.
5. Decide from complete-game timings. Use counters, memory measurements and
   microbenchmarks to explain costs. Fix the acceptance rule before testing.

The experiments used seeds 7 and 10007. Variant-specific workloads and
additional rules follow.

## Open decisions

### PPO rollout size

**Hypothesis.** Collecting 128 games per PPO iteration improves net score
over 64 games per iteration at the same total of 8,192 PPO games. The
[confirmed RL reference](../rl/README.md#rl-baseline-v1) uses 64. Pilot 03's
P64-to-P128 gain varied in sign across training seeds and missed the
criterion for a staged increase in total budget.

**Method.** Pair the two configurations within five new independent
training seeds and deal sequences. Share the BC initialization and the
committed 128-game Critic warmup boundary within each pair. At 8,192 PPO
games, compare 128 iterations of 64 games with 64 iterations of 128 games.
Keep PPO settings and iteration-based opponent publication fixed, so the
comparison includes the change in update and publication cadence per game.
The current recovery contract needs support for branching the rollout size
at the shared warmup boundary. Evaluate on 2,048 newly frozen validation
deals with all six 2N2T placements. Report paired deal-block uncertainty
and training-seed dispersion separately. Keep the baseline's Test cohort
reserved for its confirmation record.

**Proposed acceptance.** At 8,192 games, require a mean gain of at least
+0.03 points per seat per game, a positive lower paired 95% bound, and
positive estimates in at least four of the five training-seed pairs.
Freeze the protocol before collection. The decision remains open.

### Exchange-three structural proxy

**Hypothesis.** Selecting the three exchanged tiles using the remaining hand's
exact distance D and improving-tile width U improves terminal scores at an
acceptable cost. The variants differ only in exchange ranking; all other
choices use HeuristicPolicy:

| Variant | Exchange choice |
| --- | --- |
| Legacy | Existing exchange rule |
| D-only | Minimize (D, baseline tie-break) |
| D+U | Minimize (D, −U, baseline tie-break) |
| Full | Add remaining missing-suit count as a tie-break |

**Method.** Verify legal candidate enumeration, exact distance/width,
tie-break equivalence, cache independence and replay. Compare Full/Legacy,
D+U/D-only and Full/D+U separately over seeds 100000–101023. For each seed,
play all six 2A2B seat placements with fresh policies. Average the difference
between the A-seat and B-seat mean scores over those six games; calculate
mean Δ and standard error SE **across seed blocks**, not individual games.
Run five alternating-order cost repetitions using cold shared cache contexts
(27,787,264-byte budget), with full-game and exchange-only timings. Track
whether the changed decision affects the suit or only the tile multiset.

**Acceptance.** Require `Δ − 1.96 × SE > 0` for benefit contrasts and at
most 50% additional mean end-to-end cost in Full/Legacy and D+U/D-only.
Full/D+U checks a predicted equality of chosen actions, not a score gain.

**Decision.** The candidate missed the combined acceptance rule. Choosing
whether to redesign the exchange proxy or abandon it remains open.

### Needed-mask DP suffix bound

**Hypothesis.** A lower bound on the required current/next-rank tiles can
prune bounded Needed-mask DP without losing equal-cost masks. Candidate C
adds `L = max(0, a+b−hand[r]) + max(0, b−hand[r+1])` and skips states only
when `g+L > d`, where d is exact whole-hand distance; B uses the original
`g > d` cutoff.

**Method.** Use independent full-table oracles, rank 7/8 and equality
cases, all meld counts, and 40 fixed-game action/continuation comparisons
(seeds 7–26 and 10007–10026). For each seed, compare B/C with
`heuristic_bench --games 2000 --warmup 20`: three B/B and five alternating
B/C pairs. Also preregister three long B/C pairs with 10,000 games and warmup
20. Measure state/transition reductions separately from timing.

**Acceptance.** The common five-pair rule must pass for both seeds **and**
all three long-batch pairs must improve with median exceeding the short
B/B noise bound, again for both seeds.

**Decision.** Correctness checks passed, but the short and long performance
gates conflicted. Adoption requires a newly fixed complete performance study.

## Decisions against the tested candidates

### PPO round-level history waits

**Hypothesis.** Enqueue consecutive historical CUDA batches in a neural
round, preserving policy order, batch shapes, and one sampling call per
batch. Use separate pinned buffers and wait once per group instead of once
per batch, without changing the learner, eager fallback, or game steps.

**Method and acceptance.** Freeze the prior pinned per-batch path and the
candidate. Compare on the two RL Baseline v1 full-pool anchors, timing two
complete Rollouts after one warmup PPO iteration in each fresh process.
Require exact traces, tensors, and RNG, then require all three alternating
pairs to improve and their median to exceed the B/B drift at both seeds.
Use separate traces to attribute CUDA waits. A warm comparison with the same
plan, weights, cache, and sampler state isolates Rollout from Optimize and
startup. See “Same-round history waits” in the
[verification record](../specs/archive/rl-rollout-optimization/verification.md).

**Decision.** Retain per-batch pinned readback. The tested kernel seam reduced
waits but did not give a stable wall-time gain; warming one process did not
produce a consistent effect across seeds.

### Batch Needed-mask bidirectional sensitivity

**Hypothesis.** Joint forward/reverse co-occurrence analysis can replace
per-discard bounded Needed-mask queries. C computes forward and reverse
optimal-path summaries and transposes co-occurrence into candidate masks;
other inputs use B's existing per-candidate path.

**Method.** Compare exact masks/ukeire with target oracles and 40 replay/
continuation games. Count baseline builds, forward/reverse states, allocations
and fallback paths. Run 2,000 games per seed with warmup 20, three B/B and
five B/C pairs, in round order BB, BC, CB, BB, BC, CB, BB, BC.

**Acceptance / decision.** Require the common paired total-time gate at both
seeds. The tested C failed and was rolled back; any revised approach needs a
fresh comparison including reverse-scan and allocation costs.

### Suit-local masked DP u16

**Hypothesis.** Narrowing nine-bit suit-local masks from u32 to u16 reduces
whole-game cost; global masks and semantics stay u32.

**Method.** Compare complete needed/surplus tables with independent and
frozen wide-mask oracles. Replay 64 fixed games (seeds 7–38 and
10007–10038) and decision-20 continuations. Inspect layout and cold/cache-hit
costs separately. Use 10,000 games per seed, warmup 20 and the common
three B/B plus five alternating B/C pairs.

**Acceptance / decision.** Apply the paired gate independently to **both
total and policy time**, for each seed. The candidate failed; retain the u32
layout unless a new candidate meets a new preregistered gate.

### Shared needed/surplus suit DP

**Hypothesis.** One (cost, needed, surplus) suit table and shared cache can
avoid redundant construction. Whole-hand caches and ordinary deficit queries
retain their separate paths.

**Method.** Count per-evaluator cache requests, hits, builds and overlapping
keys in real request order. Check both masks against independent targets and
64 fixed-game traces with continuation. Measure isolated build, allocation
and cache overhead outside the formal timing. Use 2,000 games per seed,
warmup 20, three B/B and five alternating B/C pairs.

**Acceptance / decision.** Require the common paired total-time gate at both
seeds. The tested shared cache failed and was rolled back; a new design must
measure both saved builds and the cost of sharing.
