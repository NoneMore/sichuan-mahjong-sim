# Compare policies and benchmark heuristics

Run these examples from the repository root. Their experiment-specific
options are separate from the root self-play CLI.

## Policy A/B comparison example

`policy_ab` plays six balanced 2A2B placements for each seed, with
fresh policies and Runner per game. Options `--a` and `--b` accept
`first`, `random`, `heuristic` or `missing-only` (defaults:
`first` versus `random`). All heuristic seats share one explicit
cache context during the invocation. Random seat streams derive from
`random_seat_seed(game_seed ^ policy_seed, seat)`.

```sh
cargo run --release --example policy_ab -- \
  --seeds 1,2,3,4 --policy-seed 0 --decision-limit 10000 \
  --a heuristic --b first --out ../ab-heuristic

cargo run --release --example policy_ab -- \
  --seeds 1,2,3,4 --policy-seed 0 --decision-limit 10000 \
  --a missing-only --b heuristic --out ../ab-missing
```

Run `cargo run --release --example policy_ab -- --help` for options.

The directory contains `run.txt` (revision, options and seed plan),
`games.tsv` (one validated game per row), optional `cache.txt`
(context and allocation diagnostics), and `summary.txt` (published on
successful completion). Individual records remain after a failed game.

For each seed, average the difference between the two A-seat and B-seat
mean terminal scores over six placements. The summary reports the
mean Delta across seed blocks and the between-block standard error;
a positive Delta favors A. The independent sample unit is the seed
block, not an individual seat or game.

## Heuristic benchmark example

`heuristic_bench` times complete batches of HeuristicPolicy self-play,
with all seats sharing one cache context. Run cold and warm cache
lifecycles separately.

```sh
cargo run --release --example heuristic_bench -- \
  --games 200 --seed 7 --warmup 20 --lifecycle cold

cargo run --release --example heuristic_bench -- \
  --games 200 --seed 7 --warmup 20 --lifecycle warm \
  --cache-budget-bytes 55574528
```

Run `cargo run --release --example heuristic_bench -- --help` for options.

Cold uses a separate warmup runner/cache and measures a fresh context.
Warm reuses the warmup runner/cache, shifting initialization to the
warmup phase. Measured games use seeds `S + i`; warmup uses the
preceding W seeds.

The report includes workload and cache identity, measured games and
decisions, cache counters, total/policy/rules time, throughput and
terminal summaries. Total batch time includes game creation and
aggregation; process startup, warmup and report output are measured
separately. For optimization decisions, compare repeated runs using
the same toolchain, workload, seeds and cache lifecycle.


[Architecture](../docs/architecture.md)

## Heuristic research

The following controlled comparisons inform future work on the heuristic.
They describe specific tested candidates, not constraints on future design.
[Original research record](https://github.com/NoneMore/sichuan-mahjong-sim/blob/f8a0fa3a5ba6d78f3d4e24cbc944fbd11e8f976f/docs/research-decisions.md).

### Common performance protocol

For DP optimization comparisons:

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

The DP experiments used seeds 7 and 10007. Variant-specific workloads and
additional rules follow.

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
total and policy time**, for each seed. The candidate failed; the tested u16 layout was not adopted. A future candidate needs its own
controlled comparison.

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
