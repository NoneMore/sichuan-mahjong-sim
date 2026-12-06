# RL research findings

### PPO rollout size

**Hypothesis.** Collecting 128 games per PPO iteration improves net score
over 64 games per iteration at the same total of 8,192 PPO games. The
[confirmed RL reference](README.md#rl-baseline-v1) uses 64. Pilot 03's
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

### PPO round-level history waits

Batching waits for consecutive historical CUDA selections preserved replay and
reduced CUDA waits, but did not reliably improve wall time. Keep per-batch
pinned readback. The [paired comparison](https://github.com/NoneMore/sichuan-mahjong-sim/blob/f8a0fa3a5ba6d78f3d4e24cbc944fbd11e8f976f/specs/archive/rl-rollout-optimization/verification.md#same-round-history-waits-not-adopted)
records the fixed workloads, drift gate and warm-process check for revisiting
this decision.

### CUDA shape and optimization comparisons

Exact-shape graph capture preserved exact eager recovery in the tested
Rollout workload but was much slower than bucketed graphs; only about 9%
of learner batches hit the tested allowlist. Padding can change scorer logits
through shape-dependent FP32 computation even without a Graph. See the
[fixed-input and exact-shape trials](https://github.com/NoneMore/sichuan-mahjong-sim/blob/f8a0fa3a5ba6d78f3d4e24cbc944fbd11e8f976f/specs/archive/rl-rollout-optimization/verification.md#bounded-exact-shape-graphs-not-adopted).

The Optimize probes separate attribution from acceptance: isolated NCHW,
evaluation chunking and AdamW changes had different timing and numerical
trade-offs; isolated probes did not establish combined parity or end-to-end
speedup. The staged implementation later passed its own exact replay and
paired timing gates on the tested RTX 2070 workload. Preserve these as
revision-specific evidence, not general throughput promises.
[Optimize probes and replay harness](https://github.com/NoneMore/sichuan-mahjong-sim/blob/f8a0fa3a5ba6d78f3d4e24cbc944fbd11e8f976f/specs/archive/rl-optimize-optimization/verification.md),
[implementation verification](https://github.com/NoneMore/sichuan-mahjong-sim/blob/f8a0fa3a5ba6d78f3d4e24cbc944fbd11e8f976f/specs/archive/rl-optimize-optimization/implementation.md),
[staging verification](https://github.com/NoneMore/sichuan-mahjong-sim/blob/f8a0fa3a5ba6d78f3d4e24cbc944fbd11e8f976f/specs/archive/rl-optimize-staging/verification.md).
