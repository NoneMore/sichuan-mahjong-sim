# RL rollout optimization — verification

## Procedure

Use the [specified paired protocol](spec.md#performance-and-parity-gates-rtx-2070-rl-baseline-v1-workload)
on Windows 11, RTX 2070 (driver 591.74), PyTorch `2.14.1+cu126`, one OMP/MKL
thread, deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
All arms used the same release build of the unchanged native binding.
The anchor for each seed was a `c070b5b` checkpoint after two warmup and four
PPO iterations with four active snapshots. Each fresh process received a copy
of that anchor. Only benchmark copies rebind the resolved configuration and
source compatibility to the arm under test; ordinary recovery rejects
cross-revision checkpoints.

Phase 1 used the lean eager path at lockstep/32; Phase 2 enabled the graphs
without changing the schedule; Phase 3 used fast-forward/64. Both later phase
comparisons, including the direct comparison with `c070b5b`, excluded the first
resumed iteration. Stage profiles and action traces were collected separately
from paired timing.

## Correctness

- The final combined Python, online and RL suite passed **841 tests**, with
  one external corpus probe skipped and one opt-in diagnostic deselected. The
  CPU-only RL suite passed **66** with nine CUDA cases skipped before the
  historical readback follow-up.
- On both seeds, Phase 1 matched `c070b5b` exactly on sampled actions,
  `Behavior` log-probabilities and values, game records, diagnostics, model
  and optimizer tensors, and RNG (normalizing snapshot hashes in records).
- Both schedules passed full-workload Graph replay: two iterations in one
  invocation matched one iteration followed by a traced resume, including
  snapshot hashes. Automated tests also cover nontraced profiles, slot
  rotation, out-of-grid fallback, and valid-slice error precedence.
- **Fixed-input numerical parity on Baseline v1 weights:** padded CUDA Graph
  outputs matched padded eager bit-for-bit (`0.0`). Against unpadded eager,
  deterministic initial `Env.reset` decisions at seeds `5_000_000 + 64 * j + i`,
  where `j` indexes the batch sizes `(1, 2, 7, 9, 16, 18, 32, 43, 64)` and
  `0 <= i < batch_size`, produced maximum absolute differences of `5.91e-5` in
  valid log-probabilities and `4.47e-8` in Critic values—above the initial
  `2e-5` estimate from an early prototype (`1.3e-5`), and within the revised
  `1e-4` FP32 GEMM reassociation bound. The historical maximum was at
  `(b=16, c=34)` replaying `(16, 64)`. Small-model CUDA fixtures also verify
  bit-exact padded-eager parity and unpadded parity.
- Across PPO iterations 7–9, reference KL, entropy, explained variance and
  mean learner return showed no obvious pathology in either seed under
  fast-forward. This is a short diagnostic check, not a learning-quality claim.

## Performance

Times are medians for two complete PPO iterations in seconds. Reductions are
medians of the paired fractional reductions, not ratios of unpaired medians.
Every comparison improved in all three alternating pairs for each seed.

| Comparison | Seed 7 base → candidate | Paired reduction / B/B drift | Seed 17 base → candidate | Paired reduction / B/B drift |
| --- | ---: | ---: | ---: | ---: |
| Phase 1 vs `c070b5b` | 6.244 → 5.238 | 17.0% / 0.3% | 6.554 → 5.649 | **13.6%** / 1.2% |
| Phase 2 vs Phase 1 | 4.884 → 3.110 | 30.6% / 3.3% | 4.789 → 3.372 | 28.4% / 2.5% |
| Phase 3 vs Phase 2 | 3.450 → 3.366 | 2.4% / 1.3% | 3.407 → 3.197 | 6.2% / 0.8% |
| Phase 3 vs `c070b5b` | 5.900 → 3.347 | 43.3% / 0.1% | 5.850 → 3.181 | 46.5% / 0.4% |

History selection dropped from 80–88 ms to about 0.02 ms in separate Phase 1
profiles. Phase 1 beat B/B drift on both seeds (17.0% vs. 0.3%, 13.6% vs. 1.2%;
the initial 15% full-iteration cutoff left little margin given unmodified
Optimize). Profiled steady-state Rollouts took 305–371 ms; unprofiled
steady-state Rollouts after the historical readback follow-up reached
**291 / 297 ms** per iteration (see below), meeting the `<= 300 ms` target.
Complete unprofiled iterations averaged **1.60–1.68 s** over the respective
median pairs, bounded by the unmodified Optimize stage alone taking 1.12–1.36 s
in the final profiles.

Phase 2's first resumed iteration including lazy capture took 2.44–2.56 s
(medians by seed), vs. 3.09–3.28 s for eager. Peak PyTorch memory in that
iteration grew by about 34 MiB allocated and 82 MiB reserved. Separate cold
full-grid capture on seed 7 took about 0.6 s with four historical slots (96
graphs, 124 MiB peak reserved), vs. 0.45 s for the `[32, 128]` C grid (48
graphs, 120 MiB). Four C buckets with eight slots took about 0.84 s (176
graphs, 136 MiB peak reserved). The narrower buckets and eight-slot cap are
retained; the coarser grid has no verified steady-state or numerical advantage.

## Historical selection follow-up

A CUDA trace of the seed-7 steady-state iteration measured 177 historical
batches, 132 of them one or two rows. Before the change, the trace attributed
94 ms of host time and 2,962 CUDA kernel launches to `torch.multinomial`.
Preparing indices and validity flags for readback took 23 ms; the blocking
readback took 39 ms, while the actual device-to-host transfers totaled 0.21 ms.
These are instrumented scopes, not unprofiled timings or kernel costs.

Each historical graph now writes validity flags into fixed output storage.
The same `torch.multinomial` call writes its indices into that storage via
`out=`, outside capture. A single copy into pinned memory replaces device-side
flag reduction, concatenation, and pageable readback. CPU and eager paths are
unchanged. For the same 177 batches, the follow-up trace had no packing scope;
readback still took about 37 ms. It still has to wait for the GPU.

Three fresh-process alternating pairs at each seed timed Rollout alone over
iterations 8–9 after iteration 7 warmed the invocation. Both seeds improved in
all pairs, but reductions of **2.6%** and **6.2%** (paired medians) did not
exceed the respective **10.1%** and **10.7%** B/B drift. Full iteration medians
improved **0.8%** and **3.2%**, respectively, without establishing an
additional reduction above B/B drift. Both seeds matched the previous
implementation exactly on
games, diagnostics, snapshot hashes, model and optimizer tensors, and RNG.

The numerical probe reproduced the worst case *without* a CUDA Graph. Holding
the state representation fixed while padding `(16, 34)` to `(16, 64)` changed
raw scorer logits by up to `4.58e-5`, with the largest difference appearing
at the final linear layer. Padding the original logits and recomputing only
log-softmax gave zero difference. The observed `5.91e-5` error therefore
comes from shape-dependent scoring, not masking, readback, or stale weights.

## Bounded exact-shape Graphs (not adopted)

On `249b1c6`, padding either batch rows or candidate width alone exceeded
`2e-5` on both Learner and historical weights. Padded eager and Graph
outputs matched exactly; making only candidate width exact is insufficient.

A trial captured the 16 most frequent exact shapes separately for the Learner
and historical policies on the two iteration-7 Rollouts, with exact eager
fallback. Against the same full-pool anchors, three fresh-process comparisons
per seed timed iterations 8–9 after pre-capture and warmup. The candidate
matched exact eager byte-for-byte in recovery, but took 568/594 ms per Rollout
versus 291/297 ms for padded Graphs, missing the 300 ms gate. Only about 9%
of timed Learner batches hit the allowlist. The production path was unchanged.

## Same-round history waits (not adopted)

The prototype submitted consecutive historical Graph batches on one stream,
keeping the original policy/chunk order and one `multinomial` call per batch.
It queued a copy to separate pinned scratch for each batch, then waited once
before validating the group in order. Learner and eager selections were
barriers. No game advanced before round validation. In the seed-7 fast-forward
trace, 177 historical batches issued **64** stream waits instead of **177**;
trace host time attributed to history readback fell from 37.4 to 16.7 ms.
The number of device-to-host copies did not change.

Both seeds matched the synchronous implementation on decision traces,
settlements, diagnostics, models, optimizer and RNG. Both schedules also
matched uninterrupted execution when the second full-workload iteration was
resumed with a CUDA trace. The prototype passed 162 regression tests.

| Seed | Fresh-process Rollout reduction / B/B drift | Warm same-process reduction / median B/B drift | Warm wins |
| --- | ---: | ---: | ---: |
| 7 | 2.94% / 3.51% | 4.34% / 3.35% | 9/12 |
| 17 | 2.20% / 16.78% | −0.74% / 3.60% | 6/12 |

Fresh-process timings used three alternating pairs after one warmup iteration
per process. They had five wins in six Rollout pairs and no clear full-iteration
improvement. Warm isolation reused the same plan, weights, teacher cache and
initial sampler state on each repetition, without PPO or disk commits. It
interleaved six B/B pairs with twelve alternating B/C pairs per seed. The
wait-count reduction did not translate into a stable wall-time improvement.
The cross-package deferred-selection seam was rolled back; the per-batch pinned
readback remains.

## Closure

The Change is archived as complete under the revised acceptance gates in
[spec.md](spec.md#performance-and-parity-gates-rtx-2070-rl-baseline-v1-workload):

- **Fixed-input parity:** Graph outputs match padded eager bit-for-bit (`0.0`);
  the `5.91e-5` difference against unpadded eager on Baseline v1 weights is
  inherent FP32 cuBLAS GEMM rounding from bucket padding, and exact-shape Graphs
  proved infeasible (9% Learner hit rate, 568–594 ms Rollout).
- **End-to-end and Rollout throughput:** Phase 3 reduces full-iteration wall
  time by **43.3% / 46.5%** vs. `c070b5b` (3/3 pairs per seed) and brings
  unprofiled steady-state Rollout to **291 / 297 ms**. Further iteration-time
  reduction below ~1.6 s is bounded by unmodified Optimize (1.12–1.36 s) and
  non-goal native/sampling boundaries.
