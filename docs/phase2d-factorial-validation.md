# Phase 2D: factorial Validation report

**AC is the only combination passing the prespecified exploratory screen.**
Against the common panel its paired change from Control is +0.0190 at equal
training games and +0.0090 at the Control time budget. The direct result is
+0.0024. All three intervals cross zero. Prioritize AC versus a new Control
on independent training seeds if funding a confirmation; do not promote a
default or infer synergy. All eight cells completed, with 1,081,344 training
games and 202,752 Validation games in the formal study.

**Exploratory; one training seed.** No change to feature defaults, no Fresh
Test evaluation, no selection based on the historical short runs. The
[2A](phase2a-critic-suit-aug.md), [2B](phase2b2-actor-belief-aux.md) and
[2C](phase2c-distributional-critic.md) diagnostics motivate testing interactions,
not dropping arms. In particular the smaller Critic generalization gap with A
could matter under C, and B's additional compute may change an equal-games
ranking at equal time. Neither is assumed to improve play.

## Lock and replay

The [manifest](../rl/reference/phase2d/manifest.json) was committed at
`82d2ee8` before collection (LF SHA-256
`c5dde044e3d960498d0b28707e2c6aae67f266276c71a9ff54a0ef9e4a12b89a`).
Worker revision `0bdbfae` uses the same training sources (`360c553`) in every
arm and a single release wheel built with `maturin build --release --locked`
in `online/` at clean `6f67c03`. The worker checks the archived wheel and
installed binary, all package source identities, resolved config hashes,
Python/Torch/CUDA/GPU and model hashes. Retain that exact wheel: rebuilding
from the same source need not reproduce its zip hash.

Run from a workspace with `repo/` at the worker revision, `models/p0.pt`,
`models/v1-p704.pt` from the v3 baseline and `wheels/mahjong_eval-*.whl`.
Use the pinned environment with the BC and RL packages installed from source.
Training and Arena must not overlap on the GPU.

```sh
export PYTHONPATH="$PWD/repo/rl" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scripts=repo/rl/reference/phase2d
python "$scripts/train.py" all
python "$scripts/evaluate.py" all
```

`all` trains a new Control first, then A, B, C, AB, AC, BC, ABC in separate
processes with per-arm cold caches. Substitute one arm for `all` to run or
resume it; the other arms need the completed Control clock. Keep `phase2d/`
on a filesystem supporting hard links. Mirror it to durable storage, excluding
`cache/` if necessary. `clock.json` selects the matching `slot-*.pt`; the
trainer restores optimizer, pool, RNG, history and cursor. A crash before the
first timed update may require restarting the arm in an empty directory.
Completed histories are verified. A partial Arena matchup is rerun, not pooled
with the next attempt. `evaluate.py report` regenerates `results.json` and
`curves.csv` from all eight arms without playing games. Keep per-iteration
JSON, `done.json`, Arena plans, records, costs and summaries alongside them.

All cells use `full_tuned_lambda095`, seed 7, full Critic, 8 warmup and 256
PPO updates × 512 games (135,168 train deals, native train scan from 0 through
169040 inclusive). A is Critic-only suit augmentation; B is hand/tenpai/danger
0.05/0.10/0.10; C is HL-Gauss, 51 bins on [-2,2], sigma 0.058823529411764705.
The shared-encoder diagnostic is sampled on the same PPO multiples of 16 as
the Actor probe, not used for optimization. Losses and ordinary gradient norms
remain per iteration. Stage policies are exported after PPO 48/128/256
(total iterations 56/136/264). Report OOS MC EV separately from post-update
EV; do not compare Huber and classification loss magnitudes.

## Estimands

For each of the first 1,024 native Validation deals (2 through 10982), take
the candidate minus opponent seat mean across six balanced 2v2 placements,
then average the P0 and v1-p704 differences **within the deal**. Neither
opponent nor placement is an independent replicate. The seven direct matches
against the new final Control are separate checks, not terms in the panel.
Batch 64, concurrency 128, `cuda:0`. At both budgets, code each factor off/on
as −1/+1. Per deal and term S use `sum(product(signs in S) * panel) / 4`
over eight cells (factorial effects, twice regression coefficients). Compute
mean ± 1.96 × sample SD / √1024 **after** pairing, including cell minus Control.
These are marginal intervals conditional on trained policies, not simultaneous
intervals or training-seed uncertainty.

Equal time uses the last commit at or below Control's total committed iteration
seconds, capped at PPO 256. This measures GPU allocation wall time for the
training loop including warmup, cold compilation, graph capture, probes and
checkpoint writes, not kernel time. Startup, callbacks, downtime, discarded work
and Arena are outside that budget. Report actual step and slack, without
interpolating. For screening only, rank combinations with positive direct and
both positive panel deltas by their smaller panel delta. Confirmation requires
independent training seeds; a positive point estimate alone proves no advantage.

## Execution notes

A discarded initial Control attempt stopped at PPO 13: 17,503 of 17,631
learner rows replayed graphs; all optimization calls compiled. The strict
smoke check required 100% replay, although the existing rollout runner allows
out-of-bucket batches to bypass graphs. The worker now requires actual graph
replay and packed attention every iteration, retains coverage counts and
still rejects eager optimization. No buckets, hyperparameters or algorithms
changed. All formal arms start from scratch, including Control; no discarded
measurements enter the budgets or contrasts.

## Validation outcomes

All entries are points per seat. Panel columns are absolute candidate-minus-
opponent means; brackets show deal-paired 95% intervals. Full precision,
individual opponent intervals, timed matches and checkpoint SHA-256s are in
[results.json](../rl/reference/phase2d/results.json). Each matchup has 6,144
games. We ran 16 final panel, seven final direct and ten additional timed
panel matchups; identical timed/final policies use the same measurements.

| Cell | vs P0 | vs v1-p704 | Final panel | Final panel Δ vs Control | Direct vs Control |
| --- | ---: | ---: | ---: | --- | --- |
| Control | .0685 | .1219 | .0952 | — | — |
| A | .0892 | .0871 | .0881 | −.0071 [−.0918, .0776] | .0203 [−.0648, .1055] |
| B | .0986 | .1382 | .1184 | .0232 [−.0657, .1121] | .0374 [−.0487, .1236] |
| C | .0711 | .1348 | .1029 | .0077 [−.0799, .0954] | .0081 [−.0804, .0967] |
| AB | .1056 | .1589 | .1322 | .0370 [−.0545, .1285] | −.0436 [−.1385, .0513] |
| AC | .0913 | .1370 | .1142 | .0190 [−.0703, .1082] | .0024 [−.0859, .0908] |
| BC | .1317 | .1379 | .1348 | .0396 [−.0461, .1252] | .0526 [−.0347, .1398] |
| ABC | .0991 | .1554 | .1273 | .0321 [−.0604, .1245] | .0710 [−.0195, .1614] |

| Effect | Equal games | Control time budget |
| --- | --- | --- |
| A | .0026 [−.0419, .0471] | −.0001 [−.0447, .0445] |
| B | .0281 [−.0140, .0702] | −.0131 [−.0564, .0301] |
| C | .0113 [−.0333, .0558] | −.0008 [−.0457, .0440] |
| AB | .0005 [−.0436, .0447] | .0028 [−.0407, .0462] |
| AC | −.0008 [−.0437, .0422] | −.0048 [−.0490, .0395] |
| BC | −.0056 [−.0505, .0393] | −.0127 [−.0582, .0327] |
| ABC | −.0099 [−.0525, .0327] | −.0090 [−.0532, .0353] |

A cell contrast and an interaction answer different questions. AC's positive
cell deltas do not imply a positive AC interaction. None of the 14 factorial
intervals excludes zero. B has the largest equal-games main estimate but the
sign changes at equal time. BC has the highest final panel and ABC the largest
direct estimate; both lose their positive panel delta at equal time. AB's
positive panel deltas do not carry over to direct play. These are reasons to
retain the frozen screen, not to retune it after observing the ranking.

## Compute and matched checkpoints

Colab Tesla T4, Python 3.13.18, Torch 2.14.1+cu130, single OMP/MKL thread.
Training took 29,776.10 committed seconds (8.271 GPU-hours); Arena subprocesses
including startup took 3,393.55 seconds (0.943 GPU-hours). The sum, 9.214
hours, is measured formal workload, not a billing estimate. Session setup,
preflight, exports and backup/idle time are not added. The discarded attempt
logged 613.71 seconds through its last timed update. No formal arm required a
restart. Time comparisons are single observations, not speed benchmarks.

| Cell | Train s | Arena s | Timed PPO | Timed games incl warmup | Slack s | Timed panel | Timed panel Δ vs Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Control | 3374.67 | 198.24 | 256 | 135168 | 0 | .0952 | — |
| A | 3296.69 | 318.51 | 256 | 135168 | 77.98 | .0881 | −.0071 [−.0918, .0776] |
| B | 3882.75 | 518.59 | 216 | 114688 | 11.21 | .0831 | −.0121 [−.1041, .0798] |
| C | 3363.35 | 318.88 | 256 | 135168 | 11.32 | .1029 | .0077 [−.0799, .0954] |
| AB | 4041.82 | 523.57 | 204 | 108544 | 8.81 | .0994 | .0042 [−.0864, .0948] |
| AC | 3685.49 | 503.38 | 233 | 123392 | 148.98 | .1042 | .0090 [−.0830, .1010] |
| BC | 3959.17 | 509.48 | 211 | 112128 | 2.07 | .0833 | −.0120 [−.0974, .0734] |
| ABC | 4172.14 | 502.91 | 211 | 112128 | 10.69 | .0722 | −.0230 [−.1156, .0695] |

AC's PPO 234 took 231.2 s, so the last eligible policy leaves nearly 149 s
unused. Other long single updates included Control PPO 124 (171.5 s) and ABC
PPO 248 (235.8 s). We did not trim outliers or attribute them to a specific
cause. The capped budget cannot measure returns beyond 256 for A or C.

## Training dynamics

[Curves](../rl/reference/phase2d/curves.csv) contain all 2,112 updates by games
and cumulative seconds. EV is against learner MC returns. The first four
columns average pre-update EV over warmup, then the eight PPO iterations
ending at each stage. Remaining columns average PPO 249–256; KL is approximate
old-to-new KL. These are training diagnostics, not additional Arena samples.

| Cell | Warmup | 48 | 128 | 256 | Post EV | OOS MAE | Entropy | KL | Clip fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | .1141 | .3176 | .3296 | .3299 | .3721 | .1470 | .1814 | .00030 | .00264 |
| A | .1176 | .3211 | .3402 | .3330 | .3524 | .1459 | .1841 | .00029 | .00231 |
| B | .1141 | .3234 | .3180 | .3284 | .3690 | .1478 | .1792 | .00033 | .00304 |
| C | .0209 | .3239 | .3257 | .3288 | .3660 | .1462 | .1790 | .00029 | .00254 |
| AB | .1176 | .3167 | .3300 | .3414 | .3592 | .1465 | .1864 | .00031 | .00267 |
| AC | .0222 | .3256 | .3340 | .3474 | .3672 | .1452 | .1837 | .00026 | .00210 |
| BC | .0209 | .3154 | .3313 | .3336 | .3711 | .1451 | .1719 | .00028 | .00209 |
| ABC | .0222 | .3299 | .3400 | .3443 | .3642 | .1459 | .1855 | .00029 | .00264 |

The HL-Gauss cells lag in warmup but reach similar OOS EV by 48. With A,
the final post-minus-OOS gap is .0178–.0199 versus .0371–.0421 without it.
AC has the highest tail OOS EV, not the highest Arena mean. The direct and
panel intervals remain wide relative to every apparent improvement.

### Gradient quality and numerical behavior

Actor score-gradient statistics are means over 16 pre-update probes (four
disjoint game groups × 128 rows per probe). Noise is the mean of per-probe
ratios. Critic norm is the tail-eight mean before clipping. Skips are recorded
minibatch norms minus optimizer step counters under AMP, not dropped games.
No auxiliary optimizer steps were skipped. All Optimize paths were compiled;
learner graphs covered 37,123,017 / 37,154,012 rows (99.917%).

| Cell | Variance | Squared mean norm | Noise | Critic norm | Actor/Critic skips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 19.621 | 5.292 | 3.858 | .051 | 5/1 |
| A | 16.590 | 4.189 | 3.993 | .052 | 6/2 |
| B | 16.439 | 4.179 | 4.039 | .044 | 4/2 |
| C | 15.943 | 3.854 | 4.155 | 1.202 | 3/3 |
| AB | 22.310 | 5.529 | 4.052 | .050 | 5/2 |
| AC | 16.478 | 4.146 | 3.984 | 1.216 | 3/3 |
| BC | 18.581 | 4.402 | 4.173 | 1.447 | 5/3 |
| ABC | 17.047 | 4.182 | 4.092 | 1.391 | 5/5 |

### Auxiliary loss and HL-Gauss support

Weighted auxiliary OOS loss falls in all B cells. The final two columns are
probe means on the shared encoder, not optimizer weights. Small near-zero mean
cosines do not exclude conflicts on individual updates.

| Cell | OOS PPO 1–8 | OOS 249–256 | Post 249–256 | Aux/PPO norm | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | .12740 | .09725 | .09670 | .0299 | .0010 |
| AB | .12723 | .09714 | .09668 | .0334 | −.0156 |
| BC | .12769 | .09726 | .09685 | .0345 | −.0039 |
| ABC | .12737 | .09746 | .09681 | .0309 | .0016 |

Coverage exceeds 99.999% for each series, but is **not** universally 100%.
Counts below are clipped decision rows over the whole run; CE is tail-eight OOS.

| Cell | Rows | Target clipped | MC clipped | Target CE | MC CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 4644773 | 0 | 0 | 2.1676 | 2.3470 |
| AC | 4642267 | 33 | 44 | 2.1601 | 2.3470 |
| BC | 4640728 | 19 | 30 | 2.1597 | 2.3440 |
| ABC | 4654223 | 0 | 0 | 2.1624 | 2.3427 |

## Evidence and independent replay

[Raw Arena records](../rl/reference/phase2d/raw.tgz) include every game,
plan, cost, state, identity and summary. [Training records](../rl/reference/phase2d/diag.tgz)
include clocks, diagnostics, run IDs, hashes and logs, with preflight separate.
The local `artifacts/phase2d/` holds the exact native wheel, per-arm recovery
archives and the exported actors under `phase2d/<arm>/`; binary policies are
not in Git. All exported hashes and last-under-budget boundaries were checked.
Recompute in an empty workspace with the project packages installed; no GPU or
policy files are required to verify the saved evaluations:

```sh
ref=/path/to/repo/rl/reference/phase2d
tar xzf "$ref/diag.tgz"
tar xzf "$ref/raw.tgz"
python "$ref/verify.py"
python "$ref/evaluate.py" report
```

The independent check verified the fixed seed hash, both policy identities,
zero-sum scores, six distinct placements and both policy means for every deal.
The regenerated JSON matched the Colab result after parsing. Do not interpret
this consistency check as an independent training replication.
