# Phase 2D: factorial Validation protocol and run log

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
