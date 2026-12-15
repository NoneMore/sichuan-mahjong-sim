# AAC controlled validation and experiment protocol

This document defines the controlled validation infrastructure and the
pre-registered follow-up protocol for [Asymmetric Actor-Critic](asymmetric-critic.md).
It prepares mechanism checks and PPO ablations; it does not by itself establish
playing-strength gains, bootstrap-bias properties, or a new baseline.

The machine-readable protocol manifest is
[`rl/reference/aac-validation-protocol/manifest.json`](../rl/reference/aac-validation-protocol/manifest.json).
It records resolved configurations, sources, budgets, seed audits, evaluation
cohorts and acceptance criteria. Regenerate or verify it with:

```sh
python scripts/aac_protocol.py --check
```

## Production execution-stack validation

`scripts/validate_aac.py stack` runs one Critic warmup and one PPO iteration,
resumes, verifies committed history, exports the Actor-only v3 policy, and runs
2v2 Arena inference through the real CLI. Before starting it requires
`amp`, `cuda_graphs`, `packed_attention` and `torch_compile` to all be enabled
on CUDA, and it refuses to continue when CUDA Inductor/Triton is unavailable.
An eager run is not accepted as production compile verification.

`OptimizeRuntime` records actual per-iteration call paths in
`compile_execution` diagnostics (only when `torch_compile` is enabled):

- `compiled_initialized` and `privileged_critic_eager`;
- compiled/eager call counts for `actor_train`, `actor_eval`, `critic_train`
  and `critic_eval`;
- eager reasons, including `compiled_function_unavailable`, `uncompiled_input`
  (for example a history longer than the compiled cache) and `runtime_fallback`.

The stack validator fails if Actor training/evaluation has any eager call, if
initialization fell back, or if a Full Critic left the compiled path. The
Privileged Critic intentionally stays eager; its eager path is asserted
instead of silently being counted as compiled.

The Colab smoke script exposes the same settings for an end-to-end T4 run:
`MAHJONG_RL_CRITIC_ARCHITECTURE=privileged`, `MAHJONG_RL_AMP=1`,
`MAHJONG_RL_LENGTH_BUCKETING=1`, `MAHJONG_RL_CUDA_GRAPHS=1`,
`MAHJONG_RL_PACKED_ATTENTION=1`, `MAHJONG_RL_TORCH_COMPILE=1` and
`MAHJONG_RL_GRADIENT_PROBE_INTERVAL`. When compile is requested, the smoke
script reads `compile_execution` from the committed diagnostics and fails on
any Actor eager fallback.

## Full vs Privileged same-condition comparison

Use the existing fixed-rollout tool for numerical parity and runtime comparison
on one Actor rollout:

```sh
python scripts/check_ppo_amp.py RUN_DIR --games 32 --repeats 3 \
  --torch-compile --critic-architectures full,privileged
```

The tool reconstructs the same fixed rollout once and evaluates each requested
architecture on identical rows and seeds. It reports:

- recompute/AMP/temporal/packed-padded/attention/native-promotion parity;
- Actor and Critic first-minibatch gradients and two-epoch update deltas across
  packed, padded and Inductor modes;
- median Optimize seconds, rows/s, `gpu_memory_snapshot` peak allocated and
  reserved bytes, and per-section Optimize stage timings;
- `gradient_probe.seconds` and the direct measure of the Actor gradient probe
  overhead relative to Optimize;
- `compile_execution` per mode and a hard failure if a compiled Actor silently
  falls back.

The same script works on a single run directory with either `full` or
`privileged` committed architecture.

## Frozen Actor / Critic validation

`scripts/validate_aac.py frozen` freezes a supplied Actor (default Baseline v3
`p0`) and:

1. Collects 4N learner games on disjoint train, validation and independent
   reference train seeds once; every Critic variant reuses the exact same
   ordered training and validation rows (fingerprints are checked).
2. Trains only the Critic through the existing warmup Optimize path
   (`ppo_step=None`), so no Actor update, Actor optimizer step or Actor `.grad`
   occurs. Any such change aborts the report.
3. Evaluates every variant on the same ordered validation samples and reports
   validation EV, per-trajectory paired squared-error differences with 95% CI,
   initial/final validation EV and train pre/post-update vs validation EV gaps.
4. Runs gradient diagnostics at the fixed Actor using the final Critic's GAE
   advantages and reports variance, mean-gradient norm, sample-covariance noise
   ratio, normalization sensitivity and cosine direction against an independent
   larger Monte Carlo reference rollout with bootstrap sampling uncertainty.

Capacity and optimizer probes are controlled by a variant JSON file, for
example:

```json
{
  "full_control": {"critic_architecture": "full"},
  "privileged": {"critic_architecture": "privileged"},
  "privileged_large": {
    "critic_architecture": "privileged",
    "critic_d_model": 128,
    "critic_layers": 2,
    "critic_ffn_hidden": 256
  },
  "full_lr_wd": {
    "critic_optimizer": {"lr": 1e-4, "weight_decay": 0.05},
    "minibatch_size": 1024
  }
}
```

Example run (add `--disable-compile` or an explicit config on a host without
Triton; do not treat that as production compile verification):

```sh
python scripts/validate_aac.py frozen \
  --checkpoint artifacts/rl-baseline-v3/models/p0.pt \
  --variants variants.json --out runs/aac-frozen.json
```

Gradient diagnostics compare both rollout-normalized GAE and raw GAE gradients
on the same Actor, paired trajectories and game-group partition; the independent
Monte Carlo reference is reported with both normalized and raw MC returns. The
reference sampling uncertainty is bootstrapped over disjoint reference game
groups. Diagnostics use only `torch.autograd.grad` and local RNGs, so model
parameters, optimizer state, `.grad` fields and training RNG streams remain
unchanged.

## Pre-registered PPO ablation protocol

### Controls and resolved configuration audit

The legacy Baseline v3 manifest omits some fields. Parsing its raw configuration
with the current `TrainConfig` yields the effective legacy control:

- `critic_architecture = "full"` (omitted, not privileged);
- `critic_optimizer = {lr: 5e-4, weight_decay: 0.01, fused: true}` (AdamW
  default weight decay, not `0.05`);
- `critic_lr_schedule` constant, `actor_gradient_probe_interval = 0`;
- `amp = true`, `length_bucketing = true`, `cuda_graphs = true`,
  `packed_attention = true`, `torch_compile = true`, `kl_coef = 0.0`,
  `gae_lambda = 0.95`;
- `games_per_iteration = 256`, `minibatch_size = 768`, 8 warmup + 512 PPO
  iterations (131,072 PPO learner games).

The primary control is the validated Full-tuned Critic configuration: the four
documented validation-only overrides `games_per_iteration = 512`,
`minibatch_size = 1024`, `critic_optimizer.lr = 1e-4`,
`critic_optimizer.weight_decay = 0.05`, with PPO iterations and schedule
horizons scaled to keep 131,072 PPO games (plus 8 warmup iterations = 4,096
extra games). All ablation arms additionally fix
`actor_gradient_probe_interval = 16` as a non-semantic diagnostic. The manifest
stores both raw and fully resolved configurations and their SHA-256 hashes.

### Controlled matrix and contrasts

Four arms are pre-registered on identical Actor initialization, data budget,
optimizer, runtime, seeds and evaluation cohorts:

| Arm | Critic | GAE lambda |
| --- | --- | --- |
| `full_tuned_lambda095` | Full-tuned (primary control) | 0.95 |
| `full_tuned_lambda100` | Full-tuned | 1.0 |
| `privileged_lambda095` | Privileged | 0.95 |
| `privileged_lambda100` | Privileged | 1.0 |

Pre-declared contrasts are lambda effects within Full and within Privileged,
Privileged-vs-Full at each lambda, and the interaction
`(Privileged_1.0 - Full_1.0) - (Privileged_0.95 - Full_0.95)`. The interaction
separates a general lambda effect from an AAC-specific interaction; it does
not isolate privileged information from architecture/capacity without the
deferred small-public matched control.

### Budgets and evaluation

- **Equal games:** each arm commits 135,168 total learner games (4,096 warmup
  + 131,072 PPO) across three training replicates and is evaluated once.
- **Equal GPU time:** measure Full-tuned lambda 0.95 committed-training wall
  time on the same runtime; run each arm until its own committed-training wall
  time reaches that target, record actual games/iterations, and evaluate the
  last committed checkpoint. Equal-games and equal-time conclusions are
  reported separately and never mixed.
- **Tuning split:** only native Validation split seeds may be used for tuning,
  selection or threshold decisions. The manifest pins a 4,096-deal Validation
  cohort.
- **Confirmation cohort:** formal confirmation uses a fresh 4,096-deal Test
  cohort in `[200000000, 200100000)`, disjoint from the Baseline v3 Test range
  `[100000000, 100100000)` and from all training seed intervals.
- **Training-seed audit:** three new replicates use `run_seed` 7/17/29 and
  `train_seed_start` 20,000,000 / 20,400,000 / 20,800,000. Actual consumed
  native train-seed intervals are audited and disjoint from each other and all
  Baseline v3 intervals. Arms within a replicate intentionally share the same
  paired training-deal stream; the audit records this explicitly.

`mahjong-eval analyze` comparability checks remain mandatory for all Arena
runs. Deal-paired 95% intervals quantify fixed-checkpoint Test-deal sampling
uncertainty; training-seed Student-t intervals across the three replicate
means quantify training-seed dispersion. They are reported separately.

### Pre-registered acceptance criteria

Primary endpoint: matched-replicate direct 2v2 score difference against the
Full-tuned lambda 0.95 control on the 4,096-deal fresh Test cohort, in signed
per-seat score per deal (the same 12-seat-score/block convention as
`rl/reference/baseline-v3/test-blocks.csv`). Pre-registered practical
non-inferiority margin: `delta = 0.02`.

- **Superiority:** deal-paired 95% CI lower > 0, all three replicate point
  estimates > 0, and training-seed Student-t 95% CI lower > 0. If the deal CI
  excludes zero but the training-seed interval crosses zero, label the result
  deal-supported but training-seed-limited, not confirmed superiority.
- **Non-inferiority:** deal-paired 95% CI lower > -delta and training-seed
  Student-t 95% CI lower > -delta.
- **Regression / fallback:** deal-paired 95% CI upper < 0, or deal-paired 95%
  CI lower <= -delta, or training-seed Student-t 95% CI upper < 0; reject the
  variant and fall back to the Full-tuned lambda 0.95 control.
- **Invalid runs:** nonfinite state, checkpoint/history failure, validation
  contamination, Test cohort reuse, seed interval overlap, or missing pairing
  fingerprints invalidate the run before any strength decision.
- **Guard:** higher Critic EV, lower Actor gradient noise, or a lambda
  interaction is mechanism evidence only, never sufficient proof of playing
  strength gain or absence of bootstrap bias. Current Full/Privileged
  differences must not be attributed solely to privileged information; the
  small-public matched control and History-privileged Critic remain deferred
  research items.
