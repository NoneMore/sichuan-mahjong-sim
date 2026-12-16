# AAC controlled validation and experiment protocol

This document defines the controlled validation infrastructure and the
pre-registered follow-up protocol for [Asymmetric Actor-Critic](asymmetric-critic.md).
It prepares mechanism checks and PPO ablations; it does not by itself establish
playing-strength gains, bootstrap-bias properties, or a new baseline.

The machine-readable protocol manifest is
[`rl/reference/aac-validation-protocol/manifest.json`](../rl/reference/aac-validation-protocol/manifest.json).
It records resolved configurations, sources, budgets, seed audits, evaluation
cohorts and acceptance criteria. Check it without a GPU (omit `--check` to
print the generated JSON):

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
- actual Optimize packed layout and learner rows served by CUDA Graph replay;
- reasons for eager calls, including inputs outside the compiled history cache,
  runtime failures and compiler bypass (the callable returned without tracing).

Both warmup and PPO must use packed Optimize and graph replay for all eligible
learner decisions. The Full Critic must execute compiled training and evaluation;
the Privileged Critic must do both eagerly. PPO additionally requires compiled
Actor training and evaluation with no eager calls. This checks dispatch through
Torch Compile, not that every operation was fused into a single graph.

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

The tool collects one rollout. Multi-architecture comparisons start both
Critics fresh, with the same Actor, reference and Actor optimizer state. A
single matching architecture restores the committed Critic as well. It reports:

- recompute/AMP/temporal/packed-padded/attention/native-promotion parity;
- Actor and Critic first-minibatch gradients and update deltas over the run’s configured epochs across
  packed, padded and Inductor modes;
- median Optimize seconds, rows/s, `gpu_memory_snapshot` peak allocated and
  reserved bytes (process-wide, including other resident modes), incremental
  peaks, and host section timings. Only the overall Optimize and probe times
  synchronize CUDA; nested section timings are not GPU kernel times;
- `gradient_probe.seconds` and the direct measure of the Actor gradient probe
  overhead relative to Optimize with the scheduled probe disabled;
- `compile_execution` per mode and a hard failure if a compiled Actor silently
  falls back.

The same script works on a single run directory with either `full` or
`privileged` committed architecture.

## Frozen Actor / Critic validation

`scripts/validate_aac.py frozen` freezes a supplied Actor (default Baseline v3
`p0`) and:

1. Collects 4N games once on disjoint train, Validation and reference (train)
   deals, using separate action RNG streams. Every variant reuses the same
   ordered rows. The MC reference needs only public Actor inputs and rewards.
2. Fits only the Critic through warmup Optimize (`ppo_step=None`). Actor
   parameter changes, optimizer state or gradients abort the report.
3. Reports initial/final Validation EV, train pre/post-update EV and the gap
   to Validation. Paired MSE reduction weights each trajectory equally; its
   approximate 95% normal interval clusters the seats of each game together.
4. Computes GAE gradients on **held-out Validation games**, not the Critic
   fitting rows. The MC direction and bootstrap use independent reference
   games. Both cohorts require at least two games with eligible rows.
   Zero-norm gradients have no defined direction.

The first named variant is the paired control. Use a JSON object of named
overrides for capacity and optimizer probes, for example:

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

Example run (use `--disable-compile` without Triton or `--device cpu` without
CUDA; neither is production compile verification):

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

The legacy Baseline v3 manifest omits some fields. Resolving its raw settings
with current training defaults yields the effective legacy control:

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

Each arm starts from the pinned Baseline v3 P0. The resolved arm configurations
are templates: override **both** `run_seed` and `train_seed_start` from
`evaluation.training_seed_design.seed_audit.new_replicate_intervals` for each
replicate. Keep optimizer, runtime and evaluation cohorts matched:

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

- **Equal games:** each arm commits 135,168 learner games (4,096 warmup
  + 131,072 PPO) **per replicate** and is evaluated once per replicate.
- **Equal GPU time:** for each replicate sum the control's equal-games
  `performance[].iteration_seconds` (plan through checkpoint write, including
  warmup, graph capture, compilation and scheduled probes, excluding startup,
  downtime and evaluation). Match hardware, software and cold cache conditions.
  Keep the last commit **at or below** this budget, retaining the preceding
  checkpoint before crossing it. Report target, elapsed, slack, games and PPO
  steps. Re-audit all consumed seeds, including any overshoot. The manifest's
  audited ranges cover equal games only.
- Use the same training prefix for both endpoints. Extend `ppo_iterations`
  if necessary, never restart or rescale by time: 8 warmups, then zero-based
  PPO steps, Actor cosine LR to 0.2x at step 256, linear entropy to zero at
  step 96, both clamped thereafter, constant Critic LR. Never pool endpoints.
- **Tuning split:** only native Validation split seeds may be used for tuning,
  selection or threshold decisions. The manifest pins a 4,096-deal Validation
  cohort.
- **Confirmation cohort:** formal confirmation uses a fresh 4,096-deal Test
  cohort in `[200000000, 200100000)`, disjoint from the Baseline v3 Test range
  `[100000000, 100100000)` and from all training seed intervals.
- **Training-seed audit:** three new replicates use `run_seed` 7/17/29 and
  `train_seed_start` 20,000,000 / 20,400,000 / 20,800,000. Actual consumed
  native train-seed intervals must be disjoint from each other and all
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

Use the candidate's 12 seat scores divided by 12 per direct block (not
twice that value by subtracting its zero-sum opponent). Average across the
three matched replicates within deal for the deal CI; use the three replicate
means for the seed CI. Exclude invalid runs first, then classify in order:

1. **Regression:** either 95% upper bound < 0, even for a small loss inside
   the margin. Name the supporting source; only two negative upper bounds
   confirm regression across both uncertainty sources.
2. **Superiority:** both lower bounds > 0 and all three replicate estimates
   positive. A positive deal interval with a seed interval spanning zero
   is deal-supported but seed-limited, not confirmed superiority.
3. **Non-inferiority:** both lower bounds > -delta.
4. **Inconclusive:** otherwise. In particular, a lower bound <= -delta
   fails to establish non-inferiority; it does not establish regression.

### AAC success and selection

For each required budget, also pair candidate and matched control scores
against **each** fixed opponent (native Teacher and pinned P0) by deal and
replicate. Both candidate-minus-control differences must pass non-inferiority
without regression. Absolute wins against a reference do not meet this gate.

- **Sample efficiency:** equal-games direct superiority and both equal-games
  reference gates.
- **Compute efficiency:** equal-games direct non-inferiority without regression,
  **at least 10%** median paired throughput gain over the three replicates,
  equal-time direct superiority and both reference gates at both budgets.
  Compute each gain as candidate/control minus one using total equal-games
  learner games divided by committed seconds above, not Optimize rows/s.
  The 10% threshold is a practical deployment requirement, not a smoke estimate.

Apply these same gates on the pinned Validation cohort to the two Privileged
arms only. Prefer a qualifying sample path, then compute. Within a path choose
the highest direct panel mean at its superiority budget, breaking exact ties
in favor of lambda 0.95. Lock one arm, path and checkpoint identities before
opening Test. With no qualifier, skip Test. Confirm only that path once on
fresh Test; never switch arms or paths after seeing Test. **Fallback** means
retain Full-tuned lambda 0.95 if any required gate is unmet, including missing
or inconclusive evidence. Report the reason separately from strength.

- **Invalid runs:** nonfinite state, checkpoint/history failure, validation
  contamination, Test cohort reuse, seed interval overlap, or missing pairing
  fingerprints invalidate the run before any strength decision.
- **Guard:** higher Critic EV, lower Actor gradient noise, or a lambda
  interaction is mechanism evidence only, never sufficient proof of playing
  strength gain or absence of bootstrap bias. Current Full/Privileged
  differences must not be attributed solely to privileged information; the
  small-public matched control and History-privileged Critic remain deferred
  research items.
