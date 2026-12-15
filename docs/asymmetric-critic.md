# Asymmetric Actor-Critic training (experimental)

Asymmetric Actor-Critic (AAC) is an opt-in training path for the
[RL Baseline v3](../rl/README.md#rl-baseline-v3-encoding-v2-transformer)
Transformer. It does not establish a new baseline or a playing-strength gain.

## Scope and design

The default `full` Critic keeps the original value network. The `privileged`
Critic uses 36 tokens: the public global, player and tile tokens plus one
hidden token per seat. It has no history sequence or candidate scorer.
The Actor, player-visible encoding and Actor-only policy export are unchanged.

The [training observer](../online/README.md) supplies a separate pre-action
snapshot only for accepted, non-forced learner decisions. It contains
concealed hands, passed-Hu locks and completed exchange triples in
actor-relative seat order. During joint responses, a declined Hu affects
that player's follow-up offer immediately, but its new lock stays hidden
from later responders until arbitration.
Unfinished exchanges, wall order and future draws are never inputs.

Both Critics evaluate the fresh rollout in batches before GAE, outside the
sampling graphs. Evaluation and PPO share one device table; values return
to trajectory order after length bucketing. Privileged warmup skips history
and candidate uploads.

## Configuration

To enable AAC, add `"critic_architecture": "privileged"` to an Encoding v2
training configuration. The following fragment also shows the default
Critic dimensions and enables the optional gradient probe:

```json
{
  "critic_architecture": "privileged",
  "critic_d_model": 64,
  "critic_layers": 1,
  "critic_heads": 4,
  "critic_ffn_hidden": 128,
  "actor_gradient_probe_interval": 16
}
```

See [training options](../rl/README.md#configuration) for constraints and
[recovery](../rl/README.md#recovery-and-diagnostics) for checkpoint compatibility.

## Diagnostics

Per-iteration diagnostics include existing metrics plus:

- `out_of_sample_explained_variance`: explained variance of the pre-update
  Critic's batched values on that iteration's fresh rollout against Monte Carlo
  returns, before any optimizer step. The post-update `explained_variance` is
  retained separately.
- `actor_grad_norm_mean` / `actor_grad_norm_variance` and
  `critic_grad_norm_mean` / `critic_grad_norm_variance`: mean and population
  variance of per-minibatch gradient norms in the iteration. These measure
  update magnitudes, not gradient vector variance.

When `torch_compile` is enabled, per-iteration diagnostics also include
`compile_execution`: actual compiled/eager call counts and eager reasons for
Actor/Critic training and evaluation, plus whether the privileged Critic stayed
eager. Production validation must reject any Actor eager fallback rather than
only checking that compile initialized.

Set `actor_gradient_probe_interval` to a positive N to measure gradient
noise before every Nth PPO update. The default (0) disables the probe.
The probe randomly partitions games into up to four disjoint groups using
a local seed (run seed + zero-based PPO step). It samples equal
numbers of eligible rows without replacement within each group, capped at
128, the smallest pool size and the configured minibatch size. With fewer
than two games it reports zero groups and no estimate.

At the fixed pre-update Actor, each group gradient is the FP32 mean of
`-advantage * grad(log pi(action | public observation))` using the same
rollout-normalized GAE advantages, without KL, entropy, clipping or optimizer
steps. `actor_gradient_variance` is the trace of the sample covariance of
these group gradients (sum of squared deviations from their vector mean
divided by K−1). `actor_gradient_noise_ratio` divides it by
`actor_gradient_mean_norm_sq` (null ratio at zero signal). Compare like
`actor_gradient_groups` and `actor_gradient_rows_per_group`; this is not
a per-decision IID variance estimate. The profile reports
`optimize.actor_gradient_probe_seconds`.

## Controlled validation and protocol

The controlled infrastructure and pre-registered follow-up protocol are
documented in [AAC controlled validation and protocol](aac-validation-protocol.md):

- `scripts/validate_aac.py stack` runs the combined CUDA AMP + CUDA Graphs +
  packed attention + Torch Compile stack through training, resume, history
  verification, Actor-only export and Arena inference. It requires a real
  Inductor/Triton runtime and rejects silent Actor eager fallback.
- `scripts/check_ppo_amp.py --critic-architectures full,privileged
  --torch-compile` compares both Critic architectures on one fixed rollout,
  reporting numerical parity, throughput, memory, Optimize stage timing,
  gradient-probe overhead and actual compile execution paths.
- `scripts/validate_aac.py frozen` freezes an Actor (Baseline v3 P0 by default),
  trains only Full/Privileged and capacity/optimizer Critic variants on the
  same rollout and strictly paired validation samples, verifies zero Actor
  updates/side effects, and reports out-of-sample/validation EV plus gradient
  variance, noise ratio, normalization sensitivity and direction cosine
  against an independent large-sample Monte Carlo reference with sampling
  uncertainty. It uses the existing PPO/warmup runtime instead of changing
  formal PPO probe triggers.
- The checked-in [protocol manifest](../rl/reference/aac-validation-protocol/manifest.json)
  audits the legacy Baseline v3 resolved configuration, fixes the Full-tuned
  primary control, Full/Privileged x GAE lambda 0.95/1.0 contrasts, equal-game
  and equal-GPU-time budgets, Validation-only tuning, a fresh Test cohort,
  disjoint training seed intervals, and superiority/non-inferiority/fallback
  criteria. Deal-paired uncertainty and training-seed dispersion are reported
  separately.

## Completed validation

- Verified pre-action snapshot alignment, exclusion of forced actions and
  isolation of staged responses. With the same Actor and sampling seed,
  enabling privileged collection preserved sampled actions and log probabilities.
- Verified batched value ordering, gradient-probe non-interference, CPU
  recovery and replay, Actor-only export, and rejection of incompatible
  Critic head counts even when parameter shapes match.
- Verified the privileged combined AMP/graph/packed/compile production stack
  end to end on Colab T4 with actual CUDA Inductor/Triton: warmup, PPO commits,
  resume, history verification, Actor-only export and 2v2 Arena inference all
  completed with compiled Actor training/evaluation and zero Actor eager
  calls; the Privileged Critic recorded its expected eager path. On the local
  RTX 2070 without Triton, the stack validator fails explicitly rather than
  substituting eager execution; the explicit compile-hook tests still assert
  the same path checks.
- Ran the fixed-rollout Full-vs-Privileged comparison with actual Inductor on
  Colab T4: zero skipped updates, compiled-vs-eager gradient/update cosines
  above 0.9999, expected full-Critic compile and privileged-Critic eager
  paths, plus throughput, memory, stage timing and gradient-probe overhead
  measurements. Ran frozen-Actor paired Critic and gradient-quality
  diagnostics for P0 on the local RTX 2070, including raw/normalized GAE,
  Monte Carlo reference bootstrap uncertainty and zero Actor/optimizer/RNG
  side effects. These narrow checks are not playing-strength evidence.
- Added tests for frozen-Actor pairing, zero Actor/optimizer/grad/RNG side
  effects, Critic capacity/optimizer probes, gradient normalization and
  Monte Carlo reference sampling uncertainty, and protocol manifest/seed audits.

[PR #73](https://github.com/NoneMore/sichuan-mahjong-sim/pull/73) records
the local RTX 2070 throughput smoke test comparing `2c6314f` and `795d696`.
Those single-seed measurements cover only those revisions, not steady-state
performance or playing strength. High Critic EV, low gradient noise or a
lambda ablation result is not sufficient evidence of a playing-strength gain
or of bootstrap bias; current Full/Privileged differences cannot be attributed
to privileged information without the deferred matched control.
