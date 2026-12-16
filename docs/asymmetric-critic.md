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

See [AAC controlled validation and protocol](aac-validation-protocol.md) for
production-stack checks, fixed-rollout Full/Privileged comparisons, frozen
Actor studies and the pre-registered PPO ablations.

## Completed validation

- Verified pre-action snapshot alignment, exclusion of forced actions and
  isolation of staged responses. With the same Actor and sampling seed,
  enabling privileged collection preserved sampled actions and log probabilities.
- Verified batched value ordering, gradient-probe non-interference, CPU
  recovery and replay, Actor-only export, and rejection of incompatible
  Critic head counts even when parameter shapes match.
- The initial [PR #74](https://github.com/NoneMore/sichuan-mahjong-sim/pull/74)
  checks exercised the combined privileged stack and fixed-rollout comparison
  on Colab T4 with Inductor/Triton. These were execution and numerical checks,
  not strength evidence or verification of subsequent changes.

[PR #73](https://github.com/NoneMore/sichuan-mahjong-sim/pull/73) records
the local RTX 2070 throughput smoke test comparing `2c6314f` and `795d696`.
Those single-seed measurements cover only those revisions, not steady-state
performance or playing strength. High Critic EV, low gradient noise or a
lambda ablation result is not sufficient evidence of a playing-strength gain
or of bootstrap bias; current Full/Privileged differences cannot be attributed
to privileged information without the deferred matched control.
