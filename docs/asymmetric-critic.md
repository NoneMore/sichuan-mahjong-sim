# Asymmetric privileged Critic (experimental)

This document defines an opt-in training configuration built on the
[RL Baseline v3](../rl/README.md#rl-baseline-v3-encoding-v2-transformer) recipe.
It is an experimental candidate, **not** a confirmed Baseline v4.

## Scope and design

The default `full` Critic keeps the original value network. With Encoding v2,
set `critic_architecture` to `privileged` to train a 36-token Critic: the
public global, player and tile tokens plus one hidden token per seat. It
has no history sequence or candidate scorer. The Actor, player-visible
encoding, and Actor-only policy export are unchanged.

The [training observer](../online/README.md) supplies a separate pre-action
snapshot only for accepted, non-forced learner decisions. During joint
responses, a declined Hu affects that player's follow-up offer immediately,
but its new lock stays hidden from later responders until arbitration.
Unfinished exchanges, wall order and future draws are never inputs.

Both Critics evaluate the fresh rollout in batches before GAE, outside the
sampling graphs. Evaluation and PPO share one device table; values return
to trajectory order after length bucketing. Privileged warmup skips history
and candidate uploads. See [training options](../rl/README.md#configuration) for model
dimensions, compilation and recovery.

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

Set `actor_gradient_probe_interval` to a positive N (for example 16) in every
arm to measure gradient noise before every Nth PPO update. Default 0 disables
the extra work. The probe randomly partitions games into up to four disjoint
groups using a local seed (run seed + zero-based PPO step). It samples equal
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
`optimize.actor_gradient_probe_seconds`; include probe time in run budgets.

These diagnostics guide interpretation; they are not substitutes for Arena
strength.

## Joint experiment protocol

Before collection, register the deal cohorts, game and GPU-time budgets,
strength criteria and diagnostic tolerances. Do not select or prune factors
one at a time. Use a full-factorial design over
Critic architecture × `actor_lr` × `gae_lambda` so interaction effects are
estimable:

| Factor | Levels |
| --- | --- |
| Critic architecture | `full` (control); `privileged` `(d_model=64, layers=1, heads=4, ffn_hidden=128)`; `privileged` `(d_model=96, layers=2, heads=4, ffn_hidden=192)` |
| `actor_optimizer.lr` | `6e-6`, `1.2e-5`, `2.4e-5` with the Baseline v3 cosine schedule (`end_factor=0.2`) |
| `gae_lambda` | `0.90`, `0.95`, `0.98` |

Hold all other Baseline v3 settings, initial `p0`, frozen `v1-p704`, seed
splits, collection batches, and evaluation plans fixed. Use paired training
seeds (`7`, `17`, `29`, `train_seed_start` `6,000,000`, `6,200,000`,
`6,400,000`) for each arm and preserve every run directory/timing log. The
existing chained Colab runner (`colab/scaling.py`) accepts an arm's full
configuration through `MAHJONG_RL_CONFIG_JSON` and records per-chunk timing
used by its `gpu_hours` accounting; give every arm a distinct
`MAHJONG_EXP_ID`. A reduced fractional design is acceptable only if its
aliasing is fixed before collection and all main effects and the Critic ×
learning-rate and Critic × `gae_lambda` interactions remain estimable.

### Acceptance evidence

1. **Arena strength** on the frozen held-out validation/test deal cohort, with
   deal-paired confidence intervals against the Baseline v3 panel, `v1-p704`,
   `p0`, and the native Teacher. Report all pre-registered arms and seeds, not
   only the best one.
2. **Equal-game learning curves** from frozen snapshots at the same committed
   game budgets (for example P128/P256/P512) evaluated on the same deals.
3. **Equal-GPU-time learning curves** using recorded invocation timing (the
   existing `colab/scaling.py` timing and `gpu_hours` accounting) to compare
   strength and reached checkpoint at matched wall/GPU time, not only equal
   games.
4. **Diagnostic curves** for `out_of_sample_explained_variance` and gradient
   vector variance alongside the strength curves. Report compute cost and
   throughput with each configuration.

Accept only configurations that improve the pre-registered strength criteria
on the paired cohorts at both equal games and equal GPU time without degrading
the diagnostic curves beyond the declared tolerance. Until that confirmation,
keep this feature experimental and do not publish a Baseline v4 manifest.

## Example configuration fragment

```json
{
  "critic_architecture": "privileged",
  "critic_d_model": 64,
  "critic_layers": 1,
  "critic_heads": 4,
  "critic_ffn_hidden": 128,
  "actor_optimizer": {"lr": 1.2e-5},
  "actor_lr_schedule": {"kind": "cosine", "horizon": 512, "end_factor": 0.2},
  "gae_lambda": 0.95
}
```
