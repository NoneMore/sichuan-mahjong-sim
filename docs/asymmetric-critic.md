# Asymmetric Actor-Critic training (experimental)

Asymmetric Actor-Critic (AAC) is an opt-in training path for the
[RL Baseline v3](../rl/README.md#rl-baseline-v3-encoding-v2-transformer)
Transformer. It does not establish a new baseline or a playing-strength gain.

## Scope and design

The default `full` Critic keeps the original value network. The `privileged`
Critic (schema v2) uses 32 fixed tokens (1 global, 4 player, and 27 tile
tokens). Concealed hands are processed by a seat-and-suit-shared 1D ConvNet
along the 9 ranks of each suit (conditioned on each seat's public missing suit)
and fused residually onto the aligned 27 tile tokens and 4 player tokens
together with passed-Hu locks and completed exchange triples. It has no history
sequence or candidate scorer. The Actor, player-visible encoding and Actor-only
policy export are unchanged. The default two layers allow token-to-token
attention before the final layer updates only the global token.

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
  "critic_layers": 2,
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
  T4 smoke logs predate the warmup, graph-row and compiler-bypass checks in
  `c9051c7`. The rerun below covers those checks and the final protocol,
  shared seed scanner and single-run report compatibility changes.

### PR #74 T4 verification (Privileged schema v1)

Source identity (Git trees, independent of subsequent documentation):
`rl` `e44338e1f1e9f7d9eae5c2023feace38b89a466c`,
`scripts` `efa5d420be3a6fba7b0bf9c50ed54e282254e982`, unchanged BC and
`mahjong_eval` release wheel from `prebuilt-46efe998ce64` (no native or
Arena changes). Linux Colab Tesla T4, driver 580.82.07, Python 3.13.18,
PyTorch 2.14.1+cu130, Triton 3.8.0, OMP/MKL threads 1.

Ran `scripts/validate_aac.py stack` from Baseline v3 P0 with the bundled
v1-p704 opponent, changing only `critic_architecture` between runs. Seed 7,
train cursor 0, 16 games per iteration, AMP, length bucketing, CUDA Graphs,
packed Optimize and Inductor. In **both** runs graph replay served 570/570
warmup and 571/571 resumed PPO learner rows. Actor train/eval compiled 2/2
calls respectively in PPO, zero eager. Critic train/eval ran twice each per
phase, compiled for Full and intentionally eager for Privileged. Both verified
two history entries, exported identical-to-commit Actor weights and completed
six Arena games against Teacher on Validation deal 2.

The [fixed-rollout command](aac-validation-protocol.md#full-vs-privileged-same-condition-comparison)
used the Privileged run's `rl_last.pt` (SHA-256
`86bad676b376fb1b4cc49674c68b4fce51964d08b7c4ce3048af6e30d8027428`),
32 shared 4N games, 1,455 rows, fresh Critics, KL 0, two epochs, minibatch
1,024. Median Optimize seconds over three timed repeats after warmup:

| Critic | Packed eager | Padded eager | Packed compiled | Padded compiled | Packed compiled rows/s | Peak allocated/reserved (GB)¹ | Probe (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0.788 | 1.659 | 0.536 | 1.290 | 2,712 | 1.92 / 9.95 | 0.311 |
| Privileged | 0.498 | 1.010 | 0.369 | 0.831 | 3,948 | 1.85 / 6.78 | 0.313 |

¹ Packed compiled, process-wide. Probe timed separately. Architectures ran
sequentially, Full first; these are not end-to-end throughput estimates.
Both had recomputed ratios 0.98605–1.01074, zero clipped rows, zero packed
vs padded forward differences and no reported skipped updates. Across both
layouts and architectures, compiled vs eager minimum gradient/update cosines
were 0.9999928/0.9999898; maximum absolute differences were 2.96e-4/1.83e-4.
The single-architecture restore also returned matching legacy skip counts
(16 games, 712 rows, one repeat). No strength or efficiency gate was tested.

Report SHA-256 (Full stack, Privileged stack, fixed rollout respectively):

```text
07af0a87e8f9f16c6147faddd73f4f31f1b6673a90bf95a52292eb345a603d6f
3c4b01419bb23351e953088277f9da6dffa2089728d82e95dc169fa16f1cac7f
65f5d7d652f590d8a82514093ad254b72d06a03ee236c2bd57756ad58b101b77
```

### Earlier measurements

[PR #73](https://github.com/NoneMore/sichuan-mahjong-sim/pull/73) records
the local RTX 2070 throughput smoke test comparing `2c6314f` and `795d696`.
Those single-seed measurements cover only those revisions, not steady-state
performance or playing strength. High Critic EV, low gradient noise or a
lambda ablation result is not sufficient evidence of a playing-strength gain
or of bootstrap bias; current Full/Privileged differences cannot be attributed
to privileged information without the deferred matched control.
