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

### Seed-7 four-arm PPO ablation (Privileged schema v2, Validation only)

Executed the pre-registered `Full-tuned` / `Privileged` (schema v2, `[2, 64, 2, 4, 128]`,
127,825 params) × `gae_lambda` `0.95` / `1.0` matrix on replicate `seed-7`
(`train_seed_start = 20,000,000`, `critic_lr = 1e-4`, `weight_decay = 0.05`,
`games_per_iteration = 512`, `minibatch_size = 1024`, `8 warmup + 256 PPO` =
135,168 equal-games learner games) at commit `1e4d6a4f8a81` (`prebuilt-1e4d6a4f8a81`)
on Colab Tesla T4 (driver `580.82.07`, Python `3.13.18`, PyTorch `2.14.1+cu130`,
Triton `3.8.0`, cold Inductor/Triton cache per arm, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`). `scripts/validate_aac.py stack` first passed on the same
runtime (570/570 warmup and 571/571 PPO graph rows, zero Actor eager calls).
All four arms passed `verify-history`, had zero nonfinite diagnostics, zero
Actor/Critic skips, zero Actor eager calls, 99.92–99.93% CUDA Graph replay, and
zero training-seed overlaps (including equal-GPU-time overshoot).

All 25 paired 2v2 Arena matchups (4,096 pinned Validation deals, `seeds_sha256`
`c306e3b9357e51e4...`, 614,400 games total) ran on one clean local runtime
(`1e4d6a4f8a81`, RTX 2070, `mahjong-eval analyze` comparability passed). Fresh
Test (`[200000000, 200100000)`) was not accessed. Scores below are signed
per-seat score per deal (`delta = 0.02`); 95% CIs are deal-paired Validation
intervals only (`n = 1` replicate cannot estimate training-seed `df = 2` CIs):

| Arm | Eq-Games T4 Time (Throughput) | Eq-Time PPO Steps (Elapsed / Slack) | Tail-16 OOS EV (Gap) | Probe Mean NR | Direct vs `F095` Eq-Games [95% CI] | Direct vs `F095` Eq-Time [95% CI] | vs Teacher Eq-Games / Eq-Time | vs `p0` Eq-Games / Eq-Time |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| `full_tuned_lambda095` | 3380.8s (39.98 g/s) | 256 (3380.8s / 0.0s) | 0.3330 (+0.0442) | 4.243 | — (control) | — (control) | `+0.2206` / `+0.2206` | `+0.0317` / `+0.0317` |
| `full_tuned_lambda100` | 3398.5s (39.77 g/s) | 254 (3376.9s / 3.9s) | 0.3277 (+0.0501) | 4.268 | `-0.0003 [-0.0231, +0.0225]` | `+0.0003 [-0.0226, +0.0233]` | `+0.1908` / `+0.1937` | `+0.0420` / `+0.0456` |
| `privileged_lambda095` | 2705.8s (49.96 g/s, +25.0%) | 332 (3378.3s / 2.5s) | 0.3557 (+0.0216) | 4.035 | `-0.0020 [-0.0244, +0.0204]` | `-0.0084 [-0.0310, +0.0142]` | `+0.2018` / `+0.2048` | `+0.0190` / `+0.0231` |
| `privileged_lambda100` | 2451.3s (55.14 g/s, +37.9%) | 350 (3247.8s / 133.0s¹) | 0.3544 (+0.0180) | 4.292 | `-0.0054 [-0.0285, +0.0177]` | `-0.0067 [-0.0296, +0.0161]` | `+0.2065` / `+0.2099` | `+0.0274` / `+0.0281` |

¹ `privileged_lambda100` crossed the `3380.8s` budget at PPO 351 due to a
171.2s mid-run Inductor shape recompile (`3247.8s -> 3419.0s`), so PPO 350 was
retained per protocol. Arms ran across three identical-spec T4 VMs due to
Colab proxy session limits (VM_A: `F095`; VM_B: `F100` & `P095`; VM_C: `P100`).

- **Contrasts (`(P100 - F100) - (P095 - F095)`)**: vs Teacher `+0.0345 ± 0.0180`
  (`[-0.0008, +0.0697]` eq-games, driven by `F100 - F095 = -0.0298 [-0.0546, -0.0049]`
  rather than `P100` beating `F095`), vs `p0` `-0.0019 ± 0.0193`, direct 2v2
  `-0.0132 ± 0.0161` eq-games / `-0.0017 ± 0.0161` eq-time.
- **Decision (Fallback)**: Privileged v2 improved OOS EV (`+0.022–0.027`),
  halved the Critic overfitting gap, and increased end-to-end T4 throughput by
  25–38% (+76/+94 PPO steps in equal GPU time), but neither Privileged arm had
  a positive point estimate on any of the six direct or fixed-reference
  comparisons against `full_tuned_lambda095`. Because both pre-registered
  Validation selection paths require all three replicate direct point estimates
  to be positive, this configuration was **not** expanded to three seeds;
  `full_tuned_lambda095` remains the primary control and Fresh Test remains
  untouched. Single-seed Validation does not constitute formal superiority,
  non-inferiority or regression confirmation; the small-public matched control
  and History-privileged Critic remain deferred.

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
