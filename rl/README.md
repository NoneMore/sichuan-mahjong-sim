# mahjong-rl

Train or fine-tune Encoding v1 (`mlp`, `suit-rank-resnet`) and Encoding v2
(`mahjong-transformer`) policy checkpoints through mixed Sichuan mahjong
self-play, Critic warmup, and PPO, including mixed v1/v2 opponent pools.

## RL Baseline v3 (Encoding v2 Transformer)

The first Encoding v2 `mahjong-transformer` reference panel contains the frozen
P512 policy from each of training seeds 7, 17, and 29 (`train_seed_start`
6,000,000, 6,200,000, and 6,400,000). All three start from the same 100k-game
distilled Small Transformer (`p0`, full player-visible history
`max_history_len = null`) and train on Colab T4 (`prebuilt-b688ee8a36c9`,
`amp`, `length_bucketing`, `cuda_graphs`, `packed_attention`, `torch_compile`)
for 8 Critic warmup and 512 PPO iterations at 256 games per iteration
(`mode_weights = [55, 35, 10]`, `minibatch_size = 768`, `actor_lr` cosine
`1.2e-5 → 2.4e-6`, `critic_lr = 5e-4`, `kl_coef = 0.0`, `entropy_coef` linear
`0.0005 → 0.0` over 192 iterations, `history_capacity = 12`,
`publication_interval = 4`, and frozen external opponent `v1-p704`).

On the same 4,096 held-out Test deals as RL Baseline v1 and v2 (evaluated on
the same Colab T4 runtime alongside `p0`, `v1-p704`, and the frozen Baseline v2
panel), the Baseline v3 panel achieves `+0.2323 ± 0.0112` vs the native
Heuristic Teacher, outperforming the RL Baseline v2 panel by `+0.1075 ± 0.0100`
(95% deal-paired CI `[+0.0879, +0.1271]`) and `v1-p704` by `+0.0358 ± 0.0123`
(`95% CI [+0.0118, +0.0599]`). In direct 2v2 head-to-head play on the same
4,096 deals, the panel beats `v1-p704` by `+0.1168 ± 0.0183`
(`95% CI [+0.0808, +0.1527]`, `+0.0584` per seat) and beats `p0` by
`+0.0501 ± 0.0173` (`95% CI [+0.0162, +0.0840]`, `+0.0250` per seat). Indirect
vs-Teacher gain over `p0` (`+0.0121 ± 0.0109`, `95% CI [-0.0093, +0.0335]`) is
positive on all three seeds but does not reach per-seed 95% CI significance.

[Asymmetric Actor-Critic training](../docs/asymmetric-critic.md) optionally
gives a lightweight Critic access to a separate training-only state channel.
It is not part of the confirmed Baseline v3 panel. Controlled production-stack,
frozen-Actor Critic and gradient-quality validation plus the pre-registered
Full/Privileged x GAE lambda 0.95/1.0 protocol are documented in
[AAC controlled validation and protocol](../docs/aac-validation-protocol.md).

Follow-up validation-only tuning on Colab T4 showed that
`games_per_iteration = 512`, `minibatch_size = 1024`, `critic_lr = 1e-4`, and
`weight_decay = 0.05` eliminates full-history Critic in-batch overfitting
(raising out-of-sample explained variance from `~0.20` to `0.40` and T4
throughput to `45 games/s`), while matching Baseline v3 strength at the same
131k-game budget; use that Critic configuration as the default starting point
for future larger-model or higher-budget experiments.

The [manifest](reference/baseline-v3/manifest.json) records checkpoint hashes,
training settings, evaluator provenance, and all confirmation checks. The
[Test block data](reference/baseline-v3/test-blocks.csv) follow the same
12-score-per-seed convention as Baseline v1 and v2. The local bundle in
`artifacts/rl-baseline-v3/` contains `p0.pt`, `v1-p704.pt`, the three seed
checkpoints, and `SHA256SUMS`:

```sh
(cd artifacts/rl-baseline-v3 && sha256sum -c SHA256SUMS)
mahjong-eval arena --policy rl=checkpoint:artifacts/rl-baseline-v3/models/seed-7.pt \
  --policy teacher=native_teacher --matchup 2v2 --split validation --seeds 2,10 \
  --out runs/rl-baseline-v3-validation
```

## RL Baseline v2

The current reference panel contains the frozen P320 policy from each of
training seeds 7, 17, and 29 (`train_seed_start` 6,000,000, 6,200,000, and
6,400,000). All three start from the same suit/rank ResNet BC checkpoint and
use two Critic warmup iterations and 320 PPO iterations at 128 games per
iteration, with `kl_coef = 0.0`, `entropy_coef = 0.002`,
`history_capacity = 8`, and `publication_interval = 8`.

On the same 4,096 held-out Test deals as RL Baseline v1 (evaluated on the same
runtime alongside BC and the frozen Baseline v1 panel), the Baseline v2 panel
achieves `+0.1248 ± 0.0101` vs the native Heuristic Teacher (`+0.1922 ± 0.0138`
vs BC) and outperforms the Baseline v1 panel by `+0.0410 ± 0.0109` (95%
deal-paired CI `[+0.0195, +0.0624]`).

The [manifest](reference/baseline-v2/manifest.json) records the checkpoint
hashes, training settings, evaluator identity and confirmation checks. The
[Test block data](reference/baseline-v2/test-blocks.csv) follow the same
12-score-per-seed convention as Baseline v1. The local bundle in
`artifacts/rl-baseline-v2/` contains the four checkpoint files and `SHA256SUMS`:

```sh
(cd artifacts/rl-baseline-v2 && sha256sum -c SHA256SUMS)
mahjong-eval arena --policy rl=checkpoint:artifacts/rl-baseline-v2/models/seed-7.pt \
  --policy teacher=native_teacher --matchup 2v2 --split validation --seeds 2,10 \
  --out runs/rl-baseline-v2-validation
```

## RL Baseline v1

The reference panel contains the frozen P128 policy from each of training
seeds 7, 17, and 29. All three start from the same suit/rank ResNet BC
checkpoint and use two Critic warmup iterations and 128 PPO iterations at
64 games per iteration. The [manifest](reference/baseline-v1/manifest.json)
records the checkpoint hashes and settings, and the
[Test block data](reference/baseline-v1/test-blocks.csv) store the signed sum
of the twelve neural-seat scores per model and seed.

## Install

Use the repository virtual environment with Python 3.12 or later:

```sh
python -m pip install -e ./python
python -m pip install -e ./online
python -m pip install -e ./rl
```

## Train, resume and export

Pass any compatible Encoding v1 or v2 `best` or `policy` v3 checkpoint, or
randomly initialize from a JSON model config (`--model-config`):

```sh
mahjong-rl train --checkpoint checkpoints/best.pt --run-dir runs/rl --iteration-limit 1
mahjong-rl train --model-config configs/transformer.json --run-dir runs/rl-v2 --iteration-limit 1
mahjong-rl resume --run-dir runs/rl
mahjong-rl resume --run-dir runs/rl --ppo-iterations 3
mahjong-rl status --run-dir runs/rl
mahjong-rl export --run-dir runs/rl --out checkpoints/rl-policy.pt
mahjong-eval arena --policy rl=checkpoint:checkpoints/rl-policy.pt \
  --policy teacher=native_teacher --matchup 2v2 --split validation --seeds 2 \
  --out runs/rl-arena
```

`--iteration-limit` counts commits made by the current invocation across both
phases. `--ppo-iterations` on resume specifies a total and may increase an
exhausted budget. Random Transformer initialization requires `dropout = 0`;
PPO disables dropout on pretrained models so rollout probabilities match
training recomputation. When fine-tuning a windowed policy, set `max_history_len`
to its recorded value (`0` omits all event tokens). Export writes a
standalone v3 checkpoint with role `policy` (preserving `max_history_len` in
checkpoint metrics when configured) for
[Arena evaluation](../online/README.md#arena-evaluation-and-cross-run-analysis).

## Configuration

Pass a JSON object to `train --config FILE`. Omitted fields use the defaults
below:

| JSON field | Default | Meaning |
| --- | --- | --- |
| `run_seed`, `train_seed_start` | 7, 0 | Unsigned 64-bit RNG seed and first seed to scan for the native train split |
| `games_per_iteration`, `mode_weights` | 8, `[50, 25, 25]` | Whole-game count and weights for 4N, 2N2P, 2N2T in that order |
| `concurrent_games`, `batch_size` | 64, 64 | Active native handles and maximum inference batch size |
| `decision_limit`, `teacher_cache_bytes` | 10,000, 0 | Accepted decisions per game and native shared cache budget in bytes (`0` disables) |
| `device` | `cpu` | `cpu` or `cuda[:index]` |
| `warmup_iterations`, `ppo_iterations` | 1, 2 | Committed iterations in each phase |
| `epochs`, `minibatch_size` | 2, 128 | Shared passes and eligible rows per minibatch |
| `actor_optimizer`, `critic_optimizer` | AdamW, `lr` of 0.0001 and 0.0003 | Accepts `lr`, `betas`, `eps`, `weight_decay`, `amsgrad`, and on CUDA `fused`/`foreach` (defaults to `fused=true` on CUDA) |
| `critic_architecture` | `full` | `full` keeps the existing control Critic; `privileged` selects the experimental fixed-size, history-free Critic using `TrainingHiddenView` (Encoding v2 only) |
| `critic_d_model`, `critic_layers`, `critic_heads`, `critic_ffn_hidden` | 64, 2, 4, 128 | Privileged Critic size and depth (`critic_d_model` must be divisible by `critic_heads`) |
| `actor_lr_schedule`, `critic_lr_schedule`, `entropy_schedule` | Constant | Optional `linear` or `cosine` schedules with `horizon` and `end_factor` |
| `actor_gradient_probe_interval` | 0 | Probe pre-update Actor gradient variance every N PPO iterations (0 disables); see the [AAC diagnostics](../docs/asymmetric-critic.md#diagnostics) |
| `actor_max_grad_norm`, `critic_max_grad_norm` | 0.5, 0.5 | Independent gradient clipping limits |
| `gae_lambda`, `clip_epsilon` | 0.95, 0.2 | GAE parameter in [0, 1] and PPO clipping parameter in (0, 1) |
| `kl_coef`, `entropy_coef` | 0.02, 0.01 | Nonnegative coefficients for Actor KL to the frozen reference and entropy |
| `huber_delta` | 1 | Critic Huber threshold in scaled-score units |
| `history_capacity`, `publication_interval` | 4, 1 | Maximum active snapshots and PPO iterations between publications |
| `max_history_len` | `null` | Optional recent-event window for Encoding v2 (persisted across recovery, snapshots, and export) |
| `history_batch_capacity`, `candidate_batch_capacity` | `null`, `null` | Optional static padding floors for history events (v2) and candidate slots (v1/v2) |
| `frozen_opponents` | `[]` | Optional list of external v1/v2 checkpoint paths pinned in the `2N2P` opponent pool |
| `amp` | `false` | CUDA FP16 mixed precision with `GradScaler` (keeps probabilities, losses, and trainable weights in FP32) |
| `length_bucketing` | `false` | Group Encoding v2 minibatches by history length without changing the configured window |
| `cuda_graphs` | `false` | Bucketed static-shape CUDA Graph inference during Encoding v2 rollout (CUDA only) |
| `packed_attention` | `true` | Allow v2 CUDA varlen attention in PPO and rollout graphs. Set `false` for padded execution without changing batch capacities. |
| `torch_compile` | `false` | Compile Encoding v2 CUDA PPO Optimize forward/loss/backward and eval/reference passes with `torch.compile(backend="inductor", dynamic=True)` (requires CUDA and Triton; falls back to eager if unavailable; the privileged Critic always runs eagerly) |

## Recovery and diagnostics

`rl_last.pt` is the sole RL recovery commit (Schema v2). It stores models,
optimizers, RNG and collection cursors, the active snapshot manifest, budget
audit, `last_diagnostics`, and a fixed-size `history` anchor referencing
`diagnostics.jsonl` and `games/iter-NNNNNN.jsonl.gz`. `snapshots/` holds
immutable v3 opponents beginning at P0 and copies of any fixed opponents.
Resume uses these copies, not the original checkpoint paths. Privileged
runs also check the Critic input schema and architecture, including changes
to the attention head count that preserve parameter shapes. Privileged
schema v1 runs cannot resume with the v2 Critic; their Actor can still
be exported as a standalone policy.

With `torch_compile` enabled, committed diagnostics include
`compile_execution` call-path counts and eager reasons so validation can
confirm the Actor actually used the compiled path instead of only checking
compile initialization.

`resume` checks the resolved configuration, device, source identity, active
snapshots, history boundary, and cursors before discarding any uncommitted tail.
Keep the original runtime to resume after Python or native source changes.
Dependency and hardware details are recorded but need not match. Graphs,
FP16 templates and kernel support probes are rebuilt, not serialized. Keep
PyTorch, GPU and deterministic settings fixed for comparisons; recovery does
not promise bitwise CUDA replay across kernels or environments.
`mahjong-rl verify-history --run-dir runs/rl` checks the entire committed
diagnostics chain and every game shard.

For local verification, run `python -m pytest rl/tests`.

## Profile training iterations

Profiling is off by default. Add `--profile-out` to `train` or `resume` to
write per-iteration timing reports (`plan.json`, `iteration-NNNNNN.json`, and
optional `--profile-trace` PyTorch traces) while advancing the run normally.
See [Transformer performance benchmark and optimization](../docs/transformer-performance.md)
for benchmark commands, RTX 2070 measurements and T4 planning notes.

## Policy distillation (Encoding v1 → Encoding v2)

Distill a frozen Encoding v1 RL checkpoint into an Encoding v2
`MahjongTransformerPolicy` (default Small configuration) by collecting paired
v1/v2 decisions from the same `PlayerDecision` with T=1 Teacher sampling,
optimizing masked Teacher → Student KL divergence, and exporting a standard v3
Encoding v2 `policy` checkpoint ready for PPO and Arena:

```sh
mahjong-rl distill-train --teacher artifacts/rl-baseline-v2/models/seed-7.pt \
  --run-dir runs/distill-v2 --iteration-limit 1
mahjong-rl distill-resume --run-dir runs/distill-v2 --iterations 4
mahjong-rl distill-status --run-dir runs/distill-v2 --include-diagnostics
mahjong-rl distill-export --run-dir runs/distill-v2 --out checkpoints/student-v2.pt
mahjong-rl distill-arena --student checkpoints/student-v2.pt \
  --teacher runs/distill-v2/teacher.pt --out runs/distill-arena
mahjong-rl train --checkpoint checkpoints/student-v2.pt --run-dir runs/ppo-from-distill
```

Distillation also accepts `amp` and `length_bucketing` for the Student.
The frozen Teacher remains FP32. Both PPO and distillation save AMP loss
scales alongside the optimizer state.

Single-candidate forced decisions are skipped in Rust during paired rollout;
train and validation games use disjoint native seed splits (`train` vs
`validation`). Recovery state lives in `distill_last.pt` alongside a verified
copy of the source Teacher (`teacher.pt`) and per-iteration diagnostics
(`distill_diagnostics.jsonl`). Exported checkpoints preserve `source_teacher`
identity, `distill_config`, validation metrics, and `max_history_len` when set.
Use the same history window in the PPO configuration. `distill-arena` checks
that the Teacher matches the exported source digest; use `--matchup 2v2` to
compare only those two policies, or the general Arena CLI for other opponents.
