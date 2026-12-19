# mahjong-rl

Train or fine-tune Encoding v1 (`mlp`, `suit-rank-resnet`) and Encoding v2
(`mahjong-transformer`) policy checkpoints through mixed Sichuan mahjong
self-play, Critic warmup, and PPO, including mixed v1/v2 opponent pools.

In the repository [virtual environment](../docs/development.md#python-environment)
with Python 3.12+, run `python -m pip install -e ./python -e ./online -e ./rl`.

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

Pass a JSON object to `train --config FILE`. See [TrainSettings and validators](mahjong_rl/config.py) for defaults, schedules and constraints.

- `run_seed` controls randomness; `train_seed_start` starts the train-split
  scan. Use disjoint ranges across replicates. `mode_weights` orders games
  as 4N, 2N2P, 2N2T. The pool includes `frozen_opponents` alongside snapshots
  managed by `history_capacity`, `publication_interval`, and `history_retention`
  (`fifo` or `anchor_fifo`, which retains `P0` and spaced anchors alongside the
  recent window). `opponent_sampling` selects `uniform` or `pfsp`
  (prioritized fictitious self-play controlled by `pfsp_power`,
  `pfsp_score_scale`, and `pfsp_ema_decay`).
- `suit_augmentation=true` (v2 only) applies random $S_3$ suit permutations per
  training minibatch across Actor and Critic (including `privileged` inputs).
  `actor_suit_augmentation` and `critic_suit_augmentation` independently control
  Actor vs Critic augmentation (both default to `false`, overriding
  `suit_augmentation` when set); Critic-only augmentation keeps Actor inputs,
  PPO ratios, GAE targets, and inference unchanged.
  `reward_mode="immediate"` (v2 only) decomposes terminal settlement into
  unbiased per-step score deltas from `player_scores[0]` for GAE and Critic
  targets (`gamma=1`).
- `concurrent_games` and `batch_size` limit active games and inference rows;
  `minibatch_size` controls optimization. History and candidate batch capacities
  are padding floors. Only `max_history_len` truncates events.
- `kl_coef=0` removes the reference penalty, not the `reference_kl` diagnostic.
  This changes the objective. With AMP, check optimizer step counts for
  overflow skips; a nonfinite forward term aborts before backward.
- For v2 CUDA, `length_bucketing` groups similar histories, `cuda_graphs`
  accelerates rollout, and `packed_attention` permits variable-length execution
  when supported. `torch_compile` targets Optimize, not rollout.
- `critic_architecture` defaults to `full`. Experimental `privileged` (v2 only)
  uses a [training-only snapshot](../online/README.md#environment-and-execution-api)
  without history or candidates. It stays eager and never changes Actor inputs
  or export. Both Critics compute values in batches before GAE.
- `collect_belief_targets` defaults to `false`. When `true` (v2 only), collects
  and batches training-only actor-relative belief supervision targets (opponent
  hand counts, shape vs. rule-legal Hu tenpai/waits, legal deal-in danger/count,
  and validity masks) synchronized with Actor $S_3$ suit augmentation without
  exposing them to inference or policy export; see
  [Phase 2B-1 belief targets](../docs/phase2b1-belief-targets.md).
- `belief_aux_hand_coef`, `belief_aux_tenpai_coef`, and `belief_aux_danger_coef`
  default to `0.0`. Setting any coefficient `> 0` (v2 only) attaches lightweight
  training-only belief auxiliary heads to the Actor's final normalized static
  tokens with an independent `belief_aux_optimizer` (default `lr=1e-3`),
  auto-enables `collect_belief_targets`, persists heads/optimizer in `rl_last.pt`,
  and keeps exported policies pure; see
  [Phase 2B-2 validation](../docs/phase2b2-actor-belief-aux.md).
- `critic_value_head` defaults to `scalar` (Huber loss). Setting
  `critic_value_head="hl_gauss"` (v2 only, compatible with both `full` and
  `privileged` Critics, Critic-only suit augmentation, and Actor belief aux)
  replaces the scalar value head with a fixed-support HL-Gauss categorical
  head (`critic_hl_gauss_bins=51`, `critic_hl_gauss_v_min=-2.0`,
  `critic_hl_gauss_v_max=2.0`, default `critic_hl_gauss_sigma=0.75 * bin_width`),
  restores expected scalar `V(s)` for unchanged GAE/PPO semantics, logs return
  support truncation rates and OOS/post cross-entropy under
  `distributional_critic`, and keeps exported policies pure; see
  [Phase 2C validation](../docs/phase2c-distributional-critic.md).

When `actor_gradient_probe_interval` is positive the auxiliary shared-encoder
probe runs on the same PPO steps; zero preserves its historical every-step
behavior. See [Phase 2D factorial Validation](../docs/phase2d-factorial-validation.md)
for the frozen design, paired results and evidence.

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

With `torch_compile`, verify actual call counts and eager fallback reasons
in `compile_execution`; successful initialization alone is insufficient.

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

Profiling is off by default. Add `--profile-out` to `train` or `resume` to
write per-iteration timing reports (`plan.json`, `iteration-NNNNNN.json`, and
optional `--profile-trace` PyTorch traces) while advancing the run normally.
Measure cold start separately: in one [T4 comparison](https://github.com/NoneMore/sichuan-mahjong-sim/blob/cc9e11fa1e7804afbe9261f80cd4dc8f83678cbe/docs/ppo-t4-diagnosis.md)
Inductor cut steady iterations from 4.719 to 3.471 seconds but needed about
225 iterations to break even. Neither this threshold nor the
[RTX 2070 diagnosis](https://github.com/NoneMore/sichuan-mahjong-sim/blob/cc9e11fa1e7804afbe9261f80cd4dc8f83678cbe/docs/ppo-hardware-diagnosis.md)
generalizes across [workloads and runtimes](https://github.com/NoneMore/sichuan-mahjong-sim/blob/cc9e11fa1e7804afbe9261f80cd4dc8f83678cbe/docs/transformer-performance.md).
Use [benchmark_transformer.py](../scripts/benchmark_transformer.py) for timing
and [check_ppo_amp.py](../scripts/check_ppo_amp.py) for fixed-rollout parity.

## Reference policies and evidence

Each manifest records training settings and checkpoint identities. Test blocks
store signed sums over twelve neural seats per model and deal; use
[Arena analysis](../online/README.md#arena-evaluation-and-cross-run-analysis)
for paired comparisons, not independent seat samples.

| Panel | Checkpoints | Test blocks |
| --- | --- | --- |
| ResNet P128 | [v1 manifest](reference/baseline-v1/manifest.json) | [CSV](reference/baseline-v1/test-blocks.csv) |
| ResNet P320 | [v2 manifest](reference/baseline-v2/manifest.json) | [CSV](reference/baseline-v2/test-blocks.csv) |
| Transformer P512 | [v3 manifest](reference/baseline-v3/manifest.json) | [CSV](reference/baseline-v3/test-blocks.csv) |

On 4,096 Test deals the frozen v3 panel beat v2 against the native Teacher
by +0.1075 (deal-paired 95% CI +0.0879 to +0.1271). Against its distilled
P0, v3 won directly in 2v2, but the indirect gain against Teacher was
inconclusive. Verify a local bundle with
`(cd artifacts/rl-baseline-v3 && sha256sum -c SHA256SUMS)`.

### Experimental Critic validation

For new full-history Transformer PPO experiments, start from the Full-tuned
control rather than the historical Baseline v3 training settings. Both validation
commands read `controls.full_tuned_primary_control.resolved_config` directly
from the frozen manifest before applying overrides.

The [AAC manifest](reference/aac-validation-protocol/manifest.json) fixes
controls, budgets, cohorts and gates. Full-tuned λ=0.95 remains the control,
not a replacement for frozen v3. In the [seed-7 ablation](https://github.com/NoneMore/sichuan-mahjong-sim/blob/cc9e11fa1e7804afbe9261f80cd4dc8f83678cbe/docs/asymmetric-critic.md#L109-L157),
Privileged v2 improved T4 throughput by 25–38% and fresh-rollout explained
variance, but neither arm had a positive direct estimate against that control.
Selection stopped at Validation; Fresh Test was not opened. One seed cannot
establish superiority, non-inferiority or regression.

`out_of_sample_explained_variance` compares pre-update values with Monte Carlo
returns, unlike post-update `explained_variance`. A positive
`actor_gradient_probe_interval` probes pre-update gradient vectors by game
group every N PPO updates. Compare equal group and row counts, not minibatch
norm variances. See the [original validation methods](https://github.com/NoneMore/sichuan-mahjong-sim/blob/cc9e11fa1e7804afbe9261f80cd4dc8f83678cbe/docs/aac-validation-protocol.md).

```sh
python scripts/validate_aac.py stack --checkpoint artifacts/rl-baseline-v3/models/p0.pt --work-dir runs/aac-stack
python scripts/validate_aac.py frozen --checkpoint artifacts/rl-baseline-v3/models/p0.pt --out runs/aac-frozen.json
```

`stack` requires CUDA AMP, graph replay, packed Optimize and working Inductor
with no Actor eager fallback. `frozen` fits Critics on shared trajectories
and compares held-out gradients; it does not measure playing strength.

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
