# mahjong-rl

Fine-tune a compatible suit/rank ResNet BC checkpoint through mixed Sichuan
mahjong self-play, Critic warmup and PPO on Encoding v1.

## Install

Use the repository virtual environment with Python 3.12 or later. Install
the offline and native packages before installing RL. The native package
can also be installed from the wheel built by the
[online verification workflow](../online/README.md#build-and-verify).

```sh
python -m pip install -e ./python
python -m pip install -e ./online
python -m pip install -e ./rl
```

## Train, resume and export

Pass a compatible BC `best` or `policy` checkpoint with the
`suit-rank-resnet` topology. The checkpoint supplies the widths and activation.
The first command below commits one iteration, using the default one-iteration
warmup. The second command finishes the default two PPO iterations. The third
raises the total PPO budget to three and completes one more PPO iteration.

```sh
mahjong-rl train --checkpoint checkpoints/best.pt --run-dir runs/rl --iteration-limit 1
mahjong-rl resume --run-dir runs/rl
mahjong-rl resume --run-dir runs/rl --ppo-iterations 3
mahjong-rl status --run-dir runs/rl
mahjong-rl export --run-dir runs/rl --out checkpoints/rl-policy.pt
mahjong-eval compare --checkpoint checkpoints/rl-policy.pt --split validation --seeds 2 --out runs/rl-compare
```

`python -m mahjong_rl` is the equivalent module entry point.
`--iteration-limit` counts commits made by the current invocation across both
phases. `--ppo-iterations` on resume specifies a total and may increase an
exhausted budget. All other resolved settings are fixed for the run.

Export writes an ordinary v3 checkpoint with role `policy` to a separate
destination. It loads through
[FrozenPolicy and compare](../online/README.md#install-and-run).

## Configuration

Pass a JSON object to `train --config FILE`. Omitted fields use the defaults
below, including omitted keys within either optimizer. For example,
`{"games_per_iteration": 3, "mode_weights": [1, 1, 1], "epochs": 1}` schedules
one game of each mode per iteration.

| JSON field | Default | Meaning |
| --- | --- | --- |
| `run_seed`, `train_seed_start` | 7, 0 | Unsigned 64-bit RNG seed and first seed to scan for the native train split |
| `games_per_iteration`, `mode_weights` | 8, `[50, 25, 25]` | Whole-game count and weights for 4N, 2N2P, 2N2T in that order |
| `concurrent_games`, `batch_size` | 6, 64 | Active native handles and maximum inference batch size |
| `decision_limit`, `teacher_cache_bytes` | 10,000, 0 | Accepted decisions per game and native shared cache budget in bytes. Zero disables the cache. Positive budgets must fit the native cache. |
| `device` | `cpu` | `cpu` or `cuda[:index]`. A CUDA alias resolves to an explicit device at initialization. |
| `warmup_iterations`, `ppo_iterations` | 1, 2 | Committed iterations in each phase |
| `epochs`, `minibatch_size` | 2, 128 | Shared passes and eligible rows per minibatch. Every row is visited, including the last short minibatch. |
| `actor_optimizer`, `critic_optimizer` | AdamW, `lr` of 0.0001 and 0.0003 | Each accepts `lr`, `betas` (0.9, 0.999), `eps` (1e-8), `weight_decay` (0.01), and `amsgrad` (false). The resolved settings also record disabled `foreach`, `fused`, `capturable`, `differentiable`, and `maximize`. |
| `actor_max_grad_norm`, `critic_max_grad_norm` | 0.5, 0.5 | Independent gradient clipping limits |
| `gae_lambda`, `clip_epsilon` | 0.95, 0.2 | GAE parameter in [0, 1] and PPO clipping parameter in (0, 1) |
| `kl_coef`, `entropy_coef` | 0.02, 0.01 | Nonnegative coefficients for Actor KL to the BC reference and entropy |
| `huber_delta` | 1 | Critic Huber threshold in scaled-score units |
| `history_capacity`, `publication_interval` | 4, 1 | Maximum active snapshots and PPO iterations between publications |

Count settings are positive integers except as specified for the seeds and
cache. Weights are finite and nonnegative with a positive total. Games are
allocated by largest remainder in mode order. The learner plays four seats in
4N. In 2N2P and 2N2T it plays a cyclic seat pair against one sampled historical
policy or the native teacher, respectively.

## Recovery and diagnostics

`rl_last.pt` is the RL recovery commit. The initial commit contains the
BC-initialized Actor, independent Critic and permanent frozen BC reference.
Later commits contain the updated models and optimizers, RNG and seed cursors,
snapshot manifest, budget audit and records for every completed iteration.
`snapshots/` holds immutable v3 opponents, starting with P0. Eviction
removes an entry from the active manifest while retaining its file.

Use one writer per run directory on a local filesystem. A failure before
the next commit leaves the previous commit authoritative. Resume repeats
the uncommitted iteration and verifies current source content, dependency
versions, runtime settings, active snapshot byte hashes and collection cursors
before starting collection. The original BC file is unnecessary after
initialization.
Keep CPU thread settings stable across invocations, for example
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the environment.

`train` and `resume` print progress and the latest committed diagnostics.
`status` includes the resolved configuration and all committed iteration and
game records. Iterations record loss means, pre-clipping gradient norms,
explained variance, policy divergence, entropy, clipping fraction and learner
decision counters by mode, stage and action kind, including Hu declines.
Game records give the split seed in 16-digit hexadecimal, seat assignments,
the historical policy identity and hash where applicable, final scores,
terminal reason and forced and eligible decision counts. Undefined metrics
and PPO-only metrics during warmup appear as JSON `null`.

For local verification after installing the native package and pytest, run
`python -m pytest rl/tests`. The CPU smoke test includes native collection,
exhausted-budget extension and all six online compare placements.
