# mahjong-rl

Fine-tune a compatible suit/rank ResNet BC checkpoint through mixed Sichuan
mahjong self-play, Critic warmup and PPO on Encoding v1.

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
mahjong-eval compare --checkpoint artifacts/rl-baseline-v2/models/seed-7.pt \
  --split validation --seeds 2,10 --out runs/rl-baseline-v2-validation
```

## RL Baseline v1

The reference panel contains the frozen P128 policy from each of training
seeds 7, 17, and 29. All three start from the same suit/rank ResNet BC
checkpoint and use two Critic warmup iterations and 128 PPO iterations at
64 games per iteration. Use each checkpoint as an individual policy. Panel
comparisons give the three policies equal weight within each deal block.

The frozen panel was confirmed against BC and the native Heuristic Teacher
on 4,096 held-out Test deals at the evaluator revision recorded in the
manifest. Those results characterize the frozen models on that evaluator;
recheck comparability when evaluation semantics change. Reserve this Test
cohort for confirmation and use validation deals for policy and
hyperparameter selection.

The [manifest](reference/baseline-v1/manifest.json) records the
checkpoint hashes, training settings, evaluator identity and confirmation
rule. The [Test block data](reference/baseline-v1/test-blocks.csv)
store the signed sum of the twelve neural-seat scores per model and seed.
Divide each sum by twelve to obtain points per seat per game. Pair models
within each seed and compute the SE from the resulting 4,096 block values.
The manifest records training-seed dispersion separately.

The local bundle in `artifacts/rl-baseline-v1/` contains the four checkpoint
files and `SHA256SUMS`. Checkpoint weights and the full Pilot records are
local artifacts. Verify the bundle and use the usual evaluation entry point
after [installation](#install).

```sh
(cd artifacts/rl-baseline-v1 && sha256sum -c SHA256SUMS)
mahjong-eval compare --checkpoint artifacts/rl-baseline-v1/models/seed-7.pt \
  --split validation --seeds 2,10 --out runs/rl-baseline-v1-validation
```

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
| `concurrent_games`, `batch_size` | 64, 64 | Active native handles and maximum inference batch size |
| `rollout_schedule` | `fast_forward` | Advance forced and native Teacher turns between inference rounds, or use `lockstep` to advance every active game once per round. |
| `rollout_cuda_graphs` | `true` | Set to `false` for eager rollout inference on CUDA for both the learner and historical opponents. Does not affect CPU or Optimize. |
| `optimize_cuda` | `graphs` | On CUDA: `graphs` enables bucketed Optimize graphs and fast eager fallback; `eager` runs the same fast math without graphs; `exact` retains NHWC, baseline batch shapes and single-tensor AdamW. Does not affect CPU. |
| `decision_limit`, `teacher_cache_bytes` | 10,000, 0 | Accepted decisions per game and native shared cache budget in bytes. Zero disables the cache. Positive budgets must fit the native cache. |
| `device` | `cpu` | `cpu` or `cuda[:index]`. A CUDA alias resolves to an explicit device at initialization. |
| `warmup_iterations`, `ppo_iterations` | 1, 2 | Committed iterations in each phase |
| `epochs`, `minibatch_size` | 2, 128 | Shared passes and eligible rows per minibatch. Every row is visited, including the last short minibatch. |
| `actor_optimizer`, `critic_optimizer` | AdamW, `lr` of 0.0001 and 0.0003 | Each accepts `lr`, `betas` (0.9, 0.999), `eps` (1e-8), `weight_decay` (0.01), and `amsgrad` (false). CUDA `graphs` uses fused, capturable AdamW. CUDA `eager` defaults to fused and also permits `foreach: true` or single-tensor `fused: false`. CPU and CUDA `exact` use single-tensor AdamW. |
| `actor_lr_schedule`, `critic_lr_schedule`, `entropy_schedule` | Constant | Optional `linear` or `cosine` schedules with a positive integer `horizon` and a nonnegative `end_factor`. PPO iteration 1 uses the base LR or entropy coefficient; iteration `horizon + 1` and later use the base multiplied by `end_factor`. Warmup uses the base Critic LR, and extending the PPO budget does not move the endpoint. |
| `actor_max_grad_norm`, `critic_max_grad_norm` | 0.5, 0.5 | Independent gradient clipping limits |
| `gae_lambda`, `clip_epsilon` | 0.95, 0.2 | GAE parameter in [0, 1] and PPO clipping parameter in (0, 1) |
| `kl_coef`, `entropy_coef` | 0.02, 0.01 | Nonnegative coefficients for Actor KL to the BC reference and entropy |
| `huber_delta` | 1 | Critic Huber threshold in scaled-score units |
| `history_capacity`, `publication_interval` | 4, 1 | Maximum active snapshots and PPO iterations between publications |

Base and scheduled learning rates and entropy coefficients must fit in FP32.
Count settings are positive integers except as specified for the seeds and
cache. Weights are finite and nonnegative with a positive total. Games are
allocated by largest remainder in mode order. The learner plays four seats in
4N. In 2N2P and 2N2T it plays a cyclic seat pair against one sampled historical
policy or the native teacher, respectively.

CUDA Optimize uses graphs by default. To disable only Optimize graphs for a
new run, set `{"device": "cuda:0", "optimize_cuda": "eager"}`. This keeps the
fast eager optimizations and leaves Rollout unchanged. To also disable Rollout
graphs, set `"rollout_cuda_graphs": false`.

**Breaking change for existing CUDA training configs:** The new `graphs` default
rejects explicit `fused: false` or `capturable: false` in either optimizer.
This includes JSON copied from an older resolved config, even though those
values were valid before. For a new run with the old optimizer and arithmetic,
add `"optimize_cuda": "exact"`. To opt into Graphs, remove both options from
both optimizers so the new defaults apply. This does not migrate an existing
`rl_last.pt`: resume older commits with the version that created them.

## Recovery and diagnostics

`rl_last.pt` is the sole RL recovery commit (Schema v2). It stores models and
optimizers, RNG and collection cursors, the active snapshot manifest, budget
audit, `last_diagnostics`, and a fixed-size `history` anchor:
`diagnostics_bytes` (committed end offset), `last_diagnostics_offset` (start of
the final record), and `diagnostics_chain_sha256` (the chain tip). Each
`diagnostics.jsonl` line stores the iteration diagnostics, the previous line's
SHA-256 (SHA-256 of empty bytes for the first line), and the SHA-256 of the full
game records in `games/iter-NNNNNN.jsonl.gz`. The tip hashes the final line
including its newline. `snapshots/` holds immutable v3 opponents beginning at
P0; eviction only removes an entry from the active manifest. Keep these files
together when backing up a run.

Use one writer per run directory on a local filesystem. The writer persists
the game shard and diagnostics before atomically replacing `rl_last.pt`.
`resume` checks compatibility, active snapshots, the last committed
diagnostics line and game shard, and the collection cursors before discarding
an uncommitted tail or interrupted shard and repeating that iteration. The
per-iteration commit and the default resume check do not read older history.
Damage to older reporting data does not block training: run
`mahjong-rl verify-history --run-dir runs/rl` to check the entire committed
diagnostics chain and every game shard without modifying the run.

Legacy Schema v1 commits support `status` and `export` but need the original
runtime to resume; there is no automatic migration.

Rollout scheduling, Optimize mode and optimizer settings stay fixed on resume
because batch shapes and FP32 math can change results. The original BC file is
unnecessary after initialization. Keep CPU thread settings stable across
invocations (for example, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`).

See the [rollout runtime](mahjong_rl/_rollout_runtime.py)
for CUDA Graph and history-cache behavior.

On CUDA, Optimize reuses pinned staging storage and caches the suit/rank
features for the iteration. Fast modes also cache the frozen BC reference
distribution in PPO. Above a 128 MiB resident-payload limit, Optimize
transfers minibatches individually. Graphs apply only to full staged
minibatches up to 256 rows, with PPO candidate buckets of 32, 64 and 128;
larger widths and the short last minibatch use eager. The residency cap
excludes graph intermediates and is not a total VRAM budget. No staging or
graph state is saved in recovery.

If CUDA Graph capture fails, start a fresh process and run
`mahjong-rl resume --run-dir runs/rl --no-cuda-graphs`. The invocation retries
from the last commit using eager Rollout and Optimize, without changing the
saved configuration. Disabling Graphs can change FP32 results and sampled
trajectories; iterations using this override record `cuda_graphs_disabled` in
their diagnostics. Pass the flag again on later resumes if needed. In-process
retry after an invalidated capture is unsafe because the CUDA context or
PyTorch allocator may no longer be usable.

`train` and `resume` print progress and the latest committed diagnostics.
Default `status` and `export` read no external history. Pass
`--include-diagnostics` to `status` for committed iteration records or
`--include-games` to also load game records. Use `--iteration N` or
`--from-iteration A --to-iteration B` to select a 1-based iteration or inclusive
range. History queries verify the committed diagnostics chain and only open
the game shards requested by `--include-games`. Iterations record loss means,
scheduled `actor_lr`, `critic_lr` and `entropy_coef`, pre-clipping gradient
norms, explained variance, policy divergence, entropy, clipping fraction and
learner decision counters by mode, stage and action kind, including Hu declines.
Game records give the split seed in 16-digit hexadecimal, seat assignments,
the historical policy identity and hash where applicable, final scores, terminal
reason and forced and eligible decision counts. Undefined metrics and PPO-only
metrics during warmup appear as JSON `null`.

For local verification after installing the native package and pytest, run
`python -m pytest rl/tests`. The CPU smoke test includes native collection,
exhausted-budget extension and all six online compare placements. The
129-iteration CPU regression measures history reads at short and long
boundaries, rather than using wall time to infer scaling.

## Profile training iterations

Profiling is off by default. Add `--profile-out` to `train` or `resume` to
write measurements to a new directory while advancing the run normally:

```sh
mahjong-rl resume --run-dir runs/rl --iteration-limit 4 \
  --profile-out runs/rl-profile --profile-skip 1 --profile-iterations 3
```

`--profile-skip` (default `0`) and `--profile-iterations` (default `1`) count
from the start of this invocation, across warmup and PPO. These options select
what to measure; they do not stop training. Use `--iteration-limit` to bound
the invocation. If the training budget ends before the selected window,
there may be fewer or no measured iterations.

The output directory contains:

- `plan.json`: committed progress, opponent pool (including P0 on a new run)
  and configuration at invocation start, plus compatibility identity and the
  requested window.
- `iteration-NNNNNN.json`: wall time and throughput for the committed
  iteration, with a breakdown of planning, history selection, rollout, model
  update, snapshot publication (when applicable), and recovery commit. The
  `execution` section gives environment reset/step time and per-policy
  selection time, inference rows/batches, and teacher queries. Mean inference
  batch size is `selector_rows / selector_batches` when batches are present.
  The `rollout` section breaks down learner inference and trajectory
  collection and totals selection time, rows and batches across historical
  opponents. Learner candidate counts cover decisions with more than one legal
  action; the padded count includes graph bucket padding. Graph replay runs
  both models and is attributed to `learner_actor_seconds`.
  The `optimize` section reports staging, reference caching, collation,
  evaluation and update times. `graph_minibatches` and `eager_minibatches` split
  the update count; captured work is attributed to `graph_replay` rather than
  the eager sub-stages. `staged_rollout_bytes` counts the resident rollout
  payload, or zero without staging. Optimize candidate counts span all epochs
  and are zero in warmup. Padded counts include valid candidates.
- `iteration-NNNNNN.trace.json.gz`: optional gzip-compressed PyTorch timeline,
  enabled with `--profile-trace`. Open it in Perfetto and look for `rl.*`
  ranges. CUDA kernel events depend on the PyTorch/CUPTI build. On Windows,
  trace export requires an ASCII-only resolved output path.

The measured window excludes initialization, resume validation, and profile
export. Graphs are captured only when a batch first needs a bucket, with or
without a trace. Measured iterations include any first-use capture cost. CUDA
synchronizes at stage boundaries; sub-stage timers measure host elapsed
time, including waits for results, not kernel time.
Use timing without traces to locate slow stages and unprofiled wall time for
throughput comparisons.

Profiles are not recovery inputs. A profiling write failure stops the
invocation but leaves any completed commits intact. Use `status` to see
where to resume, and choose a new output directory to profile again.
