# Colab PPO scaling

Use this recipe to measure strength, training diagnostics and GPU wall time at
PPO milestones of the [RL Baseline v1](../../rl/README.md#rl-baseline-v1) BC
checkpoint. Use validation deals for exploration (including changes to `kl_coef`
or the stopping point). Confirm a selected regime with three training seeds and
disjoint train seed ranges on the held-out 4,096 test deals; use
[`mahjong-eval analyze --panel`](../../online/README.md#general-arena-and-cross-run-analysis)
with the completed compare directories and the frozen baseline panel.

## Start and extend a run

```sh
colab new -s rl-scale --gpu T4
colab drivemount -s rl-scale
colab exec -s rl-scale --timeout 1200 -f colab/bootstrap.py \
  --env 'MAHJONG_PREBUILT_TAG=prebuilt-<12-char-sha>'
colab upload -s rl-scale artifacts/rl-baseline-v1/models/bc.pt content/checkpoints/bc.pt

colab exec -s rl-scale --timeout 3600 -f colab/scaling.py \
  --env MAHJONG_EXP_ID=p256-kl002-seed7 --env MAHJONG_RL_MAX_MINUTES=45
```

Replace `<12-char-sha>` with the commit suffix of the prebuilt release. Re-run
the last command to continue. Add `--env MAHJONG_RL_PPO_ITERS=512`
to extend the total PPO budget. The time limit is checked **between** chunks,
not during one; leave enough time for the last chunk and Drive copy. To measure
throughput before choosing a chunk size, start with `MAHJONG_RL_CHUNK_ITERS=4`,
`MAHJONG_RL_MAX_CHUNKS=1` and `MAHJONG_RL_PROFILE=1`. Profiling advances the run
normally and the profiling overhead is included in that chunk's timing.

### Persistence and recovery

Use one training writer per experiment across VMs. Train locally in
`/content/runs/<exp_id>`. The Drive experiment directory
(`/content/drive/MyDrive/mahjong-colab/scaling/<exp_id>` by default) contains:

- `runtime.tar.gz`: the bootstrap bundle pinned before training.
- `recovery.tar`: the published `rl_last.pt`, committed `diagnostics.jsonl`,
  and `report.json` (status, timing, and snapshot names). Inspect them with
  `tar -xOf recovery.tar report.json` or `tar -xOf recovery.tar diagnostics.jsonl`.
- `snapshots/` and `games/`: immutable policies and per-iteration game shards
  copied incrementally before replacing `recovery.tar`. Restore ignores loose
  files outside the published recovery point and verifies the game shard hashes.
- `profiles/` and `eval/`: optional profiles and completed evaluations.

Between chunks, RL resume reads only the latest committed diagnostics line
and game shard, plus the active snapshots. Drive publication verifies and
repacks the committed diagnostics prefix, but does not read or re-upload
already-published game shards that are still present. A fresh-VM restore
copies and verifies the full published game history.

A Drive copy failure leaves the previous recovery point available. If the VM
survives, rerun training to publish a newer local commit, even if it has
exhausted the budget. If the VM is lost, resume from the last published Drive
point; any later local commits are lost. A failed child can leave committed
iterations without a timing record. The report omits GPU estimates that span
such a gap, rather than attributing zero time to those iterations.

On a fresh VM, mount Drive and reinstall the pinned runtime before running
`colab/scaling.py` with the same experiment ID. Use the same GPU model and a
compatible Colab image: the bundle does not contain PyTorch, NumPy or CUDA.
[`mahjong-rl resume`](../../rl/README.md#recovery-and-diagnostics) checks the
installed runtime before training. The original BC file
is not required on resume.

```sh
colab exec -s rl-scale-2 --timeout 900 -f colab/bootstrap.py \
  --env MAHJONG_PREBUILT=/content/drive/MyDrive/mahjong-colab/scaling/p256-kl002-seed7/runtime.tar.gz \
  --env MAHJONG_OFFLINE=1
```

If recovery reports a stale or unrelated local run, move that directory aside
before rerunning; the recipe does not replace it. Older archives without `diagnostics.jsonl`
keep their diagnostics in `report.json`; use the pinned runtime to continue
those runs. A legacy Drive directory with a loose `rl_last.pt` is left intact: copy the checkpoint and `snapshots/` to a
local run directory to use the original runtime and `mahjong-rl resume` directly.
For local-only use, set `MAHJONG_REQUIRE_DRIVE=0` and save the run yourself before
stopping the VM.

## Evaluate milestones

```sh
colab exec -s rl-scale --timeout 3600 -f colab/scaling.py \
  --env MAHJONG_SCALING_ACTION=eval --env MAHJONG_EXP_ID=p256-kl002-seed7
```

With Drive enabled this evaluates only published milestones. By default it
compares P0, multiples of 32 and the latest snapshot against the native Teacher
on the first 512 validation seeds. It estimates deal-paired gains over P0 and
runs direct 2v2 Arena matches of the latest milestone against P0, its selected
predecessor and P128 when selected. Arena and compare use the same seeds.

The `eval/<split>-<count>-<key>/` directory contains completed compare and Arena
runs and `scaling_summary.{json,csv}`. Only completed runs with the same cohort,
checkpoint identities and evaluation settings are reused on rerun. GPU hours
are measured child-process wall time, with linear interpolation within a chunk,
not kernel time. Stop the Colab runtime when done (`colab stop -s rl-scale`).

## Settings

Pass these via `colab exec --env`. Experiment ID defaults to `rl-scaling-seed7`;
`MAHJONG_DRIVE_DIR` overrides the base directory before `scaling/<exp_id>`.

| Training variable | Default or use |
| --- | --- |
| `MAHJONG_BC_CHECKPOINT` | `/content/checkpoints/bc.pt`; may point to a shared Drive checkpoint for new runs |
| `MAHJONG_RL_CONFIG_JSON` | Optional [RL config file](../../rl/README.md#configuration) for new runs, using RL defaults for omitted fields |
| `MAHJONG_RL_SEED`, `MAHJONG_RL_TRAIN_SEED_START` | `7`, `6000000` (without a config file) |
| `MAHJONG_RL_GAMES_PER_ITER`, `MAHJONG_RL_CONCURRENT_GAMES`, `MAHJONG_RL_BATCH_SIZE` | `64`, `64`, `64` (without a config file) |
| `MAHJONG_RL_WARMUP`, `MAHJONG_RL_KL_COEF`, `MAHJONG_RL_ENTROPY_COEF` | `2`, `0.02`, `0.01` (without a config file) |
| `MAHJONG_RL_HISTORY_CAPACITY`, `MAHJONG_RL_PUBLICATION_INTERVAL` | Optional overrides for opponent pool size and snapshot interval (without a config file) |
| `MAHJONG_RL_ACTOR_LR_SCHEDULE`, `MAHJONG_RL_CRITIC_LR_SCHEDULE`, `MAHJONG_RL_ENTROPY_SCHEDULE` | Optional [RL schedule objects](../../rl/README.md#configuration) as JSON (without a config file) |
| `MAHJONG_RL_PPO_ITERS` | `256` for new runs without a config file; an explicit value sets the initial budget or extends a saved budget |
| `MAHJONG_RL_CHUNK_ITERS`, `MAHJONG_RL_MAX_CHUNKS`, `MAHJONG_RL_MAX_MINUTES` | `16`, `0`, `0` (zero means no cap for the last two) |
| `MAHJONG_RL_NO_CUDA_GRAPHS` | `1` selects eager execution on a new CUDA run or retries in eager mode on resume |
| `MAHJONG_RL_PROFILE` | `1` profiles the first chunk (`MAHJONG_RL_PROFILE_SKIP=1`, `MAHJONG_RL_PROFILE_ITERS=3`) |

| Evaluation variable | Default or use |
| --- | --- |
| `MAHJONG_EVAL_SPLIT`, `MAHJONG_EVAL_SEEDS`, `MAHJONG_EVAL_SEED_START` | `validation`, `512`, `0` |
| `MAHJONG_EVAL_SEEDS_FILE` | Custom seed file instead of generating a cohort |
| `MAHJONG_EVAL_MILESTONES`, `MAHJONG_EVAL_STEP` | `auto`, `32`; an explicit list such as `32,128` still includes P0 |
| `MAHJONG_EVAL_ARENA_PAIRS` | `auto`, `none`, or explicit pairs such as `256:128,128:0` |
| `MAHJONG_EVAL_DEVICE`, `MAHJONG_EVAL_BATCH_SIZE`, `MAHJONG_EVAL_CONCURRENT_GAMES` | Auto device, `64`, `64` |
| `MAHJONG_EVAL_TEACHER_CACHE_BYTES` | Native default; `0` disables the Teacher cache for compare |
