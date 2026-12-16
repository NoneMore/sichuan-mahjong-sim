# Colab deployment

Run PPO training and Arena evaluation on a Colab Linux x86-64 VM with Python
3.12+ and preinstalled PyTorch and NumPy. Each `colab exec -f` sends one
standalone script, so a repository checkout is not needed on the VM.

```sh
colab new -s mahjong --gpu T4
# Optional, interactive: colab drivemount -s mahjong
colab exec -s mahjong --timeout 1200 -f colab/bootstrap.py
colab upload -s mahjong artifacts/rl-baseline-v2/models/bc.pt content/bc-run-resnet/best.pt
colab exec -s mahjong --timeout 1800 -f colab/rl_train_arena.py
```

`rl_train_arena.py` trains or resumes [PPO](../rl/README.md), exports the
committed policy and plays the initial checkpoint in 2v2 validation Arena.
Save state before `colab stop -s mahjong`.

## Runtime selection

Bootstrap uses [Linux wheels](../docs/development.md#continuous-integration)
without replacing PyTorch or NumPy. Auto tries the latest release (reusing
cached wheels), a usable Drive entry, then a clean source build.
Pass overrides with `colab exec --env KEY=VALUE`:

- Pin `MAHJONG_PREBUILT_TAG=prebuilt-<12-char-sha>` to prevent source fallback,
  or supply a local archive via `MAHJONG_PREBUILT`. `MAHJONG_OFFLINE=1` permits
  only local or Drive bundles.
- `MAHJONG_DRIVE_DIR` defaults to `/content/drive/MyDrive/mahjong-colab`.
  `MAHJONG_DRIVE_PREFER_CACHE=1` checks Drive before GitHub.
- With auto, `MAHJONG_FORCE_BUILD=1` builds from a clean checkout or
  `/content/repo.bundle`.

## Save, restore and resume

For ordinary runs, stop writers and snapshot the runtime and
[recognized experiment paths](bootstrap.py). Mount Drive on both VMs to
mirror and restore the archive, or transfer `/content/mahjong-state.tar.gz`
yourself. Restore checks local storage before Drive and refuses overwrites.

```sh
colab exec -s mahjong --timeout 600 -f colab/bootstrap.py --env MAHJONG_ACTION=snapshot
# On a fresh VM with the same Drive mounted:
colab exec -s new --timeout 900 -f colab/bootstrap.py --env MAHJONG_ACTION=restore
colab exec -s new --timeout 1800 -f colab/rl_train_arena.py \
  --env MAHJONG_RL_RESUME=1 --env MAHJONG_ARENA_OUT=/content/arena-rl-resumed
```

## Chunked PPO scaling

Mount Drive and bootstrap a pinned release as above. Use one writer per
experiment across VMs. Upload the initial checkpoint only for a new run:

```sh
colab upload -s mahjong artifacts/rl-baseline-v1/models/bc.pt content/checkpoints/bc.pt
colab exec -s mahjong --timeout 3600 -f colab/scaling.py \
  --env MAHJONG_EXP_ID=seed7 --env MAHJONG_RL_MAX_MINUTES=45
```

Repeat the last command to resume. `MAHJONG_RL_PPO_ITERS=512` extends the
**total** budget. For new runs, `MAHJONG_BC_CHECKPOINT` overrides the input
path and `MAHJONG_RL_CONFIG_JSON` points to a [config file](../rl/README.md#configuration)
using RL defaults instead of the [scaling preset](scaling.py).
Time limits apply **between** chunks; allow time for the last chunk and copy.
For a timed trial set `MAHJONG_RL_CHUNK_ITERS=4`, `MAHJONG_RL_MAX_CHUNKS=1`
and `MAHJONG_RL_PROFILE=1`. Profiling advances training and counts toward time.

### Publication and recovery

Training runs in `/content/runs/<exp_id>`. With `MAHJONG_REQUIRE_DRIVE=0`
you must save it yourself. Otherwise `MAHJONG_DRIVE_DIR/scaling/<exp_id>`
holds the pinned `runtime.tar.gz` and published state:

- Immutable `snapshots/` and `games/` shards copy incrementally **before**
  replacing `recovery.tar`. Only that archive publishes a commit: it contains
  `rl_last.pt`, the committed diagnostics prefix and `report.json`. Inspect
  timing with `tar -xOf recovery.tar report.json`.
- Between chunks, [RL resume](../rl/README.md#recovery-and-diagnostics)
  checks the latest diagnostics and shard plus active snapshots. Fresh restore
  ignores unpublished files and verifies all published game shards.
- A failed copy leaves the previous publication usable. Retry on the same VM
  to publish newer local commits even after budget exhaustion. Losing the VM
  loses unpublished work. Move stale or unrelated local runs aside; the
  recipe will not overwrite them.

On a fresh VM mount Drive, use the same GPU model and a compatible image
(the bundle excludes CUDA, PyTorch and NumPy), then reinstall the pinned
runtime and repeat the training command with the same experiment ID:

```sh
colab exec -s mahjong --timeout 900 -f colab/bootstrap.py \
  --env MAHJONG_PREBUILT=/content/drive/MyDrive/mahjong-colab/scaling/seed7/runtime.tar.gz \
  --env MAHJONG_OFFLINE=1
```

Older archives may embed diagnostics in `report.json`; use their pinned runtime.
For a loose legacy `rl_last.pt`, leave Drive intact and copy it and `snapshots/`
locally for direct `mahjong-rl resume` with the original runtime.

### Evaluate milestones

```sh
colab exec -s mahjong --timeout 3600 -f colab/scaling.py \
  --env MAHJONG_SCALING_ACTION=eval --env MAHJONG_EXP_ID=seed7
```

With Drive, only published snapshots qualify. Defaults compare P0, every
32nd PPO milestone and the latest snapshot against Teacher on 512 validation
deals, plus selected direct pairs. Override with `MAHJONG_EVAL_MILESTONES`,
`MAHJONG_EVAL_ARENA_PAIRS` or `MAHJONG_EVAL_SEEDS_FILE`. Tune on validation,
not Test. Under `eval/`, only completed runs matching cohort, checkpoints and
settings are reused. In `scaling_summary.{json,csv}`, GPU hours interpolate
child wall time within chunks, not kernel time; gaps omit estimates.

## GPU smoke tests

```sh
colab exec -s mahjong --timeout 900 -f colab/v2_gpu_smoke.py
colab exec -s mahjong --timeout 900 -f colab/distill_gpu_smoke.py --env MAHJONG_SYNTHETIC_TEACHER=1
```

For [AAC validation](../rl/README.md#experimental-critic-validation) set
`MAHJONG_RL_CRITIC_ARCHITECTURE=privileged` and enable `MAHJONG_RL_AMP`,
`MAHJONG_RL_LENGTH_BUCKETING`, `MAHJONG_RL_CUDA_GRAPHS`,
`MAHJONG_RL_PACKED_ATTENTION` and `MAHJONG_RL_TORCH_COMPILE` with `1`.
For real distillation replace the synthetic flag with
`MAHJONG_DISTILL_TEACHER=/content/teacher.pt` after upload. Use
`MAHJONG_DISTILL_MODE=small` for a larger trial. Locally set a fresh
`MAHJONG_SMOKE_DIR` and optionally `MAHJONG_ALLOW_CPU=1`.
