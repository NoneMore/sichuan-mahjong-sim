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

`rl_train_arena.py` trains or resumes PPO from the uploaded checkpoint, exports
the committed policy, and runs a 2v2 Arena matchup against the initial
checkpoint on validation deals. See the
[RL CLI](../rl/README.md#train-resume-and-export) and
[Arena documentation](../online/README.md) for full-size runs and options.
Stop the runtime with `colab stop -s mahjong` after saving anything you need.

## Runtime selection

Bootstrap installs the three wheels from a
[Linux prebuilt release](../docs/development.md#continuous-integration)
without replacing Colab's PyTorch or NumPy. In `auto` mode it checks for the
newest commit-addressed or versioned release, reusing its Drive cache entry
when present (if mounted). A missing or unusable release falls back to a usable
Drive entry, then to a source build from a clean checkout.

Use `colab exec --env KEY=VALUE` to override a recipe setting:

| Variable | Use |
| --- | --- |
| `MAHJONG_PREBUILT_TAG` | Pin a release by its full tag; do not substitute a source build if unavailable. Defaults to `auto`. |
| `MAHJONG_PREBUILT` | Use a local archive in preference to Drive or GitHub. |
| `MAHJONG_OFFLINE=1` | Use a local archive or Drive cache only; do not download or build. |
| `MAHJONG_DRIVE_DIR` | Override `/content/drive/MyDrive/mahjong-colab`. |
| `MAHJONG_DRIVE_PREFER_CACHE=1` | Try Drive before contacting GitHub. |
| `MAHJONG_FORCE_BUILD=1` | With `auto`, bypass prebuilt lookup and build from a clean checkout or `/content/repo.bundle`. |

## Save, restore and resume

Save the runtime and experiment directories before switching VMs:

```sh
colab exec -s mahjong --timeout 600 -f colab/bootstrap.py --env MAHJONG_ACTION=snapshot
```

Restore on a fresh VM and resume RL with the saved wheels. Older PPO bundles
can still supply those wheels; their offline collector and preparer are not
installed.

```sh
colab exec -s new --timeout 900 -f colab/bootstrap.py --env MAHJONG_ACTION=restore
colab exec -s new --timeout 1800 -f colab/rl_train_arena.py \
  --env MAHJONG_RL_RESUME=1 --env MAHJONG_ARENA_OUT=/content/arena-rl-resumed
```

For longer Drive-persisted PPO scaling runs and milestone evaluations, see the
[RL scaling workflow](scaling/README.md).

## Encoding v2 Transformer GPU smoke test

Run an end-to-end Encoding v2 Mahjong Transformer PPO smoke test (random init
or uploaded checkpoint, Critic warmup, PPO resume, profiling, export, and 2v2
Arena vs Teacher) on a bootstrapped Colab T4 VM:

```sh
colab exec -s mahjong --timeout 900 -f colab/v2_gpu_smoke.py
```

Override defaults with `--env` variables such as `MAHJONG_V2_CHECKPOINT`,
`MAHJONG_V1_OPPONENT`, `MAHJONG_RL_GAMES_PER_ITER`, `MAHJONG_RL_MAX_HISTORY_LEN`,
`MAHJONG_RL_HISTORY_BATCH_CAPACITY`, or `MAHJONG_RL_CANDIDATE_BATCH_CAPACITY`.
For production AAC/execution-stack validation set
`MAHJONG_RL_CRITIC_ARCHITECTURE=privileged`, `MAHJONG_RL_AMP=1`,
`MAHJONG_RL_LENGTH_BUCKETING=1`, `MAHJONG_RL_CUDA_GRAPHS=1`,
`MAHJONG_RL_PACKED_ATTENTION=1`, `MAHJONG_RL_TORCH_COMPILE=1` and optionally
`MAHJONG_RL_GRADIENT_PROBE_INTERVAL`; the smoke script checks every warmup and PPO
iteration for the required Critic and Actor execution paths. See the
[AAC validation protocol](../docs/aac-validation-protocol.md).

## Policy distillation GPU smoke and small-scale run

Distill an uploaded Encoding v1 ResNet RL checkpoint into a Small Encoding v2
Mahjong Transformer on a bootstrapped Colab GPU VM (with resume, budget
extension, v3 export, 3-way Arena comparison against the source ResNet and
Native Teacher, and Encoding v2 PPO startup check):

```sh
colab upload -s mahjong artifacts/rl-baseline-v2/models/seed-7.pt content/teacher.pt
colab exec -s mahjong --timeout 900 -f colab/distill_gpu_smoke.py \
  --env MAHJONG_DISTILL_TEACHER=/content/teacher.pt
```

Set `MAHJONG_DISTILL_MODE=small` for a small-scale distillation preset, or set
`MAHJONG_SYNTHETIC_TEACHER=1` for a zero-upload smoke test. Override budgets
with `MAHJONG_DISTILL_ITERATIONS`, `MAHJONG_DISTILL_GAMES_PER_ITER`,
`MAHJONG_DISTILL_VAL_GAMES`, `MAHJONG_DISTILL_LR`,
`MAHJONG_DISTILL_MAX_HISTORY_LEN`, `MAHJONG_ARENA_SEEDS`, or
`MAHJONG_RUN_PPO_SMOKE=0`.

For a local run, set `MAHJONG_SMOKE_DIR` to a fresh directory and run
`python colab/distill_gpu_smoke.py` with the same Teacher settings. Set
`MAHJONG_ALLOW_CPU=1` to allow a CPU fallback when CUDA is unavailable.
