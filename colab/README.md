# Colab deployment

Run a small BC → PPO → Arena workflow on a Colab Linux x86-64 VM with
Python 3.12+ and preinstalled PyTorch and NumPy. Each `colab exec -f` sends one
standalone script, so a repository checkout is not needed on the VM.

```sh
colab new -s mahjong --gpu T4
# Optional, interactive: colab drivemount -s mahjong
colab exec -s mahjong --timeout 1200 -f colab/bootstrap.py
colab exec -s mahjong --timeout 900 -f colab/collect_prepare.py
colab exec -s mahjong --timeout 900 -f colab/train_eval.py
colab exec -s mahjong --timeout 900 -f colab/online_compare.py
colab exec -s mahjong --timeout 1800 -f colab/rl_train_arena.py
```

`train_eval.py` trains both an MLP and a suit/rank ResNet on the prepared
mmap cache. Online compare uses the MLP against the native teacher; PPO starts
from the ResNet and Arena compares the exported PPO policy against BC in 2v2
on validation deals. See the [BC pipeline](../docs/bc-pipeline.md),
[RL CLI](../rl/README.md#train-resume-and-export) and
[Arena documentation](../online/README.md) for full-size runs and options.
Stop the runtime with `colab stop -s mahjong` after saving anything you need.

## Runtime selection

Bootstrap installs the binaries and all three wheels from a
[Linux prebuilt release](../docs/development.md#continuous-integration)
without replacing Colab's PyTorch or NumPy. In `auto` mode it checks for the
newest commit-addressed or versioned release, reusing its Drive cache entry
when present (if mounted). A missing or unusable release falls back to a usable
Drive entry, then to a source build from a clean checkout. Releases published
before the RL wheel was added are not usable for this workflow. Start with a
fresh kernel or restart it after switching runtimes if you already imported
any of the installed Mahjong packages.

Use `colab exec --env KEY=VALUE` to override a recipe setting:

| Variable | Use |
| --- | --- |
| `MAHJONG_PREBUILT_TAG` | Pin a release by its full tag; do not substitute a source build if that release is unavailable. Defaults to `auto`. |
| `MAHJONG_PREBUILT` | Use a local archive in preference to Drive or GitHub (default `/content/mahjong-prebuilt-linux-x86_64.tar.gz`). |
| `MAHJONG_OFFLINE=1` | Use a local archive or Drive cache only; do not download or build. |
| `MAHJONG_DRIVE_DIR` | Override `/content/drive/MyDrive/mahjong-colab`, containing `prebuilt/` and `snapshots/`. |
| `MAHJONG_DRIVE_PREFER_CACHE=1` | Try Drive before contacting GitHub. |
| `MAHJONG_FORCE_BUILD=1` | With `auto`, bypass prebuilt lookup and build from a clean checkout or `/content/repo.bundle` if uploaded. Build tools and dependencies may still need network access. |
| `MAHJONG_GAMES`, `MAHJONG_EPOCHS` | Change the collection size (200 games) or MLP training budget (2 epochs). |

## Save, restore and resume

After the active writers have finished or stopped, save the state before
switching runtimes. Keep active caches and run directories on `/content`, not
on Drive.

```sh
colab exec -s mahjong --timeout 600 -f colab/bootstrap.py --env MAHJONG_ACTION=snapshot
```

The snapshot contains the installed runtime bundle, prepared cache, BC/RL runs,
exported RL policies, profiles, online/Arena results and any source checkout
(excluding build caches). Default recipe paths are included automatically;
keep custom outputs under `/content/runs` or `/content/checkpoints` to include
them. Raw `bc-data` is not archived. The local archive is
`/content/mahjong-state.tar.gz` and is mirrored to Drive when mounted unless
`MAHJONG_DRIVE_SYNC=0`. Without Drive, download the archive **before** stopping
the VM, then upload it to the same path on the new VM:

```sh
colab download -s mahjong content/mahjong-state.tar.gz mahjong-state.tar.gz
colab upload -s new mahjong-state.tar.gz content/mahjong-state.tar.gz
```

On a fresh VM (with Drive mounted if using the mirror), restore the snapshot.
Restore installs the saved runtime, never the latest release, and refuses to
overwrite existing experiment directories.

```sh
colab exec -s new --timeout 900 -f colab/bootstrap.py --env MAHJONG_ACTION=restore
colab exec -s new --timeout 1800 -f colab/rl_train_arena.py \
  --env MAHJONG_RL_RESUME=1 --env MAHJONG_ARENA_OUT=/content/arena-rl-resumed
```

Resume needs `rl_last.pt` and the original history in the run directory, along
with a compatible Colab image and GPU/runtime settings; saving the wheels does
not preserve PyTorch, NumPy or the GPU. The wrapper also needs a BC checkpoint
for the subsequent matchup. It continues the committed PPO budget unless
`MAHJONG_RL_PPO_ITERS` is supplied to extend it. Use `MAHJONG_RL_NO_CUDA_GRAPHS=1`
to retry from the last commit after CUDA Graph capture fails. For a new run,
`MAHJONG_RL_GAMES_PER_ITER` changes the smoke budget (4 games per iteration).
`MAHJONG_BC_CHECKPOINT`, `MAHJONG_RL_RUN_DIR`, `MAHJONG_RL_EXPORT` and
`MAHJONG_ARENA_OUT` override the recipe paths; choose a new Arena output for
each matchup. The scripts do not erase existing runs or Arena results.

To check a restored prepared cache, run `bc-prepare verify --cache /content/bc-cache`.
Use `mahjong-rl status --run-dir /content/rl-run-smoke` to inspect the committed
iterations; `resume` checks compatibility before continuing. For a legacy
snapshot without a bundled runtime, inspect and unpack the trusted archive on a
fresh VM and install the original compatible runtime separately.

For longer Drive-persisted PPO scaling runs and milestone evaluations, see the
[RL scaling workflow](scaling/README.md).
