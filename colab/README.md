# Colab deployment

Runs the collection → preparation → BC training → RL PPO self-play → online/Arena
evaluation pipeline on a rented Colab VM. See [development conventions](../docs/development.md)
for the local baseline.

Each script is standalone because `colab exec -f` ships exactly one file to the
VM; nothing here is importable from the repository.

## Fast prebuilt flow (GitHub Release + optional Google Drive)

`.github/workflows/linux-prebuilt.yml` builds a Linux x86_64 archive
(`mahjong-prebuilt-linux-x86_64.tar.gz`) containing clean-provenance release
binaries (`bc-collect`, `bc-prepare`) and non-editable wheels (`mahjong_bc`,
`mahjong_eval` `cp312-abi3`, `mahjong_rl`) and publishes a commit-addressed
`prebuilt-<12-char-SHA>` prerelease on every push to `main` (and versioned
`vMAJOR.MINOR.PATCH` tags). The legacy `prebuilt-latest` tag is no longer
updated.

```sh
colab new -s mahjong --gpu T4
# Optional (interactive): mount Google Drive to cache the prebuilt bundle & snapshots
# colab drivemount -s mahjong
colab exec --timeout 300 -s mahjong -f colab/bootstrap.py         # auto-resolves latest prebuilt release (~5s)
colab exec --timeout 900 -s mahjong -f colab/collect_prepare.py   # 200 games -> prepared cache
colab exec --timeout 900 -s mahjong -f colab/train_eval.py        # MLP + suit/rank ResNet on GPU
colab exec --timeout 400 -s mahjong -f colab/eval_before.py       # metrics for restore verification
colab exec --timeout 900 -s mahjong -f colab/online_compare.py    # frozen BC policy vs HeuristicPolicy
colab exec --timeout 1800 -s mahjong -f colab/rl_train_arena.py   # PPO self-play + 2v2 Arena (RL vs BC)
colab stop -s mahjong
```

Because `bootstrap.py` installs non-editable wheels into the existing
`site-packages` and refreshes `importlib.invalidate_caches()`, **no
`colab restart-kernel` is required** and no Rust toolchain or Git clone is
needed on the VM.

By default (`MAHJONG_PREBUILT_TAG=auto`), `bootstrap.py` and `restore.py` query
GitHub Releases for the latest `prebuilt-*` / `v*` bundle (falling back to the
newest Google Drive cache when offline/rate-limited). If no prebuilt release is
available (or when `MAHJONG_FORCE_BUILD=1`), `bootstrap.py` falls back to a
parallel source build (`rustup` + `git clone`), packages the exact same prebuilt
archive (including `mahjong_rl`), and caches it to Google Drive when mounted.

`colab status -s mahjong` shows hardware, `colab url -s mahjong` attaches the
web UI to the same VM, `colab log -s mahjong -o session.ipynb` exports history.
Pass `--timeout` (seconds of kernel silence) for every long-running step; the
default is 30 s.

### Environment overrides

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAHJONG_PREBUILT_TAG` | `auto` | GitHub Release tag (`auto` resolves newest `prebuilt-*`/`v*`, or pin e.g. `prebuilt-9da8eff...`). |
| `MAHJONG_PREBUILT` | `/content/mahjong-prebuilt-linux-x86_64.tar.gz` | Explicit/uploaded local prebuilt archive path (highest priority). |
| `MAHJONG_DRIVE_DIR` | `/content/drive/MyDrive/mahjong-colab` | Drive directory for cached prebuilt bundles and state snapshots. |
| `MAHJONG_DRIVE_PREFER_CACHE` | `0` | Set `1` to use the Drive prebuilt cache without querying GitHub. |
| `MAHJONG_DRIVE_SYNC` | `1` | In `snapshot.py`, set `0` to skip copying `mahjong-state.tar.gz` to Drive. |
| `MAHJONG_FORCE_BUILD` | `0` | Set `1` to bypass prebuilt artifacts and compile from source. |
| `MAHJONG_OFFLINE` | `0` | Set `1` to skip all GitHub Release network requests. |
| `MAHJONG_GAMES` | `200` | Game count collected by `collect_prepare.py`. |
| `MAHJONG_EPOCHS` | `2` | MLP epoch count in `train_eval.py`. |
| `MAHJONG_RL_GAMES_PER_ITER` | `4` | Games per iteration in `rl_train_arena.py`. |
| `MAHJONG_RL_WARMUP` | `1` | Critic warmup iterations in `rl_train_arena.py`. |
| `MAHJONG_RL_PPO_ITERS` | `2` | Total PPO iterations in `rl_train_arena.py`. |
| `MAHJONG_RL_NO_CUDA_GRAPHS` | `0` | Set `1` to disable Rollout/Optimize CUDA Graphs in `rl_train_arena.py`. |
| `MAHJONG_RL_RESUME` | `0` | Set `1` to resume an existing `rl-run-*` directory instead of starting fresh. |
| `MAHJONG_ARENA_SEEDS` | `2` | Validation seed count for the 2v2 RL-vs-BC Arena matchup. |

## Measured on a T4 runtime

| Item | Value |
| --- | --- |
| Runtime | Python 3.13.16, torch 2.14.1+cu130, numpy 2.4.6, glibc 2.39, 2 vCPU, 12.7 GiB RAM, T4 15 GiB |
| Prebuilt archive size (`bc-collect` + `bc-prepare` + wheels) | ~1.5 MiB |
| Cold bootstrap (GitHub Release, no restart) | 5.6 s (download + SHA-256 + `uv` install + CUDA/Env check) |
| Cold bootstrap (local archive / Drive cache, no restart) | 1.8 s |
| Cold bootstrap (fallback source build on VM) | 119.6 s (was 122.8 s + kernel restart) |
| Restore from snapshot + prebuilt runtime (no restart) | 0.5 s (was 83.5 s + kernel restart) |
| Collect + prepare, 200 games | 12.1 s, 57 games/s, 11 232 decisions, 3 shards |
| Train MLP 2 epochs + ResNet 1 epoch, evaluate both | 43.9 s |
| Training throughput, batch 64, incl. validation and checkpoint | 1 379 decisions/s |
| Online compare, 2 seeds × 6 seat placements | 0.5 s inference + 12 games, `--device cuda` |

The 50 000-game baseline recipe is roughly 2.8 M decisions per epoch, about
34 min/epoch per seed at the measured batch-64 rate; a smaller corpus (5 000
games ≈ 3.4 min/epoch) is the realistic Colab scale.

## Google Drive integration

Mount Drive interactively (`colab drivemount -s mahjong` or via the Colab web
UI) before running `bootstrap.py`, `snapshot.py`, or `restore.py`.

- **Prebuilt cache (`<drive>/prebuilt/`)**: `bootstrap.py` checks Drive before
  downloading from GitHub (for `auto`, it verifies the remote manifest commit
  against the cached bundle and reuses Drive when up to date). Any newly
  downloaded or source-built archive is written back to Drive atomically.
- **Snapshots (`<drive>/snapshots/mahjong-state.tar.gz`)**: `snapshot.py`
  mirrors the tarball into Drive automatically (covering `bc-cache`, `bc-run-*`,
  `rl-run-*`, `rl-profile-*`, `rl-policy*.pt`, `online-eval-*`, `arena-*`, `runs`,
  `checkpoints`, and `sichuan-mahjong-sim` minus `target/`), and `restore.py`
  restores directly from Drive without local `colab download` / `colab upload`.
- **Keep hot working files on `/content`**: Never point `bc-cache` (`mmap`),
  active `bc-data` shards, or active RL run directories (`rl_last.pt`) directly
  at Drive FUSE; random small-file reads and writes on Drive are much slower than
  local `/content` SSD. Use Drive only for compressed archives, prebuilt bundles,
  and saved checkpoints.

## Persistence

Without Google Drive, transfer `mahjong-state.tar.gz` through your local
machine:

```sh
colab exec -s mahjong -f colab/snapshot.py
colab download -s mahjong content/mahjong-state.tar.gz mahjong-state.tar.gz
colab upload -s new mahjong-state.tar.gz content/mahjong-state.tar.gz
colab exec --timeout 300 -s new -f colab/restore.py
colab exec --timeout 400 -s new -f colab/verify_restore.py
```

With Google Drive mounted on both VMs, skip the download/upload steps:

```sh
colab exec -s mahjong -f colab/snapshot.py           # archives to /content and mirrors to Drive
# On a new VM after `colab drivemount -s new`:
colab exec --timeout 300 -s new -f colab/restore.py  # reads snapshot + prebuilt from Drive
colab exec --timeout 400 -s new -f colab/verify_restore.py
```

## Adaptation notes

- **Python 3.13, not 3.12.** The online extension is PyO3 `abi3-py312`, so the
  `cp312-abi3` wheel built on `ubuntu-22.04` (glibc 2.35) loads cleanly on
  Colab's Python 3.13 / glibc 2.39.
- **Version bounds are lower bounds only.** Installing wheels with `--no-deps`
  keeps the image's preinstalled CUDA PyTorch and NumPy untouched.
- **Clean provenance.** Both `.github/workflows/linux-prebuilt.yml` and the
  source-build fallback compile `bc-collect`/`bc-prepare` and the `online`
  PyO3 wheel with external `CARGO_TARGET_DIR`s on a spotless tree before
  building `./python` and `./rl`, so `BC_GIT_DIRTY=0` and `EXT_GIT_DIRTY=0`.
- **RL thread stability.** `rl_train_arena.py` fixes `OMP_NUM_THREADS=1` and
  `MKL_NUM_THREADS=1` across RL invocations so recovery checks and 2-vCPU
  performance stay consistent.
- **Child stdout is not in the exec stream.** Scripts run subprocesses with
  `stdout=PIPE` and reprint each line; otherwise subprocess output is lost.
- **RAM budget.** The baseline recipe's `--ram-limit-mib 14336` cannot fit the
  T4's 12.7 GiB. Default `mmap` works and forces `--num-workers 0`; for the RAM
  path use a fitted budget.
- **CUDA prefetch.** `--batch-transfer cuda-prefetch --pinned-limit-mib 64` is
  ample (two slots need <1 MiB at batch 64) and produced the same validation
  NLL as `sync` from the same seed.
- **Seed selection.** `--seeds` must belong to the frozen split, so
  `online_compare.py` and `rl_train_arena.py` derive validation seeds from
  `mahjong_eval.seed_split` instead of reusing the 50k-corpus examples.
- **Offline or rate-limited environments.** Upload `mahjong-prebuilt-linux-x86_64.tar.gz`
  to `content/mahjong-prebuilt-linux-x86_64.tar.gz` (or keep it in Google Drive
  with `MAHJONG_OFFLINE=1`). For offline source fallback, upload a `git bundle`
  to `content/repo.bundle`.

## Reproducibility across VMs

With the same commit, seed and cache, the MLP checkpoints were byte-identical on
two different T4 VMs (same `best.pt`/`last.pt` SHA-256). The suit/rank ResNet was
not: validation NLL 1.68013 vs 1.67963 with identical configuration, so GPU
kernel selection differs between instances. Compare ResNet runs with a
tolerance or on fixed hardware; do not assume byte equality.
