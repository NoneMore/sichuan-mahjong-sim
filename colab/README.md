# Colab deployment

Run PPO training and Arena evaluation on a Colab Linux x86-64 VM with Python
3.12+ and preinstalled PyTorch and NumPy. Each `colab exec -f` sends one
standalone script, so a repository checkout is not needed on the VM.

```sh
colab new -s mahjong --gpu T4
# Optional, interactive: colab drivemount -s mahjong
colab exec -s mahjong --timeout 1200 -f colab/bootstrap.py
# Run a recipe below. Save state before releasing the VM:
# colab stop -s mahjong
```

## Training inputs

Upload JSON files, not per-field environment variables. Use the same
[TrainConfig](../rl/README.md#configuration), [DistillConfig](../rl/mahjong_rl/distill_config.py)
and [model configs](../python/mahjong_bc/config.py) as the CLI. Use absolute
VM paths for checkpoints and frozen opponents. Set `"device": "cuda:0"` in
formal training JSON for GPU runs; the CLI defaults to CPU.

For ordinary runs use the installed CLI on the VM, e.g.:

```sh
mahjong-rl train --checkpoint checkpoints/bc.pt --config ppo.json --run-dir runs/ppo
mahjong-rl export --run-dir runs/ppo --out checkpoints/policy.pt
mahjong-eval arena --policy rl=checkpoint:checkpoints/policy.pt --policy bc=checkpoint:checkpoints/bc.pt \
  --matchup 2v2 --split validation --seeds 2,10 --device cuda:0 --out arena-rl-vs-bc
mahjong-rl distill-train --teacher checkpoints/teacher.pt --config distill.json \
  --student-config transformer.json --run-dir runs/distill
```

Use fresh output paths. See [distillation](../rl/README.md#policy-distillation-encoding-v1--encoding-v2)
for export, Arena and PPO handoff.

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
```

On the restored VM use `mahjong-rl resume --run-dir runs/ppo` or
`mahjong-rl distill-resume --run-dir runs/distill`. Both use committed settings;
extend total budgets with `--ppo-iterations` or `--iterations`, respectively.

## PPO scaling with synchronous publication

Mount Drive and bootstrap a pinned release as above. Use one writer per
experiment across VMs. Upload the initial checkpoint only for a new run:

```sh
colab upload -s mahjong artifacts/rl-baseline-v3/models/p0.pt content/checkpoints/bc.pt
colab upload -s mahjong ppo.json content/ppo.json
colab upload -s mahjong colab/scaling.py content/scaling.py
echo 'import subprocess; subprocess.run(["python", "/content/scaling.py"], check=True)' | \
  colab exec -s mahjong --timeout 3600 --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
    --env MAHJONG_EXP_ID=seed7 --env MAHJONG_RL_MAX_MINUTES=45 \
    --env MAHJONG_RL_CONFIG_JSON=/content/ppo.json
```

New runs require `MAHJONG_RL_CONFIG_JSON`; omitted fields use CLI defaults.
Set `MAHJONG_BC_CHECKPOINT` to change the checkpoint path, or supply
`MAHJONG_MODEL_CONFIG_JSON` instead for random initialization.
Repeat with the same ID to resume; the input files are no longer needed or
read. `MAHJONG_RL_PPO_ITERS=512` sets the initial total or extends it on resume.
Run the script in a fresh interpreter as above to avoid stale notebook imports.
Use a matching runtime with post-commit support; for older pinned runs use
the matching historical scaling script. One train/resume call keeps the
models, graphs and compiled functions alive. Every `MAHJONG_RL_CHUNK_ITERS`
iterations (default 16, counting warmup) and at the budget boundary, training
pauses after a local commit to publish. This is independent of the PPO
snapshot interval. Time limits apply **between** chunks; allow time for
the last chunk and copy.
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
- Between invocations, [RL resume](../rl/README.md#recovery-and-diagnostics)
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

Only Schema v2 scaling recovery is supported. For Schema v1 (including
unversioned status) or a loose legacy commit, leave the original untouched.
Use the matching historical `colab/scaling.py` and pinned runtime on a copy
(e.g. `git show 9e0a25e:colab/scaling.py` for the original archive format).
Do not convert the archive or substitute a newer training runtime.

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
settings are reused. In `scaling_summary.{json,csv}`, GPU hours are elapsed
training-invocation time, not kernel time or total VM billing. Per-iteration
wall times include startup on the first iteration; `iteration_seconds` covers
the training loop including compilation and local commit. Publication time is
added at the corresponding boundary. The last archive cannot time its own
replacement, so a matching optional `publication.json` supplies that duration.
Missing coverage or an unknown publication cost suppresses the estimate.
Legacy rows retain their within-chunk interpolation. VM setup, idle time and
post-publication bookkeeping after the last measurement are not included.

## GPU smoke tests

```sh
colab exec -s mahjong --timeout 900 -f colab/v2_gpu_smoke.py
colab exec -s mahjong --timeout 900 -f colab/distill_gpu_smoke.py --env MAHJONG_SYNTHETIC_TEACHER=1
```

Both accept `MAHJONG_MODEL_CONFIG_JSON` (a complete TransformerConfig).
For PPO, `MAHJONG_V2_CHECKPOINT` replaces model initialization.
Use `frozen_opponents` in the training JSON for fixed opponent paths.
`MAHJONG_RL_CONFIG_JSON` overrides the small PPO workload; for example,
upload this JSON to check the [AAC stack](../rl/README.md#experimental-critic-validation):

```json
{
  "critic_architecture": "privileged", "actor_gradient_probe_interval": 1,
  "amp": true, "length_bucketing": true, "cuda_graphs": true,
  "packed_attention": true, "torch_compile": true
}
```

For a real teacher replace the synthetic flag with
`MAHJONG_DISTILL_TEACHER=/content/teacher.pt`. `MAHJONG_DISTILL_CONFIG_JSON`
overrides the small distillation workload and uses its exact iteration budget
instead of testing an extra extension. The optional PPO handoff also reads
`MAHJONG_RL_CONFIG_JSON`; disable it with `MAHJONG_RUN_PPO_SMOKE=0`.
Colab retains environment variables between calls; clear unused overrides.
Set `MAHJONG_ARENA_SEEDS` for the validation deal count. Locally set a fresh
`MAHJONG_SMOKE_DIR` and optionally `MAHJONG_ALLOW_CPU=1`.
