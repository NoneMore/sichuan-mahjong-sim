# Phase 2A Validation Report: Critic-Only Suit Augmentation (Validation Only)

Evaluated independent Actor/Critic $S_3$ suit-permutation augmentation with
**Critic-only** mode (`critic_suit_augmentation=true`) on branch
`feat/phase2a-critic-suit-aug`, branched from `feat/phase1-compute-efficiency`
(`372994c`), using native extension `prebuilt-7ae1259f3626`.

This single-factor ablation tests the hypothesis from the
[Phase 1 validation report](phase1-validation.md): applying $S_3$ suit
permutations exclusively to Critic optimization should retain the Critic
out-of-sample explained variance (OOS EV) and anti-overfitting gains while
eliminating the Actor entropy inflation and update shrinkage observed under
joint Actor+Critic `suit_augmentation=true`.

All evaluations used the native `validation` seed split only. Fresh Test
cohorts were not accessed.

## 1. Environment and Common Conditions

- **Hardware / runtime**: Google Colab Tesla T4 (`x86_64` Linux), Python
  `3.13.18`, PyTorch `2.14.1+cu130`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  prebuilt native extension `7ae1259f36262eed00f0f1e31a6cc296e42a7cce` overlaid
  with Phase 2A Python packages (`mahjong_bc`, `mahjong_eval`, `mahjong_rl`).
- **Checkpoints**: initial Actor `artifacts/rl-baseline-v3/models/p0.pt`
  (distilled v2 Small Transformer), frozen opponent
  `artifacts/rl-baseline-v3/models/v1-p704.pt`.
- **Base PPO control (`ctrl`)**: exact `full_tuned_lambda095` resolved config
  from [aac-validation-protocol/manifest.json](../rl/reference/aac-validation-protocol/manifest.json)
  (`run_seed=7`, `train_seed_start=0`, `warmup_iterations=8`,
  `games_per_iteration=512`, `concurrent_games=128`, `batch_size=128`,
  `minibatch_size=1024`, `epochs=2`, `actor_lr=1.2e-5` cosine horizon 256 to
  `0.2`, `critic_lr=1e-4` with `weight_decay=0.05`, `gae_lambda=0.95`,
  `kl_coef=0.0`, `entropy_coef=0.0005` linear horizon 96 to `0.0`,
  `actor_gradient_probe_interval=16`, `history_capacity=12`,
  `publication_interval=4`, `mode_weights=[55, 35, 10]`,
  `teacher_cache_bytes=27787264`, `amp=true`, `cuda_graphs=true`,
  `packed_attention=true`, `length_bucketing=true`), truncated to
  `ppo_iterations=48` (56 total iterations, 28,672 learner games per arm) with
  `torch_compile=false` on the main 48-iter ablation to avoid ~280s Inductor
  cold-start confounding.
- **Treatment (`critic_suit_aug`)**: identical to `ctrl` except
  `critic_suit_augmentation=true` (`actor_suit_augmentation=false`).
- **Primary Arena metric**: signed per-seat net score difference per deal in
  balanced 2v2 Arena evaluation (`6` placements per deal) over the first
  **1,024 native `validation` seeds** (`2..10982`, 6,144 games per matchup,
  `batch_size=64`, `concurrent_games=128`, `cuda:0`). Reported 95% CIs are
  deal-paired Validation intervals only (`n = 1` training seed).

## 2. CUDA Stack & Resume Health Check (`torch_compile=true`)

Before the main ablation, verified `critic_suit_augmentation=true` under the
full compiled CUDA stack (`amp=true`, `cuda_graphs=true`,
`packed_attention=true`, `torch_compile=true`, `actor_gradient_probe_interval=1`,
`games_per_iteration=64`) across a split `train(2) + resume(1)` boundary
(1 warmup + 2 PPO iterations) for both Critic architectures:

| Critic Arch | Verified Iters | `actor_train` (comp/eager) | `actor_eval` (comp/eager) | `critic_train` (comp/eager) | `critic_eval` (comp/eager) | AMP Steps (A/C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 3 | `6 / 0` | `6 / 0` | `6 / 0` | `6 / 0` | `12 / 18` |
| `privileged` | 3 | `6 / 0` | `6 / 0` | `0 / 6` (eager by design) | `0 / 6` (eager by design) | `12 / 18` |

Both runs completed with zero NaNs, zero AMP overflow skips, zero unexpected
Inductor eager fallbacks, and full `verify-history` integrity.

## 3. Single-Factor 48-PPO-Iteration Ablation Results

### 3.1 Throughput and Optimization Summary

| Arm | Elapsed (s) | Throughput (g/s) | Decisions/s | Warmup / PPO (s/iter) | AMP Steps (A/C) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ctrl` | `717.2` | `39.98` | `1,384.7` | `7.88 / 13.63` | `1728 / 2016` |
| `critic_suit_aug` | `725.7` | `39.51` | `1,367.9` | `8.05 / 13.78` | `1726 / 2014` |

Critic-only suit augmentation added **~1.2%** total wall time (~0.15s per PPO
iteration), with zero NaNs and zero AMP skips. (The 2-step difference in
optimizer step counts reflects 359 fewer eligible learner decisions across
28,672 games after trajectory divergence, not overflow skips.)

### 3.2 Critic OOS EV and Actor Dynamics Across Training Windows

| Window | Arm | `ev` | `oos_ev` | EV Gap (`ev - oos_ev`) | `critic_loss` | `clip` | `ref_kl` | `old_new_kl` | `entropy` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup end (iter 8) | `ctrl` | `0.3298` | `0.2457` | `+0.0841` | `0.0215` | — | — | — | — |
| Warmup end (iter 8) | `critic_suit_aug` | `0.2971` | **`0.2515`** | **`+0.0457`** | `0.0220` | — | — | — | — |
| PPO 1–16 | `ctrl` | `0.3412` | `0.2822` | `+0.0590` | `0.0140` | `0.0204` | `0.0160` | `0.00168` | `0.3060` |
| PPO 1–16 | `critic_suit_aug` | `0.3240` | **`0.3008`** | **`+0.0232`** | `0.0139` | `0.0203` | `0.0144` | `0.00164` | `0.3026` |
| PPO 17–32 | `ctrl` | `0.3575` | `0.3119` | `+0.0455` | `0.0137` | `0.0212` | `0.0484` | `0.00169` | `0.2599` |
| PPO 17–32 | `critic_suit_aug` | `0.3366` | **`0.3194`** | **`+0.0171`** | `0.0140` | `0.0208` | `0.0373` | `0.00172` | `0.2515` |
| PPO 33–48 | `ctrl` | `0.3542` | `0.3138` | `+0.0405` | `0.0133` | `0.0222` | `0.0669` | `0.00179` | `0.2357` |
| PPO 33–48 | `critic_suit_aug` | `0.3481` | **`0.3291`** | **`+0.0190`** | `0.0136` | `0.0204` | `0.0596` | `0.00164` | `0.2322` |
| **PPO tail-8 (41–48)** | `ctrl` | `0.3574` | `0.3169` | `+0.0405` | `0.0134` | `0.0215` | `0.0696` | `0.00172` | `0.2323` |
| **PPO tail-8 (41–48)** | `critic_suit_aug` | `0.3544` | **`0.3357`** | **`+0.0188`** | `0.0136` | `0.0205` | `0.0616` | `0.00166` | `0.2297` |
| PPO all (1–48) | `ctrl` | `0.3510` | `0.3026` | `+0.0484` | `0.0137` | `0.0213` | `0.0437` | `0.00172` | `0.2672` |
| PPO all (1–48) | `critic_suit_aug` | `0.3362` | **`0.3165`** | **`+0.0198`** | `0.0138` | `0.0205` | `0.0371` | `0.00167` | `0.2621` |

### 3.3 Actor Gradient Probe Diagnostics

Pre-update Actor score-gradient probes (`actor_gradient_probe_interval=16`,
`4` disjoint game groups × `128` rows per probe):

| PPO Step (Iter) | Arm | `variance` | `mean_norm_sq` | `noise_ratio` |
| ---: | --- | ---: | ---: | ---: |
| 16 (iter 24) | `ctrl` | `8.4026` | `2.3395` | `3.5917` |
| 16 (iter 24) | `critic_suit_aug` | `12.4500` | `3.3422` | `3.7251` |
| 32 (iter 40) | `ctrl` | `12.8822` | `3.5786` | `3.5998` |
| 32 (iter 40) | `critic_suit_aug` | `19.4022` | `4.6562` | `4.1670` |
| 48 (iter 56) | `ctrl` | `17.5447` | `3.7477` | `4.6815` |
| 48 (iter 56) | `critic_suit_aug` | `6.5603` | `1.9250` | `3.4079` |
| **3-probe mean** | `ctrl` | `12.9431` | `3.2219` | `3.9576` |
| **3-probe mean** | `critic_suit_aug` | `12.8042` | `3.3078` | `3.7667` |

### 3.4 1,024-Deal Validation 2v2 Arena (`validation` seeds `2..10982`, 6,144 games/matchup)

| Matchup | Elapsed (g/s) | Deal Mean Diff (A − B) | Deal SE | Deal-Paired 95% CI | Win Rate (A / B) |
| --- | ---: | ---: | ---: | --- | --- |
| `critic_suit_aug` vs `ctrl` | `130.3s (47.17)` | `+0.0114` | `0.0443` | `[-0.0754, +0.0982]` | `72.02% / 71.57%` |
| `critic_suit_aug` vs `p0` | `149.6s (41.08)` | `+0.0306` | `0.0434` | `[-0.0544, +0.1156]` | `71.67% / 71.53%` |
| `ctrl` vs `p0` | `149.4s (41.14)` | `+0.0894` | `0.0430` | `[+0.0052, +0.1735]` | `72.23% / 71.25%` |
| Indirect `(caug vs p0) − (ctrl vs p0)` | paired on 1,024 deals | `-0.0588` | `0.0488` | `[-0.1544, +0.0369]` | — |

## 4. Mechanism Analysis

1. **Critic generalization gain confirmed cleanly**: `critic_suit_augmentation=true`
   raised Critic OOS EV in every window (`+0.0187` in tail-8, `+0.0138` across
   all 48 PPO iterations) and reduced the train-to-OOS EV overfitting gap by
   54–59% (`+0.0405 → +0.0188` in tail-8), at only ~1.2% wall-time cost.
2. **Phase 1 Actor interference eliminated**: Unlike Phase 1's joint
   `suit_augmentation=true` (tail-8 entropy `0.2906`, clip `0.0144`, direct vs
   `ctrl` `-0.0789`), Critic-only augmentation preserved normal Actor entropy
   (`0.2297` vs `0.2323`), clipping (`0.0205` vs `0.0215`), and `old_new_kl`
   (`0.00166` vs `0.00172`), while slightly reducing `reference_kl` drift from
   `p0` (`0.0616` vs `0.0696`).
3. **Playing strength remains statistically inconclusive at 48 PPO iterations**:
   Direct 2v2 (`+0.0114`, 95% CI `[-0.0754, +0.0982]`) and deal-paired indirect
   contrast vs `p0` (`-0.0588`, 95% CI `[-0.1544, +0.0369]`) both span zero
   with opposite signs. Improved Critic OOS EV does not by itself establish
   playing-strength superiority.

## 5. Limitations

- **Single training seed (`n = 1`, `run_seed=7`)**: Cannot estimate
  between-seed variance or establish superiority, non-inferiority, or
  regression.
- **Short training horizon (48 PPO iterations)**: Represents 18.75% of the full
  256-iteration `full_tuned_lambda095` budget. Higher Critic OOS EV may need
  longer horizons or higher-capacity value heads to translate into measurable
  policy differences.
- **Noisy gradient probes**: Only 3 probe points (4 groups × 128 rows each)
  show high step-to-step variance (`noise_ratio` 3.41–4.17 vs 3.59–4.68).
- **Validation split only**: Results are strictly exploratory; Fresh Test was
  never accessed.

## 6. Decisions and Recommendations

- **Do not claim playing-strength improvement** and **do not enable
  `critic_suit_augmentation` by default**.
- **Do not expand to a standalone multi-seed 256-iteration budget for Phase 2A
  alone**: With near-neutral direct (`+0.0114`) and slightly negative indirect
  (`-0.0588`) 48-iter estimates, standalone budget scaling has lower leverage
  than implementing the remaining Phase 2 modules first.
- **Retain as a clean, default-off, composable Phase 2 building block**:
  Because Critic-only suit augmentation delivers a >50% reduction in Critic
  overfitting and +0.019 tail-8 OOS EV at ~1.2% compute overhead with zero
  CUDA/Inductor regressions, keep it enabled as one factor in the planned
  Phase 2 $2^3$ full-factorial ablation alongside **Phase 2B** (Actor auxiliary
  supervision) and **Phase 2C** (Distributional Critic / HL-Gauss), where
  distributional value heads have greater overfitting risk and stronger
  potential positive interaction with Critic suit symmetry.
