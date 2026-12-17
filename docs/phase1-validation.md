# Phase 1 Compute-Efficiency Validation Report (Validation Only)

Evaluated the four opt-in Phase 1 efficiency mechanisms implemented on branch
`feat/phase1-compute-efficiency` (commit `e156942`, native extension from
`prebuilt-7ae1259f3626`):

1. Encoding v2 $S_3$ suit-permutation primitives and inference-time 3×/6× TTA
   (`mahjong_bc.encoding_v2`, `mahjong_eval.inference.FrozenPolicy`).
2. Training-time 6× suit-permutation augmentation (`suit_augmentation=true`).
3. Unbiased immediate settlement reward decomposition (`reward_mode="immediate"`).
4. Prioritized Fictitious Self-Play (`opponent_sampling="pfsp"`) and
   anchor-preserving history retention (`history_retention="anchor_fifo"`).

All runs used the native `validation` seed split only. Fresh Test cohorts were
not accessed.

## 1. Environment and Common Conditions

- **Hardware / runtime**: Google Colab Tesla T4 (`x86_64` Linux), Python
  `3.13.18`, PyTorch `2.14.1+cu130`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  prebuilt native extension commit `7ae1259f36262eed00f0f1e31a6cc296e42a7cce`
  overlaid with branch `e156942` Python packages.
- **Checkpoints**: initial Actor `artifacts/rl-baseline-v3/models/p0.pt`
  (distilled v2 Small Transformer), frozen opponent `models/v1-p704.pt`, and
  `models/seed-7.pt` for the standalone TTA check.
- **Base PPO control**: `full_tuned_lambda095` settings from
  [aac-validation-protocol/manifest.json](../rl/reference/aac-validation-protocol/manifest.json)
  (`run_seed=7`, `train_seed_start=0`, `games_per_iteration=512`,
  `concurrent_games=128`, `batch_size=128`, `minibatch_size=1024`, `epochs=2`,
  `actor_lr=1.2e-5` cosine horizon 256 to `0.2`, `critic_lr=1e-4` with
  `weight_decay=0.05`, `gae_lambda=0.95`, `kl_coef=0.0`, `entropy_coef=0.0005`
  linear horizon 96 to `0.0`, `history_capacity=12`, `publication_interval=4`,
  `mode_weights=[55, 35, 10]`, `amp=true`, `cuda_graphs=true`,
  `packed_attention=true`, `length_bucketing=true`), truncated to a 4-warmup +
  48-PPO prefix (26,624 learner games per arm).
- **Primary metric**: signed per-seat net score difference per deal in balanced
  2v2 Arena evaluation (`6` placements per deal). Reported 95% CIs are
  deal-paired Validation intervals only (`n = 1` training seed).

## 2. Experiment 1: Inference-Time Suit TTA (`seed-7.pt`)

Evaluated `tta6` vs `base` on the first 512 native `validation` seeds
(`2..5558`, 3,072 games, `batch_size=64`, `concurrent_games=128`, `cuda:0`):

| Matchup | Elapsed (g/s) | Deal Mean Diff (A − B) | Deal SE | 95% CI | Win Rate (A / B) |
| --- | ---: | ---: | ---: | --- | --- |
| `tta6` vs `base` | 119.8s (25.65) | `-0.0166` | `0.0632` | `[-0.1404, +0.1072]` | 71.84% / 71.63% |

**Finding**: On an already-trained Baseline v3 checkpoint (`seed-7.pt`),
6× suit-permutation TTA doubled Arena wall time (~2× slower than base 2v2) with
no positive playing-strength signal.

## 3. Experiment 2: Bundled Phase 1 + CUDA Stack & Resume Check

Ran `control_p48` vs `phase1_p48` with `torch_compile=true` enabled on T4.
`phase1_p48` combined `suit_augmentation=true`, `reward_mode="immediate"`,
`opponent_sampling="pfsp"`, `history_retention="anchor_fifo"`,
`mode_weights=[68, 30, 2]`, `actor_lr=3e-5`, and `entropy_schedule` linear
horizon 256 to `0.2`, and exercised a split `train (50) + resume (2)` boundary.

- **Stack health**: Both arms completed with zero NaNs, zero AMP skips, and
  **zero Inductor eager fallbacks** (`actor_train`, `actor_eval`,
  `critic_train`, `critic_eval`: `36/0` for `control_p48`, `40/0` for
  `phase1_p48`). `anchor_fifo` retained `P0` and evicted `P3`
  (`pool=[0, 1, 2, 4..12]`).
- **Throughput**: `control_p48` ran in `994.0s` (`26.78 g/s`), `phase1_p48`
  (including one resume and 10.7% more learner decisions from higher 4N share)
  ran in `1008.8s` (`26.39 g/s`). The lower average throughput compared to
  full 512-iter runs is due to ~280s of Inductor cold compilation over only 52
  iterations.

| Arm | `tail8_ev` / `oos_ev` | `tail8_clip` | `tail8_refkl` | `tail8_old_new_kl` | `tail8_ent` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `control_p48` | `0.3762 / 0.3259` | `0.0209` | `0.0744` | `0.00171` | `0.2459` |
| `phase1_p48` | `0.1768 / 0.1544` | `0.0539` | `0.1270` | `0.00554` | `0.2786` |

512-deal (3,072-game) Validation 2v2 Arena results:

| Matchup | Deal Mean Diff (A − B) | Deal SE | 95% CI |
| --- | ---: | ---: | --- |
| `control_p48` vs `p0` | `+0.0716` | `0.0634` | `[-0.0527, +0.1959]` |
| `phase1_p48` vs `p0` | `+0.0306` | `0.0732` | `[-0.1129, +0.1741]` |
| `phase1_p48` vs `control_p48` | `-0.1058` | `0.0667` | `[-0.2365, +0.0249]` |
| `phase1_p48 (tta6)` vs `control_p48` | `-0.1771` | `0.0704` | `[-0.3150, -0.0391]` |

**Finding**: Bundling all Phase 1 options with 2.5× higher `actor_lr` halved
Critic OOS EV and regressed against `control_p48`.

## 4. Experiment 3: Four-Arm Single-Factor Ablation

To isolate each factor without LR confounding, ran four matched arms on a single
T4 VM with identical `actor_lr=1.2e-5` and `torch_compile=false` (eliminating
short-run Inductor cold start), evaluated on the first **1,024 native
`validation` seeds** (`2..10982`, 6,144 games per 2v2 Arena):

- `ctrl`: exact `full_tuned_lambda095` prefix.
- `arm_a_pfsp`: only `opponent_sampling="pfsp"` (`power=2.0`,
  `score_scale=0.25`, `ema_decay=0.9`), `history_retention="anchor_fifo"`,
  `mode_weights=[68, 30, 2]`.
- `arm_b_immediate`: only `reward_mode="immediate"`.
- `arm_c_suit_aug`: only `suit_augmentation=true`.

| Arm | Elapsed (g/s) | `tail8_ev` / `oos_ev` | EV Gap | `tail8_clip` | `tail8_ent` | 2v2 vs `ctrl` [95% CI] | 2v2 vs `p0` [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `ctrl` | 673.8s (39.51) | `0.3611 / 0.3167` | `+0.0444` | `0.0226` | `0.2177` | — | **`+0.0892`** `[+0.0053, +0.1731]` |
| `arm_a_pfsp` | 705.2s (37.76) | `0.3690 / 0.3216` | `+0.0474` | `0.0230` | `0.2503` | `-0.0394` `[-0.1271, +0.0483]` | `+0.0111` `[-0.0749, +0.0971]` |
| `arm_b_immediate` | 664.7s (40.06) | **`0.1975 / 0.1342`** | `+0.0633` | `0.0208` | `0.2398` | `-0.0428` `[-0.1310, +0.0454]` | `+0.0319` `[-0.0561, +0.1199]` |
| `arm_c_suit_aug` | 679.6s (39.18) | **`0.3559 / 0.3347`** | **`+0.0212`** | **`0.0144`** | **`0.2906`** | `-0.0789` `[-0.1684, +0.0105]` | *(not captured¹)* |

¹ The Colab websocket dropped during the final `arm_c_vs_p0` Arena after all
four training runs and all three `vs ctrl` comparisons had printed.

## 5. Mechanism Analysis

1. **`reward_mode="immediate"` caused the entire OOS EV drop (`0.3167 → 0.1342`)**:
   - Subtracting `player_scores[0]` removes already-banked points from the
     prediction target, leaving only future variance (`S_T - S_t`).
   - More importantly, under blood-battle rules (血战到底), early kong payments
     are refunded on wall exhaustion if the player fails to reach tenpai
     (退税). Crediting kong points immediately while discounting later refunds
     under `gae_lambda=0.95` biases short-term value estimates and slightly
     hurts strength (`-0.0428 ± 0.0450` vs `ctrl`).
2. **`suit_augmentation=true` helped the Critic but slowed pretrained Actor
   fine-tuning**:
   - `arm_c_suit_aug` achieved the **highest Critic OOS EV (`0.3347`)** and
     halved the train-to-OOS EV overfitting gap (`0.0444 → 0.0212`).
   - However, because `p0.pt` was distilled without suit equivariance, permuting
     suits on 5/6 of Actor minibatches inflated Actor entropy (`0.2177 → 0.2906`)
     and shrank effective updates (`clip 0.0226 → 0.0144`, `old_new_kl
     0.00186 → 0.00140`), costing `-0.0789 ± 0.0456` over 48 iterations.
3. **`arm_a_pfsp` suffered from scale mismatch on short-horizon sampling**:
   - Observed final `pfsp_weights` collapsed to extremes (`P8: 0.00018`,
     `P0: 0.00024` vs `P4: 0.1765`, `P6: 0.1506`). With ~10 `2N2P` games per
     opponent per iteration and multi-point per-game score variance,
     `pfsp_score_scale=0.25` amplifies single-iteration noise into near-total
     starvation. In addition, 48 iterations barely filled `history_capacity=12`,
     so `anchor_fifo` had minimal opportunity to demonstrate long-horizon
     anti-forgetting benefits.

## 6. Decisions and Next Steps

- **Decision**: Retain `full_tuned_lambda095` as the primary PPO control. Keep
  this work on branch `feat/phase1-compute-efficiency` rather than enabling any
  Phase 1 flag by default on `main`.
- **Keep as reusable building blocks**:
  - `mahjong_bc.encoding_v2` suit-permutation primitives are validated and fast;
    consider applying them **Critic-only** (where they raised OOS EV and halved
    overfitting) or during **distillation / from-scratch training**, rather than
    on pretrained Actor PPO updates.
  - If PFSP is revisited in long runs (256–512+ iterations), raise
    `pfsp_score_scale` into the raw-score noise scale (e.g. `2.0–4.0`) or weight
    by win-rate / cumulative count-shrunk means.
- **Recommended next direction (Phase 2)**: Focus compute on higher-leverage
  changes beyond pure-PPO hyperparameter tweaks—specifically dense auxiliary
  supervision heads on the Actor backed by `TrainingHiddenView` (opponent hand
  and tenpai/danger prediction, zero inference overhead), Distributional Critic
  (HL-Gauss, optionally with Critic-only suit augmentation), model/budget
  scaling, and belief-sampled test-time search.
