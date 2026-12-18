# Phase 2B-2 Validation Report: Actor Belief Auxiliary Heads (Validation Only)

Training-only belief auxiliary supervision heads for Encoding v2 PPO on branch
`feat/phase2b2-actor-belief-aux`, branched from `feat/phase2b1-belief-targets`
(`a88758f`), reusing the Phase 2B-1 native belief-target pipeline
([`docs/phase2b1-belief-targets.md`](phase2b1-belief-targets.md)).

All evaluations used the native `validation` seed split only. Fresh Test
cohorts were not accessed.

## 1. Architecture, Losses, and Isolation Contract

### 1.1 Shared Encoder Representation & Training-Only Heads

[`MahjongTransformerPolicy`](../python/mahjong_bc/transformer.py) exposes
`score_with_static_tokens` and `encode_static_tokens` to extract the final
`RMSNorm`-normalized static token slice (`[B, 32, d_model]`, ordered
`[Global, Self, NextCW, Opposite, PrevCW, Tile_0..Tile_26]`) in both padded
(`DecisionInputsV2`) and packed (`PackedDecisionInputsV2`) layouts without
altering `forward`, `score`, `state_dict`, rollout, inference, or v3 policy
checkpoint format.

[`ActorBeliefAuxHeads`](../rl/mahjong_rl/belief_aux.py) attaches three
lightweight training-only MLP heads (`17,096` total parameters at `d_model=64`,
~6% of the Small Transformer Actor) outside the exported Actor:

| Task | Config Weight (default `0.0`) | Input Tokens | Output Shape | Loss & Validity Mask |
| --- | --- | --- | --- | --- |
| Opponent concealed hand counts (`0..=4`) | `belief_aux_hand_coef` | `T[0..27]` + `P[1..4]` (additive SiLU MLP) | `(B, 3, 27, 5)` | 5-class FP32 CE, masked by `opponent_active_mask[:, :, None]` |
| Opponent shape tenpai & legal Hu readiness | `belief_aux_tenpai_coef` | `P[1..4]` (SiLU MLP) | `(B, 3, 2)` | Mean of two FP32 BCEs (`opponent_shape_tenpai`, `opponent_legal_hu_ready`), masked by `opponent_wait_mask` |
| Per-tile legal deal-in danger | `belief_aux_danger_coef` | `T[0..27]` (SiLU MLP) | `(B, 27)` | FP32 BCE (`tile_deal_in_danger`), masked by `deal_in_danger_mask[:, None]` |

Key invariants:

- **Default off & legacy preservation**: All three weights default to `0.0`
  and are omitted from `TrainSettings.to_dict()` when disabled, preserving the
  exact `full_tuned_lambda095` resolved config SHA-256, legacy recovery keys
  (`models={actor, critic, reference}`, `optimizers={actor, critic}`), and
  bit-identical disabled-path behavior.
- **Auto-enabling & strict isolation**: Setting any weight `> 0` automatically
  enables `collect_belief_targets=true` (Encoding v2 only; rejected on v1).
  Hidden belief targets never enter `MahjongTransformerPolicy`, rollout
  selectors, CUDA graphs, published snapshots, or `export_policy` outputs.
- **Masking, zero-valid batches & AMP stability**: Heads execute under the
  Actor's optional FP16 autocast, cast logits to FP32, validate finiteness via
  `FiniteChecks`, zero masked losses with `torch.where`, and divide by
  `valid_elements.clamp_min(1.0)` so all-zero valid minibatches return finite
  `0.0` with zero (not `None`) gradients.
- **Joint backward with decoupled head optimizer**: A single backward pass of
  `ppo_loss + aux_loss` routes auxiliary gradients into `actor.state_encoder`
  (never `actor.candidate_decoder`). Only enabled heads are instantiated and
  updated by `belief_aux_optimizer` (default `AdamW(lr=1e-3, weight_decay=0.01)`)
  with independent gradient clipping so newly initialized heads can adapt
  despite the Actor's small `1.2e-5` fine-tuning LR without distorting Actor
  gradient clipping. Head weights, optimizer state, and
  `belief_aux_optimizer_steps` are persisted and validated across `rl_last.pt`
  checkpoint/resume.

## 2. Conservative Weight Selection Rationale

Before running the ablation, we measured pre-update encoder gradient norms on a
single 32-game `train`-split rollout (`train_seed_start=0`, no validation/test
access) from `p0.pt` at unit weights `(1.0, 1.0, 1.0)`:

- Fresh heads: `ppo_norm = 1.574`, unit `hand_norm = 0.757`, `tenpai_norm = 0.173`, `danger_norm = 0.497`.
- After 1 warmup update of the heads: `ppo_norm = 0.748`, unit `hand_norm = 0.626`, `tenpai_norm = 0.147`, `danger_norm = 0.522` (total unit `aux_norm / ppo_norm = 1.08`, too large relative to PPO).

To keep auxiliary gradients clearly active yet conservatively subordinate to
PPO (`~3–10%` of `ppo_norm`) without hyperparameter sweeping, we fixed one
round, balanced weight vector:

- `belief_aux_hand_coef = 0.05`
- `belief_aux_tenpai_coef = 0.10`
- `belief_aux_danger_coef = 0.10`
- `belief_aux_optimizer = {"lr": 1e-3, "weight_decay": 0.01}` (default; `fused=true` on CUDA)

## 3. Environment and Common Conditions

- **Hardware / runtime**: Google Colab Tesla T4 (`x86_64` Linux `6.6.159+`),
  Python `3.13.18`, PyTorch `2.14.1+cu130`, `OMP_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, release native wheel `mahjong_eval._native` built from
  clean commit `8aa33484b420db29c721694989b3147083f125e5` (`rustc 1.100.1`,
  `source_complete=true`, `git_dirty=false`, including Phase 2B-1
  `TrainingBeliefTargets`).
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
  `packed_attention=true`, `length_bucketing=true`,
  `critic_suit_augmentation=false`, `actor_suit_augmentation=false`), truncated
  to `ppo_iterations=48` (56 total iterations, 28,672 learner games per arm)
  with `torch_compile=false` on the main 48-iter ablation to match Phase 2A and
  avoid ~280s Inductor cold-start confounding.
- **Treatment (`belief_aux`)**: identical to `ctrl` except
  `belief_aux_hand_coef=0.05`, `belief_aux_tenpai_coef=0.10`,
  `belief_aux_danger_coef=0.10`.
- **Primary Arena metric**: signed per-seat net score difference per deal in
  balanced 2v2 Arena evaluation (`6` placements per deal) over the first
  **1,024 native `validation` seeds** (`2..10982`, 6,144 games per matchup,
  `batch_size=64`, `concurrent_games=128`, `cuda:0`). Reported 95% CIs are
  deal-paired Validation intervals only (`n = 1` training seed).

## 4. CUDA Compiled Stack & Resume Smoke Verification (`torch_compile=true`)

Before the main ablation, verified the full compiled CUDA stack (`amp=true`,
`cuda_graphs=true`, `packed_attention=true`, `length_bucketing=true`,
`torch_compile=true`, `actor_gradient_probe_interval=1`,
`games_per_iteration=64`) across a split `train(2) + resume(1)` boundary
(1 warmup + 2 PPO iterations) for three configurations including Phase 2A
Critic-only suit augmentation and Privileged Critic:

| Smoke Arm | Verified Iters | `actor_train` (comp/eager) | `actor_eval` (comp/eager) | `belief_aux_eval` (comp/eager) | `critic_train` (comp/eager) | `critic_eval` (comp/eager) | AMP Steps (A/C/Aux) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` + `belief_aux` | 3 | `36 / 0` | `12 / 0` | `12 / 0` | `54 / 0` | `18 / 0` | `36 / 54 / 36` |
| `full` + `belief_aux` + `critic_suit_aug` | 3 | `36 / 0` | `12 / 0` | `12 / 0` | `54 / 0` | `18 / 0` | `36 / 54 / 36` |
| `privileged` + `belief_aux` | 3 | `36 / 0` | `12 / 0` | `12 / 0` | `0 / 54` (eager by design) | `0 / 18` (eager by design) | `36 / 54 / 36` |

All three arms passed with zero NaNs, zero AMP overflow skips, zero unexpected
Inductor eager fallbacks, full `verify-history` integrity, and pure v3
`MahjongTransformerPolicy` export (zero auxiliary weights in exported
checkpoints).

## 5. Single-Factor 48-PPO-Iteration Ablation Results

### 5.1 Throughput and Training Overhead

| Arm | Elapsed (s) | Throughput (g/s) | Decisions/s | Warmup (s/iter) | PPO Total (s/iter) | PPO Rollout / Optimize (s/iter) | AMP Steps (A/C/Aux) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl` | `666.0` | `43.05` | `1,490.3` | `7.32` | `12.61` | `2.70 / 9.59` | `1,724 / 2,012 / —` |
| `belief_aux` | `803.8` | `35.67` | `1,240.3` | `7.96` | `15.41` | `3.07 / 11.98` | `1,728 / 2,016 / 1,728` |

In eager mode (`torch_compile=false`), `belief_aux` added **`+20.7%`** wall
time (`+2.80s` per PPO iteration: `+0.37s` rollout belief-target collection,
`+2.39s` optimize including auxiliary forward/backward, pre- and post-update
rollout auxiliary evaluation passes, and per-iteration shared-encoder gradient
probing), with zero NaNs and zero AMP overflow skips. (The 4-step difference in
Actor/Critic optimizer steps reflects `+4,382` eligible learner decisions across
28,672 games after trajectory divergence, not overflow skips.)

### 5.2 Auxiliary Task Out-of-Sample Loss, Positive Rates & Marginal Baselines

Simple baselines are the exact empirical marginal entropy on each rollout's
valid elements (`H(p)` for 5-class hand counts and binary entropy `H_2(p)` for
each BCE target). Across all 48 PPO iterations, valid-element empirical target
rates were:

- **Opponent hand counts** (`opponent_active_mask`): `0: 65.86%`, `1: 25.39%`,
  `2: 7.47%`, `3: 1.27%`, `4: 0.02%` (nonzero rate `34.15%`, marginal CE `0.8740`).
- **Opponent tenpai & legal Hu readiness** (`opponent_wait_mask`):
  `shape_tenpai` positive rate `27.99%` (marginal BCE `0.5927`),
  `legal_hu_ready` positive rate `27.96%` (marginal BCE `0.5925`).
- **Per-tile legal deal-in danger** (`deal_in_danger_mask`): positive rate
  `4.25%` (marginal BCE `0.1759`).

| Window | `hand_ce` OOS / Base (Δ%) | `shape_tenpai` OOS / Base (Δ%) | `legal_hu_ready` OOS / Base (Δ%) | `danger_bce` OOS / Base (Δ%) | Post-Update (H / T / D) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO 1 (init) | `1.6189 / 0.8750` (`+85.0%`) | `0.7062 / 0.5885` (`+20.0%`) | `0.6920 / 0.5880` (`+17.7%`) | `0.6785 / 0.1728` (`+292.8%`) | `0.8844 / 0.5762 / 0.2317` |
| PPO 2 | `0.8861 / 0.8757` (`+1.2%`) | `0.5814 / 0.5936` (`-2.1%`) | `0.5843 / 0.5930` (`-1.5%`) | `0.2328 / 0.1760` (`+32.2%`) | `0.8695 / 0.5575 / 0.1892` |
| PPO 1–16 | `0.8858 / 0.8734` (`+1.4%`) | `0.5149 / 0.5924` (`-13.1%`) | `0.5145 / 0.5921` (`-13.1%`) | `0.2091 / 0.1747` (`+19.7%`) | `0.8335 / 0.4991 / 0.1768` |
| PPO 17–32 | `0.7792 / 0.8740` (`-10.8%`) | `0.4636 / 0.5928` (`-21.8%`) | `0.4629 / 0.5925` (`-21.9%`) | `0.1686 / 0.1765` (`-4.4%`) | `0.7762 / 0.4606 / 0.1679` |
| PPO 33–48 | `0.7621 / 0.8746` (`-12.9%`) | `0.4522 / 0.5930` (`-23.7%`) | `0.4515 / 0.5928` (`-23.8%`) | `0.1661 / 0.1767` (`-6.0%`) | `0.7599 / 0.4495 / 0.1653` |
| **PPO tail-8 (41–48)** | **`0.7600 / 0.8751` (`-13.2%`)** | **`0.4530 / 0.5941` (`-23.7%`)** | **`0.4522 / 0.5939` (`-23.9%`)** | **`0.1662 / 0.1772` (`-6.2%`)** | `0.7579 / 0.4506 / 0.1655` |
| PPO 48 (iter 56) | `0.7564 / 0.8759` (`-13.6%`) | `0.4524 / 0.6016` (`-24.8%`) | `0.4509 / 0.6012` (`-25.0%`) | `0.1694 / 0.1816` (`-6.7%`) | `0.7538 / 0.4502 / 0.1689` |

All three tasks beat their empirical marginal entropy baselines out-of-sample
with negligible train-to-OOS overfitting gaps (`0.0007–0.0021` in tail-8).

### 5.3 Shared Encoder Gradient Scale & Head Gradient Norms

Pre-update FP32 probes (`256` strided rows per PPO iteration) comparing
`actor.state_encoder` gradient L2 norms from PPO vs. weighted auxiliary losses:

| Window | `ppo_norm` | `aux_norm` | `aux / ppo` | `cos(ppo, aux)` | Weighted `hand` | Weighted `tenpai` | Weighted `danger` | Head Grad Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO 1 | `1.9075` | `0.0520` | `0.0273` | `+0.0453` | `0.0368` | `0.0184` | `0.0481` | `0.1713` |
| PPO 1–16 | `2.2550` | `0.0618` | `0.0279` | `+0.0062` | `0.0083` | `0.0558` | `0.0135` | `0.0493` |
| PPO 17–32 | `2.3636` | `0.0737` | `0.0335` | `+0.0035` | `0.0161` | `0.0698` | `0.0094` | `0.0245` |
| PPO 33–48 | `2.3081` | `0.0885` | `0.0407` | `+0.0046` | `0.0146` | `0.0846` | `0.0110` | `0.0172` |
| **PPO tail-8 (41–48)** | `2.1823` | `0.0845` | **`0.0414`** | **`+0.0103`** | `0.0161` | `0.0806` | `0.0115` | `0.0182` |
| PPO all (1–48) | `2.3089` | `0.0747` | `0.0340` | `+0.0048` | `0.0130` | `0.0701` | `0.0113` | `0.0303` |

### 5.4 PPO, Critic, and Actor Gradient Probe Dynamics

| Window | Arm | `ev` | `oos_ev` | EV Gap | `critic_loss` | `clip` | `ref_kl` | `old_new_kl` | `entropy` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup end (iter 8) | `ctrl` | `0.3298` | `0.2457` | `+0.0841` | `0.0215` | — | — | — | — |
| Warmup end (iter 8) | `belief_aux` | `0.3298` | `0.2457` | `+0.0841` | `0.0215` | — | — | — | — |
| PPO 1–16 | `ctrl` | `0.3434` | `0.2900` | `+0.0533` | `0.0139` | `0.0209` | `0.0160` | `0.00169` | `0.2970` |
| PPO 1–16 | `belief_aux` | `0.3417` | `0.2861` | `+0.0556` | `0.0140` | `0.0210` | `0.0183` | `0.00169` | `0.3038` |
| PPO 17–32 | `ctrl` | `0.3514` | `0.3035` | `+0.0478` | `0.0135` | `0.0218` | `0.0451` | `0.00178` | `0.2544` |
| PPO 17–32 | `belief_aux` | `0.3564` | `0.3090` | `+0.0474` | `0.0142` | `0.0221` | `0.0476` | `0.00175` | `0.2557` |
| PPO 33–48 | `ctrl` | `0.3700` | `0.3205` | `+0.0495` | `0.0136` | `0.0204` | `0.0683` | `0.00163` | `0.2355` |
| PPO 33–48 | `belief_aux` | `0.3647` | `0.3197` | `+0.0451` | `0.0133` | `0.0218` | `0.0773` | `0.00174` | `0.2311` |
| **PPO tail-8 (41–48)** | `ctrl` | `0.3698` | `0.3207` | `+0.0491` | `0.0136` | `0.0200` | `0.0701` | `0.00160` | `0.2332` |
| **PPO tail-8 (41–48)** | `belief_aux` | `0.3704` | `0.3249` | `+0.0454` | `0.0134` | `0.0209` | `0.0825` | `0.00167` | `0.2240` |
| PPO all (1–48) | `ctrl` | `0.3549` | `0.3047` | `+0.0502` | `0.0137` | `0.0210` | `0.0431` | `0.00170` | `0.2623` |
| PPO all (1–48) | `belief_aux` | `0.3543` | `0.3049` | `+0.0494` | `0.0138` | `0.0216` | `0.0477` | `0.00173` | `0.2635` |

Pre-update Actor score-gradient probes (`actor_gradient_probe_interval=16`,
`4` disjoint game groups × `128` rows):

| PPO Step (Iter) | Arm | `variance` | `mean_norm_sq` | `noise_ratio` |
| ---: | --- | ---: | ---: | ---: |
| 16 (iter 24) | `ctrl` | `13.6302` | `3.4070` | `4.0006` |
| 16 (iter 24) | `belief_aux` | `13.4243` | `3.4614` | `3.8783` |
| 32 (iter 40) | `ctrl` | `18.3840` | `4.4317` | `4.1483` |
| 32 (iter 40) | `belief_aux` | `15.1130` | `3.7215` | `4.0610` |
| 48 (iter 56) | `ctrl` | `27.5820` | `6.0687` | `4.5449` |
| 48 (iter 56) | `belief_aux` | `27.0171` | `6.3443` | `4.2585` |
| **3-probe mean** | `ctrl` | `19.8654` | `4.6358` | `4.2313` |
| **3-probe mean** | `belief_aux` | `18.5181` | `4.5091` | `4.0659` |

### 5.5 1,024-Deal Validation 2v2 Arena (`validation` seeds `2..10982`, 6,144 games/matchup)

| Matchup | Elapsed (g/s) | Deal Mean Diff (A − B) | Deal SE | Deal-Paired 95% CI | Win Rate (A / B) |
| --- | ---: | ---: | ---: | --- | --- |
| `belief_aux` vs `ctrl` | `125.5s (48.95)` | `+0.0394` | `0.0444` | `[-0.0476, +0.1264]` | `71.52% / 71.35%` |
| `belief_aux` vs `p0` | `132.4s (46.42)` | `+0.0246` | `0.0443` | `[-0.0622, +0.1114]` | `71.36% / 71.69%` |
| `ctrl` vs `p0` | `129.2s (47.55)` | `+0.0358` | `0.0412` | `[-0.0450, +0.1166]` | `71.57% / 71.80%` |
| Indirect `(aux vs p0) − (ctrl vs p0)` | paired on 1,024 deals | `-0.0112` | `0.0506` | `[-0.1103, +0.0879]` | — |

## 6. Mechanism Analysis & Limitations

1. **Out-of-sample belief supervision works cleanly without PPO destabilization**:
   All three auxiliary tasks beat their empirical marginal entropy baselines
   out-of-sample (`-13.2%` hand CE, `-23.8%` tenpai/legal-Hu BCE, `-6.2%`
   deal-in danger BCE in tail-8) with minimal OOS-to-post gap (`<= 0.0021`).
   Shared encoder auxiliary gradients stayed conservative (`3.4%–4.1%` of PPO
   encoder gradient norm) and nearly orthogonal (`cos = +0.0048` mean,
   `+0.0103` tail-8), preserving normal PPO clipping (`0.0216` vs `0.0210`),
   `old_new_kl` (`0.00173` vs `0.00170`), entropy (`0.2635` vs `0.2623`), and
   Critic OOS EV (`0.3049` vs `0.3047`).
2. **Gradient distribution across tasks**: Once the heads adapt past PPO 1,
   `tenpai` (`0.0806` tail-8) provides ~5–7× more encoder gradient norm than
   `hand` (`0.0161`) or `danger` (`0.0115`) because `hand` and `danger` rapidly
   concentrate on dominant zero/safe classes.
3. **Playing strength is statistically inconclusive at 48 PPO iterations**:
   Direct 2v2 (`+0.0394`, 95% CI `[-0.0476, +0.1264]`) is positive while the
   deal-paired indirect contrast vs `p0` (`-0.0112`, 95% CI `[-0.1103, +0.0879]`)
   is near zero; both intervals span zero. Auxiliary loss reduction does not
   substitute for playing-strength evidence.
4. **Compute overhead & limitations**: Single training seed (`run_seed=7`),
   short horizon (`48` of `256` iterations), and `+20.7%` eager training time
   overhead (partly from per-iteration diagnostic passes and eager head ops;
   amortized better under Inductor on 256-iteration runs). Validation split
   only; Fresh Test was never accessed.

## 7. Decisions and Combination Recommendations

- **Do not claim playing-strength superiority** and **keep all auxiliary
  weights at `0.0` by default**.
- **Retain Phase 2B-2 as a verified, composable Phase 2 module**: Zero Inductor
  eager fallbacks, zero AMP skips, clean `critic_suit_augmentation=true` and
  `privileged` Critic interoperability, and exact checkpoint/export isolation.
- **Next steps before any full-factorial evaluation**:
  1. Implement **Phase 2C** (Distributional Critic) so Phase 2A (`critic_suit_augmentation`),
     Phase 2B (`belief_aux`), and Phase 2C can be evaluated together in the
     planned multi-factor study (with longer 256-iteration horizon under
     `torch_compile=true`, where Inductor amortizes the auxiliary head cost and
     representation shaping has enough Actor steps to influence policy quality).
  2. When running longer horizons, optionally gate the diagnostic-only
     `shared_encoder_grad` probe to `actor_gradient_probe_interval` to recover
     part of the `+20.7%` eager overhead, and consider testing moderately
     higher `hand`/`danger` weights (e.g. `hand=0.10, tenpai=0.10, danger=0.20`)
     if aiming to equalize per-task encoder gradient contributions alongside
     Phase 2A + Phase 2C.
