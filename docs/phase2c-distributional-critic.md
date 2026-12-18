# Phase 2C Validation Report: HL-Gauss Distributional Critic (Validation Only)

Independent, opt-in HL-Gauss Distributional Critic for Encoding v2 PPO on branch
`feat/phase2c-distributional-critic`, branched from
`feat/phase2b2-actor-belief-aux` (`b8cd81c`).

All training diagnostics and Arena evaluations used the native `train` and
`validation` seed splits only. Fresh Test cohorts were not accessed.

## 1. Architecture, Target Construction, and Isolation Contract

### 1.1 HL-Gauss Value Head & Scalar Restoration

[`HLGaussValueHead`](../rl/mahjong_rl/distributional.py) mirrors
[`MahjongValueHead`](../python/mahjong_bc/transformer.py) (`RMSNorm -> Linear ->
SiLU -> Linear`) while projecting to `num_bins` categorical logits (`3,315`
output parameters vs. `65` scalar parameters at `d_model=64, num_bins=51`, ~1.2%
of the Critic). It plugs directly into both `full` (`MahjongValueNetwork`) and
`privileged` (`PrivilegedCritic`) Critic architectures without modifying the
Actor, rollout selectors, CUDA graphs, published snapshots, or v3 policy export.

- **Default off & legacy preservation**: `critic_value_head` defaults to
  `"scalar"` (existing Huber Critic). When disabled, `critic_value_head` and
  all `critic_hl_gauss_*` fields are omitted from `TrainSettings.to_dict()`,
  preserving the exact `full_tuned_lambda095` resolved config SHA-256
  (`417b2c597d5eb35ff0fcef23536ddb0849461e684242f61b996047d5383c2519`), legacy
  scalar `state_dict` keys, and default-path behavior. Encoding v1 rejects
  `critic_value_head="hl_gauss"` cleanly.
- **Discrete support & Gaussian-smoothed classification targets**: A fixed
  equal-width grid over `[v_min, v_max]` defines `K + 1` bin edges $e_0, \dots,
  e_K$ and `K` bin centers $c_i = \frac{1}{2}(e_i + e_{i+1})$. Scalar targets
  $y$ (Monte Carlo returns in warmup; GAE $\lambda$-returns in PPO, keeping
  `SCORE_SCALE = 16` unchanged) are projected via truncated Gaussian CDF
  integrals:
  $$p_i(y) \propto \tfrac{1}{2}\left[\operatorname{erf}\!\left(\frac{e_{i+1} - \tilde{y}}{\sqrt{2}\,\sigma}\right) - \operatorname{erf}\!\left(\frac{e_i - \tilde{y}}{\sqrt{2}\,\sigma}\right)\right]_+, \quad \tilde{y} = \operatorname{clip}(y, v_{\min}, v_{\max}),$$
  normalized over the `K` bins in FP32 (`hl_gauss_target_probs`) and trained
  with FP32 categorical cross-entropy (`hl_gauss_cross_entropy`).
- **Explicit out-of-support handling**: Targets outside `[v_min, v_max]` are
  clamped to `[v_min, v_max]` before Gaussian smoothing so normalization never
  underflows. Every iteration logs `target_support` and `mc_support`
  (`in_support_rate`, `below_support_rate`, `above_support_rate`,
  `clipped_rate`, `min`, `max`) under `diagnostics["distributional_critic"]`.
- **Unchanged scalar expectation semantics**: `critic_values` restores scalar
  $V_\theta(s) = \sum_{i=0}^{K-1} \operatorname{softmax}(\ell_\theta(s))_i c_i$
  in FP32. GAE, advantage normalization, PPO clipping/entropy objectives, Actor
  rollout, and inference remain identical to the scalar Critic path. No
  risk-sensitive objective is introduced.
- **AMP, Inductor & recovery integrity**: Forward passes run under optional FP16
  autocast and immediately cast logits to FP32 before `FiniteChecks`, softmax,
  expected value, and cross-entropy. `HLGaussValueHead` persists a `float64`
  `hl_gauss_spec` buffer (`[schema_version, num_bins, v_min, v_max, sigma]`)
  checked by `recovery.load_model_state` on resume.

## 2. Support, Bins, and Sigma Selection Rationale

Before running the ablation, we combined the fixed game settlement rules
([`docs/baseline-rules.md`](baseline-rules.md), `SCORE_SCALE = 16.0`) with
`train`-split return statistics from `2,048` games (`train_seed_start=0`, `p0.pt`
under `full_tuned_lambda095` mixed-mode rollout; `8,192` seat outcomes,
`71,757` learner decision rows; no validation or test access):

- **Settlement rules**: Capped fan `F <= 5` yields at most `±15` points per
  self-draw or triple-Hu (`±0.9375` scaled) plus kongs (`2–6` pts), keeping
  ordinary non-flower-pig settlements well within `[-32, +32]` (`[-2.0, +2.0]`).
  Rare wall-exhaustion flower pigs (`查花猪`, `16` pts/opponent) can reach
  `±48` (`±3.0`), observed once in `8,192` all-seat outcomes (`0.012%`) and
  `0` times across `71,757` trained learner rows.
- **Empirical `train`-split learner returns (`N = 71,757`)**:
  - Scaled MC returns: `mean = -0.0167`, `std = 0.2556`, `min = -1.0000`,
    `max = +1.3125`, `p0.1% = -0.812`, `p1% = -0.625`, `p99% = +0.688`,
    `p99.9% = +1.125`, `0.0000%` outside `[-1.5, +1.5]`.
  - GAE returns (`λ = 0.95`): `mean = -0.0019`, `std = 0.2062`,
    `min = -1.0000`, `max = +1.3125`, `0.0000%` outside `[-1.5, +1.5]`.
- **Fixed HL-Gauss configuration (no hyperparameter sweep)**:
  - `critic_hl_gauss_v_min = -2.0`, `critic_hl_gauss_v_max = +2.0` (`±7.8 σ_return`,
    covering `±32` raw points without wasting half the bins on empty
    flower-pig tails).
  - `critic_hl_gauss_bins = 51` (canonical odd C51/HL-Gauss bin count with exact
    center `0.0` at bin 25; bin width $\zeta = 4/51 \approx 0.07843$, or `1.255`
    raw points — closely matched to 1-point fan granularity).
  - `critic_hl_gauss_sigma = 0.75 * ζ ≈ 0.0588235` (Farebrother et al. 2024
    default `σ / ζ = 0.75`). Active learner returns (`|y| <= 1.5`) sit `> 8.5 σ`
    inside both boundaries, giving target expectation reconstruction error
    `< 4e-7` across all interior returns.

## 3. Environment and Common Conditions

- **Hardware / runtime**: Google Colab Tesla T4 (`x86_64` Linux `6.6.159+`),
  Python `3.13.18`, PyTorch `2.14.1+cu130`, `OMP_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, clean release native wheel `mahjong_eval._native` built
  from commit `fb9f447cd46178c66e18b9d4652f29fc0ec4f8f6` (`rustc 1.100.1`,
  `source_complete=true`, `git_dirty=false`).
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
  `packed_attention=true`, `length_bucketing=true`, Phase 2A and 2B disabled),
  truncated to `ppo_iterations=48` (56 total iterations, `28,672` learner games
  per arm) with `torch_compile=false` on the main 48-iter ablation to match
  Phase 2A and Phase 2B-2 and avoid ~280s Inductor cold-start confounding.
- **Treatment (`hl_gauss`)**: identical to `ctrl` except
  `critic_value_head="hl_gauss"`, `critic_hl_gauss_bins=51`,
  `critic_hl_gauss_v_min=-2.0`, `critic_hl_gauss_v_max=2.0`,
  `critic_hl_gauss_sigma=0.058823529411764705`.
- **Primary Arena metric**: signed per-seat net score difference per deal in
  balanced 2v2 Arena evaluation (`6` placements per deal) over the first
  **1,024 native `validation` seeds** (`2..10982`, `6,144` games per matchup,
  `batch_size=64`, `concurrent_games=128`, `cuda:0`). Reported 95% CIs are
  deal-paired Validation intervals only (`n = 1` training seed).

## 4. CUDA Compiled Stack, Combination & Resume Smoke Verification (`torch_compile=true`)

Before the main ablation, verified the full compiled CUDA stack (`amp=true`,
`cuda_graphs=true`, `packed_attention=true`, `length_bucketing=true`,
`torch_compile=true`, `actor_gradient_probe_interval=1`,
`games_per_iteration=64`) across a split `train(2) + resume(1)` boundary
(1 warmup + 2 PPO iterations) for four configurations covering standalone
HL-Gauss, Phase 2A (`critic_suit_augmentation=true`), Phase 2B-2
(`belief_aux` `0.05/0.10/0.10`), and `privileged` Critic:

| Smoke Arm | Verified Iters | `actor_train` (comp/eager) | `actor_eval` (comp/eager) | `belief_aux_eval` (comp/eager) | `critic_train` (comp/eager) | `critic_eval` (comp/eager) | AMP Steps (A/C/Aux) | Export Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `full` + `hl_gauss` | 3 | `36 / 0` | `12 / 0` | — | `54 / 0` | `18 / 0` | `36 / 54 / —` | Yes |
| `full` + `hl_gauss` + `critic_suit_aug` | 3 | `36 / 0` | `12 / 0` | — | `54 / 0` | `18 / 0` | `36 / 54 / —` | Yes |
| `full` + `hl_gauss` + `critic_suit_aug` + `belief_aux` | 3 | `36 / 0` | `12 / 0` | `12 / 0` | `54 / 0` | `18 / 0` | `36 / 54 / 36` | Yes |
| `privileged` + `hl_gauss` + `critic_suit_aug` + `belief_aux` | 3 | `36 / 0` | `12 / 0` | `12 / 0` | `0 / 54` (eager by design) | `0 / 18` (eager by design) | `36 / 53 / 36` | Yes |

All four arms passed `validate_compile_execution(..., require_stack=True)` on
every iteration with zero NaNs, zero unexpected Inductor eager fallbacks, full
`verify-history` integrity, `100%` support coverage, and pure v3
`MahjongTransformerPolicy` exports (zero Critic, HL-Gauss, or belief-aux
weights). On `privileged` + full combo, one initial FP16 GradScaler backoff
occurred during warmup (`53` of `54` Critic steps) and recovered cleanly across
the resume boundary.

## 5. Single-Factor 48-PPO-Iteration Ablation Results

### 5.1 Throughput and Training Overhead

| Arm | Elapsed (s) | Throughput (g/s) | Decisions/s | Warmup (s/iter) | PPO Total (s/iter) | PPO Rollout / Optimize (s/iter) | AMP Steps (A/C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl` (scalar Huber) | `688.5` | `41.65` | `1,440.4` | `7.64` | `13.06` | `2.93 / 9.80` | `1,724 / 2,012` |
| `hl_gauss` (51-bin) | `699.6` | `40.98` | `1,420.2` | `7.92` | `13.24` | `2.92 / 10.02` | `1,727 / 2,016` |

In eager mode (`torch_compile=false`), HL-Gauss added only **`+1.6%`** wall time
(`+0.18s` per PPO iteration, `+0.22s` in optimize), with zero NaNs and zero AMP
overflow skips. (The `+3 / +4` optimizer-step difference reflects `+1,946` more
eligible learner decisions — `993,605` vs. `991,659` — after trajectory
divergence, not overflow skips.)

### 5.2 Return Support Coverage & Out-of-Sample Distributional Loss (`hl_gauss`)

Uniform 51-bin cross-entropy baseline is $\ln 51 = 3.9318$. Across all 56
iterations (`28,672` games, `993,605` learner decisions), support `[-2.0, +2.0]`
achieved **`100.0000%` coverage (`0.0000%` clipped)** on both training targets
and Monte Carlo returns (observed range `[-1.3750, +1.8750]`):

| Window | `oos_target_ce` | `post_target_ce` | Target CE Gap | `oos_mc_ce` | `post_mc_ce` | MC In-Support (`[min, max]`) | Target In-Support (`[min, max]`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup all (1–8) | `2.9028` | `2.7175` | `+0.1853` | `2.9028` | `2.7175` | `100.00% ([-1.000, +1.438])` | `100.00% ([-1.000, +1.438])` |
| Warmup end (iter 8) | `2.5290` | `2.4754` | `+0.0536` | `2.5290` | `2.4754` | `100.00% ([-0.812, +1.250])` | `100.00% ([-0.812, +1.250])` |
| PPO 1–16 | `2.2303` | `2.1863` | `+0.0440` | `2.4569` | `2.4114` | `100.00% ([-1.062, +1.875])` | `100.00% ([-1.062, +1.875])` |
| PPO 17–32 | `2.2125` | `2.1676` | `+0.0449` | `2.4184` | `2.3651` | `100.00% ([-1.125, +1.312])` | `100.00% ([-1.125, +1.312])` |
| PPO 33–48 | `2.2070` | `2.1612` | `+0.0458` | `2.4083` | `2.3532` | `100.00% ([-1.375, +1.562])` | `100.00% ([-1.375, +1.562])` |
| **PPO tail-8 (41–48)** | **`2.2106`** | `2.1661` | `+0.0445` | **`2.4109`** | `2.3542` | `100.00% ([-1.375, +1.438])` | `100.00% ([-1.375, +1.438])` |
| PPO all (1–48) | `2.2166` | `2.1717` | `+0.0449` | `2.4279` | `2.3766` | `100.00% ([-1.375, +1.875])` | `100.00% ([-1.375, +1.875])` |

Scalar Huber loss and HL-Gauss cross-entropy have different definitions and are
not compared directly.

### 5.3 Expected Value Accuracy (EV / MAE) and PPO Dynamics

| Window | Arm | `ev` | `oos_ev` | EV Gap | `mae` | `oos_mae` | `clip` | `ref_kl` | `old_new_kl` | `entropy` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup end (iter 8) | `ctrl` | `0.3298` | `0.2457` | `+0.0841` | `0.1507` | `0.1605` | — | — | — | — |
| Warmup end (iter 8) | `hl_gauss` | `0.1833` | `0.1078` | `+0.0755` | `0.1671` | `0.1756` | — | — | — | — |
| PPO 1–16 | `ctrl` | `0.3421` | `0.2887` | `+0.0534` | `0.1495` | `0.1555` | `0.0200` | `0.0134` | `0.00163` | `0.3054` |
| PPO 1–16 | `hl_gauss` | `0.3084` | `0.2593` | `+0.0491` | `0.1515` | `0.1577` | `0.0205` | `0.0164` | `0.00168` | `0.3026` |
| PPO 17–32 | `ctrl` | `0.3557` | `0.3076` | `+0.0481` | `0.1474` | `0.1526` | `0.0207` | `0.0343` | `0.00171` | `0.2644` |
| PPO 17–32 | `hl_gauss` | `0.3527` | `0.3026` | `+0.0500` | `0.1460` | **`0.1524`** | `0.0226` | `0.0430` | `0.00184` | `0.2603` |
| PPO 33–48 | `ctrl` | `0.3647` | `0.3176` | `+0.0470` | `0.1461` | `0.1519` | `0.0203` | `0.0543` | `0.00166` | `0.2393` |
| PPO 33–48 | `hl_gauss` | `0.3608` | `0.3114` | `+0.0494` | `0.1450` | **`0.1512`** | `0.0231` | `0.0661` | `0.00190` | `0.2416` |
| **PPO tail-8 (41–48)** | `ctrl` | `0.3733` | `0.3285` | `+0.0448` | `0.1446` | `0.1498` | `0.0198` | `0.0594` | `0.00161` | `0.2378` |
| **PPO tail-8 (41–48)** | `hl_gauss` | `0.3652` | `0.3174` | `+0.0477` | `0.1458` | `0.1519` | `0.0232` | `0.0671` | `0.00189` | `0.2369` |
| PPO all (1–48) | `ctrl` | `0.3541` | `0.3046` | `+0.0495` | `0.1477` | `0.1533` | `0.0203` | `0.0340` | `0.00167` | `0.2697` |
| PPO all (1–48) | `hl_gauss` | `0.3406` | `0.2911` | `+0.0495` | `0.1475` | `0.1538` | `0.0221` | `0.0418` | `0.00181` | `0.2682` |

### 5.4 Actor Gradient Probe Diagnostics

Pre-update Actor score-gradient probes (`actor_gradient_probe_interval=16`,
`4` disjoint game groups × `128` rows per probe):

| PPO Step (Iter) | Arm | `variance` | `mean_norm_sq` | `noise_ratio` |
| ---: | --- | ---: | ---: | ---: |
| 16 (iter 24) | `ctrl` | `11.9382` | `2.8582` | `4.1769` |
| 16 (iter 24) | `hl_gauss` | `19.7571` | `6.3268` | `3.1228` |
| 32 (iter 40) | `ctrl` | `9.3199` | `2.1047` | `4.4282` |
| 32 (iter 40) | `hl_gauss` | `10.5589` | `3.0865` | `3.4210` |
| 48 (iter 56) | `ctrl` | `14.6423` | `4.0124` | `3.6493` |
| 48 (iter 56) | `hl_gauss` | `20.2452` | `3.7753` | `5.3626` |
| **3-probe mean** | `ctrl` | `11.9668` | `2.9917` | `4.0848` |
| **3-probe mean** | `hl_gauss` | `16.8537` | `4.3962` | `3.9688` |

### 5.5 1,024-Deal Validation 2v2 Arena (`validation` seeds `2..10982`, 6,144 games/matchup)

| Matchup | Elapsed (g/s) | Deal Mean Diff (A − B) | Deal SE | Deal-Paired 95% CI | Win Rate (A / B) |
| --- | ---: | ---: | ---: | --- | --- |
| `hl_gauss` vs `ctrl` | `116.4s (52.80)` | `+0.0531` | `0.0432` | `[-0.0316, +0.1378]` | `72.17% / 71.41%` |
| `hl_gauss` vs `p0` | `114.1s (53.84)` | `+0.0648` | `0.0442` | `[-0.0219, +0.1514]` | `72.19% / 71.83%` |
| `ctrl` vs `p0` | `114.9s (53.49)` | `-0.0041` | `0.0432` | `[-0.0887, +0.0806]` | `71.35% / 72.02%` |
| Indirect `(hl_gauss vs p0) − (ctrl vs p0)` | paired on 1,024 deals | `+0.0688` | `0.0499` | `[-0.0290, +0.1667]` | — |

## 6. Mechanism Analysis & Limitations

1. **Support coverage and distributional calibration**: Fixed support
   `[-2.0, +2.0]` with `51` bins and `σ = 0.05882` covered `100.0000%` of
   `993,605` learner decisions across all 56 iterations (`0.0000%` truncated),
   cutting out-of-sample MC cross-entropy from `3.9318` (uniform) to `2.4109`
   (`-38.7%`) in tail-8 with a stable train-to-OOS CE gap (`+0.0445` on targets,
   `+0.0567` on MC) at only `+1.6%` training wall-time overhead.
2. **Slower initial Critic warmup under fixed scalar Critic hyperparameters**:
   Keeping `critic_lr=1e-4`, `weight_decay=0.05`, and `critic_max_grad_norm=0.5`
   unchanged caused HL-Gauss Critic pre-clip gradient norms to sit around
   `1.05–1.78` (vs. `0.064–0.123` for scalar Huber), clipping every Critic step
   and slowing early warmup (`oos_ev = 0.1078` vs. `0.2457` at iter 8). By PPO
   17–48, HL-Gauss nearly closed the OOS EV gap (`0.3114` vs. `0.3176` in PPO
   33–48) and matched or slightly improved OOS MAE (`0.1512` vs. `0.1519` in
   PPO 33–48; `0.1524` vs. `0.1526` in PPO 17–32).
3. **Healthy PPO dynamics and statistically inconclusive playing strength**:
   PPO entropy (`0.2369` vs. `0.2378` tail-8), clipping (`0.0232` vs. `0.0198`),
   `old_new_kl` (`0.00189` vs. `0.00161`), and 3-probe mean Actor gradient noise
   ratio (`3.97` vs. `4.08`) remained stable. Both direct (`+0.0531`, 95% CI
   `[-0.0316, +0.1378]`) and deal-paired indirect (`+0.0688`, 95% CI
   `[-0.0290, +0.1667]`) 1,024-deal Validation Arena contrasts were positive,
   but both intervals span zero at `n = 1` training seed and 48 PPO iterations.
4. **Limitations**: Single training seed (`run_seed=7`), short horizon (`48` of
   `256` iterations, where the 8-iter warmup lag occupies a meaningful fraction
   of total steps), and no Critic LR/grad-clip re-tuning. Validation split only;
   Fresh Test was never accessed.

## 7. Decisions and Combination Recommendations

- **Do not claim playing-strength superiority** and **keep
  `critic_value_head="scalar"` as the default**.
- **Retain Phase 2C as a verified, low-overhead (`+1.6%`), composable Phase 2
  module**: Verified across standalone `full`, `full + critic_suit_aug`,
  `full + critic_suit_aug + belief_aux`, and
  `privileged + critic_suit_aug + belief_aux` with zero Inductor eager fallbacks
  on `full`, full split-resume parity, `verify-history` integrity, and pure v3
  policy exports.
- **Readiness for Phase 2 multi-factor evaluation**: All three Phase 2 modules
  — Phase 2A (`critic_suit_augmentation`), Phase 2B (`belief_aux`), and
  Phase 2C (`critic_value_head="hl_gauss"`) — are now cleanly composable in one
  codebase. In longer 256-iteration multi-factor studies, HL-Gauss's initial
  warmup lag will be amortized over `5.3×` more PPO updates, and pairing
  Phase 2A (`critic_suit_augmentation=true`) with HL-Gauss directly targets the
  51-bin head's overfitting gap (`+0.0477`).
