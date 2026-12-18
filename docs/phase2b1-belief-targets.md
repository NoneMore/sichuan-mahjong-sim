# Phase 2B-1: Actor Auxiliary Belief Supervision Targets & Data Pipeline

Training-only, actor-relative belief supervision targets and data pipeline for
Encoding v2 PPO (`collect_belief_targets=true`, default `false`), built on
`feat/phase2a-critic-suit-aug` (`de606a6`).

This stage establishes the target contract, rule reuse, information isolation,
batching, and $S_3$ suit-symmetry pipeline without adding neural auxiliary heads
or modifying the PPO objective.

## 1. Target Contract (`BELIEF_TARGET_SCHEMA_VERSION = 1`)

Targets are computed in Rust by [`Game::training_belief_targets`](../src/game/hidden.rs)
from pre-decision hidden state, exposed via `Env.training_belief_targets()` as a
frozen [`TrainingBeliefTargets`](../crates/python/src/snapshot.rs) snapshot, and
batched into [`BeliefTargets`](../rl/mahjong_rl/belief.py) on `PolicyBatch`.

- **Relative opponent axis (`3`)**: clockwise distance from the deciding actor:
  `0 = NextClockwise`, `1 = Opposite`, `2 = PreviousClockwise`.
- **Tile axis (`27`)**: canonical suit-major tile IDs (`0..27`: Wan `0..9`,
  Tong `9..18`, Tiao `18..27`).
- **Storage footprint**: `310` bytes per decision row (`~9.3 MB` per `30,000`
  rows).

| Field (`BeliefTargets`) | Native (`TrainingBeliefTargets`) | Batched Shape | Dtype | Domain / Semantics |
| --- | --- | --- | --- | --- |
| `opponent_hand_counts` | `opponent_hand_counts` | `(B, 3, 27)` | `uint8` | Exact concealed tile copies (`0..=4`) of the three opponents. Preserves physical concealed hands even for already-won seats; filter with `opponent_active_mask`. |
| `opponent_active_mask` | `opponent_active_mask` | `(B, 3)` | `bool` | `True` iff the opponent has not yet won (`!has_won`). |
| `opponent_wait_mask` | `opponent_wait_mask` | `(B, 3)` | `bool` | `True` iff play has started (missing suits declared), the opponent is active (`!has_won`), and their concealed hand has waiting size `13 - 3 * melds.len()`. |
| `opponent_shape_tenpai` | `opponent_shape_tenpai` | `(B, 3)` | `bool` | Pure winning-shape tenpai (`eval::waiting_tiles` nonempty), ignoring missing-suit and passed-Hu lock rules. Always `False` when `opponent_wait_mask` is `False`. |
| `opponent_shape_waits` | `opponent_shape_waits` | `(B, 3, 27)` | `bool` | Pure winning-shape waiting tiles (`eval::waiting_tiles`), respecting the 4-copy limit across the opponent's own hand and melds. Always `False` when `opponent_wait_mask` is `False`. |
| `opponent_legal_hu_ready` | `opponent_legal_hu_ready` | `(B, 3)` | `bool` | Rule-permitted Hu readiness right now: `opponent_legal_hu_waits.any(-1)`. Always `False` when `opponent_wait_mask` is `False`. |
| `opponent_legal_hu_waits` | `opponent_legal_hu_waits` | `(B, 3, 27)` | `bool` | Per-opponent, per-tile rule-legal Hu waits: `opponent_wait_mask && !pass_lock && Game::can_hu_on_tile`. Always a subset of `opponent_shape_waits`. |
| `deal_in_danger_mask` | `deal_in_danger_valid` (`bool`) | `(B,)` | `bool` | `True` iff the deciding actor is on `DecisionStage::Turn` and at least one opponent is wait-valid. |
| `tile_deal_in_danger` | `tile_deal_in_danger` | `(B, 27)` | `bool` | Binary legal deal-in danger (`tile_deal_in_count > 0`) per tile kind if discarded or added-konged on this turn. Zeroed when `deal_in_danger_mask` is `False`. |
| `tile_deal_in_count` | `tile_deal_in_count` | `(B, 27)` | `uint8` | Multi-ron count (`0..=3`): number of active, unlocked opponents who can legally claim Hu on each tile kind right now. Zeroed when `deal_in_danger_mask` is `False`. |

### Shape Tenpai vs. Rule-Legal Hu & Stage Semantics

All rule checks reuse Rust's authoritative [`eval::waiting_tiles`](../src/eval.rs),
[`eval::expected_concealed_len`](../src/eval.rs),
[`Game::training_hidden_view`](../src/game/hidden.rs), and
[`Game::can_hu_on_tile`](../src/game.rs) (`rules::can_hu`):

- **Missing suit (定缺)**: An active opponent with a winning shape that still
  contains a missing-suit tile has `opponent_shape_tenpai = True` and populated
  `opponent_shape_waits`, but `opponent_legal_hu_ready = False` and
  `opponent_legal_hu_waits = False`.
- **Passed-Hu lock (过胡锁)**: An active, missing-suit-cleared opponent who is
  pass-locked still has `opponent_shape_tenpai = True` and `opponent_shape_waits`,
  but `opponent_legal_hu_ready = False`, `opponent_legal_hu_waits = False`, and
  contributes `0` to `tile_deal_in_count` until their next draw clears the lock.
- **Joint response isolation**: Passed-Hu locks are read from
  `TrainingHiddenView::pass_locks()`, which masks out earlier responders'
  declined Hu choices during the same `Response` round so simultaneous choices
  never leak.
- **Already-won players (已胡玩家)**: Both discard-win and self-draw-win exited
  opponents have `opponent_active_mask = False`, `opponent_wait_mask = False`,
  and zero wait/tenpai/deal-in targets while retaining exact physical concealed
  counts in `opponent_hand_counts`.
- **Decision stages**:
  - `Exchange` (0): pre-exchange concealed hands (staged `exchange_choices`
    never leak), `opponent_active_mask = [T, T, T]`, `opponent_wait_mask = [F, F, F]`,
    `deal_in_danger_mask = False`.
  - `MissingSuit` (1): post-exchange concealed hands (staged `missing_choices`
    never leak), `opponent_active_mask = [T, T, T]`, `opponent_wait_mask = [F, F, F]`,
    `deal_in_danger_mask = False`.
  - `Turn` (2): `opponent_wait_mask == opponent_active_mask`,
    `deal_in_danger_mask = True`. On every legal discard tile `t`,
    `opponent_legal_hu_waits[:, t]` matches `Game::begin_discard_response`'s
    `hu_offered` identically.
  - `DiscardResponse` (3): `opponent_wait_mask == opponent_active_mask`
    (discarder already holds `13 - 3 * melds`), `deal_in_danger_mask = False`.
  - `AddedKongResponse` (4): the added-kong declarer still holds
    `14 - 3 * melds` tiles so `opponent_wait_mask` is `False` for the declarer
    and `True` for the remaining active opponent; `deal_in_danger_mask = False`.

## 2. Pipeline Isolation & $S_3$ Suit Synchronization

- **Strict isolation**: `TrainingBeliefTargets` is unreachable from `Decision`,
  `DecisionV2`, `DecisionRequest`, `PlayerObservation`, `LearnerSelector`,
  `_HistorySelector`, inference, and exported policy checkpoints. In
  [`execute_games`](../online/mahjong_eval/execution.py), `belief_observers`
  captures pre-action targets before `commit`/`step` and delivers them only
  after acceptance for non-forced learner decisions.
- **Default off & config compatibility**: `TrainSettings.collect_belief_targets`
  defaults to `False` (omitted from `to_dict()` when `False` to preserve legacy
  config digests) and rejects Encoding v1.
- **Composable with Critic & augmentation modes**:
  - Works with both `critic_architecture="full"` and `"privileged"`, padded and
    packed attention, and `length_bucketing`.
  - In [`permute_optimize_batch`](../rl/mahjong_rl/_optimize_batches.py),
    `PolicyBatch.belief_targets` transforms via `permute_belief_targets` **iff**
    `permute_actor=True` (staying strictly synchronized with `policy.inputs`):
    - Phase 2A Critic-only (`critic_suit_augmentation=true`,
      `actor_suit_augmentation=false`): Actor inputs and `belief_targets` stay
      unpermuted while Critic inputs are permuted.
    - Actor-only or joint (`actor_suit_augmentation=true` /
      `suit_augmentation=true`): Actor inputs and `belief_targets` receive the
      exact same $S_3$ permutation.

## 3. Measured Collection & Batching Overhead

Controlled local measurements (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
release native wheel `mahjong_eval._native`, `d_model=64` v2 Transformer, CPU):

1. **Isolated native call (`128` Teacher games, `7,230` total decisions, `5,377` Turn decisions)**:
   - `Env.training_hidden_view()`: `1.85 µs / decision`
   - `Env.training_belief_targets()`: `5.61 µs / decision` (`0.32 ms / game`)
   - Reference native Teacher step: `32.27 µs / decision`
2. **Paired AB/BA rollout + prepack + batch/S3 (`64` games, `3,692` eligible rows, 5 repeats, medians)**:

| Critic Arch | Rollout (ctrl → belief) | Rollout Δ | Prepack Δ (`PrepackedV2Table`) | Minibatch + $S_3$ Δ (`bs=256`) |
| --- | ---: | ---: | ---: | ---: |
| `full` | `3,688.6 ms → 3,708.7 ms` | `+20.1 ms (+0.55%)` | `+28.0 ms` | `+4.6 ms` |
| `privileged` | `3,660.8 ms → 3,692.6 ms` | `+31.8 ms (+0.87%)` | `+27.7 ms` | `+1.6 ms` |

At a `512`-game PPO iteration (`~18k–30k` eligible rows), total belief-target
collection, prepacking, and $S_3$ permutation overhead is well under `~0.35s`
per iteration (`< 2.5%` of a typical T4 iteration).

## 4. Phase 2B-2 Integration Recommendations

1. **Attach lightweight training-only auxiliary heads outside exported weights**:
   - Pool from the Transformer Actor's final normalized **tile tokens** (`T[0..27]`)
     and **opponent player tokens** (`P[1..4]`), keeping the heads in a separate
     training wrapper or optional module excluded from `export_policy` /
     `publish_snapshot` so Arena checkpoints remain pure `MahjongTransformerPolicy`.
2. **Recommended initial auxiliary tasks & losses**:
   - **Opponent hand counts** (`opponent_hand_counts: [B, 3, 27]` in `0..=4`):
     5-class cross-entropy (or ordinal/BCE) on tile tokens `(T_t -> 3 × 5 logits)`,
     masked by `opponent_active_mask[:, :, None]` (optionally excluding `Exchange`
     stage via `stage != 0` if desired).
   - **Opponent tenpai & legal Hu readiness** (`opponent_shape_tenpai`,
     `opponent_legal_hu_ready`: `[B, 3]`): binary cross-entropy on opponent
     player tokens `P[1..4]`, masked by `opponent_wait_mask`.
   - **Per-tile legal deal-in danger** (`tile_deal_in_danger`: `[B, 27]`):
     binary cross-entropy on tile tokens `T[0..27]`, masked by
     `deal_in_danger_mask[:, None]` (or `tile_deal_in_count` Poisson/ordinal/CE
     if weighting multi-ron).
   - **Optional per-opponent waits** (`opponent_legal_hu_waits`: `[B, 3, 27]`):
     can be tested in a second step if tile-level danger + hand counts under-utilize
     per-seat attention, noting high class sparsity (`pos_weight` or focal tuning).
3. **Training & `torch.compile` integration**:
   - Auto-enable `collect_belief_targets` when any Phase 2B-2 auxiliary loss
     weight is positive, keeping all coefficients `0.0` by default.
   - Pass `policy.belief_targets` tensors as explicit arguments into
     `_actor_train_fn` (when enabled) so Inductor traces the auxiliary loss in
     the same compiled Actor graph with zero eager fallback; guard zero-valid
     minibatches with safe denominators (`mask.sum().clamp_min(1)`).
   - Monitor auxiliary metrics (`aux_hand_ce`, `aux_tenpai_bce`,
     `aux_danger_bce`, plus positive-rate diagnostics) on `evaluate_rollout`
     alongside `actor_gradient_probe_interval` and `critic_suit_augmentation=true`.
