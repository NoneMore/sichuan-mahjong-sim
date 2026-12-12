# Structured Neural Encoding v2 Contract

Encoding v2 defines a simulator-, client-, and model-scale-independent
structured player-visible input contract for Mahjong Transformer models.
It consumes only [`PlayerObservation`](../src/observation.rs) and
[`DecisionObservation`](../src/observation.rs) and is implemented in
[`sichuan_mahjong_neural::encoding_v2`](../crates/neural/src/encoding_v2/mod.rs).

Encoding v1 ([`sichuan_mahjong_neural::encoding`](../crates/neural/src/encoding/mod.rs))
and its frozen layout, golden fixtures, and existing v3 policy checkpoints remain
unchanged.

## Versioning and compatibility

- `ENCODING_V2_VERSION = 2`. Persist this version with serialized trajectories,
  datasets, and checkpoints; reject mismatched versions even if tensor shapes
  match.
- All discrete IDs are explicit frozen `u8` values independent of Rust enum
  declaration order.
- The encoder is pure, deterministic, and stateless. It contains no learnable
  embeddings, no Transformer width/depth assumptions, no normalization divisors,
  and no derived strategy features (shanten, danger, tenpai, or teacher
  analysis).
- `TrainingHiddenView` is never accepted by Encoding v2.

## Seat relativization

Every seat reference across Tile, Player, Global, and History is encoded as the
clockwise distance from `observation.actor()`:

| Relative ID | Meaning |
| --- | --- |
| `0` | `SelfSeat` (observing actor) |
| `1` | `NextClockwise` |
| `2` | `Opposite` |
| `3` | `PreviousClockwise` |

Won players keep their fixed relative seats. Rotating every seat in an
observation by `+k (mod 4)` leaves the entire v2 encoding identical.

## Sentinel semantics

Discrete vocabularies explicitly separate the following states so
downstream embedding layers never conflate them:

- **Known False** (`BoolCode::KnownFalse = 0`): observed and known false.
- **Not Applicable**: field does not apply to this stage, turn kind, meld kind,
  event kind, or action kind (e.g. `drawn_tile` on `Opening`/`AfterPeng`,
  `target_seat` on concealed kongs and self-draw wins, `own_exchange` during
  `Exchange`, `missing_suit` before publication).
- **Unknown**: field applies in principle, but is hidden by game rules
  (opponent draws, opponent pass locks, undisclosed self-draw winning tiles) or
  omitted by a lossy source such as v1 `Decision`.
- **Padding**: unoccupied fixed-size slots (unused `MeldSlotV2` entries) or
  downstream batch padding (`MeldSlotV2::padding()`, `HistoryEventV2::padding()`,
  `CandidateFeaturesV2::padding()`).

## Discrete vocabularies

| Code type | Real values | `NotApplicable` | `Unknown` | `Padding` | `VOCAB_SIZE` |
| --- | --- | --- | --- | --- | --- |
| `BoolCode` | `0=KnownFalse`, `1=KnownTrue` | `2` | `3` | `4` | `5` |
| `TileCode` | `0..=26` (`Tile::index()`) | `27` | `28` | `29` | `30` |
| `SuitCode` | `0=Wan`, `1=Tong`, `2=Tiao` | `3` | `4` | `5` | `6` |
| `RelativeSeatCode` | `0=Self`, `1=NextCW`, `2=Opposite`, `3=PrevCW` | `4` | `5` | `6` | `7` |
| `ExchangeDirectionCode` | `0=Clockwise`, `1=CounterClockwise`, `2=Opposite` | `3` | `4` | `5` | `6` |
| `StageCode` | `0=Exchange`, `1=MissingSuit`, `2=Turn`, `3=DiscardResponse`, `4=AddedKongResponse` | — | — | `5` | `6` |
| `TurnKindCode` | `0=Opening`, `1=AfterNormalDraw`, `2=AfterReplacementDraw`, `3=AfterPeng` | `4` | `5` | `6` | `7` |
| `ResponseKindCode` | `0=Discard`, `1=KongDiscard`, `2=RobbingAddedKong`, `3=UnclassifiedDiscard` | `4` | `5` | `6` | `7` |
| `MeldKindCode` | `0=Peng`, `1=OpenKong`, `2=AddedKong`, `3=ConcealedKong` | `4` | `5` | `6` | `7` |
| `WinMethodCode` | `0=Discard`, `1=SelfDraw`, `2=AfterKong`, `3=KongDiscard`, `4=RobbingKong` | `5` | `6` | `7` | `8` |
| `HistoryEventKindCode` | `0=ExchangeCompleted`, `1=MissingSuitsDeclared`, `2=Draw`, `3=Discard`, `4=AddedKongProposed`, `5=MeldDeclared`, `6=Win` | — | `7` | `8` | `9` |
| `ActionKindCode` | `0=Exchange`, `1=ChooseMissing`, `2=Discard`, `3=Peng`, `4=OpenKong`, `5=ConcealedKong`, `6=AddedKong`, `7=Hu`, `8=Pass` | — | — | `9` | `10` |
| `FanCode` | `0..=5` (capped fan) | `6` | `7` | `8` | `9` |
| `ExchangeTileCountCode` | `0..=3` (copies in own exchange) | `4` | `5` | `6` | `7` |
| `HistoryAvailability` | `0=Unavailable`, `1=Present` | — | — | — | `2` |
| `ExchangeMemoryStatus` | `0=NotApplicable`, `1=Unknown`, `2=Known` | `0` | `1` | `3` | `4` |

## Using the feature groups

The [Rust schema](../crates/neural/src/encoding_v2/schema.rs) defines all fields,
ranges and padding constructors. Tile tokens follow canonical tile order;
player tokens follow relative seat order, with melds sorted by tile. A claimed
discard belongs to its meld or counts once for all Hu winners. A proposed
added-kong tile is public but still in the declarer's concealed hand, so it
must not be counted twice from that seat.

Use `Game::with_history` and `next_player_decision()` for full history. Each
public event produces one token in order. Exchange completion includes the
actor's sorted triples, and private draws fill only the actor's draw tokens
at matching public event indices. Missing private identities remain `Unknown`.
Windowing and batch padding belong downstream.

An unavailable timeline (`None`) differs from an empty one (`Some(&[])`).
Without public events, discard counts remain available, but the encoding does
not preserve discard order or individual Hu associations. Projecting through
v1 `Decision` also loses private turn details, pass lock, exchange memory and
the distinction between ordinary and post-kong discards.

Candidates are sorted by `(action_kind, tile_ids, suit_id)`, independent of
client action numbering. Use `EncodedDecisionV2::target_index` to resolve an
`Action`, including any permutation of an exchange triple.

## Declining Hu

Under the [fixed rules](baseline-rules.md), declining Hu (including choosing
a lower claim) locks Hu until the player's next draw. The lock and current
legal candidates distinguish follow-up decisions on the same turn or discard
even when the public timeline has not changed. The encoder does not infer
private passes or overridden claims from public events.

## Native tensor contract and history boundaries

The [Rust tensor contract](../crates/neural/src/encoding_v2/tensor.rs) is the
single source of truth for flat cross-language arrays, field orders, dtypes,
vocabularies, and canonical padding rows. Both
[`mahjong_eval.encoding_v2_contract()`](../crates/python/src/lib.rs) and the
Rust-verified [`python/mahjong_bc/_encoding_v2_contract.json`](../python/mahjong_bc/_encoding_v2_contract.json)
export this exact contract. After an intentional schema change, regenerate the
Python artifact with `UPDATE_ENCODING_V2_CONTRACT=1 cargo test -p sichuan-mahjong-neural --test encoding_v2_contract python_encoding_v2_contract_json_matches_rust_source_of_truth`.

| Tensor | Dtype | Shape (single / batched) | Notes |
| --- | --- | --- | --- |
| `tiles` | `uint8` | `(27, 27)` / `(B, 27, 27)` | Canonical tile order |
| `players` | `uint8` | `(4, 21)` / `(B, 4, 21)` | Relative seat order (`0 = self`) |
| `player_scores` | `int32` | `(4,)` / `(B, 4)` | Exact unclipped net scores |
| `global_features` | `uint8` | `(20,)` / `(B, 20)` | Includes `history_availability` and `own_draws_availability` |
| `history_len` / `history_lengths` | `int32` | scalar / `(B,)` | True event count (`u16` promoted to `int32`) |
| `history` | `uint8` | `(H, 20)` / `(B, H_max, 20)` | Padded with `HistoryEventV2::padding()` |
| `history_mask` | `bool` | — / `(B, H_max)` | `True` for valid chronological events |
| `candidates` | `uint8` | `(C, 6)` / `(B, C_max, 6)` | Padded with `CandidateFeaturesV2::padding()` |
| `candidate_mask` | `bool` | — / `(B, C_max)` | `True` for legal candidates (`>= 1` per row) |

`Env(encoding_version=2)` uses `Game::with_history` and `next_player_decision()`
and emits `DecisionV2` snapshots. `Env(seat_encoding_versions=(...))` supports
mixed v1/v2 games on one authoritative game handle.

Downstream v2 consumers ([`mahjong_bc.encoding_v2`](../python/mahjong_bc/encoding_v2.py))
enforce the following history boundaries:

- **Full history**: `history_availability=Present`, `own_draws_availability=Present`,
  `history_lengths == valid_events`.
- **Empty present history**: `history_availability=Present`, `history_lengths == 0`
  (opening exchange).
- **Unavailable (missing) history**: `history_availability=Unavailable`. Must
  have zero valid events and `history_lengths == 0`.
- **Partial history**: either public-only (`history_availability=Present`,
  `own_draws_availability=Unavailable`) or a recent-event window where
  `history_availability=Present` and `history_lengths > valid_events`. A zero-size
  window still retains the original length.
