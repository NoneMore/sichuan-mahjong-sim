# Structured Neural Encoding v2 Contract

Encoding v2 defines a simulator-, client-, and model-scale-independent
structured player-visible input contract for Mahjong Transformer models.
It consumes only [`PlayerObservation`](../src/observation.rs) and
[`DecisionObservation`](../src/observation.rs) and is implemented in
[`sichuan_mahjong_neural::encoding_v2`](../crates/neural/src/encoding_v2/mod.rs).

Encoding v1 ([`sichuan_mahjong_neural::encoding`](../crates/neural/src/encoding/mod.rs))
and its frozen layout, golden fixtures, and v3 policy checkpoints remain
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

Discrete vocabularies explicitly separate four non-positive states so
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

## Feature groups

1. **Tile (`[TileFeaturesV2; 27]`)**: one token per canonical tile kind
   (`Wan 1..9`, `Tong 1..9`, `Tiao 1..9`). Carries `tile_id`, `suit`,
   `rank: u8` (`0..=8`), `own_hand_count: u8` (`0..=4`),
   `public_visible_count: u8` (`0..=4`), `actor_known_count: u8` (`0..=4`),
   per-relative-seat discard counts (`unclaimed`, `meld_claimed`, `hu_claimed`,
   each `[u8; 4]`), `meld_kind_by_seat: [MeldKindCode; 4]`, `is_drawn_tile`,
   `is_response_tile`, `is_own_missing_suit`, and `own_exchange_given_count` /
   `own_exchange_received_count`.
2. **Player (`[PlayerFeaturesV2; 4]`)**: one token per relative seat (`0 = self`).
   Carries `relative_seat`, `concealed_count: u8` (`0..=14`), `missing_suit`,
   exact unclipped `score: i32`, `has_won`, `pass_locked` (`Unknown` for active
   opponents during play, `NotApplicable` for won/pre-play opponents),
   `is_response_source`, `meld_count: u8`, `kong_count: u8`,
   `discard_count: u8`, and 4 `MeldSlotV2` slots sorted by ascending tile index
   with unused slots set to `MeldSlotV2::padding()`.
3. **Global (`GlobalFeaturesV2`)**: `wall_count: u8` (`0..=108`),
   `active_player_count: u8` (`1..=4`), `total_discard_records: u8` (`0..=108`),
   `exchange_direction`, `stage`, `turn_kind`, `drawn_tile`, `response_kind`,
   `response_tile`, `response_source`, `own_pass_locked`, `own_exchange_status`,
   canonical sorted `own_exchange_given` / `own_exchange_received`,
   `history_availability`, `own_draws_availability`, and `history_len: u16`.
4. **History (`HistoryFeaturesV2`)**: unified, untruncated chronological sequence
   of `HistoryEventV2` joining `public_events`, `own_draws`, and `own_exchange`:
   - `availability == Unavailable` (`public_events() == None`) is explicitly
     distinct from `availability == Present` with `events.is_empty()`
     (`public_events() == Some(&[])`).
   - `ExchangeCompleted` embeds sorted `own_exchange` triples when known, or
     `[TileCode::UNKNOWN; 3]` when omitted.
   - `MissingSuitsDeclared` reorders all four declared suits into relative seat
     order `0..4`.
   - `Draw` joins `own_draws` by event index for `actor_seat == SelfSeat`
     (falling back to `TileCode::UNKNOWN` when unavailable) and always encodes
     opponent draws as `TileCode::UNKNOWN`.
   - History is never truncated at the observation or encoder boundary.
5. **Candidate (`Vec<CandidateV2>`)**: canonical semantic actions sorted by
   `(action_kind, tile_ids, suit_id)`, independent of offered order and client
   action numbering. Each `CandidateFeaturesV2` holds `kind: ActionKindCode`,
   `tiles: [TileCode; 3]`, `tile_count: u8` (`0`, `1`, or `3`), and
   `suit: SuitCode`. `EncodedDecisionV2::target_index` resolves any semantic
   `Action` after canonicalization.

## Own decisions and Pass completeness audit

Under the [fixed gameplay rules](baseline-rules.md), `PlayerObservation` plus
`DecisionObservation` already capture all necessary player-visible decision and
Pass information without adding simulator-specific private pass logs:

- The sole rule-state consequence of passing (or declining Hu via a lower
  claim) is the passed-Hu lock until the actor's next draw, exposed by
  `own_pass_locked`.
- Follow-up decisions after declining Hu on the same turn or same discard are
  unambiguously distinguished by `own_pass_locked` (`KnownFalse` → `KnownTrue`)
  and the updated legal `candidates`.
- Declined claims and overridden claim attempts are private and never observed
  by opponents, so they do not alter opponent beliefs; the actor's full hand
  trajectory is already recoverable from `own_exchange`, `own_draws`, and
  `public_events`.
