//! Versioned structured Encoding v2 for Mahjong Transformer models.
//!
//! Encoding v2 builds on [`sichuan_mahjong_sim::PlayerObservation`] and
//! [`sichuan_mahjong_sim::DecisionObservation`] to provide a simulator-,
//! client-, and model-scale-independent structured representation of every
//! player-visible fact.
//!
//! # Example
//!
//! ```
//! use sichuan_mahjong_neural::encoding_v2::{
//!     encode_decision, ENCODING_V2_VERSION, HistoryAvailability,
//! };
//! use sichuan_mahjong_sim::Game;
//!
//! let mut game = Game::with_history(7);
//! let decision = game.next_player_decision().expect("opening exchange");
//! let encoded = encode_decision(&decision);
//! assert_eq!(ENCODING_V2_VERSION, 2);
//! assert_eq!(encoded.observation.history.availability, HistoryAvailability::Present);
//! assert!(encoded.observation.history.events.is_empty());
//! assert!(!encoded.candidates.is_empty());
//! ```
//!
//! # Structured feature groups
//!
//! Unlike v1's flat `f32` one-hot layout, v2 separates five structured groups
//! using compact `u8` discrete integer IDs and exact numeric types (`u8`,
//! `u16`, `i32`):
//!
//! 1. **Tile** ([`TileFeaturesV2`], fixed `[TileFeaturesV2; 27]`): per-tile
//!    identity (`tile_id`, `suit`, `rank`), own hand count, public/actor-known
//!    visibility counts, per-seat discard counts, per-seat meld kinds, turn
//!    drawn-tile flag, response-tile flag, own missing-suit flag, and own
//!    exchange given/received counts.
//! 2. **Player** ([`PlayerFeaturesV2`], fixed `[PlayerFeaturesV2; 4]`):
//!    relative seat (`0 = self` clockwise), concealed count, missing suit,
//!    exact unclipped net score, win flag, pass-lock status, response-source
//!    flag, meld/kong/discard counts, and 4 sorted [`MeldSlotV2`] slots.
//! 3. **Global** ([`GlobalFeaturesV2`]): wall count, active player count,
//!    discard record count, exchange direction, stage, turn sub-kind and drawn
//!    tile, response classification/tile/source, own pass-lock, own exchange
//!    memory, and explicit history availability + length.
//! 4. **History** ([`HistoryFeaturesV2`]): unified, untruncated chronological
//!    sequence of [`HistoryEventV2`] joining `public_events`, `own_draws`, and
//!    `own_exchange`, with [`HistoryAvailability`] separating missing history
//!    (`Unavailable`) from empty history (`Present` with `events.is_empty()`).
//! 5. **Candidate** ([`CandidateV2`]): canonical semantic actions paired with
//!    discrete [`CandidateFeaturesV2`] in deterministic canonical order,
//!    matching via [`EncodedDecisionV2::target_index`].
//!
//! # Seat relativization
//!
//! Every seat reference across Tile, Player, Global, and History is encoded as
//! a clockwise distance from `observation.actor()`:
//! `0 = Self`, `1 = NextClockwise`, `2 = Opposite`, `3 = PreviousClockwise`.
//! Won players keep their fixed relative seats. Rotating all seats in an
//! observation by `+k (mod 4)` leaves the entire v2 encoding identical.
//!
//! # Sentinel semantics
//!
//! Discrete ID domains explicitly separate:
//! - **Known False** (`BoolCode::KnownFalse = 0`),
//! - **Not Applicable** (field does not apply to this stage/event/slot),
//! - **Unknown** (hidden by rules or omitted by a lossy source such as v1
//!   `Decision`),
//! - **Padding** (unused fixed-size slots or downstream batch padding).
//!
//! # Information completeness and boundaries
//!
//! - Only `PlayerObservation` and `DecisionObservation` are read;
//!   `TrainingHiddenView` is never accepted.
//! - No derived strategy features (shanten, danger, teacher analysis) and no
//!   learnable embeddings live in the encoder.
//! - History is never truncated by the encoder; windowing/batch padding belongs
//!   to downstream collators.
//! - Own historical `Pass` actions are intentionally not required as separate
//!   history events: rule-relevant pass state is captured by `own_pass_locked`,
//!   follow-up decisions after declining Hu are distinguished by
//!   `own_pass_locked` and `candidates`, private passes are unobserved by
//!   opponents, and the actor's hand trajectory is already recoverable from
//!   `own_exchange`, `own_draws`, and `public_events`.

mod codes;
mod encode;
mod schema;

#[cfg(test)]
mod tests;

pub use crate::encoding::{canonicalize, sole_action_for, TargetNotCandidate};
pub use codes::{
    ActionKindCode, BoolCode, ExchangeDirectionCode, ExchangeMemoryStatus, ExchangeTileCountCode,
    FanCode, HistoryAvailability, HistoryEventKindCode, MeldKindCode, RelativeSeatCode,
    ResponseKindCode, StageCode, SuitCode, TileCode, TurnKindCode, WinMethodCode,
};
pub use encode::{encode_decision, encode_observation};
pub use schema::{
    CandidateFeaturesV2, CandidateV2, EncodedDecisionV2, EncodedObservationV2, GlobalFeaturesV2,
    HistoryEventV2, HistoryFeaturesV2, MeldSlotV2, PlayerFeaturesV2, TileFeaturesV2,
    ENCODING_V2_VERSION, MAX_ACTION_TILES, MELD_SLOT_COUNT, PLAYER_TOKEN_COUNT, TILE_TOKEN_COUNT,
};
