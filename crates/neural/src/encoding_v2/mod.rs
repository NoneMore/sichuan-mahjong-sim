//! Versioned structured Encoding v2 for Mahjong Transformer models.
//!
//! Encoding v2 builds on [`sichuan_mahjong_sim::PlayerObservation`] and
//! [`sichuan_mahjong_sim::DecisionObservation`] to provide a simulator-,
//! client-, and model-scale-independent structured representation of player-visible state.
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
//! See [`EncodedObservationV2`] for tile, player, global and history fields,
//! and [`EncodedDecisionV2`] for canonical legal actions and target lookup.
//! Use [`sichuan_mahjong_sim::Game::with_history`] for the full timeline.
//! Without public events, discards contribute counts but not their chronology.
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

mod codes;
mod encode;
mod schema;
mod tensor;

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
pub use tensor::{
    encoding_v2_contract_json, pack_candidate, pack_candidate_padding, pack_global,
    pack_history_event, pack_history_padding, pack_player, pack_tile, PackedDecisionV2,
    PackedObservationV2, VocabContract, CANDIDATE_FEATURE_WIDTH, CANDIDATE_FIELD_NAMES,
    GLOBAL_FEATURE_WIDTH, GLOBAL_FIELD_NAMES, HISTORY_FEATURE_WIDTH, HISTORY_FIELD_NAMES,
    PLAYER_FEATURE_WIDTH, PLAYER_FIELD_NAMES, TENSOR_V2_CONTRACT_VERSION, TILE_FEATURE_WIDTH,
    TILE_FIELD_NAMES, VOCABULARY_CONTRACTS,
};
