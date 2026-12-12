//! Structured Encoding v2 schema types and version constants.
//!
//! Encoding v2 separates player-visible state and candidates into five
//! structured groups:
//!
//! 1. **Tile** ([`TileFeaturesV2`], fixed `[TileFeaturesV2; 27]`)
//! 2. **Player** ([`PlayerFeaturesV2`], fixed `[PlayerFeaturesV2; 4]`)
//! 3. **Global** ([`GlobalFeaturesV2`])
//! 4. **History** ([`HistoryFeaturesV2`], untruncated [`Vec<HistoryEventV2>`]
//!    with explicit [`HistoryAvailability`])
//! 5. **Candidate** ([`CandidateV2`] / [`CandidateFeaturesV2`], canonical
//!    semantic actions)
//!
//! Discrete fields use compact `u8` integer IDs from [`super::codes`];
//! numeric fields use exact integer types (`u8`, `u16`, `i32`). No learnable
//! embeddings, model dimensions, normalization divisors, or strategy heuristics
//! belong in this schema.

use sichuan_mahjong_sim::{Action, PLAYER_COUNT, TILE_KINDS};

use super::codes::{
    ActionKindCode, BoolCode, ExchangeDirectionCode, ExchangeMemoryStatus, ExchangeTileCountCode,
    FanCode, HistoryAvailability, HistoryEventKindCode, MeldKindCode, RelativeSeatCode,
    ResponseKindCode, StageCode, SuitCode, TileCode, TurnKindCode, WinMethodCode,
};
use crate::encoding::{canonicalize, TargetNotCandidate};

/// Identifies the frozen Encoding v2 contract: field semantics, integer ID
/// vocabularies, seat relativization, canonical ordering, and sentinel rules.
///
/// Any breaking semantic change requires incrementing this version, even if
/// Rust struct field shapes happen to look unchanged.
pub const ENCODING_V2_VERSION: u32 = 2;

/// Number of canonical tile tokens in [`EncodedObservationV2::tiles`].
pub const TILE_TOKEN_COUNT: usize = TILE_KINDS;

/// Number of relative player tokens in [`EncodedObservationV2::players`].
pub const PLAYER_TOKEN_COUNT: usize = PLAYER_COUNT;

/// Number of fixed meld slots per player in [`PlayerFeaturesV2::melds`].
pub const MELD_SLOT_COUNT: usize = 4;

/// Maximum number of tile parameters carried by a single candidate action.
pub const MAX_ACTION_TILES: usize = 3;

/// Per-tile structured features for one canonical tile kind (`0..27`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileFeaturesV2 {
    /// Canonical tile identity (`0..=26`).
    pub tile_id: TileCode,
    /// Suit of this tile (`Wan=0`, `Tong=1`, `Tiao=2`).
    pub suit: SuitCode,
    /// Zero-based rank within the suit (`0..=8` for ranks `1..=9`).
    pub rank: u8,
    /// Physical copies held in the actor's concealed hand (`0..=4`).
    pub own_hand_count: u8,
    /// Physical copies publicly visible on the table (`0..=4`), counting meld
    /// multiplicities, unclaimed/Hu-claimed discards once each, and the pending
    /// added-kong tile during `AddedKongResponse`.
    pub public_visible_count: u8,
    /// Physical copies known to the actor (`0..=4`), combining public table
    /// visibility with the actor's concealed hand without double-counting.
    pub actor_known_count: u8,
    /// Unclaimed discard count of this tile by relative seat (`0..=4`).
    pub discard_unclaimed_counts: [u8; PLAYER_TOKEN_COUNT],
    /// Meld-claimed discard count of this tile by relative seat (`0..=4`).
    pub discard_meld_claimed_counts: [u8; PLAYER_TOKEN_COUNT],
    /// Hu-claimed (including robbed-kong) discard count by relative seat (`0..=4`).
    pub discard_hu_claimed_counts: [u8; PLAYER_TOKEN_COUNT],
    /// Meld kind declared on this tile by relative seat, or
    /// [`MeldKindCode::NotApplicable`] if that seat has no meld of this tile.
    pub meld_kind_by_seat: [MeldKindCode; PLAYER_TOKEN_COUNT],
    /// Whether this tile is the actor's just-drawn tile on a draw turn.
    /// `NotApplicable` outside `Turn` or on `Opening`/`AfterPeng`; `Unknown`
    /// when `Turn` context is unavailable.
    pub is_drawn_tile: BoolCode,
    /// Whether this tile is the pending claim tile during a response stage.
    /// `NotApplicable` outside response stages; `Unknown` if response context
    /// is missing during a response stage.
    pub is_response_tile: BoolCode,
    /// Whether this tile belongs to the actor's declared missing suit.
    /// `NotApplicable` before missing suits are published; `Unknown` if missing
    /// suit is omitted during play.
    pub is_own_missing_suit: BoolCode,
    /// Copies of this tile given by the actor in the opening exchange (`0..=3`),
    /// `NotApplicable` during `Exchange`, or `Unknown` when exchange memory is
    /// unavailable.
    pub own_exchange_given_count: ExchangeTileCountCode,
    /// Copies of this tile received by the actor in the opening exchange (`0..=3`),
    /// `NotApplicable` during `Exchange`, or `Unknown` when exchange memory is
    /// unavailable.
    pub own_exchange_received_count: ExchangeTileCountCode,
}

/// One declared meld slot on a player, or a canonical padding slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeldSlotV2 {
    /// Declared meld kind, or [`MeldKindCode::Padding`] if unused.
    pub kind: MeldKindCode,
    /// Tile repeated by the meld, or [`TileCode::PADDING`] if unused.
    pub tile: TileCode,
    /// Discard source relative to the observing actor,
    /// [`RelativeSeatCode::NotApplicable`] for concealed kongs, or
    /// [`RelativeSeatCode::Padding`] if unused.
    pub source: RelativeSeatCode,
}

impl MeldSlotV2 {
    /// Canonical padding value for unoccupied meld slots.
    pub const fn padding() -> Self {
        Self {
            kind: MeldKindCode::Padding,
            tile: TileCode::PADDING,
            source: RelativeSeatCode::Padding,
        }
    }

    /// Whether this slot is unoccupied padding.
    pub const fn is_padding(self) -> bool {
        matches!(self.kind, MeldKindCode::Padding)
    }
}

/// Per-player structured features for one relative seat (`0 = self`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlayerFeaturesV2 {
    /// Relative seat (`0=Self`, `1=NextCW`, `2=Opposite`, `3=PrevCW`).
    pub relative_seat: RelativeSeatCode,
    /// Physical concealed tile count (`0..=14`).
    pub concealed_count: u8,
    /// Public missing suit, `NotApplicable` before publication (`Exchange` /
    /// `MissingSuit`), or `Unknown` if omitted during play.
    pub missing_suit: SuitCode,
    /// Exact current net score, unclipped.
    pub score: i32,
    /// Whether this seat has already won and left the hand.
    pub has_won: BoolCode,
    /// Passed-Hu lock status:
    /// - For `Self` (if not won): `KnownFalse`, `KnownTrue`, or `Unknown`.
    /// - For won seats or opponents before play starts: `NotApplicable`.
    /// - For active opponents during play: `Unknown` (hidden state).
    pub pass_locked: BoolCode,
    /// Whether this seat is the source of the pending claim response.
    /// `NotApplicable` outside response stages; `Unknown` if response context
    /// is missing during a response stage.
    pub is_response_source: BoolCode,
    /// Number of declared melds (`0..=4`).
    pub meld_count: u8,
    /// Number of declared kongs (`0..=4`).
    pub kong_count: u8,
    /// Total discard/robbed-kong records attributed to this seat (`0..=108`).
    pub discard_count: u8,
    /// Declared melds sorted by ascending tile index; slots `meld_count..4`
    /// contain [`MeldSlotV2::padding`].
    pub melds: [MeldSlotV2; MELD_SLOT_COUNT],
}

/// Global table, stage, turn, response, exchange, and history status features.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalFeaturesV2 {
    /// Tiles remaining in the wall (`0..=108`).
    pub wall_count: u8,
    /// Active (not-yet-won) players remaining (`1..=4`).
    pub active_player_count: u8,
    /// Total public discard/robbed-kong records so far (`0..=108`).
    pub total_discard_records: u8,
    /// Public opening exchange giving direction (`0..=2`).
    pub exchange_direction: ExchangeDirectionCode,
    /// Current public decision stage (`0..=4`).
    pub stage: StageCode,
    /// Actor's turn sub-kind during `Turn`, `NotApplicable` outside `Turn`, or
    /// `Unknown` when turn context is omitted.
    pub turn_kind: TurnKindCode,
    /// Actor's newly drawn tile during a draw turn, `NOT_APPLICABLE` outside
    /// `Turn` or on `Opening`/`AfterPeng`, or `UNKNOWN` when omitted.
    pub drawn_tile: TileCode,
    /// Pending claim response classification, `NotApplicable` outside response
    /// stages, `UnclassifiedDiscard` for v1 discards, or `Unknown` if omitted.
    pub response_kind: ResponseKindCode,
    /// Tile under pending claim, `NOT_APPLICABLE` outside response stages, or
    /// `UNKNOWN` if omitted.
    pub response_tile: TileCode,
    /// Source seat of pending claim relative to actor, `NotApplicable` outside
    /// response stages, or `Unknown` if omitted.
    pub response_source: RelativeSeatCode,
    /// Actor's passed-Hu lock (`KnownFalse`, `KnownTrue`, `Unknown`, or
    /// `NotApplicable` when observing an already-won seat).
    pub own_pass_locked: BoolCode,
    /// Status of the actor's completed opening exchange memory.
    pub own_exchange_status: ExchangeMemoryStatus,
    /// Three tiles given by the actor in ascending tile order,
    /// `[NOT_APPLICABLE; 3]` during `Exchange`, or `[UNKNOWN; 3]` when omitted.
    pub own_exchange_given: [TileCode; 3],
    /// Three tiles received by the actor in ascending tile order,
    /// `[NOT_APPLICABLE; 3]` during `Exchange`, or `[UNKNOWN; 3]` when omitted.
    pub own_exchange_received: [TileCode; 3],
    /// Whether the observation provided a public event timeline (`Unavailable`
    /// vs `Present`, distinct from an empty present history).
    pub history_availability: HistoryAvailability,
    /// Whether the observation provided actor-private draw identities.
    pub own_draws_availability: HistoryAvailability,
    /// Number of events in [`HistoryFeaturesV2::events`] (`0` when unavailable
    /// or empty).
    pub history_len: u16,
}

/// One unified player-visible event token in chronological order.
///
/// Combines [`sichuan_mahjong_sim::PublicEvent`], [`sichuan_mahjong_sim::OwnDraw`],
/// and [`sichuan_mahjong_sim::OwnExchange`] into one seat-relativized token
/// format without truncating the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HistoryEventV2 {
    /// Event kind (`0..=6`, `Unknown = 7`, `Padding = 8`).
    pub kind: HistoryEventKindCode,
    /// Acting seat relative to the observing player (`Draw`, `Discard`,
    /// `AddedKongProposed`, `MeldDeclared`, `Win`), or `NotApplicable` for
    /// table-wide events (`ExchangeCompleted`, `MissingSuitsDeclared`).
    pub actor_seat: RelativeSeatCode,
    /// Secondary seat relative to the observing player:
    /// - `MeldDeclared`: claimed discard source (`NotApplicable` for concealed kong).
    /// - `Win`: paying discarder/declarer (`NotApplicable` for self-draw wins;
    ///   `Unknown` if a non-self-draw win omitted its payer).
    /// - All other events: `NotApplicable`.
    pub target_seat: RelativeSeatCode,
    /// Primary tile of the event:
    /// - `Draw`: actor's joined draw tile if `actor_seat == SelfSeat` and known,
    ///   otherwise `UNKNOWN` (always `UNKNOWN` for opponents).
    /// - `Discard`, `AddedKongProposed`, `MeldDeclared`: public tile.
    /// - `Win`: public winning tile, or `UNKNOWN` when undisclosed (self-draw).
    /// - `ExchangeCompleted`, `MissingSuitsDeclared`: `NOT_APPLICABLE`.
    pub tile: TileCode,
    /// For `Draw`: `KnownTrue` for replacement draw, `KnownFalse` for normal
    /// draw. `NotApplicable` for all other events.
    pub is_replacement_draw: BoolCode,
    /// For `Discard`: `KnownTrue` if immediately after a kong replacement draw,
    /// `KnownFalse` otherwise. `NotApplicable` for all other events.
    pub after_kong: BoolCode,
    /// For `MeldDeclared`: declared meld kind. `NotApplicable` otherwise.
    pub meld_kind: MeldKindCode,
    /// For `Win`: public win method. `NotApplicable` otherwise.
    pub win_method: WinMethodCode,
    /// For `Win`: capped fan (`0..=5`). `NotApplicable` otherwise.
    pub win_fan: FanCode,
    /// For `ExchangeCompleted`: public exchange giving direction.
    /// `NotApplicable` otherwise.
    pub exchange_direction: ExchangeDirectionCode,
    /// For `ExchangeCompleted`: actor's private given tiles in ascending order,
    /// or `[UNKNOWN; 3]` if `own_exchange` is unavailable. `[NOT_APPLICABLE; 3]`
    /// for all other events.
    pub exchange_given: [TileCode; 3],
    /// For `ExchangeCompleted`: actor's private received tiles in ascending
    /// order, or `[UNKNOWN; 3]` if `own_exchange` is unavailable.
    /// `[NOT_APPLICABLE; 3]` for all other events.
    pub exchange_received: [TileCode; 3],
    /// For `MissingSuitsDeclared`: all four seats' missing suits indexed by
    /// relative seat (`0=Self..3=PrevCW`). `[NotApplicable; 4]` otherwise.
    pub missing_suits: [SuitCode; PLAYER_TOKEN_COUNT],
}

impl HistoryEventV2 {
    /// Template event with all fields initialized to `NotApplicable` for `kind`.
    pub(super) const fn base(kind: HistoryEventKindCode) -> Self {
        Self {
            kind,
            actor_seat: RelativeSeatCode::NotApplicable,
            target_seat: RelativeSeatCode::NotApplicable,
            tile: TileCode::NOT_APPLICABLE,
            is_replacement_draw: BoolCode::NotApplicable,
            after_kong: BoolCode::NotApplicable,
            meld_kind: MeldKindCode::NotApplicable,
            win_method: WinMethodCode::NotApplicable,
            win_fan: FanCode::NOT_APPLICABLE,
            exchange_direction: ExchangeDirectionCode::NotApplicable,
            exchange_given: [TileCode::NOT_APPLICABLE; 3],
            exchange_received: [TileCode::NOT_APPLICABLE; 3],
            missing_suits: [SuitCode::NotApplicable; PLAYER_TOKEN_COUNT],
        }
    }

    /// Template for an unrecognized future `#[non_exhaustive]` event variant.
    pub(super) const fn unknown() -> Self {
        Self {
            kind: HistoryEventKindCode::Unknown,
            actor_seat: RelativeSeatCode::Unknown,
            target_seat: RelativeSeatCode::Unknown,
            tile: TileCode::UNKNOWN,
            is_replacement_draw: BoolCode::Unknown,
            after_kong: BoolCode::Unknown,
            meld_kind: MeldKindCode::Unknown,
            win_method: WinMethodCode::Unknown,
            win_fan: FanCode::UNKNOWN,
            exchange_direction: ExchangeDirectionCode::Unknown,
            exchange_given: [TileCode::UNKNOWN; 3],
            exchange_received: [TileCode::UNKNOWN; 3],
            missing_suits: [SuitCode::Unknown; PLAYER_TOKEN_COUNT],
        }
    }

    /// Canonical padding token for downstream batching of variable-length
    /// history sequences.
    pub const fn padding() -> Self {
        Self {
            kind: HistoryEventKindCode::Padding,
            actor_seat: RelativeSeatCode::Padding,
            target_seat: RelativeSeatCode::Padding,
            tile: TileCode::PADDING,
            is_replacement_draw: BoolCode::Padding,
            after_kong: BoolCode::Padding,
            meld_kind: MeldKindCode::Padding,
            win_method: WinMethodCode::Padding,
            win_fan: FanCode::PADDING,
            exchange_direction: ExchangeDirectionCode::Padding,
            exchange_given: [TileCode::PADDING; 3],
            exchange_received: [TileCode::PADDING; 3],
            missing_suits: [SuitCode::Padding; PLAYER_TOKEN_COUNT],
        }
    }

    /// Whether this token is a padding token.
    pub const fn is_padding(self) -> bool {
        matches!(self.kind, HistoryEventKindCode::Padding)
    }
}

/// Full player-visible history container.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HistoryFeaturesV2 {
    /// Whether a public event timeline was provided by the observation.
    pub availability: HistoryAvailability,
    /// Whether actor-private draw identities were provided by the observation.
    pub own_draws_availability: HistoryAvailability,
    /// Untruncated chronological sequence of player-visible events.
    /// Always empty when `availability == HistoryAvailability::Unavailable`.
    pub events: Vec<HistoryEventV2>,
}

/// Structured discrete intent features of one canonical semantic action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CandidateFeaturesV2 {
    /// Semantic action kind (`0..=8`, or `Padding = 9`).
    pub kind: ActionKindCode,
    /// Up to three canonical tile parameters in ascending tile order.
    /// Unused slots are [`TileCode::NOT_APPLICABLE`] (or [`TileCode::PADDING`]
    /// on a padded candidate).
    pub tiles: [TileCode; MAX_ACTION_TILES],
    /// Number of tile parameters (`0`, `1`, or `3`).
    pub tile_count: u8,
    /// Chosen missing suit for `ChooseMissing`, [`SuitCode::NotApplicable`]
    /// for all other actions, or [`SuitCode::Padding`] on a padded candidate.
    pub suit: SuitCode,
}

impl CandidateFeaturesV2 {
    /// Builds structured features from a canonical [`Action`].
    pub fn from_action(action: Action) -> Self {
        let canonical = canonicalize(action);
        let kind = ActionKindCode::from_action(&canonical);
        match canonical {
            Action::Exchange(tiles) => Self {
                kind,
                tiles: [
                    TileCode::from_tile(tiles[0]),
                    TileCode::from_tile(tiles[1]),
                    TileCode::from_tile(tiles[2]),
                ],
                tile_count: 3,
                suit: SuitCode::NotApplicable,
            },
            Action::ChooseMissing(suit) => Self {
                kind,
                tiles: [TileCode::NOT_APPLICABLE; MAX_ACTION_TILES],
                tile_count: 0,
                suit: SuitCode::from_suit(suit),
            },
            Action::Discard(tile) | Action::ConcealedKong(tile) | Action::AddedKong(tile) => Self {
                kind,
                tiles: [
                    TileCode::from_tile(tile),
                    TileCode::NOT_APPLICABLE,
                    TileCode::NOT_APPLICABLE,
                ],
                tile_count: 1,
                suit: SuitCode::NotApplicable,
            },
            Action::Peng | Action::OpenKong | Action::Hu | Action::Pass => Self {
                kind,
                tiles: [TileCode::NOT_APPLICABLE; MAX_ACTION_TILES],
                tile_count: 0,
                suit: SuitCode::NotApplicable,
            },
        }
    }

    /// Canonical padding features for downstream batching of candidate sets.
    pub const fn padding() -> Self {
        Self {
            kind: ActionKindCode::Padding,
            tiles: [TileCode::PADDING; MAX_ACTION_TILES],
            tile_count: 0,
            suit: SuitCode::Padding,
        }
    }

    /// Whether this candidate feature entry is padding.
    pub const fn is_padding(self) -> bool {
        matches!(self.kind, ActionKindCode::Padding)
    }
}

/// One canonical semantic candidate paired with its v2 structured features.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CandidateV2 {
    /// Canonical semantic action.
    pub action: Action,
    /// Discrete intent features of `action`.
    pub features: CandidateFeaturesV2,
}

impl CandidateV2 {
    /// Creates a candidate from an already-canonical [`Action`].
    pub(super) fn from_canonical(action: Action) -> Self {
        Self {
            action,
            features: CandidateFeaturesV2::from_action(action),
        }
    }
}

/// Complete structured player-visible observation in Encoding v2.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EncodedObservationV2 {
    /// Per-tile features for all 27 canonical tile kinds (`0..27`).
    pub tiles: [TileFeaturesV2; TILE_TOKEN_COUNT],
    /// Per-player features for all 4 seats in relative order (`0 = self`).
    pub players: [PlayerFeaturesV2; PLAYER_TOKEN_COUNT],
    /// Global table, stage, turn, response, exchange, and history context.
    pub global: GlobalFeaturesV2,
    /// Unified, untruncated player-visible history sequence.
    pub history: HistoryFeaturesV2,
}

/// Complete structured pending decision (observation + canonical candidates)
/// in Encoding v2.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EncodedDecisionV2 {
    /// Structured player-visible observation features.
    pub observation: EncodedObservationV2,
    /// Nonempty canonical candidate list for a valid pending decision.
    pub candidates: Vec<CandidateV2>,
}

impl EncodedDecisionV2 {
    /// Position of the canonical form of `action` in [`Self::candidates`].
    ///
    /// Matches by canonical semantic identity so offered order never matters.
    pub fn target_index(&self, action: &Action) -> Result<usize, TargetNotCandidate> {
        let canonical = canonicalize(*action);
        self.candidates
            .iter()
            .position(|candidate| candidate.action == canonical)
            .ok_or(TargetNotCandidate { action: *action })
    }
}

const _: () = {
    assert!(ENCODING_V2_VERSION == 2);
    assert!(TILE_TOKEN_COUNT == 27);
    assert!(PLAYER_TOKEN_COUNT == 4);
    assert!(MELD_SLOT_COUNT == 4);
    assert!(MAX_ACTION_TILES == 3);
};
