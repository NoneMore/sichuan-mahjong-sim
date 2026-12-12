//! Frozen flat integer tensor contract and packing helpers for Encoding v2.
//!
//! This module is the single source of truth for cross-language Encoding v2
//! tensor layouts, field orders, dtypes, discrete vocabularies, and canonical
//! padding rows. Both the PyO3 extension (`crates/python`) and the Python
//! model package (`python/mahjong_bc`) consume this exact contract rather than
//! maintaining duplicate discrete ID tables.

use std::fmt::Write as _;

use super::codes::{
    ActionKindCode, BoolCode, ExchangeDirectionCode, ExchangeMemoryStatus, ExchangeTileCountCode,
    FanCode, HistoryAvailability, HistoryEventKindCode, MeldKindCode, RelativeSeatCode,
    ResponseKindCode, StageCode, SuitCode, TileCode, TurnKindCode, WinMethodCode,
};
use super::schema::{
    CandidateFeaturesV2, EncodedDecisionV2, EncodedObservationV2, GlobalFeaturesV2, HistoryEventV2,
    PlayerFeaturesV2, TileFeaturesV2, ENCODING_V2_VERSION, MAX_ACTION_TILES, MELD_SLOT_COUNT,
    PLAYER_TOKEN_COUNT, TILE_TOKEN_COUNT,
};

/// Version of the flat tensor packing contract for Encoding v2.
pub const TENSOR_V2_CONTRACT_VERSION: u32 = 1;

/// Number of `u8` columns in one packed [`TileFeaturesV2`] row.
pub const TILE_FEATURE_WIDTH: usize = 27;

/// Number of `u8` columns in one packed [`PlayerFeaturesV2`] row (excluding
/// exact signed `i32` scores).
pub const PLAYER_FEATURE_WIDTH: usize = 21;

/// Number of `u8` columns in one packed [`GlobalFeaturesV2`] vector (excluding
/// `history_len`, carried as `i32`).
pub const GLOBAL_FEATURE_WIDTH: usize = 20;

/// Number of `u8` columns in one packed [`HistoryEventV2`] row.
pub const HISTORY_FEATURE_WIDTH: usize = 20;

/// Number of `u8` columns in one packed [`CandidateFeaturesV2`] row.
pub const CANDIDATE_FEATURE_WIDTH: usize = 6;

/// Frozen column names for packed tile features (`uint8[27, 27]`).
pub const TILE_FIELD_NAMES: [&str; TILE_FEATURE_WIDTH] = [
    "tile_id",
    "suit",
    "rank",
    "own_hand_count",
    "public_visible_count",
    "actor_known_count",
    "discard_unclaimed_seat_0",
    "discard_unclaimed_seat_1",
    "discard_unclaimed_seat_2",
    "discard_unclaimed_seat_3",
    "discard_meld_claimed_seat_0",
    "discard_meld_claimed_seat_1",
    "discard_meld_claimed_seat_2",
    "discard_meld_claimed_seat_3",
    "discard_hu_claimed_seat_0",
    "discard_hu_claimed_seat_1",
    "discard_hu_claimed_seat_2",
    "discard_hu_claimed_seat_3",
    "meld_kind_seat_0",
    "meld_kind_seat_1",
    "meld_kind_seat_2",
    "meld_kind_seat_3",
    "is_drawn_tile",
    "is_response_tile",
    "is_own_missing_suit",
    "own_exchange_given_count",
    "own_exchange_received_count",
];

/// Frozen column names for packed player features (`uint8[4, 21]`).
pub const PLAYER_FIELD_NAMES: [&str; PLAYER_FEATURE_WIDTH] = [
    "relative_seat",
    "concealed_count",
    "missing_suit",
    "has_won",
    "pass_locked",
    "is_response_source",
    "meld_count",
    "kong_count",
    "discard_count",
    "meld_0_kind",
    "meld_0_tile",
    "meld_0_source",
    "meld_1_kind",
    "meld_1_tile",
    "meld_1_source",
    "meld_2_kind",
    "meld_2_tile",
    "meld_2_source",
    "meld_3_kind",
    "meld_3_tile",
    "meld_3_source",
];

/// Frozen column names for packed global features (`uint8[20]`).
pub const GLOBAL_FIELD_NAMES: [&str; GLOBAL_FEATURE_WIDTH] = [
    "wall_count",
    "active_player_count",
    "total_discard_records",
    "exchange_direction",
    "stage",
    "turn_kind",
    "drawn_tile",
    "response_kind",
    "response_tile",
    "response_source",
    "own_pass_locked",
    "own_exchange_status",
    "own_exchange_given_0",
    "own_exchange_given_1",
    "own_exchange_given_2",
    "own_exchange_received_0",
    "own_exchange_received_1",
    "own_exchange_received_2",
    "history_availability",
    "own_draws_availability",
];

/// Frozen column names for packed history events (`uint8[H, 20]`).
pub const HISTORY_FIELD_NAMES: [&str; HISTORY_FEATURE_WIDTH] = [
    "kind",
    "actor_seat",
    "target_seat",
    "tile",
    "is_replacement_draw",
    "after_kong",
    "meld_kind",
    "win_method",
    "win_fan",
    "exchange_direction",
    "exchange_given_0",
    "exchange_given_1",
    "exchange_given_2",
    "exchange_received_0",
    "exchange_received_1",
    "exchange_received_2",
    "missing_suit_seat_0",
    "missing_suit_seat_1",
    "missing_suit_seat_2",
    "missing_suit_seat_3",
];

/// Frozen column names for packed candidates (`uint8[C, 6]`).
pub const CANDIDATE_FIELD_NAMES: [&str; CANDIDATE_FEATURE_WIDTH] =
    ["kind", "tile_0", "tile_1", "tile_2", "tile_count", "suit"];

/// Packs one [`TileFeaturesV2`] token into its frozen `u8` row.
pub const fn pack_tile(tile: &TileFeaturesV2) -> [u8; TILE_FEATURE_WIDTH] {
    [
        tile.tile_id.id(),
        tile.suit.id(),
        tile.rank,
        tile.own_hand_count,
        tile.public_visible_count,
        tile.actor_known_count,
        tile.discard_unclaimed_counts[0],
        tile.discard_unclaimed_counts[1],
        tile.discard_unclaimed_counts[2],
        tile.discard_unclaimed_counts[3],
        tile.discard_meld_claimed_counts[0],
        tile.discard_meld_claimed_counts[1],
        tile.discard_meld_claimed_counts[2],
        tile.discard_meld_claimed_counts[3],
        tile.discard_hu_claimed_counts[0],
        tile.discard_hu_claimed_counts[1],
        tile.discard_hu_claimed_counts[2],
        tile.discard_hu_claimed_counts[3],
        tile.meld_kind_by_seat[0].id(),
        tile.meld_kind_by_seat[1].id(),
        tile.meld_kind_by_seat[2].id(),
        tile.meld_kind_by_seat[3].id(),
        tile.is_drawn_tile.id(),
        tile.is_response_tile.id(),
        tile.is_own_missing_suit.id(),
        tile.own_exchange_given_count.id(),
        tile.own_exchange_received_count.id(),
    ]
}

/// Packs one [`PlayerFeaturesV2`] token into its frozen `u8` row.
pub const fn pack_player(player: &PlayerFeaturesV2) -> [u8; PLAYER_FEATURE_WIDTH] {
    [
        player.relative_seat.id(),
        player.concealed_count,
        player.missing_suit.id(),
        player.has_won.id(),
        player.pass_locked.id(),
        player.is_response_source.id(),
        player.meld_count,
        player.kong_count,
        player.discard_count,
        player.melds[0].kind.id(),
        player.melds[0].tile.id(),
        player.melds[0].source.id(),
        player.melds[1].kind.id(),
        player.melds[1].tile.id(),
        player.melds[1].source.id(),
        player.melds[2].kind.id(),
        player.melds[2].tile.id(),
        player.melds[2].source.id(),
        player.melds[3].kind.id(),
        player.melds[3].tile.id(),
        player.melds[3].source.id(),
    ]
}

/// Packs [`GlobalFeaturesV2`] into its frozen `u8` vector and exact `i32`
/// history length.
pub const fn pack_global(global: &GlobalFeaturesV2) -> ([u8; GLOBAL_FEATURE_WIDTH], i32) {
    (
        [
            global.wall_count,
            global.active_player_count,
            global.total_discard_records,
            global.exchange_direction.id(),
            global.stage.id(),
            global.turn_kind.id(),
            global.drawn_tile.id(),
            global.response_kind.id(),
            global.response_tile.id(),
            global.response_source.id(),
            global.own_pass_locked.id(),
            global.own_exchange_status.id(),
            global.own_exchange_given[0].id(),
            global.own_exchange_given[1].id(),
            global.own_exchange_given[2].id(),
            global.own_exchange_received[0].id(),
            global.own_exchange_received[1].id(),
            global.own_exchange_received[2].id(),
            global.history_availability.id(),
            global.own_draws_availability.id(),
        ],
        global.history_len as i32,
    )
}

/// Packs one [`HistoryEventV2`] token into its frozen `u8` row.
pub const fn pack_history_event(event: &HistoryEventV2) -> [u8; HISTORY_FEATURE_WIDTH] {
    [
        event.kind.id(),
        event.actor_seat.id(),
        event.target_seat.id(),
        event.tile.id(),
        event.is_replacement_draw.id(),
        event.after_kong.id(),
        event.meld_kind.id(),
        event.win_method.id(),
        event.win_fan.id(),
        event.exchange_direction.id(),
        event.exchange_given[0].id(),
        event.exchange_given[1].id(),
        event.exchange_given[2].id(),
        event.exchange_received[0].id(),
        event.exchange_received[1].id(),
        event.exchange_received[2].id(),
        event.missing_suits[0].id(),
        event.missing_suits[1].id(),
        event.missing_suits[2].id(),
        event.missing_suits[3].id(),
    ]
}

/// Canonical padding row for batched history tensors.
pub const fn pack_history_padding() -> [u8; HISTORY_FEATURE_WIDTH] {
    pack_history_event(&HistoryEventV2::padding())
}

/// Packs one [`CandidateFeaturesV2`] entry into its frozen `u8` row.
pub const fn pack_candidate(candidate: &CandidateFeaturesV2) -> [u8; CANDIDATE_FEATURE_WIDTH] {
    [
        candidate.kind.id(),
        candidate.tiles[0].id(),
        candidate.tiles[1].id(),
        candidate.tiles[2].id(),
        candidate.tile_count,
        candidate.suit.id(),
    ]
}

/// Canonical padding row for batched candidate tensors.
pub const fn pack_candidate_padding() -> [u8; CANDIDATE_FEATURE_WIDTH] {
    pack_candidate(&CandidateFeaturesV2::padding())
}

/// Contiguous row-major packed buffers for one [`EncodedObservationV2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedObservationV2 {
    /// Row-major `uint8[27, 27]` tile features.
    pub tiles: [u8; TILE_TOKEN_COUNT * TILE_FEATURE_WIDTH],
    /// Row-major `uint8[4, 21]` player features.
    pub players: [u8; PLAYER_TOKEN_COUNT * PLAYER_FEATURE_WIDTH],
    /// Exact unclipped net scores `int32[4]`.
    pub player_scores: [i32; PLAYER_TOKEN_COUNT],
    /// Global discrete and small-count features `uint8[20]`.
    pub global_features: [u8; GLOBAL_FEATURE_WIDTH],
    /// Number of events in the history sequence (`int32`).
    pub history_len: i32,
    /// Row-major `uint8[history_len, 20]` history events.
    pub history: Vec<u8>,
}

impl PackedObservationV2 {
    /// Packs an [`EncodedObservationV2`] into contiguous flat buffers.
    pub fn from_encoded(encoded: &EncodedObservationV2) -> Self {
        let mut tiles = [0u8; TILE_TOKEN_COUNT * TILE_FEATURE_WIDTH];
        for (index, tile) in encoded.tiles.iter().enumerate() {
            let start = index * TILE_FEATURE_WIDTH;
            tiles[start..start + TILE_FEATURE_WIDTH].copy_from_slice(&pack_tile(tile));
        }

        let mut players = [0u8; PLAYER_TOKEN_COUNT * PLAYER_FEATURE_WIDTH];
        let mut player_scores = [0i32; PLAYER_TOKEN_COUNT];
        for (index, player) in encoded.players.iter().enumerate() {
            let start = index * PLAYER_FEATURE_WIDTH;
            players[start..start + PLAYER_FEATURE_WIDTH].copy_from_slice(&pack_player(player));
            player_scores[index] = player.score;
        }

        let (global_features, history_len) = pack_global(&encoded.global);
        debug_assert_eq!(history_len as usize, encoded.history.events.len());

        let mut history = Vec::with_capacity(encoded.history.events.len() * HISTORY_FEATURE_WIDTH);
        for event in &encoded.history.events {
            history.extend_from_slice(&pack_history_event(event));
        }

        Self {
            tiles,
            players,
            player_scores,
            global_features,
            history_len,
            history,
        }
    }
}

/// Contiguous row-major packed buffers for one [`EncodedDecisionV2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedDecisionV2 {
    /// Packed observation buffers.
    pub observation: PackedObservationV2,
    /// Number of canonical candidates (`>= 1`).
    pub candidate_count: usize,
    /// Row-major `uint8[candidate_count, 6]` candidate features.
    pub candidates: Vec<u8>,
}

impl PackedDecisionV2 {
    /// Packs an [`EncodedDecisionV2`] into contiguous flat buffers.
    pub fn from_encoded(encoded: &EncodedDecisionV2) -> Self {
        let observation = PackedObservationV2::from_encoded(&encoded.observation);
        let candidate_count = encoded.candidates.len();
        let mut candidates = Vec::with_capacity(candidate_count * CANDIDATE_FEATURE_WIDTH);
        for candidate in &encoded.candidates {
            candidates.extend_from_slice(&pack_candidate(&candidate.features));
        }
        Self {
            observation,
            candidate_count,
            candidates,
        }
    }
}

/// Static description of one discrete vocabulary in the v2 contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocabContract {
    /// Stable vocabulary identifier.
    pub name: &'static str,
    /// Total number of valid IDs (`0..size`).
    pub size: usize,
    /// Number of real domain values before sentinels (or total values when
    /// there are no sentinels).
    pub real_count: usize,
    /// Named values in ascending ID order (`(name, id)`).
    pub values: &'static [(&'static str, u8)],
    /// `NotApplicable` sentinel ID, if this vocabulary defines one.
    pub not_applicable: Option<u8>,
    /// `Unknown` sentinel ID, if this vocabulary defines one.
    pub unknown: Option<u8>,
    /// `Padding` sentinel ID, if this vocabulary defines one.
    pub padding: Option<u8>,
}

/// All frozen discrete vocabularies exported by Encoding v2.
pub const VOCABULARY_CONTRACTS: &[VocabContract] = &[
    VocabContract {
        name: "bool",
        size: BoolCode::VOCAB_SIZE,
        real_count: 2,
        values: &[
            ("known_false", BoolCode::KnownFalse.id()),
            ("known_true", BoolCode::KnownTrue.id()),
            ("not_applicable", BoolCode::NotApplicable.id()),
            ("unknown", BoolCode::Unknown.id()),
            ("padding", BoolCode::Padding.id()),
        ],
        not_applicable: Some(BoolCode::NotApplicable.id()),
        unknown: Some(BoolCode::Unknown.id()),
        padding: Some(BoolCode::Padding.id()),
    },
    VocabContract {
        name: "tile",
        size: TileCode::VOCAB_SIZE,
        real_count: TILE_TOKEN_COUNT,
        values: &[
            ("not_applicable", TileCode::NOT_APPLICABLE.id()),
            ("unknown", TileCode::UNKNOWN.id()),
            ("padding", TileCode::PADDING.id()),
        ],
        not_applicable: Some(TileCode::NOT_APPLICABLE.id()),
        unknown: Some(TileCode::UNKNOWN.id()),
        padding: Some(TileCode::PADDING.id()),
    },
    VocabContract {
        name: "suit",
        size: SuitCode::VOCAB_SIZE,
        real_count: 3,
        values: &[
            ("wan", SuitCode::Wan.id()),
            ("tong", SuitCode::Tong.id()),
            ("tiao", SuitCode::Tiao.id()),
            ("not_applicable", SuitCode::NotApplicable.id()),
            ("unknown", SuitCode::Unknown.id()),
            ("padding", SuitCode::Padding.id()),
        ],
        not_applicable: Some(SuitCode::NotApplicable.id()),
        unknown: Some(SuitCode::Unknown.id()),
        padding: Some(SuitCode::Padding.id()),
    },
    VocabContract {
        name: "relative_seat",
        size: RelativeSeatCode::VOCAB_SIZE,
        real_count: 4,
        values: &[
            ("self", RelativeSeatCode::SelfSeat.id()),
            ("next_clockwise", RelativeSeatCode::NextClockwise.id()),
            ("opposite", RelativeSeatCode::Opposite.id()),
            (
                "previous_clockwise",
                RelativeSeatCode::PreviousClockwise.id(),
            ),
            ("not_applicable", RelativeSeatCode::NotApplicable.id()),
            ("unknown", RelativeSeatCode::Unknown.id()),
            ("padding", RelativeSeatCode::Padding.id()),
        ],
        not_applicable: Some(RelativeSeatCode::NotApplicable.id()),
        unknown: Some(RelativeSeatCode::Unknown.id()),
        padding: Some(RelativeSeatCode::Padding.id()),
    },
    VocabContract {
        name: "exchange_direction",
        size: ExchangeDirectionCode::VOCAB_SIZE,
        real_count: 3,
        values: &[
            ("clockwise", ExchangeDirectionCode::Clockwise.id()),
            (
                "counter_clockwise",
                ExchangeDirectionCode::CounterClockwise.id(),
            ),
            ("opposite", ExchangeDirectionCode::Opposite.id()),
            ("not_applicable", ExchangeDirectionCode::NotApplicable.id()),
            ("unknown", ExchangeDirectionCode::Unknown.id()),
            ("padding", ExchangeDirectionCode::Padding.id()),
        ],
        not_applicable: Some(ExchangeDirectionCode::NotApplicable.id()),
        unknown: Some(ExchangeDirectionCode::Unknown.id()),
        padding: Some(ExchangeDirectionCode::Padding.id()),
    },
    VocabContract {
        name: "stage",
        size: StageCode::VOCAB_SIZE,
        real_count: 5,
        values: &[
            ("exchange", StageCode::Exchange.id()),
            ("missing_suit", StageCode::MissingSuit.id()),
            ("turn", StageCode::Turn.id()),
            ("discard_response", StageCode::DiscardResponse.id()),
            ("added_kong_response", StageCode::AddedKongResponse.id()),
            ("padding", StageCode::Padding.id()),
        ],
        not_applicable: None,
        unknown: None,
        padding: Some(StageCode::Padding.id()),
    },
    VocabContract {
        name: "turn_kind",
        size: TurnKindCode::VOCAB_SIZE,
        real_count: 4,
        values: &[
            ("opening", TurnKindCode::Opening.id()),
            ("after_normal_draw", TurnKindCode::AfterNormalDraw.id()),
            (
                "after_replacement_draw",
                TurnKindCode::AfterReplacementDraw.id(),
            ),
            ("after_peng", TurnKindCode::AfterPeng.id()),
            ("not_applicable", TurnKindCode::NotApplicable.id()),
            ("unknown", TurnKindCode::Unknown.id()),
            ("padding", TurnKindCode::Padding.id()),
        ],
        not_applicable: Some(TurnKindCode::NotApplicable.id()),
        unknown: Some(TurnKindCode::Unknown.id()),
        padding: Some(TurnKindCode::Padding.id()),
    },
    VocabContract {
        name: "response_kind",
        size: ResponseKindCode::VOCAB_SIZE,
        real_count: 4,
        values: &[
            ("discard", ResponseKindCode::Discard.id()),
            ("kong_discard", ResponseKindCode::KongDiscard.id()),
            (
                "robbing_added_kong",
                ResponseKindCode::RobbingAddedKong.id(),
            ),
            (
                "unclassified_discard",
                ResponseKindCode::UnclassifiedDiscard.id(),
            ),
            ("not_applicable", ResponseKindCode::NotApplicable.id()),
            ("unknown", ResponseKindCode::Unknown.id()),
            ("padding", ResponseKindCode::Padding.id()),
        ],
        not_applicable: Some(ResponseKindCode::NotApplicable.id()),
        unknown: Some(ResponseKindCode::Unknown.id()),
        padding: Some(ResponseKindCode::Padding.id()),
    },
    VocabContract {
        name: "meld_kind",
        size: MeldKindCode::VOCAB_SIZE,
        real_count: 4,
        values: &[
            ("peng", MeldKindCode::Peng.id()),
            ("open_kong", MeldKindCode::OpenKong.id()),
            ("added_kong", MeldKindCode::AddedKong.id()),
            ("concealed_kong", MeldKindCode::ConcealedKong.id()),
            ("not_applicable", MeldKindCode::NotApplicable.id()),
            ("unknown", MeldKindCode::Unknown.id()),
            ("padding", MeldKindCode::Padding.id()),
        ],
        not_applicable: Some(MeldKindCode::NotApplicable.id()),
        unknown: Some(MeldKindCode::Unknown.id()),
        padding: Some(MeldKindCode::Padding.id()),
    },
    VocabContract {
        name: "win_method",
        size: WinMethodCode::VOCAB_SIZE,
        real_count: 5,
        values: &[
            ("discard", WinMethodCode::Discard.id()),
            ("self_draw", WinMethodCode::SelfDraw.id()),
            ("after_kong", WinMethodCode::AfterKong.id()),
            ("kong_discard", WinMethodCode::KongDiscard.id()),
            ("robbing_kong", WinMethodCode::RobbingKong.id()),
            ("not_applicable", WinMethodCode::NotApplicable.id()),
            ("unknown", WinMethodCode::Unknown.id()),
            ("padding", WinMethodCode::Padding.id()),
        ],
        not_applicable: Some(WinMethodCode::NotApplicable.id()),
        unknown: Some(WinMethodCode::Unknown.id()),
        padding: Some(WinMethodCode::Padding.id()),
    },
    VocabContract {
        name: "history_event_kind",
        size: HistoryEventKindCode::VOCAB_SIZE,
        real_count: 7,
        values: &[
            (
                "exchange_completed",
                HistoryEventKindCode::ExchangeCompleted.id(),
            ),
            (
                "missing_suits_declared",
                HistoryEventKindCode::MissingSuitsDeclared.id(),
            ),
            ("draw", HistoryEventKindCode::Draw.id()),
            ("discard", HistoryEventKindCode::Discard.id()),
            (
                "added_kong_proposed",
                HistoryEventKindCode::AddedKongProposed.id(),
            ),
            ("meld_declared", HistoryEventKindCode::MeldDeclared.id()),
            ("win", HistoryEventKindCode::Win.id()),
            ("unknown", HistoryEventKindCode::Unknown.id()),
            ("padding", HistoryEventKindCode::Padding.id()),
        ],
        not_applicable: None,
        unknown: Some(HistoryEventKindCode::Unknown.id()),
        padding: Some(HistoryEventKindCode::Padding.id()),
    },
    VocabContract {
        name: "action_kind",
        size: ActionKindCode::VOCAB_SIZE,
        real_count: 9,
        values: &[
            ("exchange", ActionKindCode::Exchange.id()),
            ("choose_missing", ActionKindCode::ChooseMissing.id()),
            ("discard", ActionKindCode::Discard.id()),
            ("peng", ActionKindCode::Peng.id()),
            ("open_kong", ActionKindCode::OpenKong.id()),
            ("concealed_kong", ActionKindCode::ConcealedKong.id()),
            ("added_kong", ActionKindCode::AddedKong.id()),
            ("hu", ActionKindCode::Hu.id()),
            ("pass", ActionKindCode::Pass.id()),
            ("padding", ActionKindCode::Padding.id()),
        ],
        not_applicable: None,
        unknown: None,
        padding: Some(ActionKindCode::Padding.id()),
    },
    VocabContract {
        name: "fan",
        size: FanCode::VOCAB_SIZE,
        real_count: (FanCode::MAX_FAN as usize) + 1,
        values: &[
            ("not_applicable", FanCode::NOT_APPLICABLE.id()),
            ("unknown", FanCode::UNKNOWN.id()),
            ("padding", FanCode::PADDING.id()),
        ],
        not_applicable: Some(FanCode::NOT_APPLICABLE.id()),
        unknown: Some(FanCode::UNKNOWN.id()),
        padding: Some(FanCode::PADDING.id()),
    },
    VocabContract {
        name: "exchange_tile_count",
        size: ExchangeTileCountCode::VOCAB_SIZE,
        real_count: 4,
        values: &[
            ("not_applicable", ExchangeTileCountCode::NOT_APPLICABLE.id()),
            ("unknown", ExchangeTileCountCode::UNKNOWN.id()),
            ("padding", ExchangeTileCountCode::PADDING.id()),
        ],
        not_applicable: Some(ExchangeTileCountCode::NOT_APPLICABLE.id()),
        unknown: Some(ExchangeTileCountCode::UNKNOWN.id()),
        padding: Some(ExchangeTileCountCode::PADDING.id()),
    },
    VocabContract {
        name: "history_availability",
        size: HistoryAvailability::VOCAB_SIZE,
        real_count: 2,
        values: &[
            ("unavailable", HistoryAvailability::Unavailable.id()),
            ("present", HistoryAvailability::Present.id()),
        ],
        not_applicable: None,
        unknown: None,
        padding: None,
    },
    VocabContract {
        name: "exchange_memory_status",
        size: ExchangeMemoryStatus::VOCAB_SIZE,
        real_count: 3,
        values: &[
            ("not_applicable", ExchangeMemoryStatus::NotApplicable.id()),
            ("unknown", ExchangeMemoryStatus::Unknown.id()),
            ("known", ExchangeMemoryStatus::Known.id()),
            ("padding", ExchangeMemoryStatus::Padding.id()),
        ],
        not_applicable: Some(ExchangeMemoryStatus::NotApplicable.id()),
        unknown: Some(ExchangeMemoryStatus::Unknown.id()),
        padding: Some(ExchangeMemoryStatus::Padding.id()),
    },
];

/// Renders the canonical, deterministic JSON specification of the Encoding v2
/// tensor contract directly from Rust definitions (zero external dependencies).
pub fn encoding_v2_contract_json() -> String {
    fn write_opt_u8(out: &mut String, value: Option<u8>) {
        match value {
            Some(v) => write!(out, "{v}").expect("string write"),
            None => out.push_str("null"),
        }
    }

    fn write_str_slice(out: &mut String, items: &[&str], indent: &str) {
        out.push_str("[\n");
        for (i, item) in items.iter().enumerate() {
            let comma = if i + 1 < items.len() { "," } else { "" };
            writeln!(out, "{indent}  \"{item}\"{comma}").expect("string write");
        }
        write!(out, "{indent}]").expect("string write");
    }

    fn write_u8_slice(out: &mut String, items: &[u8]) {
        out.push('[');
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write!(out, "{item}").expect("string write");
        }
        out.push(']');
    }

    let history_pad = pack_history_padding();
    let candidate_pad = pack_candidate_padding();

    let mut out = String::with_capacity(8192);
    out.push_str("{\n");
    writeln!(out, "  \"contract_version\": {TENSOR_V2_CONTRACT_VERSION},").expect("string write");
    writeln!(out, "  \"encoding_version\": {ENCODING_V2_VERSION},").expect("string write");
    out.push_str("  \"counts\": {\n");
    writeln!(out, "    \"tile_tokens\": {TILE_TOKEN_COUNT},").expect("string write");
    writeln!(out, "    \"player_tokens\": {PLAYER_TOKEN_COUNT},").expect("string write");
    writeln!(out, "    \"meld_slots\": {MELD_SLOT_COUNT},").expect("string write");
    writeln!(out, "    \"max_action_tiles\": {MAX_ACTION_TILES},").expect("string write");
    writeln!(out, "    \"ranks\": 9,").expect("string write");
    writeln!(out, "    \"max_tile_copies\": 4,").expect("string write");
    writeln!(out, "    \"max_concealed_tiles\": 14,").expect("string write");
    writeln!(out, "    \"max_wall_tiles\": 108,").expect("string write");
    writeln!(out, "    \"max_discards\": 108").expect("string write");
    out.push_str("  },\n");

    out.push_str("  \"tensors\": {\n");
    out.push_str("    \"tiles\": {\n");
    out.push_str("      \"dtype\": \"uint8\",\n");
    writeln!(
        out,
        "      \"shape\": [{TILE_TOKEN_COUNT}, {TILE_FEATURE_WIDTH}],"
    )
    .expect("string write");
    out.push_str("      \"fields\": ");
    write_str_slice(&mut out, &TILE_FIELD_NAMES, "      ");
    out.push_str("\n    },\n");

    out.push_str("    \"players\": {\n");
    out.push_str("      \"dtype\": \"uint8\",\n");
    writeln!(
        out,
        "      \"shape\": [{PLAYER_TOKEN_COUNT}, {PLAYER_FEATURE_WIDTH}],"
    )
    .expect("string write");
    out.push_str("      \"fields\": ");
    write_str_slice(&mut out, &PLAYER_FIELD_NAMES, "      ");
    out.push_str("\n    },\n");

    out.push_str("    \"player_scores\": {\n");
    out.push_str("      \"dtype\": \"int32\",\n");
    writeln!(out, "      \"shape\": [{PLAYER_TOKEN_COUNT}]").expect("string write");
    out.push_str("    },\n");

    out.push_str("    \"global_features\": {\n");
    out.push_str("      \"dtype\": \"uint8\",\n");
    writeln!(out, "      \"shape\": [{GLOBAL_FEATURE_WIDTH}],").expect("string write");
    out.push_str("      \"fields\": ");
    write_str_slice(&mut out, &GLOBAL_FIELD_NAMES, "      ");
    out.push_str("\n    },\n");

    out.push_str("    \"history_len\": {\n");
    out.push_str("      \"dtype\": \"int32\",\n");
    out.push_str("      \"shape\": []\n");
    out.push_str("    },\n");

    out.push_str("    \"history\": {\n");
    out.push_str("      \"dtype\": \"uint8\",\n");
    writeln!(out, "      \"shape\": [null, {HISTORY_FEATURE_WIDTH}],").expect("string write");
    out.push_str("      \"fields\": ");
    write_str_slice(&mut out, &HISTORY_FIELD_NAMES, "      ");
    out.push_str(",\n      \"padding_row\": ");
    write_u8_slice(&mut out, &history_pad);
    out.push_str("\n    },\n");

    out.push_str("    \"history_mask\": {\n");
    out.push_str("      \"dtype\": \"bool\",\n");
    out.push_str("      \"shape\": [null]\n");
    out.push_str("    },\n");

    out.push_str("    \"candidates\": {\n");
    out.push_str("      \"dtype\": \"uint8\",\n");
    writeln!(out, "      \"shape\": [null, {CANDIDATE_FEATURE_WIDTH}],").expect("string write");
    out.push_str("      \"fields\": ");
    write_str_slice(&mut out, &CANDIDATE_FIELD_NAMES, "      ");
    out.push_str(",\n      \"padding_row\": ");
    write_u8_slice(&mut out, &candidate_pad);
    out.push_str("\n    },\n");

    out.push_str("    \"candidate_mask\": {\n");
    out.push_str("      \"dtype\": \"bool\",\n");
    out.push_str("      \"shape\": [null]\n");
    out.push_str("    }\n");
    out.push_str("  },\n");

    out.push_str("  \"vocabularies\": {\n");
    for (vi, vocab) in VOCABULARY_CONTRACTS.iter().enumerate() {
        writeln!(out, "    \"{}\": {{", vocab.name).expect("string write");
        writeln!(out, "      \"size\": {},", vocab.size).expect("string write");
        writeln!(out, "      \"real_count\": {},", vocab.real_count).expect("string write");
        out.push_str("      \"not_applicable\": ");
        write_opt_u8(&mut out, vocab.not_applicable);
        out.push_str(",\n      \"unknown\": ");
        write_opt_u8(&mut out, vocab.unknown);
        out.push_str(",\n      \"padding\": ");
        write_opt_u8(&mut out, vocab.padding);
        out.push_str(",\n      \"values\": {\n");
        for (i, &(k, v)) in vocab.values.iter().enumerate() {
            let comma = if i + 1 < vocab.values.len() { "," } else { "" };
            writeln!(out, "        \"{k}\": {v}{comma}").expect("string write");
        }
        out.push_str("      }\n");
        let vcomma = if vi + 1 < VOCABULARY_CONTRACTS.len() {
            ","
        } else {
            ""
        };
        writeln!(out, "    }}{vcomma}").expect("string write");
    }
    out.push_str("  }\n");
    out.push_str("}\n");
    out
}

const _: () = {
    assert!(TILE_FEATURE_WIDTH == 27);
    assert!(PLAYER_FEATURE_WIDTH == 21);
    assert!(GLOBAL_FEATURE_WIDTH == 20);
    assert!(HISTORY_FEATURE_WIDTH == 20);
    assert!(CANDIDATE_FEATURE_WIDTH == 6);
};
