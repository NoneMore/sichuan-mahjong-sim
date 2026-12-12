//! Discrete integer ID domains for Encoding v2.

use sichuan_mahjong_sim::{
    Action, DecisionStage, ExchangeDirection, MeldKind, ResponseKind, Suit, Tile, TurnKind,
    WinMethod, FAN_CAP, TILE_KINDS,
};

// Keep the frozen IDs and their inverse together, independent of declaration order.
macro_rules! vocabulary {
    ($(#[$doc:meta])* pub enum $name:ident {
        $($(#[$note:meta])* $variant:ident = $id:literal,)*
    }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
        #[repr(u8)]
        pub enum $name {
            $($(#[$note])* $variant = $id,)*
        }

        impl $name {
            /// Number of distinct IDs, including sentinels.
            pub const VOCAB_SIZE: usize = [$($id),*].len();

            /// Frozen numeric ID.
            pub const fn id(self) -> u8 { self as u8 }

            /// Returns None for IDs outside this vocabulary.
            pub const fn from_id(raw: u8) -> Option<Self> {
                match raw {
                    $($id => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    };
}

vocabulary! {
    /// Five-state discrete boolean code.
    ///
    /// Explicitly separates `KnownFalse`, `KnownTrue`, `NotApplicable`, `Unknown`,
    /// and `Padding`.
    pub enum BoolCode {
        /// Observed and known to be false.
        KnownFalse = 0,
        /// Observed and known to be true.
        KnownTrue = 1,
        /// Does not apply in this stage, event, or seat context.
        NotApplicable = 2,
        /// Applies in principle, but hidden by rules or unavailable from source.
        Unknown = 3,
        /// Unused slot or downstream batch padding.
        Padding = 4,
    }
}

impl BoolCode {
    /// Converts a known boolean into [`Self::KnownFalse`] or [`Self::KnownTrue`].
    pub const fn from_bool(value: bool) -> Self {
        if value {
            Self::KnownTrue
        } else {
            Self::KnownFalse
        }
    }

    /// Converts an optional boolean where `None` means [`Self::Unknown`].
    pub const fn from_known_option(value: Option<bool>) -> Self {
        match value {
            Some(flag) => Self::from_bool(flag),
            None => Self::Unknown,
        }
    }
}

/// Discrete tile identity code (`0..=26` for tiles, plus explicit sentinels).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(transparent)]
pub struct TileCode(u8);

impl TileCode {
    /// Number of distinct IDs in this vocabulary (`0..30`).
    pub const VOCAB_SIZE: usize = TILE_KINDS + 3;
    /// No tile applies to this stage, event, or action parameter.
    pub const NOT_APPLICABLE: Self = Self(27);
    /// A real tile exists, but its identity is hidden or omitted by source.
    pub const UNKNOWN: Self = Self(28);
    /// Unused slot or downstream batch padding.
    pub const PADDING: Self = Self(29);

    /// Encodes a known tile using its canonical index (`0..=26`).
    pub const fn from_tile(tile: Tile) -> Self {
        Self(tile.index())
    }

    /// Numeric ID in `0..Self::VOCAB_SIZE`.
    pub const fn id(self) -> u8 {
        self.0
    }

    /// Reconstructs a code from its numeric ID.
    pub const fn from_id(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::VOCAB_SIZE {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Returns the concrete [`Tile`] if this code represents a known tile.
    pub const fn as_tile(self) -> Option<Tile> {
        Tile::from_index(self.0)
    }

    /// Whether this code is [`Self::PADDING`].
    pub const fn is_padding(self) -> bool {
        self.0 == Self::PADDING.0
    }
}

vocabulary! {
    /// Discrete suit code (`Wan`, `Tong`, `Tiao`, plus sentinels).
    pub enum SuitCode {
        /// Wan suit (`0..=8`).
        Wan = 0,
        /// Tong suit (`9..=17`).
        Tong = 1,
        /// Tiao suit (`18..=26`).
        Tiao = 2,
        /// No suit applies (for example, unpublished missing suit during setup or
        /// non-`ChooseMissing` actions).
        NotApplicable = 3,
        /// A suit exists, but its value is hidden or unavailable from source.
        Unknown = 4,
        /// Unused slot or downstream batch padding.
        Padding = 5,
    }
}

impl SuitCode {
    /// Encodes a known suit.
    pub const fn from_suit(suit: Suit) -> Self {
        match suit {
            Suit::Wan => Self::Wan,
            Suit::Tong => Self::Tong,
            Suit::Tiao => Self::Tiao,
        }
    }
}

vocabulary! {
    /// Seat code relative to the observing actor (`0 = Self`, clockwise).
    pub enum RelativeSeatCode {
        /// Observing actor (`clockwise_distance == 0`).
        SelfSeat = 0,
        /// Next seat clockwise (`clockwise_distance == 1`).
        NextClockwise = 1,
        /// Opposite seat (`clockwise_distance == 2`).
        Opposite = 2,
        /// Previous seat clockwise (`clockwise_distance == 3`).
        PreviousClockwise = 3,
        /// No single seat applies (for example, concealed kong source, self-draw
        /// payer, or simultaneous table-wide events).
        NotApplicable = 4,
        /// A seat applies, but was omitted by source.
        Unknown = 5,
        /// Unused slot or downstream batch padding.
        Padding = 6,
    }
}

impl RelativeSeatCode {
    /// Encodes a clockwise distance in `0..=3`.
    pub const fn from_clockwise_distance(distance: u8) -> Self {
        match distance {
            0 => Self::SelfSeat,
            1 => Self::NextClockwise,
            2 => Self::Opposite,
            3 => Self::PreviousClockwise,
            _ => Self::Unknown,
        }
    }
}

vocabulary! {
    /// Discrete opening exchange giving direction code.
    pub enum ExchangeDirectionCode {
        /// Give to the next seat clockwise.
        Clockwise = 0,
        /// Give to the previous seat clockwise.
        CounterClockwise = 1,
        /// Give across the table to the opposite seat.
        Opposite = 2,
        /// Does not apply to this event.
        NotApplicable = 3,
        /// Unavailable from source.
        Unknown = 4,
        /// Unused slot or downstream batch padding.
        Padding = 5,
    }
}

impl ExchangeDirectionCode {
    /// Encodes a known exchange direction.
    pub const fn from_direction(direction: ExchangeDirection) -> Self {
        match direction {
            ExchangeDirection::Clockwise => Self::Clockwise,
            ExchangeDirection::CounterClockwise => Self::CounterClockwise,
            ExchangeDirection::Opposite => Self::Opposite,
        }
    }
}

vocabulary! {
    /// Discrete decision stage code.
    pub enum StageCode {
        /// Opening three-tile exchange selection.
        Exchange = 0,
        /// Missing-suit declaration.
        MissingSuit = 1,
        /// Active player's turn.
        Turn = 2,
        /// Collecting claim responses on a discard.
        DiscardResponse = 3,
        /// Collecting robbing-Hu responses on an added kong.
        AddedKongResponse = 4,
        /// Downstream batch padding.
        Padding = 5,
    }
}

impl StageCode {
    /// Encodes a public decision stage.
    pub const fn from_stage(stage: DecisionStage) -> Self {
        match stage {
            DecisionStage::Exchange => Self::Exchange,
            DecisionStage::MissingSuit => Self::MissingSuit,
            DecisionStage::Turn => Self::Turn,
            DecisionStage::DiscardResponse => Self::DiscardResponse,
            DecisionStage::AddedKongResponse => Self::AddedKongResponse,
        }
    }
}

vocabulary! {
    /// Discrete turn sub-kind code during [`DecisionStage::Turn`].
    pub enum TurnKindCode {
        /// Dealer's opening 14-tile turn before any draw.
        Opening = 0,
        /// Turn started by a normal wall-head draw.
        AfterNormalDraw = 1,
        /// Turn started by a kong replacement wall-tail draw.
        AfterReplacementDraw = 2,
        /// Mandatory discard turn immediately following a peng.
        AfterPeng = 3,
        /// Not in [`DecisionStage::Turn`].
        NotApplicable = 4,
        /// In [`DecisionStage::Turn`], but source did not supply turn context.
        Unknown = 5,
        /// Downstream batch padding.
        Padding = 6,
    }
}

impl TurnKindCode {
    /// Encodes a known turn sub-kind.
    pub const fn from_turn_kind(kind: TurnKind) -> Self {
        match kind {
            TurnKind::Opening => Self::Opening,
            TurnKind::AfterNormalDraw => Self::AfterNormalDraw,
            TurnKind::AfterReplacementDraw => Self::AfterReplacementDraw,
            TurnKind::AfterPeng => Self::AfterPeng,
        }
    }
}

vocabulary! {
    /// Discrete pending response classification code.
    pub enum ResponseKindCode {
        /// Ordinary discard (known not immediately after a kong replacement draw).
        Discard = 0,
        /// Discard made immediately after a kong replacement draw.
        KongDiscard = 1,
        /// Robbing an added-kong upgrade.
        RobbingAddedKong = 2,
        /// Discard whose post-kong status is unknown (for example, v1 `Decision`).
        UnclassifiedDiscard = 3,
        /// Not in a response stage.
        NotApplicable = 4,
        /// In a response stage, but source did not provide a response context.
        Unknown = 5,
        /// Downstream batch padding.
        Padding = 6,
    }
}

impl ResponseKindCode {
    /// Encodes a known [`ResponseKind`].
    pub const fn from_response_kind(kind: ResponseKind) -> Self {
        match kind {
            ResponseKind::Discard => Self::Discard,
            ResponseKind::KongDiscard => Self::KongDiscard,
            ResponseKind::RobbingAddedKong => Self::RobbingAddedKong,
            ResponseKind::UnclassifiedDiscard => Self::UnclassifiedDiscard,
        }
    }
}

vocabulary! {
    /// Discrete declared meld kind code.
    pub enum MeldKindCode {
        /// Three identical tiles claimed from a discard.
        Peng = 0,
        /// Four identical tiles claimed from a discard.
        OpenKong = 1,
        /// Peng upgraded to a kong with the fourth tile.
        AddedKong = 2,
        /// Concealed kong declared from hand.
        ConcealedKong = 3,
        /// No meld applies (for example, a tile not melded by a seat, or a
        /// non-meld history event).
        NotApplicable = 4,
        /// A meld applies, but its kind is unknown.
        Unknown = 5,
        /// Unused meld slot or downstream batch padding.
        Padding = 6,
    }
}

impl MeldKindCode {
    /// Encodes a known [`MeldKind`].
    pub const fn from_meld_kind(kind: MeldKind) -> Self {
        match kind {
            MeldKind::Peng => Self::Peng,
            MeldKind::OpenKong => Self::OpenKong,
            MeldKind::AddedKong => Self::AddedKong,
            MeldKind::ConcealedKong => Self::ConcealedKong,
        }
    }
}

vocabulary! {
    /// Discrete public win method code.
    pub enum WinMethodCode {
        /// Plain discard win.
        Discard = 0,
        /// Normal self-draw win.
        SelfDraw = 1,
        /// Win on a kong replacement draw.
        AfterKong = 2,
        /// Win on a discard immediately after a kong replacement draw.
        KongDiscard = 3,
        /// Win by robbing an added kong.
        RobbingKong = 4,
        /// Does not apply to this event.
        NotApplicable = 5,
        /// Unavailable from source.
        Unknown = 6,
        /// Downstream batch padding.
        Padding = 7,
    }
}

impl WinMethodCode {
    /// Encodes a known [`WinMethod`].
    pub const fn from_win_method(method: WinMethod) -> Self {
        match method {
            WinMethod::Discard => Self::Discard,
            WinMethod::SelfDraw => Self::SelfDraw,
            WinMethod::AfterKong => Self::AfterKong,
            WinMethod::KongDiscard => Self::KongDiscard,
            WinMethod::RobbingKong => Self::RobbingKong,
        }
    }
}

vocabulary! {
    /// Discrete history event kind code for the unified player-visible timeline.
    pub enum HistoryEventKindCode {
        /// Simultaneous opening exchange completed (enriched with `own_exchange` when known).
        ExchangeCompleted = 0,
        /// All four missing suits published simultaneously (seat-relativized).
        MissingSuitsDeclared = 1,
        /// One tile drawn from the wall (enriched with `own_draws` for self, `UNKNOWN` for opponents).
        Draw = 2,
        /// One tile discarded.
        Discard = 3,
        /// Added-kong upgrade proposed (before robbing resolution).
        AddedKongProposed = 4,
        /// Meld committed (peng, open kong, concealed kong, or unrobbed added kong).
        MeldDeclared = 5,
        /// One seat won the hand.
        Win = 6,
        /// Unrecognized future `#[non_exhaustive]` event variant.
        Unknown = 7,
        /// Downstream batch padding.
        Padding = 8,
    }
}

vocabulary! {
    /// Discrete canonical semantic action kind code.
    ///
    /// Real action kind IDs `0..=8` intentionally match the frozen semantic action
    /// order used by candidate canonicalization.
    pub enum ActionKindCode {
        /// Opening three-tile exchange.
        Exchange = 0,
        /// Permanent missing-suit declaration.
        ChooseMissing = 1,
        /// Discard one concealed tile.
        Discard = 2,
        /// Claim pending discard as peng.
        Peng = 3,
        /// Claim pending discard as open kong.
        OpenKong = 4,
        /// Declare concealed kong from hand.
        ConcealedKong = 5,
        /// Upgrade existing peng to added kong.
        AddedKong = 6,
        /// Declare win.
        Hu = 7,
        /// Decline current opportunity.
        Pass = 8,
        /// Downstream batch padding.
        Padding = 9,
    }
}

impl ActionKindCode {
    /// Encodes a semantic [`Action`].
    pub const fn from_action(action: &Action) -> Self {
        match action {
            Action::Exchange(_) => Self::Exchange,
            Action::ChooseMissing(_) => Self::ChooseMissing,
            Action::Discard(_) => Self::Discard,
            Action::Peng => Self::Peng,
            Action::OpenKong => Self::OpenKong,
            Action::ConcealedKong(_) => Self::ConcealedKong,
            Action::AddedKong(_) => Self::AddedKong,
            Action::Hu => Self::Hu,
            Action::Pass => Self::Pass,
        }
    }
}

/// Discrete capped-fan code for win events (`0..=5`, plus sentinels).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(transparent)]
pub struct FanCode(u8);

impl FanCode {
    /// Maximum capped fan representable directly (`5`).
    pub const MAX_FAN: u8 = FAN_CAP;
    /// Number of distinct IDs in this vocabulary (`0..9`).
    pub const VOCAB_SIZE: usize = FAN_CAP as usize + 4;
    /// Does not apply to this event.
    pub const NOT_APPLICABLE: Self = Self(FAN_CAP + 1);
    /// Fan value is unknown or outside the baseline capped range.
    pub const UNKNOWN: Self = Self(FAN_CAP + 2);
    /// Downstream batch padding.
    pub const PADDING: Self = Self(FAN_CAP + 3);

    /// Encodes a baseline capped fan in `0..=5`, mapping out-of-range values to [`Self::UNKNOWN`].
    pub const fn from_capped_fan(fan: u8) -> Self {
        if fan <= Self::MAX_FAN {
            Self(fan)
        } else {
            Self::UNKNOWN
        }
    }

    /// Numeric ID in `0..Self::VOCAB_SIZE`.
    pub const fn id(self) -> u8 {
        self.0
    }

    /// Reconstructs a code from its numeric ID.
    pub const fn from_id(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::VOCAB_SIZE {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Returns the known fan value if in `0..=5`.
    pub const fn as_fan(self) -> Option<u8> {
        if self.0 <= Self::MAX_FAN {
            Some(self.0)
        } else {
            None
        }
    }
}

/// Discrete per-tile copy count in the actor's own opening exchange (`0..=3`, plus sentinels).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(transparent)]
pub struct ExchangeTileCountCode(u8);

impl ExchangeTileCountCode {
    /// Number of distinct IDs in this vocabulary (`0..7`).
    pub const VOCAB_SIZE: usize = 7;
    /// Opening exchange has not yet completed (`DecisionStage::Exchange`).
    pub const NOT_APPLICABLE: Self = Self(4);
    /// Exchange completed, but source did not retain `own_exchange`.
    pub const UNKNOWN: Self = Self(5);
    /// Downstream batch padding.
    pub const PADDING: Self = Self(6);

    /// Encodes a known copy count in `0..=3`.
    pub const fn from_count(count: u8) -> Self {
        if count <= 3 {
            Self(count)
        } else {
            Self::UNKNOWN
        }
    }

    /// Numeric ID in `0..Self::VOCAB_SIZE`.
    pub const fn id(self) -> u8 {
        self.0
    }

    /// Reconstructs a code from its numeric ID.
    pub const fn from_id(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::VOCAB_SIZE {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Returns the known count in `0..=3`, if known.
    pub const fn as_count(self) -> Option<u8> {
        if self.0 <= 3 {
            Some(self.0)
        } else {
            None
        }
    }
}

vocabulary! {
    /// Explicit availability status for optional history streams.
    ///
    /// Distinguishes a missing history stream (`Unavailable`) from a present but
    /// empty history stream (`Present` with length `0`).
    pub enum HistoryAvailability {
        /// Backing source does not provide this history stream (`None`).
        Unavailable = 0,
        /// Backing source provides this history stream (`Some`, possibly empty).
        Present = 1,
    }
}

impl HistoryAvailability {
    /// Converts stream presence (`is_some`) into [`HistoryAvailability`].
    pub const fn from_present(present: bool) -> Self {
        if present {
            Self::Present
        } else {
            Self::Unavailable
        }
    }
}

vocabulary! {
    /// Status of the actor's opening exchange memory.
    pub enum ExchangeMemoryStatus {
        /// Opening exchange has not yet completed (`DecisionStage::Exchange`).
        NotApplicable = 0,
        /// Exchange has completed, but the source omitted `own_exchange`.
        Unknown = 1,
        /// Exchange has completed and the actor's given/received triples are known.
        Known = 2,
        /// Downstream batch padding.
        Padding = 3,
    }
}

// These numeric domains depend on constants from the simulator.
const _: () = {
    assert!(TILE_KINDS == 27);
    assert!(FAN_CAP == 5);
};
