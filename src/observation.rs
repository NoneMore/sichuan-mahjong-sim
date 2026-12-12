//! Player-visible state for policies, teachers and encoders.
//!
//! The actor sees their own hand, turn, passed-Hu lock and completed exchange.
//! Other seats expose only [public facts](PlayerView). Staged choices, wall
//! order and other concealed hands never belong in a player observation.
//!
//! Use [`PlayerDecision`] when turn or response details matter. Projecting to
//! [`Decision`] for v1 consumers is lossy: the original decision cannot recover
//! a passed-Hu lock, the drawn tile, exchange memory or a post-kong discard.

use crate::action::{Action, ExchangeDirection, Meld};
use crate::hand::Hand;
use crate::rules::WinMethod;
use crate::seat::{Seat, PLAYER_COUNT};
use crate::tile::{Suit, Tile};

/// Public stage of a pending decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecisionStage {
    /// Opening exchange selection.
    Exchange,
    /// Missing-suit declaration.
    MissingSuit,
    /// The current player's own turn (opening, draw, replacement, or peng).
    Turn,
    /// Collecting claims on a discard.
    DiscardResponse,
    /// Collecting Hu responses to an added kong.
    AddedKongResponse,
}

/// Public information about one seat, safe to expose to every player.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlayerView<'a> {
    /// Seat represented by this view.
    pub seat: Seat,
    /// Physical number of concealed tiles (not their identities).
    ///
    /// This is the count of tiles actually owned by the seat's [`Hand`], not a
    /// scoring-hand size. A discard or robbing winner therefore reports one
    /// tile fewer than a self-draw winner: the winning tile stays owned by its
    /// [`DiscardInfo`] record instead of moving into the hand, and no virtual
    /// tile is inserted here. Consumers that need the complete 14-tile scoring
    /// hand must pair this count with the discard history association.
    pub concealed_count: usize,
    /// Public declared melds.
    pub melds: &'a [Meld],
    /// Public missing-suit declaration, or `None` until all four are collected.
    pub missing_suit: Option<Suit>,
    /// Current net score.
    pub score: i32,
    /// Whether this seat has already won and left the hand.
    pub has_won: bool,
}

/// Public context of a response decision (v1 compatibility view).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ResponseView {
    /// Player whose discard or added kong is being claimed.
    pub source: Seat,
    /// Tile under claim.
    pub tile: Tile,
    /// Whether this is a robbed added kong rather than an ordinary discard.
    pub robbing_added_kong: bool,
}

impl ResponseView {
    /// Converts this v1 response view into a [`ResponseContext`].
    ///
    /// Because [`ResponseView`] does not distinguish an ordinary discard from a
    /// post-kong discard, `robbing_added_kong == false` maps to
    /// [`ResponseKind::Discard`].
    pub const fn into_context(self) -> ResponseContext {
        ResponseContext {
            source: self.source,
            tile: self.tile,
            kind: if self.robbing_added_kong {
                ResponseKind::RobbingAddedKong
            } else {
                ResponseKind::Discard
            },
        }
    }
}

/// Public classification of a pending claim opportunity.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResponseKind {
    /// Ordinary discard claim opportunity.
    Discard,
    /// Discard made immediately after a kong replacement draw.
    KongDiscard,
    /// Added-kong upgrade claim opportunity (robbing a kong).
    RobbingAddedKong,
}

/// Full public context of a pending claim response.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ResponseContext {
    /// Player whose discard or added kong is being claimed.
    pub source: Seat,
    /// Tile under claim.
    pub tile: Tile,
    /// Public kind of claim opportunity.
    pub kind: ResponseKind,
}

impl ResponseContext {
    /// Whether this response is robbing an added kong.
    pub const fn is_robbing_added_kong(self) -> bool {
        matches!(self.kind, ResponseKind::RobbingAddedKong)
    }

    /// Whether this response is on a discard made immediately after a kong draw.
    pub const fn is_kong_discard(self) -> bool {
        matches!(self.kind, ResponseKind::KongDiscard)
    }

    /// Projects this context into the v1 [`ResponseView`].
    pub const fn as_view(self) -> ResponseView {
        ResponseView {
            source: self.source,
            tile: self.tile,
            robbing_added_kong: self.is_robbing_added_kong(),
        }
    }
}

/// How the acting player's current turn started.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TurnKind {
    /// Dealer's opening 14-tile turn before any draw.
    Opening,
    /// Turn started by a normal draw from the head of the wall.
    AfterNormalDraw,
    /// Turn started by a kong replacement draw from the tail of the wall.
    AfterReplacementDraw,
    /// Mandatory discard turn immediately following a peng claim.
    AfterPeng,
}

/// Actor-visible turn context during [`DecisionStage::Turn`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TurnContext {
    /// How this turn began.
    pub kind: TurnKind,
    /// Tile just drawn by the acting seat, if this turn began with a draw.
    ///
    /// Always `None` on [`TurnKind::Opening`] and [`TurnKind::AfterPeng`].
    /// Never populated with another seat's drawn tile.
    pub drawn_tile: Option<Tile>,
}

/// The acting player's own completed opening exchange.
///
/// Only available after all four seats have submitted their exchange choices
/// and the swap has been applied. Tile triples are sorted in ascending tile
/// index order. Never exposes any other seat's exchanged tiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OwnExchange {
    /// Three tiles passed by the acting seat to `exchange_direction.recipient(actor)`.
    pub given: [Tile; 3],
    /// Three tiles received by the acting seat from `exchange_direction.donor(actor)`.
    pub received: [Tile; 3],
}

/// One public discard record.
///
/// A record represents one physical tile. If `meld_claim` is set, the tile was
/// physically incorporated into that claimant's peng/open kong, and the record
/// is a public association rather than extra ownership. If one or more Hu
/// claimants are set, the tile was consumed once by the win; every winner
/// references the same record, and their scoring hands use a virtual copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DiscardInfo {
    /// Seat that discarded or whose added-kong tile was robbed.
    pub seat: Seat,
    /// The discarded or robbed tile.
    pub tile: Tile,
    /// Seat whose peng or open kong incorporated this physical tile.
    pub meld_claim: Option<Seat>,
    /// Seats that claimed Hu on this tile.
    pub winners: [bool; PLAYER_COUNT],
    /// Whether this record came from an added-kong tile rather than a discard.
    pub robbed_kong: bool,
}

impl DiscardInfo {
    /// Creates an unclaimed ordinary discard record.
    pub const fn new(seat: Seat, tile: Tile) -> Self {
        Self {
            seat,
            tile,
            meld_claim: None,
            winners: [false; PLAYER_COUNT],
            robbed_kong: false,
        }
    }

    /// Creates a robbed added-kong record.
    pub const fn robbed(seat: Seat, tile: Tile) -> Self {
        Self {
            robbed_kong: true,
            ..Self::new(seat, tile)
        }
    }
}

/// One table-public gameplay event in chronological order.
///
/// This enum defines the extension boundary for future full-history recording
/// and Encoding v2 / Transformer pipelines. Every variant contains strictly
/// table-public facts shared by all four seats—never concealed opponent hands,
/// wall order, or another seat's drawn tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum PublicEvent {
    /// All four seats completed the simultaneous opening exchange.
    ExchangeCompleted {
        /// Public giving direction applied to all seats.
        direction: ExchangeDirection,
    },
    /// All four seats' missing-suit declarations became public simultaneously.
    MissingSuitsDeclared {
        /// Missing suit for each seat, indexed by [`Seat::index`].
        suits: [Suit; PLAYER_COUNT],
    },
    /// A seat drew one concealed tile from the wall (tile identity is hidden).
    Draw {
        /// Seat that drew.
        seat: Seat,
        /// `true` for a kong replacement draw from the wall tail; `false` for a
        /// normal draw from the wall head.
        replacement: bool,
    },
    /// A seat discarded a tile.
    Discard {
        /// Discarding seat.
        seat: Seat,
        /// Discarded tile.
        tile: Tile,
        /// `true` if discarded immediately after a kong replacement draw.
        after_kong: bool,
    },
    /// A seat declared a public meld (peng, open kong, added kong, or concealed kong).
    MeldDeclared {
        /// Seat that declared the meld.
        seat: Seat,
        /// Declared meld.
        meld: Meld,
    },
    /// A seat won the hand.
    Win {
        /// Winning seat.
        winner: Seat,
        /// Public win method.
        method: WinMethod,
        /// Public winning tile for discard/robbing wins, or `None` when not
        /// publicly disclosed.
        tile: Option<Tile>,
        /// Paying discarder/declarer for non-self-draw wins, or `None` for
        /// self-draw wins.
        payer: Option<Seat>,
        /// Capped fan awarded for this win.
        fan: u8,
    },
}

/// Hidden-information-safe v1 view for one decision.
///
/// `own_hand` is the only concealed hand present. Opponents appear as
/// [`PlayerView`] values with public melds and concealed tile counts only. The
/// wall is reduced to `wall_count`; its ordered contents are never exposed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Observation<'a> {
    /// The deciding player's concealed hand.
    pub own_hand: &'a Hand,
    /// The deciding player's declared melds.
    pub own_melds: &'a [Meld],
    /// Public information for all four seats, including the deciding seat.
    pub players: [PlayerView<'a>; PLAYER_COUNT],
    /// Global ordered public discard history.
    pub discards: &'a [DiscardInfo],
    /// Public exchange direction, fixed for the whole hand.
    pub exchange_direction: ExchangeDirection,
    /// Number of tiles still in the wall.
    pub wall_count: usize,
    /// Stage of this decision.
    pub stage: DecisionStage,
    /// Response context, present only for discard or added-kong responses.
    pub response: Option<ResponseView>,
}

/// Legal actions for the pending decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LegalActions<'a> {
    /// Exchange constraint: only these suits have at least three legal tiles.
    /// The game deliberately does not enumerate every triple.
    Exchange {
        /// Whether each suit (`Wan`, `Tong`, `Tiao`) holds at least three tiles.
        eligible_suits: [bool; 3],
    },
    /// Compact list of ordinary semantic actions.
    Actions(&'a [Action]),
}

/// A pending player decision (v1 compatibility view).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Decision<'a> {
    /// Seat that must choose.
    pub seat: Seat,
    /// Player-visible information.
    pub observation: Observation<'a>,
    /// Legality for this exact decision.
    pub legal_actions: LegalActions<'a>,
}

/// Simulator- and client-agnostic contract for player-visible state at one
/// decision point.
///
/// Implementations borrow from their backing game state or client structures
/// without requiring a full state copy per decision. The trait is object-safe
/// and exposes only actor-private visible information and table-public facts.
pub trait PlayerObservation {
    /// Seat whose perspective this observation represents.
    fn actor(&self) -> Seat;

    /// The acting seat's concealed hand.
    fn own_hand(&self) -> &Hand;

    /// Public view of `seat`.
    fn player(&self, seat: Seat) -> PlayerView<'_>;

    /// Global ordered public discard and robbed-kong history.
    fn discards(&self) -> &[DiscardInfo];

    /// Public opening exchange direction, fixed for the whole hand.
    fn exchange_direction(&self) -> ExchangeDirection;

    /// Number of tiles still remaining in the wall.
    fn wall_count(&self) -> usize;

    /// Public stage of the table/decision.
    fn stage(&self) -> DecisionStage;

    /// Public response context during discard or added-kong responses.
    /// The v1 [`Decision`] reports all discard responses as [`ResponseKind::Discard`].
    fn response_context(&self) -> Option<ResponseContext>;

    /// Actor-visible turn context during the actor's own [`DecisionStage::Turn`].
    ///
    /// Returns `None` outside the actor's turn or when the backing source does
    /// not provide turn sub-kind details. Never exposes another seat's drawn tile.
    fn turn_context(&self) -> Option<TurnContext> {
        None
    }

    /// Whether the acting seat currently has an active passed-Hu lock.
    ///
    /// The v1 [`Decision`] and sources without lock tracking return `false`.
    /// This fallback is not evidence of Hu eligibility; use the legal actions.
    fn own_pass_locked(&self) -> bool {
        false
    }

    /// The acting seat's completed opening exchange (tiles given and received).
    ///
    /// Returns `None` while opening exchanges are still being collected or when
    /// the source does not track exchange memory. Never exposes other seats'
    /// exchanged tiles.
    fn own_exchange(&self) -> Option<OwnExchange> {
        None
    }

    /// Optional chronological table-public event history.
    ///
    /// Extension boundary for future full-history recording and Encoding v2.
    /// Sources that only expose snapshot state plus [`Self::discards`] return `None`.
    fn public_events(&self) -> Option<&[PublicEvent]> {
        None
    }

    /// Convenience accessor for the acting seat's public [`PlayerView`].
    fn own_player(&self) -> PlayerView<'_> {
        self.player(self.actor())
    }

    /// Convenience accessor for the acting seat's declared melds.
    fn own_melds(&self) -> &[Meld] {
        self.own_player().melds
    }

    /// Public views for all four seats in canonical seat order (`0..4`).
    fn players(&self) -> [PlayerView<'_>; PLAYER_COUNT] {
        Seat::ALL.map(|seat| self.player(seat))
    }

    /// Legacy v1 response view derived from [`Self::response_context`].
    fn response(&self) -> Option<ResponseView> {
        self.response_context().map(ResponseContext::as_view)
    }

    /// Projects this observation into a borrowed v1 [`Observation`].
    fn to_v1_observation(&self) -> Observation<'_> {
        Observation {
            own_hand: self.own_hand(),
            own_melds: self.own_melds(),
            players: self.players(),
            discards: self.discards(),
            exchange_direction: self.exchange_direction(),
            wall_count: self.wall_count(),
            stage: self.stage(),
            response: self.response(),
        }
    }
}

/// A player-visible decision combining [`PlayerObservation`] with legal actions.
pub trait DecisionObservation: PlayerObservation {
    /// Legality specification for this exact decision.
    fn legal_actions(&self) -> LegalActions<'_>;

    /// Projects this decision into a borrowed v1 [`Decision`].
    fn to_v1_decision(&self) -> Decision<'_> {
        Decision {
            seat: self.actor(),
            observation: self.to_v1_observation(),
            legal_actions: self.legal_actions(),
        }
    }
}

/// Borrowed player-visible observation snapshot implementing [`PlayerObservation`].
///
/// Independent of [`crate::Game`]: any simulator, replay reader, or external
/// client can construct this view from borrowed data without copying full game
/// state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlayerObservationView<'a> {
    /// Seat whose perspective this observation represents.
    pub actor: Seat,
    /// Acting seat's concealed hand.
    pub own_hand: &'a Hand,
    /// Public views of all four seats in seat order (`0..4`).
    pub players: [PlayerView<'a>; PLAYER_COUNT],
    /// Global ordered public discard and robbed-kong history.
    pub discards: &'a [DiscardInfo],
    /// Public opening exchange direction, fixed for the whole hand.
    pub exchange_direction: ExchangeDirection,
    /// Number of tiles still in the wall.
    pub wall_count: usize,
    /// Public stage of the table/decision.
    pub stage: DecisionStage,
    /// Public claim context during response stages.
    pub response: Option<ResponseContext>,
    /// Actor-visible turn context during the actor's own turn.
    pub turn: Option<TurnContext>,
    /// Whether the acting seat currently has an active passed-Hu lock.
    pub own_pass_locked: bool,
    /// The acting seat's completed opening exchange, once all four seats have exchanged.
    pub own_exchange: Option<OwnExchange>,
    /// Optional ordered table-public event history (Encoding v2 extension boundary).
    pub public_events: Option<&'a [PublicEvent]>,
}

impl<'a> PlayerObservationView<'a> {
    /// Projects this view into the v1 [`Observation`] while preserving `'a`.
    pub fn as_v1_observation(self) -> Observation<'a> {
        let own_melds = self.players[self.actor.index()].melds;
        Observation {
            own_hand: self.own_hand,
            own_melds,
            players: self.players,
            discards: self.discards,
            exchange_direction: self.exchange_direction,
            wall_count: self.wall_count,
            stage: self.stage,
            response: self.response.map(ResponseContext::as_view),
        }
    }
}

impl PlayerObservation for PlayerObservationView<'_> {
    fn actor(&self) -> Seat {
        self.actor
    }

    fn own_hand(&self) -> &Hand {
        self.own_hand
    }

    fn player(&self, seat: Seat) -> PlayerView<'_> {
        self.players[seat.index()]
    }

    fn discards(&self) -> &[DiscardInfo] {
        self.discards
    }

    fn exchange_direction(&self) -> ExchangeDirection {
        self.exchange_direction
    }

    fn wall_count(&self) -> usize {
        self.wall_count
    }

    fn stage(&self) -> DecisionStage {
        self.stage
    }

    fn response_context(&self) -> Option<ResponseContext> {
        self.response
    }

    fn turn_context(&self) -> Option<TurnContext> {
        self.turn
    }

    fn own_pass_locked(&self) -> bool {
        self.own_pass_locked
    }

    fn own_exchange(&self) -> Option<OwnExchange> {
        self.own_exchange
    }

    fn public_events(&self) -> Option<&[PublicEvent]> {
        self.public_events
    }
}

/// Borrowed player-visible decision implementing [`DecisionObservation`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlayerDecision<'a> {
    /// Player-visible observation for the deciding seat.
    pub observation: PlayerObservationView<'a>,
    /// Legality specification for this exact decision.
    pub legal_actions: LegalActions<'a>,
}

impl<'a> PlayerDecision<'a> {
    /// Projects this decision into the v1 [`Decision`] while preserving `'a`.
    pub fn as_v1_decision(self) -> Decision<'a> {
        Decision {
            seat: self.observation.actor,
            observation: self.observation.as_v1_observation(),
            legal_actions: self.legal_actions,
        }
    }
}

impl PlayerObservation for PlayerDecision<'_> {
    fn actor(&self) -> Seat {
        self.observation.actor()
    }

    fn own_hand(&self) -> &Hand {
        self.observation.own_hand()
    }

    fn player(&self, seat: Seat) -> PlayerView<'_> {
        self.observation.player(seat)
    }

    fn discards(&self) -> &[DiscardInfo] {
        self.observation.discards()
    }

    fn exchange_direction(&self) -> ExchangeDirection {
        self.observation.exchange_direction()
    }

    fn wall_count(&self) -> usize {
        self.observation.wall_count()
    }

    fn stage(&self) -> DecisionStage {
        self.observation.stage()
    }

    fn response_context(&self) -> Option<ResponseContext> {
        self.observation.response_context()
    }

    fn turn_context(&self) -> Option<TurnContext> {
        self.observation.turn_context()
    }

    fn own_pass_locked(&self) -> bool {
        self.observation.own_pass_locked()
    }

    fn own_exchange(&self) -> Option<OwnExchange> {
        self.observation.own_exchange()
    }

    fn public_events(&self) -> Option<&[PublicEvent]> {
        self.observation.public_events()
    }
}

impl DecisionObservation for PlayerDecision<'_> {
    fn legal_actions(&self) -> LegalActions<'_> {
        self.legal_actions
    }
}

impl PlayerObservation for Decision<'_> {
    fn actor(&self) -> Seat {
        self.seat
    }

    fn own_hand(&self) -> &Hand {
        self.observation.own_hand
    }

    fn player(&self, seat: Seat) -> PlayerView<'_> {
        // Unlike PlayerObservationView, v1 permits arbitrary seat order.
        *self
            .observation
            .players
            .iter()
            .find(|view| view.seat == seat)
            .expect("observation covers every seat")
    }

    fn discards(&self) -> &[DiscardInfo] {
        self.observation.discards
    }

    fn exchange_direction(&self) -> ExchangeDirection {
        self.observation.exchange_direction
    }

    fn wall_count(&self) -> usize {
        self.observation.wall_count
    }

    fn stage(&self) -> DecisionStage {
        self.observation.stage
    }

    fn response_context(&self) -> Option<ResponseContext> {
        self.observation.response.map(ResponseView::into_context)
    }

    fn own_melds(&self) -> &[Meld] {
        self.observation.own_melds
    }
}

impl DecisionObservation for Decision<'_> {
    fn legal_actions(&self) -> LegalActions<'_> {
        self.legal_actions
    }
}
