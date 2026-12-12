//! Stateless, deterministic Encoding v2 extraction from [`PlayerObservation`]
//! and [`DecisionObservation`].

use sichuan_mahjong_sim::{
    DecisionObservation, DecisionStage, Meld, PlayerObservation, PublicEvent, Seat, Suit, Tile,
    TurnKind, PLAYER_COUNT, TILE_KINDS,
};

use super::codes::{
    BoolCode, ExchangeDirectionCode, ExchangeMemoryStatus, ExchangeTileCountCode, FanCode,
    HistoryAvailability, HistoryEventKindCode, MeldKindCode, RelativeSeatCode, ResponseKindCode,
    StageCode, SuitCode, TileCode, TurnKindCode, WinMethodCode,
};
use super::schema::{
    CandidateV2, EncodedDecisionV2, EncodedObservationV2, GlobalFeaturesV2, HistoryEventV2,
    HistoryFeaturesV2, MeldSlotV2, PlayerFeaturesV2, TileFeaturesV2, MELD_SLOT_COUNT,
};
use crate::encoding::candidate_actions;

/// Encodes a player-visible observation under the fixed four-player rules.
///
/// # Panics
///
/// A malformed adapter can exceed the four meld slots or the integer ranges
/// for counts and history length. These limits cannot be exceeded in a legal hand.
///
/// The encoder is deterministic, stateless, and performs no heap allocation
/// beyond the single `Vec` needed for `history.events` when history is present
/// (and zero heap allocation when history is unavailable or empty).
pub fn encode_observation<O: PlayerObservation + ?Sized>(observation: &O) -> EncodedObservationV2 {
    let actor = observation.actor();
    let stage = observation.stage();
    let own_hand = observation.own_hand();

    let mut seats = Seat::ALL;
    seats.rotate_left(actor.index());
    let player_views = seats.map(|seat| observation.player(seat));

    let mut discard_unclaimed = [[0u8; PLAYER_COUNT]; TILE_KINDS];
    let mut discard_meld_claimed = [[0u8; PLAYER_COUNT]; TILE_KINDS];
    let mut discard_hu_claimed = [[0u8; PLAYER_COUNT]; TILE_KINDS];
    let mut discard_total_by_seat = [0u8; PLAYER_COUNT];
    let mut public_owned = [0u8; TILE_KINDS];

    let discards = observation.discards();
    for record in discards {
        let rel_source = actor.clockwise_distance(record.seat) as usize;
        let tile_idx = record.tile.index() as usize;
        discard_total_by_seat[rel_source] += 1;
        // A meld owns its claimed tile. Multiple Hu winners share one physical discard.
        if record.meld_claim.is_some() {
            discard_meld_claimed[tile_idx][rel_source] += 1;
        } else {
            public_owned[tile_idx] += 1;
            if record.winners.contains(&true) {
                discard_hu_claimed[tile_idx][rel_source] += 1;
            } else {
                discard_unclaimed[tile_idx][rel_source] += 1;
            }
        }
    }

    let (turn_kind, drawn_tile) = encode_turn_context(stage, observation);

    let (response_kind, response_tile, response_source) =
        encode_response_context(stage, actor, observation);

    let (own_exchange_status, own_exchange_given, own_exchange_received) =
        match (stage, observation.own_exchange()) {
            (DecisionStage::Exchange, _) => (
                ExchangeMemoryStatus::NotApplicable,
                [TileCode::NOT_APPLICABLE; 3],
                [TileCode::NOT_APPLICABLE; 3],
            ),
            (_, None) => (
                ExchangeMemoryStatus::Unknown,
                [TileCode::UNKNOWN; 3],
                [TileCode::UNKNOWN; 3],
            ),
            (_, Some(mut exchange)) => {
                exchange.given.sort_unstable();
                exchange.received.sort_unstable();
                (
                    ExchangeMemoryStatus::Known,
                    exchange.given.map(TileCode::from_tile),
                    exchange.received.map(TileCode::from_tile),
                )
            }
        };
    let tile_exchange_given = exchange_counts(own_exchange_given);
    let tile_exchange_received = exchange_counts(own_exchange_received);

    let mut meld_kind_by_seat = [[MeldKindCode::NotApplicable; PLAYER_COUNT]; TILE_KINDS];
    let mut active_player_count = 0u8;

    let players: [PlayerFeaturesV2; PLAYER_COUNT] = std::array::from_fn(|rel| {
        let view = &player_views[rel];
        if !view.has_won {
            active_player_count += 1;
        }
        let rel_code = RelativeSeatCode::from_clockwise_distance(rel as u8);
        let (meld_slots, meld_count, kong_count) = encode_melds(
            view.melds,
            actor,
            rel,
            &mut meld_kind_by_seat,
            &mut public_owned,
        );

        let pass_locked = if view.has_won {
            BoolCode::NotApplicable
        } else if rel == 0 {
            BoolCode::from_known_option(observation.own_pass_locked())
        } else if matches!(stage, DecisionStage::Exchange | DecisionStage::MissingSuit) {
            BoolCode::NotApplicable
        } else {
            BoolCode::Unknown
        };

        let is_response_source = match response_source {
            RelativeSeatCode::NotApplicable => BoolCode::NotApplicable,
            RelativeSeatCode::Unknown => BoolCode::Unknown,
            known => BoolCode::from_bool(known == rel_code),
        };

        PlayerFeaturesV2 {
            relative_seat: rel_code,
            concealed_count: view
                .concealed_count
                .try_into()
                .expect("concealed count fits u8"),
            missing_suit: encode_missing_suit(view.missing_suit, stage),
            score: view.score,
            has_won: BoolCode::from_bool(view.has_won),
            pass_locked,
            is_response_source,
            meld_count,
            kong_count,
            discard_count: discard_total_by_seat[rel],
            melds: meld_slots,
        }
    });

    let own_missing_suit = players[0].missing_suit;
    let hand_counts = own_hand.counts();
    let tiles: [TileFeaturesV2; TILE_KINDS] = std::array::from_fn(|index| {
        let tile = Tile::ALL[index];
        let tile_code = TileCode::from_tile(tile);
        let suit_code = SuitCode::from_suit(tile.suit());
        let hand_count = hand_counts[index];

        // A proposed fourth tile is public but still in the declarer's hand.
        let proposed = stage == DecisionStage::AddedKongResponse && response_tile == tile_code;
        let public_visible_count = public_owned[index] + u8::from(proposed);
        let actor_known_count = public_owned[index]
            + hand_count
            + u8::from(proposed && response_source != RelativeSeatCode::SelfSeat);
        let is_own_missing_suit = match own_missing_suit {
            SuitCode::Wan | SuitCode::Tong | SuitCode::Tiao => {
                BoolCode::from_bool(suit_code == own_missing_suit)
            }
            SuitCode::NotApplicable => BoolCode::NotApplicable,
            SuitCode::Unknown => BoolCode::Unknown,
            SuitCode::Padding => BoolCode::Padding,
        };

        TileFeaturesV2 {
            tile_id: tile_code,
            suit: suit_code,
            rank: tile.rank_index() as u8,
            own_hand_count: hand_count,
            public_visible_count,
            actor_known_count,
            discard_unclaimed_counts: discard_unclaimed[index],
            discard_meld_claimed_counts: discard_meld_claimed[index],
            discard_hu_claimed_counts: discard_hu_claimed[index],
            meld_kind_by_seat: meld_kind_by_seat[index],
            is_drawn_tile: tile_matches(drawn_tile, tile_code),
            is_response_tile: tile_matches(response_tile, tile_code),
            is_own_missing_suit,
            own_exchange_given_count: tile_exchange_given[index],
            own_exchange_received_count: tile_exchange_received[index],
        }
    });

    let history = encode_history(
        actor,
        observation,
        own_exchange_given,
        own_exchange_received,
    );

    let global = GlobalFeaturesV2 {
        wall_count: observation
            .wall_count()
            .try_into()
            .expect("wall count fits u8"),
        active_player_count,
        total_discard_records: discards.len().try_into().expect("discard count fits u8"),
        exchange_direction: ExchangeDirectionCode::from_direction(observation.exchange_direction()),
        stage: StageCode::from_stage(stage),
        turn_kind,
        drawn_tile,
        response_kind,
        response_tile,
        response_source,
        own_pass_locked: players[0].pass_locked,
        own_exchange_status,
        own_exchange_given,
        own_exchange_received,
        history_availability: history.availability,
        own_draws_availability: history.own_draws_availability,
        history_len: history
            .events
            .len()
            .try_into()
            .expect("hand history fits u16"),
    };

    EncodedObservationV2 {
        tiles,
        players,
        global,
        history,
    }
}

/// Encodes any valid pending decision implementing [`DecisionObservation`] into
/// structured Encoding v2.
pub fn encode_decision<D: DecisionObservation + ?Sized>(decision: &D) -> EncodedDecisionV2 {
    EncodedDecisionV2 {
        observation: encode_observation(decision),
        candidates: candidate_actions(decision)
            .into_iter()
            .map(CandidateV2::from_canonical)
            .collect(),
    }
}

fn encode_turn_context<O: PlayerObservation + ?Sized>(
    stage: DecisionStage,
    observation: &O,
) -> (TurnKindCode, TileCode) {
    if stage != DecisionStage::Turn {
        return (TurnKindCode::NotApplicable, TileCode::NOT_APPLICABLE);
    }
    match observation.turn_context() {
        Some(turn) => {
            let kind = TurnKindCode::from_turn_kind(turn.kind);
            let drawn = match turn.kind {
                TurnKind::Opening | TurnKind::AfterPeng => TileCode::NOT_APPLICABLE,
                TurnKind::AfterNormalDraw | TurnKind::AfterReplacementDraw => turn
                    .drawn_tile
                    .map_or(TileCode::UNKNOWN, TileCode::from_tile),
            };
            (kind, drawn)
        }
        None => (TurnKindCode::Unknown, TileCode::UNKNOWN),
    }
}

fn encode_response_context<O: PlayerObservation + ?Sized>(
    stage: DecisionStage,
    actor: Seat,
    observation: &O,
) -> (ResponseKindCode, TileCode, RelativeSeatCode) {
    if !matches!(
        stage,
        DecisionStage::DiscardResponse | DecisionStage::AddedKongResponse
    ) {
        return (
            ResponseKindCode::NotApplicable,
            TileCode::NOT_APPLICABLE,
            RelativeSeatCode::NotApplicable,
        );
    }
    match observation.response_context() {
        Some(response) => {
            let kind = ResponseKindCode::from_response_kind(response.kind);
            let tile = TileCode::from_tile(response.tile);
            let source = relative_seat(actor, response.source);
            (kind, tile, source)
        }
        None => (
            ResponseKindCode::Unknown,
            TileCode::UNKNOWN,
            RelativeSeatCode::Unknown,
        ),
    }
}

fn tile_matches(context: TileCode, tile: TileCode) -> BoolCode {
    match context {
        TileCode::NOT_APPLICABLE => BoolCode::NotApplicable,
        TileCode::UNKNOWN => BoolCode::Unknown,
        known => BoolCode::from_bool(known == tile),
    }
}

fn exchange_counts(tiles: [TileCode; 3]) -> [ExchangeTileCountCode; TILE_KINDS] {
    match tiles[0] {
        TileCode::NOT_APPLICABLE => [ExchangeTileCountCode::NOT_APPLICABLE; TILE_KINDS],
        TileCode::UNKNOWN => [ExchangeTileCountCode::UNKNOWN; TILE_KINDS],
        _ => {
            let mut counts = [0; TILE_KINDS];
            for tile in tiles {
                counts[tile.id() as usize] += 1;
            }
            counts.map(ExchangeTileCountCode::from_count)
        }
    }
}

fn encode_missing_suit(missing: Option<Suit>, stage: DecisionStage) -> SuitCode {
    match missing {
        Some(suit) => SuitCode::from_suit(suit),
        None if matches!(stage, DecisionStage::Exchange | DecisionStage::MissingSuit) => {
            SuitCode::NotApplicable
        }
        None => SuitCode::Unknown,
    }
}

fn encode_melds(
    melds: &[Meld],
    actor: Seat,
    relative_owner: usize,
    meld_kind_by_seat: &mut [[MeldKindCode; PLAYER_COUNT]; TILE_KINDS],
    public_owned: &mut [u8; TILE_KINDS],
) -> ([MeldSlotV2; MELD_SLOT_COUNT], u8, u8) {
    let mut slots = [MeldSlotV2::padding(); MELD_SLOT_COUNT];
    let mut kongs = 0;
    for (index, meld) in melds.iter().enumerate() {
        let kind = MeldKindCode::from_meld_kind(meld.kind());
        let tile = TileCode::from_tile(meld.tile());
        slots[index] = MeldSlotV2 {
            kind,
            tile,
            source: meld.from().map_or(RelativeSeatCode::NotApplicable, |seat| {
                relative_seat(actor, seat)
            }),
        };
        kongs += u8::from(meld.is_kong());
        meld_kind_by_seat[tile.id() as usize][relative_owner] = kind;
        public_owned[tile.id() as usize] += meld.tile_count();
    }
    slots[..melds.len()].sort_unstable_by_key(|slot| slot.tile);
    (slots, melds.len() as u8, kongs)
}

fn encode_history<O: PlayerObservation + ?Sized>(
    actor: Seat,
    observation: &O,
    exchange_given: [TileCode; 3],
    exchange_received: [TileCode; 3],
) -> HistoryFeaturesV2 {
    let public_events = observation.public_events();
    let own_draws = observation.own_draws();
    let raw_events = public_events.unwrap_or_default();
    let mut events = Vec::with_capacity(raw_events.len());
    for event in raw_events {
        let token = match *event {
            PublicEvent::ExchangeCompleted { direction } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::ExchangeCompleted);
                token.exchange_direction = ExchangeDirectionCode::from_direction(direction);
                token.exchange_given = exchange_given;
                token.exchange_received = exchange_received;
                token
            }
            PublicEvent::MissingSuitsDeclared { suits } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::MissingSuitsDeclared);
                token.missing_suits = suits.map(SuitCode::from_suit);
                token.missing_suits.rotate_left(actor.index());
                token
            }
            PublicEvent::Draw { seat, replacement } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::Draw);
                token.actor_seat = relative_seat(actor, seat);
                token.is_replacement_draw = BoolCode::from_bool(replacement);
                token.tile = TileCode::UNKNOWN;
                token
            }
            PublicEvent::Discard {
                seat,
                tile,
                after_kong,
            } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::Discard);
                token.actor_seat = relative_seat(actor, seat);
                token.tile = TileCode::from_tile(tile);
                token.after_kong = BoolCode::from_bool(after_kong);
                token
            }
            PublicEvent::AddedKongProposed { seat, tile } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::AddedKongProposed);
                token.actor_seat = relative_seat(actor, seat);
                token.tile = TileCode::from_tile(tile);
                token
            }
            PublicEvent::MeldDeclared { seat, meld } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::MeldDeclared);
                token.actor_seat = relative_seat(actor, seat);
                token.target_seat = match meld.from() {
                    Some(source) => relative_seat(actor, source),
                    None => RelativeSeatCode::NotApplicable,
                };
                token.tile = TileCode::from_tile(meld.tile());
                token.meld_kind = MeldKindCode::from_meld_kind(meld.kind());
                token
            }
            PublicEvent::Win {
                winner,
                method,
                tile,
                payer,
                fan,
            } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::Win);
                token.actor_seat = relative_seat(actor, winner);
                token.target_seat = match payer {
                    Some(seat) => relative_seat(actor, seat),
                    None if method.is_self_draw() => RelativeSeatCode::NotApplicable,
                    None => RelativeSeatCode::Unknown,
                };
                token.tile = tile.map_or(TileCode::UNKNOWN, TileCode::from_tile);
                token.win_method = WinMethodCode::from_win_method(method);
                token.win_fan = FanCode::from_capped_fan(fan);
                token
            }
            _ => HistoryEventV2::unknown(),
        };
        events.push(token);
    }

    // Private identities are indexed by public event position, never by draw order.
    for draw in own_draws.unwrap_or_default() {
        if let Some(event) = events.get_mut(draw.event_index) {
            if event.kind == HistoryEventKindCode::Draw
                && event.actor_seat == RelativeSeatCode::SelfSeat
            {
                event.tile = TileCode::from_tile(draw.tile);
            }
        }
    }
    HistoryFeaturesV2 {
        availability: HistoryAvailability::from_present(public_events.is_some()),
        own_draws_availability: HistoryAvailability::from_present(own_draws.is_some()),
        events,
    }
}

fn relative_seat(actor: Seat, seat: Seat) -> RelativeSeatCode {
    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(seat))
}
