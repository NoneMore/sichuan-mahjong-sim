//! Stateless, deterministic Encoding v2 extraction from [`PlayerObservation`]
//! and [`DecisionObservation`].

use sichuan_mahjong_sim::{
    DecisionObservation, DecisionStage, Meld, OwnDraw, OwnExchange, PlayerObservation, PublicEvent,
    Seat, Suit, Tile, TurnKind, PLAYER_COUNT, TILE_KINDS,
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

/// Encodes any player-visible observation into structured Encoding v2.
///
/// The encoder is deterministic, stateless, and performs no heap allocation
/// beyond the single `Vec` needed for `history.events` when history is present
/// (and zero heap allocation when history is unavailable or empty).
pub fn encode_observation<O: PlayerObservation + ?Sized>(observation: &O) -> EncodedObservationV2 {
    let actor = observation.actor();
    let stage = observation.stage();
    let own_hand = observation.own_hand();

    let rel_seats: [Seat; PLAYER_COUNT] =
        std::array::from_fn(|relative| seat_at_relative(actor, relative));
    let player_views = rel_seats.map(|seat| observation.player(seat));

    // Single pass over public discard records for per-tile and per-seat counts.
    let mut discard_unclaimed = [[0u8; PLAYER_COUNT]; TILE_KINDS];
    let mut discard_meld_claimed = [[0u8; PLAYER_COUNT]; TILE_KINDS];
    let mut discard_hu_claimed = [[0u8; PLAYER_COUNT]; TILE_KINDS];
    let mut discard_total_by_seat = [0u8; PLAYER_COUNT];
    let mut public_owned = [0u8; TILE_KINDS];

    let discards = observation.discards();
    for record in discards {
        let rel_source = actor.clockwise_distance(record.seat) as usize;
        let tile_idx = record.tile.index() as usize;
        discard_total_by_seat[rel_source] = discard_total_by_seat[rel_source].saturating_add(1);
        if record.winners.iter().any(|&won| won) {
            discard_hu_claimed[tile_idx][rel_source] =
                discard_hu_claimed[tile_idx][rel_source].saturating_add(1);
            public_owned[tile_idx] = public_owned[tile_idx].saturating_add(1);
        } else if record.meld_claim.is_some() {
            discard_meld_claimed[tile_idx][rel_source] =
                discard_meld_claimed[tile_idx][rel_source].saturating_add(1);
        } else {
            discard_unclaimed[tile_idx][rel_source] =
                discard_unclaimed[tile_idx][rel_source].saturating_add(1);
            public_owned[tile_idx] = public_owned[tile_idx].saturating_add(1);
        }
    }

    // Turn context (applicable only during DecisionStage::Turn).
    let (turn_kind, drawn_tile) = encode_turn_context(stage, observation);

    // Response context (applicable only during response stages).
    let (response_kind, response_tile, response_source, pending_added_kong) =
        encode_response_context(stage, actor, observation);

    // Own opening exchange memory (canonicalized by ascending tile order).
    let canonical_exchange = observation.own_exchange().map(canonicalize_exchange);
    let (
        own_exchange_status,
        own_exchange_given,
        own_exchange_received,
        tile_exchange_given,
        tile_exchange_received,
    ) = encode_own_exchange(stage, canonical_exchange);

    // Own passed-Hu lock (consistent across Global and Player[0]).
    let own_pass_locked = encode_own_pass_locked(player_views[0].has_won, observation);

    // Per-player features and per-tile meld map.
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

        let pass_locked = if rel == 0 {
            own_pass_locked
        } else if view.has_won
            || matches!(stage, DecisionStage::Exchange | DecisionStage::MissingSuit)
        {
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
            concealed_count: saturating_u8(view.concealed_count),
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

    // Per-tile features for all 27 canonical tile kinds.
    let own_missing_suit = players[0].missing_suit;
    let hand_counts = own_hand.counts();
    let tiles: [TileFeaturesV2; TILE_KINDS] = std::array::from_fn(|index| {
        let tile = Tile::ALL[index];
        let tile_code = TileCode::from_tile(tile);
        let suit_code = SuitCode::from_suit(tile.suit());
        let hand_count = hand_counts[index];

        let (public_extra, actor_extra) = match pending_added_kong {
            Some((pending_tile, source)) if pending_tile == tile => {
                // During AddedKongResponse the proposed 4th tile is publicly
                // revealed while still physically held in the declarer's hand.
                // Do not double-count if observing from the declarer's own seat.
                (1u8, u8::from(source != actor))
            }
            _ => (0u8, 0u8),
        };
        let public_visible_count = public_owned[index].saturating_add(public_extra);
        let actor_known_count = public_owned[index]
            .saturating_add(hand_count)
            .saturating_add(actor_extra);

        let is_drawn_tile = match drawn_tile {
            TileCode::NOT_APPLICABLE => BoolCode::NotApplicable,
            TileCode::UNKNOWN => BoolCode::Unknown,
            known => BoolCode::from_bool(known == tile_code),
        };
        let is_response_tile = match response_tile {
            TileCode::NOT_APPLICABLE => BoolCode::NotApplicable,
            TileCode::UNKNOWN => BoolCode::Unknown,
            known => BoolCode::from_bool(known == tile_code),
        };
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
            is_drawn_tile,
            is_response_tile,
            is_own_missing_suit,
            own_exchange_given_count: tile_exchange_given[index],
            own_exchange_received_count: tile_exchange_received[index],
        }
    });

    // Unified player-visible history (never truncated here).
    let history = encode_history(actor, observation, canonical_exchange);

    let global = GlobalFeaturesV2 {
        wall_count: saturating_u8(observation.wall_count()),
        active_player_count,
        total_discard_records: saturating_u8(discards.len()),
        exchange_direction: ExchangeDirectionCode::from_direction(observation.exchange_direction()),
        stage: StageCode::from_stage(stage),
        turn_kind,
        drawn_tile,
        response_kind,
        response_tile,
        response_source,
        own_pass_locked,
        own_exchange_status,
        own_exchange_given,
        own_exchange_received,
        history_availability: history.availability,
        own_draws_availability: history.own_draws_availability,
        history_len: saturating_u16(history.events.len()),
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
) -> (
    ResponseKindCode,
    TileCode,
    RelativeSeatCode,
    Option<(Tile, Seat)>,
) {
    if !matches!(
        stage,
        DecisionStage::DiscardResponse | DecisionStage::AddedKongResponse
    ) {
        return (
            ResponseKindCode::NotApplicable,
            TileCode::NOT_APPLICABLE,
            RelativeSeatCode::NotApplicable,
            None,
        );
    }
    match observation.response_context() {
        Some(response) => {
            let kind = ResponseKindCode::from_response_kind(response.kind);
            let tile = TileCode::from_tile(response.tile);
            let source = RelativeSeatCode::from_clockwise_distance(
                actor.clockwise_distance(response.source),
            );
            let pending_added_kong = (stage == DecisionStage::AddedKongResponse)
                .then_some((response.tile, response.source));
            (kind, tile, source, pending_added_kong)
        }
        None => (
            ResponseKindCode::Unknown,
            TileCode::UNKNOWN,
            RelativeSeatCode::Unknown,
            None,
        ),
    }
}

fn canonicalize_exchange(mut exchange: OwnExchange) -> OwnExchange {
    exchange.given.sort_unstable();
    exchange.received.sort_unstable();
    exchange
}

fn encode_own_exchange(
    stage: DecisionStage,
    exchange: Option<OwnExchange>,
) -> (
    ExchangeMemoryStatus,
    [TileCode; 3],
    [TileCode; 3],
    [ExchangeTileCountCode; TILE_KINDS],
    [ExchangeTileCountCode; TILE_KINDS],
) {
    if stage == DecisionStage::Exchange {
        return (
            ExchangeMemoryStatus::NotApplicable,
            [TileCode::NOT_APPLICABLE; 3],
            [TileCode::NOT_APPLICABLE; 3],
            [ExchangeTileCountCode::NOT_APPLICABLE; TILE_KINDS],
            [ExchangeTileCountCode::NOT_APPLICABLE; TILE_KINDS],
        );
    }
    match exchange {
        Some(ex) => {
            let mut given_counts = [0u8; TILE_KINDS];
            let mut received_counts = [0u8; TILE_KINDS];
            for tile in ex.given {
                let slot = &mut given_counts[tile.index() as usize];
                *slot = slot.saturating_add(1);
            }
            for tile in ex.received {
                let slot = &mut received_counts[tile.index() as usize];
                *slot = slot.saturating_add(1);
            }
            (
                ExchangeMemoryStatus::Known,
                ex.given.map(TileCode::from_tile),
                ex.received.map(TileCode::from_tile),
                given_counts.map(ExchangeTileCountCode::from_count),
                received_counts.map(ExchangeTileCountCode::from_count),
            )
        }
        None => (
            ExchangeMemoryStatus::Unknown,
            [TileCode::UNKNOWN; 3],
            [TileCode::UNKNOWN; 3],
            [ExchangeTileCountCode::UNKNOWN; TILE_KINDS],
            [ExchangeTileCountCode::UNKNOWN; TILE_KINDS],
        ),
    }
}

fn encode_own_pass_locked<O: PlayerObservation + ?Sized>(
    actor_has_won: bool,
    observation: &O,
) -> BoolCode {
    if actor_has_won {
        BoolCode::NotApplicable
    } else {
        BoolCode::from_known_option(observation.own_pass_locked())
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
    // A legal hand declares at most four melds; sort by ascending tile index
    // so output is independent of input meld order.
    let mut ordered: [Option<Meld>; MELD_SLOT_COUNT] = [None; MELD_SLOT_COUNT];
    let mut count = 0u8;
    let mut kongs = 0u8;
    for (slot, &meld) in ordered.iter_mut().zip(melds) {
        *slot = Some(meld);
        count += 1;
        if meld.is_kong() {
            kongs += 1;
        }
        let tile_idx = meld.tile().index() as usize;
        meld_kind_by_seat[tile_idx][relative_owner] = MeldKindCode::from_meld_kind(meld.kind());
        public_owned[tile_idx] = public_owned[tile_idx].saturating_add(meld.tile_count());
    }
    ordered.sort_by_key(|slot| slot.map_or(u8::MAX, |meld| meld.tile().index()));

    let slots = std::array::from_fn(|index| match ordered[index] {
        Some(meld) => MeldSlotV2 {
            kind: MeldKindCode::from_meld_kind(meld.kind()),
            tile: TileCode::from_tile(meld.tile()),
            source: match meld.from() {
                Some(source) => {
                    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(source))
                }
                None => RelativeSeatCode::NotApplicable,
            },
        },
        None => MeldSlotV2::padding(),
    });
    (slots, count, kongs)
}

fn encode_history<O: PlayerObservation + ?Sized>(
    actor: Seat,
    observation: &O,
    canonical_exchange: Option<OwnExchange>,
) -> HistoryFeaturesV2 {
    let public_events = observation.public_events();
    let own_draws = observation.own_draws();
    let availability = HistoryAvailability::from_present(public_events.is_some());
    let own_draws_availability = HistoryAvailability::from_present(own_draws.is_some());

    let Some(raw_events) = public_events else {
        return HistoryFeaturesV2 {
            availability,
            own_draws_availability,
            events: Vec::new(),
        };
    };

    let draws_sorted = own_draws.map_or(true, |draws| {
        draws
            .windows(2)
            .all(|pair| pair[0].event_index <= pair[1].event_index)
    });
    let mut draw_cursor = 0usize;

    let (exchange_given, exchange_received) = match canonical_exchange {
        Some(ex) => (
            ex.given.map(TileCode::from_tile),
            ex.received.map(TileCode::from_tile),
        ),
        None => ([TileCode::UNKNOWN; 3], [TileCode::UNKNOWN; 3]),
    };

    let mut events = Vec::with_capacity(raw_events.len());
    for (event_index, event) in raw_events.iter().enumerate() {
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
                token.missing_suits = std::array::from_fn(|rel| {
                    let seat = seat_at_relative(actor, rel);
                    SuitCode::from_suit(suits[seat.index()])
                });
                token
            }
            PublicEvent::Draw { seat, replacement } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::Draw);
                token.actor_seat =
                    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(seat));
                token.is_replacement_draw = BoolCode::from_bool(replacement);
                token.tile = if seat == actor {
                    own_draws
                        .and_then(|draws| {
                            lookup_own_draw(draws, draws_sorted, &mut draw_cursor, event_index)
                        })
                        .map_or(TileCode::UNKNOWN, TileCode::from_tile)
                } else {
                    // Opponent draws are always hidden regardless of adapter contents.
                    TileCode::UNKNOWN
                };
                token
            }
            PublicEvent::Discard {
                seat,
                tile,
                after_kong,
            } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::Discard);
                token.actor_seat =
                    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(seat));
                token.tile = TileCode::from_tile(tile);
                token.after_kong = BoolCode::from_bool(after_kong);
                token
            }
            PublicEvent::AddedKongProposed { seat, tile } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::AddedKongProposed);
                token.actor_seat =
                    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(seat));
                token.tile = TileCode::from_tile(tile);
                token
            }
            PublicEvent::MeldDeclared { seat, meld } => {
                let mut token = HistoryEventV2::base(HistoryEventKindCode::MeldDeclared);
                token.actor_seat =
                    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(seat));
                token.target_seat = match meld.from() {
                    Some(source) => {
                        RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(source))
                    }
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
                token.actor_seat =
                    RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(winner));
                token.target_seat = match payer {
                    Some(seat) => {
                        RelativeSeatCode::from_clockwise_distance(actor.clockwise_distance(seat))
                    }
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

    HistoryFeaturesV2 {
        availability,
        own_draws_availability,
        events,
    }
}

fn lookup_own_draw(
    draws: &[OwnDraw],
    sorted: bool,
    cursor: &mut usize,
    event_index: usize,
) -> Option<Tile> {
    if sorted {
        while *cursor < draws.len() && draws[*cursor].event_index < event_index {
            *cursor += 1;
        }
        if *cursor < draws.len() && draws[*cursor].event_index == event_index {
            Some(draws[*cursor].tile)
        } else {
            None
        }
    } else {
        draws
            .iter()
            .find(|draw| draw.event_index == event_index)
            .map(|draw| draw.tile)
    }
}

fn seat_at_relative(origin: Seat, relative: usize) -> Seat {
    debug_assert!(relative < PLAYER_COUNT);
    let mut seat = origin;
    for _ in 0..relative {
        seat = seat.next_clockwise();
    }
    seat
}

fn saturating_u8(value: usize) -> u8 {
    u8::try_from(value).unwrap_or(u8::MAX)
}

fn saturating_u16(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}
