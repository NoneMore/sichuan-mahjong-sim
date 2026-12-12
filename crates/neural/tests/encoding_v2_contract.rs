//! Black-box contract, determinism, seat-rotation invariance, information
//! isolation, and independent external Observation Adapter consistency tests
//! for Structured Encoding v2.

use std::collections::HashSet;

use sichuan_mahjong_neural::encoding_v2::{
    encode_decision, encode_observation, sole_action_for, BoolCode, CandidateFeaturesV2,
    EncodedDecisionV2, ExchangeDirectionCode, ExchangeMemoryStatus, ExchangeTileCountCode, FanCode,
    HistoryAvailability, HistoryEventKindCode, HistoryEventV2, MeldKindCode, MeldSlotV2,
    RelativeSeatCode, ResponseKindCode, StageCode, SuitCode, TargetNotCandidate, TileCode,
    TurnKindCode, WinMethodCode, ENCODING_V2_VERSION, MELD_SLOT_COUNT, PLAYER_TOKEN_COUNT,
    TILE_TOKEN_COUNT,
};
use sichuan_mahjong_sim::{
    Action, DecisionObservation, DecisionStage, DiscardInfo, ExchangeDirection, Game, Hand,
    HeuristicPolicy, LegalActions, Meld, OwnDraw, OwnExchange, PlayerObservation, PlayerView,
    Policy, PublicEvent, ResponseContext, ResponseKind, Seat, Suit, Tile, TurnContext, TurnKind,
    WinMethod, PLAYER_COUNT, TILE_KINDS,
};

/// Seed whose aggressive claim/kong script reaches a pending AddedKongResponse.
const ADDED_KONG_SEED: u64 = 61;

fn tile(suit: Suit, rank: u8) -> Tile {
    Tile::from_suit_rank(suit, rank).expect("rank in 1..=9")
}

fn seat(index: usize) -> Seat {
    Seat::new(index).expect("seat index in 0..=3")
}

fn rotate_seat(s: Seat, offset: usize) -> Seat {
    seat((s.index() + offset) % PLAYER_COUNT)
}

fn rotate_meld(meld: Meld, offset: usize) -> Meld {
    Meld::new(
        meld.kind(),
        meld.tile(),
        meld.from().map(|src| rotate_seat(src, offset)),
    )
    .expect("rotated meld is valid")
}

fn rotate_discard(record: DiscardInfo, offset: usize) -> DiscardInfo {
    let mut winners = [false; PLAYER_COUNT];
    for (idx, &won) in record.winners.iter().enumerate() {
        winners[(idx + offset) % PLAYER_COUNT] = won;
    }
    DiscardInfo {
        seat: rotate_seat(record.seat, offset),
        tile: record.tile,
        meld_claim: record.meld_claim.map(|s| rotate_seat(s, offset)),
        winners,
        robbed_kong: record.robbed_kong,
    }
}

fn rotate_public_event(event: PublicEvent, offset: usize) -> PublicEvent {
    match event {
        PublicEvent::ExchangeCompleted { direction } => {
            PublicEvent::ExchangeCompleted { direction }
        }
        PublicEvent::MissingSuitsDeclared { suits } => {
            let mut rotated = [Suit::Wan; PLAYER_COUNT];
            for (idx, &suit) in suits.iter().enumerate() {
                rotated[(idx + offset) % PLAYER_COUNT] = suit;
            }
            PublicEvent::MissingSuitsDeclared { suits: rotated }
        }
        PublicEvent::Draw { seat, replacement } => PublicEvent::Draw {
            seat: rotate_seat(seat, offset),
            replacement,
        },
        PublicEvent::Discard {
            seat,
            tile,
            after_kong,
        } => PublicEvent::Discard {
            seat: rotate_seat(seat, offset),
            tile,
            after_kong,
        },
        PublicEvent::AddedKongProposed { seat, tile } => PublicEvent::AddedKongProposed {
            seat: rotate_seat(seat, offset),
            tile,
        },
        PublicEvent::MeldDeclared { seat, meld } => PublicEvent::MeldDeclared {
            seat: rotate_seat(seat, offset),
            meld: rotate_meld(meld, offset),
        },
        PublicEvent::Win {
            winner,
            method,
            tile,
            payer,
            fan,
        } => PublicEvent::Win {
            winner: rotate_seat(winner, offset),
            method,
            tile,
            payer: payer.map(|p| rotate_seat(p, offset)),
            fan,
        },
        _ => unreachable!("all baseline PublicEvent variants covered"),
    }
}

/// Independent external client state that does NOT wrap `Game`,
/// `PlayerObservationView`, or `Decision`.
///
/// Stores privileged hidden fields alongside player-visible fields so we can
/// verify both cross-source encoding equivalence and hidden-state isolation.
#[derive(Clone, Debug)]
struct ExternalSeatRecord {
    seat_id: Seat,
    concealed_tiles_count: usize,
    declared_melds: Vec<Meld>,
    declared_missing: Option<Suit>,
    net_score: i32,
    already_won: bool,
    // Privileged hidden opponent data that must never enter PlayerObservation:
    hidden_concealed_hand: Hand,
    hidden_pass_lock: bool,
}

#[derive(Clone, Debug)]
struct ExternalDecisionAdapter {
    actor: Seat,
    own_hand: Hand,
    seats: Vec<ExternalSeatRecord>, // deliberately stored in non-canonical Vec order
    discards: Vec<DiscardInfo>,
    exchange_direction: ExchangeDirection,
    wall_remaining: usize,
    stage: DecisionStage,
    response: Option<ResponseContext>,
    turn: Option<TurnContext>,
    own_pass_locked: Option<bool>,
    own_exchange: Option<OwnExchange>,
    public_events: Option<Vec<PublicEvent>>,
    own_draws: Option<Vec<OwnDraw>>,
    legal_exchange_suits: Option<[bool; 3]>,
    legal_ordinary: Vec<Action>,
    // Privileged hidden table state that must never affect encoding:
    hidden_wall_order: Vec<Tile>,
    hidden_rng_seed: u64,
    hidden_opponent_exchanges: [[Tile; 3]; PLAYER_COUNT],
}

impl ExternalDecisionAdapter {
    /// Captures ONLY player-visible facts from any `DecisionObservation`,
    /// scrambling non-semantic input orders (seat vec, meld order, discard
    /// slice order, exchange triple order, own_draws order, offered actions).
    fn from_visible_scrambled<D: DecisionObservation + ?Sized>(decision: &D) -> Self {
        let mut seats: Vec<ExternalSeatRecord> = Seat::ALL
            .into_iter()
            .rev()
            .map(|s| {
                let view = decision.player(s);
                let mut declared_melds = view.melds.to_vec();
                declared_melds.reverse();
                ExternalSeatRecord {
                    seat_id: s,
                    concealed_tiles_count: view.concealed_count,
                    declared_melds,
                    declared_missing: view.missing_suit,
                    net_score: view.score,
                    already_won: view.has_won,
                    hidden_concealed_hand: Hand::new(),
                    hidden_pass_lock: false,
                }
            })
            .collect();
        // Rotate seat record storage order to ensure seat lookup never depends on storage index.
        seats.rotate_left(1);

        let mut discards = decision.discards().to_vec();
        discards.reverse();

        let own_exchange = decision.own_exchange().map(|ex| OwnExchange {
            given: [ex.given[2], ex.given[0], ex.given[1]],
            received: [ex.received[1], ex.received[2], ex.received[0]],
        });

        let own_draws = decision.own_draws().map(|draws| {
            let mut scrambled = draws.to_vec();
            scrambled.reverse();
            scrambled
        });

        let (legal_exchange_suits, legal_ordinary) = match decision.legal_actions() {
            LegalActions::Exchange { eligible_suits } => (Some(eligible_suits), Vec::new()),
            LegalActions::Actions(actions) => {
                let mut reversed: Vec<Action> = actions.iter().rev().copied().collect();
                if let Some(&first) = actions.first() {
                    // Add a duplicate to confirm deduplication matches Game.
                    reversed.push(first);
                }
                (None, reversed)
            }
        };

        Self {
            actor: decision.actor(),
            own_hand: *decision.own_hand(),
            seats,
            discards,
            exchange_direction: decision.exchange_direction(),
            wall_remaining: decision.wall_count(),
            stage: decision.stage(),
            response: decision.response_context(),
            turn: decision.turn_context(),
            own_pass_locked: decision.own_pass_locked(),
            own_exchange,
            public_events: decision.public_events().map(|slice| slice.to_vec()),
            own_draws,
            legal_exchange_suits,
            legal_ordinary,
            hidden_wall_order: vec![tile(Suit::Wan, 1), tile(Suit::Tong, 9)],
            hidden_rng_seed: 0x1234_5678,
            hidden_opponent_exchanges: [[tile(Suit::Wan, 1); 3]; PLAYER_COUNT],
        }
    }

    /// Rotates every seat reference by `+offset (mod 4)`.
    fn rotated(&self, offset: usize) -> Self {
        let mut seats = self.seats.clone();
        for rec in &mut seats {
            rec.seat_id = rotate_seat(rec.seat_id, offset);
            rec.declared_melds = rec
                .declared_melds
                .iter()
                .map(|&m| rotate_meld(m, offset))
                .collect();
        }
        let discards = self
            .discards
            .iter()
            .map(|&d| rotate_discard(d, offset))
            .collect();
        let response = self.response.map(|rc| ResponseContext {
            source: rotate_seat(rc.source, offset),
            tile: rc.tile,
            kind: rc.kind,
        });
        let public_events = self.public_events.as_ref().map(|events| {
            events
                .iter()
                .map(|&e| rotate_public_event(e, offset))
                .collect()
        });
        Self {
            actor: rotate_seat(self.actor, offset),
            own_hand: self.own_hand,
            seats,
            discards,
            exchange_direction: self.exchange_direction,
            wall_remaining: self.wall_remaining,
            stage: self.stage,
            response,
            turn: self.turn,
            own_pass_locked: self.own_pass_locked,
            own_exchange: self.own_exchange,
            public_events,
            own_draws: self.own_draws.clone(),
            legal_exchange_suits: self.legal_exchange_suits,
            legal_ordinary: self.legal_ordinary.clone(),
            hidden_wall_order: self.hidden_wall_order.clone(),
            hidden_rng_seed: self.hidden_rng_seed,
            hidden_opponent_exchanges: self.hidden_opponent_exchanges,
        }
    }
}

impl PlayerObservation for ExternalDecisionAdapter {
    fn actor(&self) -> Seat {
        self.actor
    }

    fn own_hand(&self) -> &Hand {
        &self.own_hand
    }

    fn player(&self, target: Seat) -> PlayerView<'_> {
        let rec = self
            .seats
            .iter()
            .find(|rec| rec.seat_id == target)
            .expect("external adapter covers every seat");
        PlayerView {
            seat: rec.seat_id,
            concealed_count: rec.concealed_tiles_count,
            melds: &rec.declared_melds,
            missing_suit: rec.declared_missing,
            score: rec.net_score,
            has_won: rec.already_won,
        }
    }

    fn discards(&self) -> &[DiscardInfo] {
        &self.discards
    }

    fn exchange_direction(&self) -> ExchangeDirection {
        self.exchange_direction
    }

    fn wall_count(&self) -> usize {
        self.wall_remaining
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

    fn own_pass_locked(&self) -> Option<bool> {
        self.own_pass_locked
    }

    fn own_exchange(&self) -> Option<OwnExchange> {
        self.own_exchange
    }

    fn public_events(&self) -> Option<&[PublicEvent]> {
        self.public_events.as_deref()
    }

    fn own_draws(&self) -> Option<&[OwnDraw]> {
        self.own_draws.as_deref()
    }
}

impl DecisionObservation for ExternalDecisionAdapter {
    fn legal_actions(&self) -> LegalActions<'_> {
        match self.legal_exchange_suits {
            Some(eligible_suits) => LegalActions::Exchange { eligible_suits },
            None => LegalActions::Actions(&self.legal_ordinary),
        }
    }
}

/// Aggressive policy script matching `encoding_contract.rs` to reliably reach
/// Peng, OpenKong, ConcealedKong, AddedKong, AddedKongResponse, and wins.
fn aggressive_choice(decision: &impl DecisionObservation) -> Action {
    match decision.legal_actions() {
        LegalActions::Exchange { eligible_suits } => {
            let suit = Suit::ALL
                .into_iter()
                .find(|s| eligible_suits[s.index()] && decision.own_hand().suit_count(*s) >= 3)
                .expect("eligible suit exists");
            let mut tiles = decision.own_hand().tiles().filter(|t| t.suit() == suit);
            Action::Exchange([
                tiles.next().unwrap(),
                tiles.next().unwrap(),
                tiles.next().unwrap(),
            ])
        }
        LegalActions::Actions(offered) => {
            for predicate in [
                (|a: &Action| matches!(a, Action::Hu)) as fn(&Action) -> bool,
                |a| matches!(a, Action::AddedKong(_)),
                |a| matches!(a, Action::ConcealedKong(_)),
                |a| matches!(a, Action::OpenKong),
                |a| matches!(a, Action::Peng),
                |a| matches!(a, Action::ChooseMissing(_)),
                |a| matches!(a, Action::Discard(_)),
                |a| matches!(a, Action::Pass),
            ] {
                if let Some(&action) = offered.iter().find(|a| predicate(a)) {
                    return action;
                }
            }
            unreachable!("offered actions non-empty")
        }
    }
}

fn assert_visibility_invariants(decision: &impl DecisionObservation, encoded: &EncodedDecisionV2) {
    let mut expected_public = [0u8; TILE_KINDS];
    for s in Seat::ALL {
        for meld in decision.player(s).melds {
            expected_public[meld.tile().index() as usize] += meld.tile_count();
        }
    }
    for rec in decision.discards() {
        let hu = rec.winners.iter().any(|&w| w);
        if hu || rec.meld_claim.is_none() {
            expected_public[rec.tile.index() as usize] += 1;
        }
    }
    let mut expected_actor = expected_public;
    for (idx, &c) in decision.own_hand().counts().iter().enumerate() {
        expected_actor[idx] += c;
    }
    if decision.stage() == DecisionStage::AddedKongResponse {
        if let Some(rc) = decision.response_context() {
            expected_public[rc.tile.index() as usize] += 1;
            if rc.source != decision.actor() {
                expected_actor[rc.tile.index() as usize] += 1;
            }
        }
    }

    for idx in 0..TILE_TOKEN_COUNT {
        let tf = &encoded.observation.tiles[idx];
        assert_eq!(tf.tile_id.id(), idx as u8);
        assert_eq!(tf.own_hand_count, decision.own_hand().counts()[idx]);
        assert_eq!(tf.public_visible_count, expected_public[idx]);
        assert_eq!(tf.actor_known_count, expected_actor[idx]);
        assert!(tf.public_visible_count <= 4);
        assert!(tf.actor_known_count <= 4);
        assert!(tf.public_visible_count <= tf.actor_known_count);
    }
}

#[test]
fn frozen_v2_version_and_history_unavailable_vs_empty_distinction() {
    assert_eq!(ENCODING_V2_VERSION, 2);
    assert_eq!(TILE_TOKEN_COUNT, 27);
    assert_eq!(PLAYER_TOKEN_COUNT, 4);
    assert_eq!(MELD_SLOT_COUNT, 4);

    // Game::new has unavailable history (`None`).
    let mut no_history_game = Game::new(7);
    let d_no_hist = no_history_game.next_player_decision().unwrap();
    let e_no_hist = encode_decision(&d_no_hist);

    // Game::with_history at opening has present but empty history (`Some(&[])`).
    let mut with_history_game = Game::with_history(7);
    let d_with_hist = with_history_game.next_player_decision().unwrap();
    let e_with_hist = encode_decision(&d_with_hist);

    assert_eq!(
        e_no_hist.observation.history.availability,
        HistoryAvailability::Unavailable
    );
    assert_eq!(
        e_no_hist.observation.history.own_draws_availability,
        HistoryAvailability::Unavailable
    );
    assert_eq!(
        e_no_hist.observation.global.history_availability,
        HistoryAvailability::Unavailable
    );
    assert!(e_no_hist.observation.history.events.is_empty());
    assert_eq!(e_no_hist.observation.global.history_len, 0);

    assert_eq!(
        e_with_hist.observation.history.availability,
        HistoryAvailability::Present
    );
    assert_eq!(
        e_with_hist.observation.history.own_draws_availability,
        HistoryAvailability::Present
    );
    assert_eq!(
        e_with_hist.observation.global.history_availability,
        HistoryAvailability::Present
    );
    assert!(e_with_hist.observation.history.events.is_empty());
    assert_eq!(e_with_hist.observation.global.history_len, 0);

    // The two encodings MUST differ solely because history availability differs.
    assert_ne!(e_no_hist, e_with_hist);
    assert_eq!(e_no_hist.observation.tiles, e_with_hist.observation.tiles);
    assert_eq!(
        e_no_hist.observation.players,
        e_with_hist.observation.players
    );
    assert_eq!(e_no_hist.candidates, e_with_hist.candidates);
}

#[test]
fn v1_legacy_decision_preserves_unknown_without_fabricating_known_false() {
    let mut game = Game::with_history(11);
    let mut heuristic = HeuristicPolicy::new();

    // Advance into mid-game Turn stage.
    let mut saw_turn = false;
    let mut saw_discard_response = false;
    while let Some(player_decision) = game.next_player_decision() {
        let stage = player_decision.stage();
        let legacy = player_decision.as_v1_decision();
        let full_v2 = encode_decision(&player_decision);
        let legacy_v2 = encode_decision(&legacy);

        // Legacy v1 cannot report own_pass_locked or history.
        assert_eq!(
            legacy_v2.observation.global.own_pass_locked,
            BoolCode::Unknown
        );
        assert_eq!(
            legacy_v2.observation.players[0].pass_locked,
            BoolCode::Unknown
        );
        assert_eq!(
            legacy_v2.observation.history.availability,
            HistoryAvailability::Unavailable
        );

        // Full PlayerDecision reports known pass lock (`KnownFalse` or `KnownTrue`).
        assert!(matches!(
            full_v2.observation.global.own_pass_locked,
            BoolCode::KnownFalse | BoolCode::KnownTrue
        ));

        if stage == DecisionStage::Exchange {
            // During Exchange, own_exchange is NotApplicable in BOTH full and legacy!
            assert_eq!(
                legacy_v2.observation.global.own_exchange_status,
                ExchangeMemoryStatus::NotApplicable
            );
            assert_eq!(
                full_v2.observation.global.own_exchange_status,
                ExchangeMemoryStatus::NotApplicable
            );
            assert_eq!(
                legacy_v2.observation.global.own_exchange_given,
                [TileCode::NOT_APPLICABLE; 3]
            );
            assert_eq!(
                legacy_v2.observation.tiles[0].own_exchange_given_count,
                ExchangeTileCountCode::NOT_APPLICABLE
            );
        } else {
            // After Exchange, full knows own_exchange; legacy preserves Unknown!
            assert_eq!(
                full_v2.observation.global.own_exchange_status,
                ExchangeMemoryStatus::Known
            );
            assert_eq!(
                legacy_v2.observation.global.own_exchange_status,
                ExchangeMemoryStatus::Unknown
            );
            assert_eq!(
                legacy_v2.observation.global.own_exchange_given,
                [TileCode::UNKNOWN; 3]
            );
            assert_eq!(
                legacy_v2.observation.tiles[0].own_exchange_given_count,
                ExchangeTileCountCode::UNKNOWN
            );
        }

        if stage == DecisionStage::Turn {
            saw_turn = true;
            assert_ne!(full_v2.observation.global.turn_kind, TurnKindCode::Unknown);
            assert_eq!(
                legacy_v2.observation.global.turn_kind,
                TurnKindCode::Unknown
            );
            assert_eq!(legacy_v2.observation.global.drawn_tile, TileCode::UNKNOWN);
            assert!(legacy_v2
                .observation
                .tiles
                .iter()
                .all(|t| t.is_drawn_tile == BoolCode::Unknown));
        }

        if stage == DecisionStage::DiscardResponse {
            saw_discard_response = true;
            assert!(matches!(
                full_v2.observation.global.response_kind,
                ResponseKindCode::Discard | ResponseKindCode::KongDiscard
            ));
            assert_eq!(
                legacy_v2.observation.global.response_kind,
                ResponseKindCode::UnclassifiedDiscard
            );
        }

        // Candidates are identical regardless of v1/v2 observation source.
        assert_eq!(full_v2.candidates, legacy_v2.candidates);

        let seat = player_decision.actor();
        let action = heuristic.choose(&legacy);
        game.submit(seat, action).unwrap();
        if saw_turn && saw_discard_response {
            break;
        }
    }
    assert!(saw_turn && saw_discard_response);
}

#[test]
fn seeded_games_cover_all_stages_actions_untruncated_history_and_adapter_consistency() {
    let mut stages_seen = [false; 5];
    let mut turn_kinds_seen = [false; 4];
    let mut response_kinds_seen = [false; 3];
    let mut action_kinds_seen = [false; 9];
    let mut history_kinds_seen = [false; 7];
    let mut saw_own_draw_tile = false;
    let mut saw_opp_draw_unknown = false;
    let mut saw_concealed_kong_na_source = false;
    let mut saw_self_draw_win_na_payer = false;
    let mut saw_discard_win_payer = false;
    let mut saw_pass_locked_true = false;

    // Run HeuristicPolicy on a small fixed seed batch (natural winning hands,
    // self-draw Hu, KongDiscard) plus aggressive_choice on ADDED_KONG_SEED
    // (guarantees AddedKongResponse and all kong variants).
    let mut heuristic = HeuristicPolicy::new();
    let runs: Vec<(u64, bool)> = (1u64..=12)
        .map(|seed| (seed, true))
        .chain([(7, false), (19, false), (ADDED_KONG_SEED, false)])
        .collect();

    for (seed, use_heuristic) in runs {
        let mut game = Game::with_history(seed);
        let mut step = 0usize;

        while let Some(decision) = game.next_player_decision() {
            let encoded = encode_decision(&decision);
            let encoded_again = encode_decision(&decision);
            assert_eq!(
                encoded, encoded_again,
                "seed {seed} step {step}: nondeterministic"
            );

            // State-only encode_observation must match encode_decision().observation exactly.
            assert_eq!(encode_observation(&decision), encoded.observation);

            // External independent adapter with scrambled non-semantic orders must produce
            // bit-for-bit identical v2 encoding.
            let adapter = ExternalDecisionAdapter::from_visible_scrambled(&decision);
            let adapter_encoded = encode_decision(&adapter);
            assert_eq!(
                adapter_encoded, encoded,
                "seed {seed} step {step}: external adapter encoding mismatch"
            );

            // 4-fold seat rotation invariance on every decision!
            for offset in 1..PLAYER_COUNT {
                let rotated = adapter.rotated(offset);
                let rotated_encoded = encode_decision(&rotated);
                assert_eq!(
                    rotated_encoded, encoded,
                    "seed {seed} step {step}: rotation +{offset} changed encoding"
                );
            }

            // Visibility invariants.
            assert_visibility_invariants(&decision, &encoded);

            // History is NEVER truncated!
            let raw_events = decision
                .public_events()
                .expect("with_history provides events");
            assert_eq!(
                encoded.observation.history.availability,
                HistoryAvailability::Present
            );
            assert_eq!(encoded.observation.history.events.len(), raw_events.len());
            assert_eq!(
                encoded.observation.global.history_len as usize,
                raw_events.len()
            );

            // Track stage / turn / response / history / action coverage.
            stages_seen[encoded.observation.global.stage.id() as usize] = true;
            if let Some(tc) = decision.turn_context() {
                let tk_id = encoded.observation.global.turn_kind.id() as usize;
                assert!(tk_id < 4);
                turn_kinds_seen[tk_id] = true;
                match tc.kind {
                    TurnKind::Opening | TurnKind::AfterPeng => {
                        assert_eq!(
                            encoded.observation.global.drawn_tile,
                            TileCode::NOT_APPLICABLE
                        );
                    }
                    TurnKind::AfterNormalDraw | TurnKind::AfterReplacementDraw => {
                        let drawn = tc.drawn_tile.expect("draw turn carries drawn tile");
                        assert_eq!(
                            encoded.observation.global.drawn_tile,
                            TileCode::from_tile(drawn)
                        );
                        for (idx, tile_feat) in encoded.observation.tiles.iter().enumerate() {
                            let expected = BoolCode::from_bool(idx == drawn.index() as usize);
                            assert_eq!(tile_feat.is_drawn_tile, expected);
                        }
                    }
                }
            }
            if let Some(rc) = decision.response_context() {
                match rc.kind {
                    ResponseKind::Discard => response_kinds_seen[0] = true,
                    ResponseKind::KongDiscard => response_kinds_seen[1] = true,
                    ResponseKind::RobbingAddedKong => response_kinds_seen[2] = true,
                    ResponseKind::UnclassifiedDiscard => panic!("Game never emits unclassified"),
                }
            }
            if encoded.observation.global.own_pass_locked == BoolCode::KnownTrue {
                saw_pass_locked_true = true;
            }
            // Opponent pass_locked must NEVER be KnownTrue or KnownFalse!
            for opp in &encoded.observation.players[1..] {
                assert!(matches!(
                    opp.pass_locked,
                    BoolCode::Unknown | BoolCode::NotApplicable
                ));
            }
            // Unused meld slots must be Padding.
            for player in &encoded.observation.players {
                let count = player.meld_count as usize;
                for slot in &player.melds[..count] {
                    assert!(!slot.is_padding());
                    if slot.kind == MeldKindCode::ConcealedKong {
                        assert_eq!(slot.source, RelativeSeatCode::NotApplicable);
                        saw_concealed_kong_na_source = true;
                    }
                }
                for slot in &player.melds[count..] {
                    assert_eq!(*slot, MeldSlotV2::padding());
                }
            }
            // Inspect unified history events.
            for ev in &encoded.observation.history.events {
                let kind_id = ev.kind.id() as usize;
                assert!(kind_id < 7);
                history_kinds_seen[kind_id] = true;
                match ev.kind {
                    HistoryEventKindCode::Draw => {
                        if ev.actor_seat == RelativeSeatCode::SelfSeat {
                            assert!(ev.tile.as_tile().is_some());
                            saw_own_draw_tile = true;
                        } else {
                            assert_eq!(ev.tile, TileCode::UNKNOWN);
                            saw_opp_draw_unknown = true;
                        }
                    }
                    HistoryEventKindCode::Win => {
                        if matches!(
                            ev.win_method,
                            WinMethodCode::SelfDraw | WinMethodCode::AfterKong
                        ) {
                            assert_eq!(ev.target_seat, RelativeSeatCode::NotApplicable);
                            assert_eq!(ev.tile, TileCode::UNKNOWN);
                            saw_self_draw_win_na_payer = true;
                        } else {
                            assert!(ev.target_seat.id() < 4);
                            assert!(ev.tile.as_tile().is_some());
                            saw_discard_win_payer = true;
                        }
                    }
                    HistoryEventKindCode::ExchangeCompleted => {
                        assert!(ev.exchange_given.iter().all(|t| t.as_tile().is_some()));
                        assert!(ev.exchange_received.iter().all(|t| t.as_tile().is_some()));
                        assert!(ev.exchange_given[0] <= ev.exchange_given[1]);
                        assert!(ev.exchange_given[1] <= ev.exchange_given[2]);
                    }
                    _ => {}
                }
            }

            // Verify candidates are unique, non-empty, submittable, and target_index resolves.
            assert!(!encoded.candidates.is_empty());
            let mut seen = HashSet::new();
            for (idx, candidate) in encoded.candidates.iter().enumerate() {
                assert!(seen.insert(candidate.action));
                action_kinds_seen[candidate.features.kind.id() as usize] = true;
                assert_eq!(encoded.target_index(&candidate.action), Ok(idx));
                if let Action::Exchange(tiles) = candidate.action {
                    let permuted = Action::Exchange([tiles[2], tiles[0], tiles[1]]);
                    assert_eq!(encoded.target_index(&permuted), Ok(idx));
                }
            }
            assert_eq!(
                sole_action_for(&decision).is_some(),
                encoded.candidates.len() == 1
            );

            // Pick next action before ending the borrow on `decision`.
            let seat = decision.actor();
            let chosen = if use_heuristic
                && !saw_pass_locked_true
                && decision.stage() == DecisionStage::Turn
                && encoded.target_index(&Action::Hu).is_ok()
                && encoded.target_index(&Action::Pass).is_ok()
            {
                Action::Pass
            } else if use_heuristic {
                heuristic.choose(&decision.as_v1_decision())
            } else {
                aggressive_choice(&decision)
            };
            assert!(encoded.target_index(&chosen).is_ok());

            // On seed 1 and ADDED_KONG_SEED, verify every candidate submits cleanly to Game.
            if seed == 1 || seed == ADDED_KONG_SEED {
                for candidate in &encoded.candidates {
                    let mut fork = game.clone();
                    assert!(
                        fork.submit(seat, candidate.action).is_ok(),
                        "seed {seed} step {step}: candidate {:?} rejected",
                        candidate.action
                    );
                }
            }

            game.submit(seat, chosen).unwrap();
            step += 1;
        }
    }

    assert!(
        stages_seen.iter().all(|&x| x),
        "stages_seen={stages_seen:?}"
    );
    assert!(
        turn_kinds_seen.iter().all(|&x| x),
        "turn_kinds_seen={turn_kinds_seen:?}"
    );
    assert!(
        response_kinds_seen.iter().all(|&x| x),
        "response_kinds_seen={response_kinds_seen:?}"
    );
    assert!(
        action_kinds_seen.iter().all(|&x| x),
        "action_kinds_seen={action_kinds_seen:?}"
    );
    assert!(
        history_kinds_seen.iter().all(|&x| x),
        "history_kinds_seen={history_kinds_seen:?}"
    );
    assert!(saw_own_draw_tile);
    assert!(saw_opp_draw_unknown);
    assert!(saw_concealed_kong_na_source);
    assert!(saw_self_draw_win_na_payer);
    assert!(saw_discard_win_payer);
    assert!(saw_pass_locked_true);
}

#[test]
fn hidden_state_perturbations_do_not_affect_v2_encoding() {
    let mut game = Game::with_history(42);
    let mut policy = HeuristicPolicy::new();
    for _ in 0..20 {
        let decision = game.next_player_decision().expect("active mid-game");
        let seat = decision.actor();
        let action = policy.choose(&decision.as_v1_decision());
        game.submit(seat, action).unwrap();
    }

    let decision = game.next_player_decision().expect("mid-game decision");
    let baseline_encoded = encode_decision(&decision);

    // Build an external world carrying privileged hidden opponent hands, wall
    // order, RNG seed, opponent pass locks, and opponent exchange triples.
    let mut adapter = ExternalDecisionAdapter::from_visible_scrambled(&decision);
    assert_eq!(encode_decision(&adapter), baseline_encoded);

    // Perturb EVERY hidden field aggressively without altering player-visible state.
    adapter.hidden_wall_order.reverse();
    adapter.hidden_wall_order.push(tile(Suit::Tiao, 7));
    adapter.hidden_rng_seed ^= 0xDEAD_BEEF_CAFE_BABEu64;
    adapter.hidden_opponent_exchanges = [[tile(Suit::Tiao, 9); 3]; PLAYER_COUNT];
    for rec in &mut adapter.seats {
        if rec.seat_id != adapter.actor {
            rec.hidden_pass_lock = !rec.hidden_pass_lock;
            rec.hidden_concealed_hand =
                Hand::from_tiles(&[tile(Suit::Wan, 3), tile(Suit::Tong, 7)]).unwrap();
        }
    }
    assert_eq!(encode_decision(&adapter), baseline_encoded);

    // Even if a buggy external adapter tries to include an opponent's draw index
    // in `own_draws`, Encoding v2 MUST still encode opponent draws as `UNKNOWN`.
    let events = adapter.public_events.as_ref().unwrap();
    if let Some((opp_draw_idx, _)) = events
        .iter()
        .enumerate()
        .find(|(_, ev)| matches!(ev, PublicEvent::Draw { seat, .. } if *seat != adapter.actor))
    {
        adapter.own_draws.as_mut().unwrap().push(OwnDraw {
            event_index: opp_draw_idx,
            tile: tile(Suit::Tong, 8),
        });
        let leaked_attempt = encode_decision(&adapter);
        assert_eq!(
            leaked_attempt.observation.history.events[opp_draw_idx].tile,
            TileCode::UNKNOWN
        );
        assert_eq!(leaked_attempt, baseline_encoded);
    } else {
        panic!("expected an opponent draw in mid-game history");
    }
}

#[test]
fn partial_history_public_events_without_own_draws_marks_own_draws_unknown() {
    let mut game = Game::with_history(7);
    let mut policy = HeuristicPolicy::new();
    for _ in 0..24 {
        let decision = game.next_player_decision().unwrap();
        let seat = decision.actor();
        let action = policy.choose(&decision.as_v1_decision());
        game.submit(seat, action).unwrap();
    }

    let decision = game.next_player_decision().unwrap();
    let full = encode_decision(&decision);

    // Simulate an external replay/client that provides public_events but NOT own_draws.
    let mut public_only = ExternalDecisionAdapter::from_visible_scrambled(&decision);
    public_only.own_draws = None;
    let encoded = encode_decision(&public_only);

    assert_eq!(
        encoded.observation.history.availability,
        HistoryAvailability::Present
    );
    assert_eq!(
        encoded.observation.history.own_draws_availability,
        HistoryAvailability::Unavailable
    );
    assert_eq!(
        encoded.observation.history.events.len(),
        full.observation.history.events.len()
    );

    let mut saw_self_draw = false;
    for ev in &encoded.observation.history.events {
        if ev.kind == HistoryEventKindCode::Draw {
            assert_eq!(ev.tile, TileCode::UNKNOWN);
            if ev.actor_seat == RelativeSeatCode::SelfSeat {
                saw_self_draw = true;
            }
        }
    }
    assert!(saw_self_draw);
}

#[test]
fn observe_seat_on_declarer_during_added_kong_response_does_not_double_count() {
    let mut game = Game::with_history(ADDED_KONG_SEED);
    while let Some(decision) = game.next_player_decision() {
        if decision.stage() == DecisionStage::AddedKongResponse {
            let rc = decision.response_context().unwrap();
            let declarer = rc.source;
            let declarer_obs = game.observe_seat(declarer).unwrap();
            let encoded_declarer = encode_observation(&declarer_obs);
            let tf = &encoded_declarer.tiles[rc.tile.index() as usize];
            // Declarer has Peng (3) + 1 in concealed hand (proposed added kong).
            assert_eq!(tf.own_hand_count, 1);
            assert_eq!(tf.public_visible_count, 4);
            assert_eq!(tf.actor_known_count, 4);
            return;
        }
        let seat = decision.actor();
        let action = aggressive_choice(&decision);
        game.submit(seat, action).unwrap();
    }
    panic!("expected AddedKongResponse on seed {ADDED_KONG_SEED}");
}

#[test]
fn unified_history_event_fields_and_seat_rotation_golden_fixture() {
    let actor = seat(2);
    let own_hand = Hand::from_tiles(&[
        tile(Suit::Wan, 1),
        tile(Suit::Wan, 2),
        tile(Suit::Tong, 5),
        tile(Suit::Tiao, 9),
    ])
    .unwrap();
    let own_exchange = OwnExchange {
        given: [tile(Suit::Wan, 9), tile(Suit::Wan, 3), tile(Suit::Wan, 3)],
        received: [
            tile(Suit::Tong, 7),
            tile(Suit::Tong, 2),
            tile(Suit::Tong, 4),
        ],
    };
    let events = vec![
        PublicEvent::ExchangeCompleted {
            direction: ExchangeDirection::CounterClockwise,
        },
        PublicEvent::MissingSuitsDeclared {
            suits: [Suit::Wan, Suit::Tong, Suit::Tiao, Suit::Wan],
        },
        PublicEvent::Draw {
            seat: seat(3),
            replacement: false,
        },
        PublicEvent::Discard {
            seat: seat(3),
            tile: tile(Suit::Wan, 4),
            after_kong: false,
        },
        PublicEvent::MeldDeclared {
            seat: seat(0),
            meld: Meld::peng(tile(Suit::Wan, 4), seat(3)),
        },
        PublicEvent::Draw {
            seat: actor,
            replacement: true,
        },
        PublicEvent::Discard {
            seat: actor,
            tile: tile(Suit::Tiao, 9),
            after_kong: true,
        },
        PublicEvent::AddedKongProposed {
            seat: seat(0),
            tile: tile(Suit::Wan, 4),
        },
        PublicEvent::MeldDeclared {
            seat: seat(1),
            meld: Meld::concealed_kong(tile(Suit::Tong, 1)),
        },
        PublicEvent::Win {
            winner: seat(1),
            method: WinMethod::SelfDraw,
            tile: None,
            payer: None,
            fan: 3,
        },
        PublicEvent::Win {
            winner: seat(0),
            method: WinMethod::KongDiscard,
            tile: Some(tile(Suit::Tiao, 9)),
            payer: Some(actor),
            fan: 5,
        },
    ];
    let own_draws = vec![OwnDraw {
        event_index: 5,
        tile: tile(Suit::Tong, 5),
    }];

    let adapter = ExternalDecisionAdapter {
        actor,
        own_hand,
        seats: vec![
            ExternalSeatRecord {
                seat_id: seat(0),
                concealed_tiles_count: 10,
                declared_melds: vec![Meld::peng(tile(Suit::Wan, 4), seat(3))],
                declared_missing: Some(Suit::Wan),
                net_score: 12,
                already_won: true,
                hidden_concealed_hand: Hand::new(),
                hidden_pass_lock: false,
            },
            ExternalSeatRecord {
                seat_id: seat(1),
                concealed_tiles_count: 10,
                declared_melds: vec![Meld::concealed_kong(tile(Suit::Tong, 1))],
                declared_missing: Some(Suit::Tong),
                net_score: 9,
                already_won: true,
                hidden_concealed_hand: Hand::new(),
                hidden_pass_lock: false,
            },
            ExternalSeatRecord {
                seat_id: actor,
                concealed_tiles_count: 4,
                declared_melds: vec![],
                declared_missing: Some(Suit::Tiao),
                net_score: -15,
                already_won: false,
                hidden_concealed_hand: own_hand,
                hidden_pass_lock: true,
            },
            ExternalSeatRecord {
                seat_id: seat(3),
                concealed_tiles_count: 13,
                declared_melds: vec![],
                declared_missing: Some(Suit::Wan),
                net_score: -6,
                already_won: false,
                hidden_concealed_hand: Hand::new(),
                hidden_pass_lock: false,
            },
        ],
        discards: vec![
            DiscardInfo {
                seat: seat(3),
                tile: tile(Suit::Wan, 4),
                meld_claim: Some(seat(0)),
                winners: [false; 4],
                robbed_kong: false,
            },
            DiscardInfo {
                seat: actor,
                tile: tile(Suit::Tiao, 9),
                meld_claim: None,
                winners: [true, false, false, false],
                robbed_kong: false,
            },
        ],
        exchange_direction: ExchangeDirection::CounterClockwise,
        wall_remaining: 21,
        stage: DecisionStage::Turn,
        response: None,
        turn: Some(TurnContext {
            kind: TurnKind::AfterReplacementDraw,
            drawn_tile: Some(tile(Suit::Tong, 5)),
        }),
        own_pass_locked: Some(true),
        own_exchange: Some(own_exchange),
        public_events: Some(events),
        own_draws: Some(own_draws),
        legal_exchange_suits: None,
        legal_ordinary: vec![Action::Discard(tile(Suit::Tiao, 9))],
        hidden_wall_order: vec![],
        hidden_rng_seed: 0,
        hidden_opponent_exchanges: [[tile(Suit::Wan, 1); 3]; 4],
    };

    let encoded = encode_decision(&adapter);
    let obs = &encoded.observation;

    // Global checks.
    assert_eq!(obs.global.wall_count, 21);
    assert_eq!(obs.global.active_player_count, 2);
    assert_eq!(obs.global.total_discard_records, 2);
    assert_eq!(
        obs.global.exchange_direction,
        ExchangeDirectionCode::CounterClockwise
    );
    assert_eq!(obs.global.stage, StageCode::Turn);
    assert_eq!(obs.global.turn_kind, TurnKindCode::AfterReplacementDraw);
    assert_eq!(
        obs.global.drawn_tile,
        TileCode::from_tile(tile(Suit::Tong, 5))
    );
    assert_eq!(obs.global.response_kind, ResponseKindCode::NotApplicable);
    assert_eq!(obs.global.response_tile, TileCode::NOT_APPLICABLE);
    assert_eq!(obs.global.response_source, RelativeSeatCode::NotApplicable);
    assert_eq!(obs.global.own_pass_locked, BoolCode::KnownTrue);
    assert_eq!(obs.global.own_exchange_status, ExchangeMemoryStatus::Known);
    assert_eq!(
        obs.global.own_exchange_given,
        [
            TileCode::from_tile(tile(Suit::Wan, 3)),
            TileCode::from_tile(tile(Suit::Wan, 3)),
            TileCode::from_tile(tile(Suit::Wan, 9)),
        ]
    );
    assert_eq!(
        obs.global.own_exchange_received,
        [
            TileCode::from_tile(tile(Suit::Tong, 2)),
            TileCode::from_tile(tile(Suit::Tong, 4)),
            TileCode::from_tile(tile(Suit::Tong, 7)),
        ]
    );

    // Tile exchange counts & missing-suit flags.
    assert_eq!(
        obs.tiles[tile(Suit::Wan, 3).index() as usize].own_exchange_given_count,
        ExchangeTileCountCode::from_count(2)
    );
    assert_eq!(
        obs.tiles[tile(Suit::Tong, 4).index() as usize].own_exchange_received_count,
        ExchangeTileCountCode::from_count(1)
    );
    assert_eq!(
        obs.tiles[tile(Suit::Tiao, 9).index() as usize].is_own_missing_suit,
        BoolCode::KnownTrue
    );
    assert_eq!(
        obs.tiles[tile(Suit::Wan, 1).index() as usize].is_own_missing_suit,
        BoolCode::KnownFalse
    );

    // Player relative seat order for actor = seat 2: [2, 3, 0, 1].
    assert_eq!(obs.players[0].score, -15);
    assert_eq!(obs.players[0].pass_locked, BoolCode::KnownTrue);
    assert_eq!(obs.players[1].score, -6);
    assert_eq!(obs.players[1].pass_locked, BoolCode::Unknown); // active opponent
    assert_eq!(obs.players[2].score, 12);
    assert_eq!(obs.players[2].has_won, BoolCode::KnownTrue);
    assert_eq!(obs.players[2].pass_locked, BoolCode::NotApplicable); // won opponent
    assert_eq!(obs.players[2].melds[0].kind, MeldKindCode::Peng);
    assert_eq!(
        obs.players[2].melds[0].source,
        RelativeSeatCode::NextClockwise
    ); // seat 3 is +1 from seat 2
    assert_eq!(obs.players[3].melds[0].kind, MeldKindCode::ConcealedKong);
    assert_eq!(
        obs.players[3].melds[0].source,
        RelativeSeatCode::NotApplicable
    );

    // Unified history checks.
    let hist = &obs.history.events;
    assert_eq!(hist.len(), 11);
    assert_eq!(hist[0].kind, HistoryEventKindCode::ExchangeCompleted);
    assert_eq!(hist[0].exchange_given, obs.global.own_exchange_given);
    assert_eq!(hist[0].exchange_received, obs.global.own_exchange_received);
    assert_eq!(
        hist[1].missing_suits,
        [SuitCode::Tiao, SuitCode::Wan, SuitCode::Wan, SuitCode::Tong]
    );
    assert_eq!(hist[2].actor_seat, RelativeSeatCode::NextClockwise);
    assert_eq!(hist[2].tile, TileCode::UNKNOWN);
    assert_eq!(hist[2].is_replacement_draw, BoolCode::KnownFalse);
    assert_eq!(hist[5].actor_seat, RelativeSeatCode::SelfSeat);
    assert_eq!(hist[5].tile, TileCode::from_tile(tile(Suit::Tong, 5)));
    assert_eq!(hist[5].is_replacement_draw, BoolCode::KnownTrue);
    assert_eq!(hist[6].after_kong, BoolCode::KnownTrue);
    assert_eq!(hist[8].target_seat, RelativeSeatCode::NotApplicable);
    assert_eq!(hist[9].win_method, WinMethodCode::SelfDraw);
    assert_eq!(hist[9].target_seat, RelativeSeatCode::NotApplicable);
    assert_eq!(hist[9].tile, TileCode::UNKNOWN);
    assert_eq!(hist[9].win_fan, FanCode::from_capped_fan(3));
    assert_eq!(hist[10].win_method, WinMethodCode::KongDiscard);
    assert_eq!(hist[10].actor_seat, RelativeSeatCode::Opposite);
    assert_eq!(hist[10].target_seat, RelativeSeatCode::SelfSeat);
    assert_eq!(hist[10].win_fan, FanCode::from_capped_fan(5));
    assert_ne!(hist[10], HistoryEventV2::padding());

    // Exact 4-fold rotation invariance on this golden fixture.
    for offset in 1..PLAYER_COUNT {
        assert_eq!(encode_decision(&adapter.rotated(offset)), encoded);
    }

    // Absent target action returns TargetNotCandidate with original action intact.
    assert_eq!(
        encoded.target_index(&Action::Hu),
        Err(TargetNotCandidate { action: Action::Hu })
    );
    assert_eq!(
        encoded.candidates[0].features,
        CandidateFeaturesV2::from_action(Action::Discard(tile(Suit::Tiao, 9)))
    );
}

#[test]
fn passing_self_draw_hu_updates_pass_lock_and_candidates_without_mutating_history() {
    let mut policy = HeuristicPolicy::new();
    for seed in 1u64..=30 {
        let mut game = Game::with_history(seed);
        while let Some(decision) = game.next_player_decision() {
            let encoded_before = encode_decision(&decision);
            let seat = decision.actor();
            if decision.stage() == DecisionStage::Turn
                && encoded_before.target_index(&Action::Hu).is_ok()
                && encoded_before.target_index(&Action::Pass).is_ok()
            {
                assert_eq!(
                    encoded_before.observation.global.own_pass_locked,
                    BoolCode::KnownFalse
                );
                assert_eq!(
                    encoded_before.observation.players[0].pass_locked,
                    BoolCode::KnownFalse
                );
                game.submit(seat, Action::Pass).unwrap();

                let follow_up = game
                    .next_player_decision()
                    .expect("follow-up turn decision");
                assert_eq!(follow_up.actor(), seat);
                let encoded_after = encode_decision(&follow_up);
                assert_eq!(
                    encoded_after.observation.global.own_pass_locked,
                    BoolCode::KnownTrue
                );
                assert_eq!(
                    encoded_after.observation.players[0].pass_locked,
                    BoolCode::KnownTrue
                );
                assert_eq!(
                    encoded_after.observation.history,
                    encoded_before.observation.history
                );
                assert!(encoded_after.target_index(&Action::Hu).is_err());
                assert!(encoded_after.target_index(&Action::Pass).is_err());
                assert_ne!(encoded_after, encoded_before);
                return;
            }
            let chosen = policy.choose(&decision.as_v1_decision());
            game.submit(seat, chosen).unwrap();
        }
    }
    panic!("expected a self-draw Hu opportunity within seeds 1..=30");
}
