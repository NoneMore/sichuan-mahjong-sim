//! Black-box checks of the decoupled player-visible observation contract.

use sichuan_mahjong_sim::{
    Action, DecisionObservation, DecisionStage, DiscardInfo, ExchangeDirection, Game, Hand,
    HeuristicPolicy, LegalActions, Meld, OwnExchange, PlayerObservation, PlayerView, Policy,
    PublicEvent, ResponseContext, Seat, Suit, Tile, TurnContext, TurnKind, PLAYER_COUNT,
};

fn tile(suit: Suit, rank: u8) -> Tile {
    Tile::from_suit_rank(suit, rank).expect("valid tile")
}

/// Independent client-side state that does not reference `Game`, `Observation`,
/// or `Decision` in its own storage layout.
struct ExternalClientDecision {
    my_seat: Seat,
    my_hand: Hand,
    seat_concealed: [usize; PLAYER_COUNT],
    seat_melds: [Vec<Meld>; PLAYER_COUNT],
    seat_missing: [Option<Suit>; PLAYER_COUNT],
    seat_scores: [i32; PLAYER_COUNT],
    seat_won: [bool; PLAYER_COUNT],
    discard_log: Vec<DiscardInfo>,
    direction: ExchangeDirection,
    remaining_wall: usize,
    stage: DecisionStage,
    response: Option<ResponseContext>,
    turn: Option<TurnContext>,
    pass_locked: bool,
    exchange: Option<OwnExchange>,
    events: Vec<PublicEvent>,
    offered: Vec<Action>,
}

impl PlayerObservation for ExternalClientDecision {
    fn actor(&self) -> Seat {
        self.my_seat
    }

    fn own_hand(&self) -> &Hand {
        &self.my_hand
    }

    fn player(&self, seat: Seat) -> PlayerView<'_> {
        let idx = seat.index();
        PlayerView {
            seat,
            concealed_count: self.seat_concealed[idx],
            melds: &self.seat_melds[idx],
            missing_suit: self.seat_missing[idx],
            score: self.seat_scores[idx],
            has_won: self.seat_won[idx],
        }
    }

    fn discards(&self) -> &[DiscardInfo] {
        &self.discard_log
    }

    fn exchange_direction(&self) -> ExchangeDirection {
        self.direction
    }

    fn wall_count(&self) -> usize {
        self.remaining_wall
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
        self.pass_locked
    }

    fn own_exchange(&self) -> Option<OwnExchange> {
        self.exchange
    }

    fn public_events(&self) -> Option<&[PublicEvent]> {
        Some(&self.events)
    }
}

impl DecisionObservation for ExternalClientDecision {
    fn legal_actions(&self) -> LegalActions<'_> {
        LegalActions::Actions(&self.offered)
    }
}

#[test]
fn next_player_decision_matches_next_decision_and_preserves_heuristic_replay() {
    let mut saw_directions = [false; 3];
    let mut saw_opening = false;
    let mut saw_normal_draw = false;
    let mut saw_replacement_draw = false;
    let mut saw_after_peng = false;
    let mut saw_kong_discard = false;

    for seed in 0..24u64 {
        let mut game_v1 = Game::new(seed);
        let mut game_v2 = Game::new(seed);
        let mut teacher_v1 = HeuristicPolicy::new();
        let mut teacher_v2 = HeuristicPolicy::new();

        loop {
            let dec_v1 = game_v1.next_decision();
            let dec_v2 = game_v2.next_player_decision();
            match (dec_v1, dec_v2) {
                (None, None) => break,
                (Some(d1), Some(d2)) => {
                    assert_eq!(d2.as_v1_decision(), d1);
                    assert_eq!(d2.to_v1_decision(), d1);

                    // Verify contract invariants on Game's PlayerDecision.
                    let dir = d2.exchange_direction();
                    saw_directions[match dir {
                        ExchangeDirection::Clockwise => 0,
                        ExchangeDirection::CounterClockwise => 1,
                        ExchangeDirection::Opposite => 2,
                    }] = true;

                    match d2.stage() {
                        DecisionStage::Exchange => {
                            assert_eq!(d2.own_exchange(), None);
                            assert_eq!(d2.turn_context(), None);
                            assert_eq!(d2.response_context(), None);
                        }
                        DecisionStage::MissingSuit => {
                            let exchange = d2
                                .own_exchange()
                                .expect("completed exchange visible in MissingSuit");
                            assert!(d2.own_hand().contains_tiles(&exchange.received));
                            assert_eq!(d2.turn_context(), None);
                            assert_eq!(d2.response_context(), None);
                        }
                        DecisionStage::Turn => {
                            let turn = d2.turn_context().expect("turn context on Turn");
                            match turn.kind {
                                TurnKind::Opening => {
                                    saw_opening = true;
                                    assert_eq!(turn.drawn_tile, None);
                                }
                                TurnKind::AfterNormalDraw => {
                                    saw_normal_draw = true;
                                    let drawn = turn.drawn_tile.expect("normal draw tile");
                                    assert!(d2.own_hand().contains(drawn));
                                }
                                TurnKind::AfterReplacementDraw => {
                                    saw_replacement_draw = true;
                                    let drawn = turn.drawn_tile.expect("replacement draw tile");
                                    assert!(d2.own_hand().contains(drawn));
                                }
                                TurnKind::AfterPeng => {
                                    saw_after_peng = true;
                                    assert_eq!(turn.drawn_tile, None);
                                }
                            }
                            assert_eq!(d2.response_context(), None);
                        }
                        DecisionStage::DiscardResponse => {
                            assert_eq!(d2.turn_context(), None);
                            let resp = d2.response_context().expect("response context");
                            assert!(!resp.is_robbing_added_kong());
                            if resp.is_kong_discard() {
                                saw_kong_discard = true;
                            }
                        }
                        DecisionStage::AddedKongResponse => {
                            assert_eq!(d2.turn_context(), None);
                            let resp = d2.response_context().expect("response context");
                            assert!(resp.is_robbing_added_kong());
                        }
                    }

                    let seat = d1.seat;
                    let a1 = teacher_v1.choose(&d1);
                    let a2 = teacher_v2.choose(&d2.as_v1_decision());
                    assert_eq!(a1, a2, "seed {seed}: teacher diverged");

                    // Verify idempotent re-read does not mutate Game.
                    let again = game_v2.next_player_decision().expect("idempotent re-read");
                    assert_eq!(again.as_v1_decision(), d1);

                    game_v1.submit(seat, a1).unwrap();
                    game_v2.submit(seat, a2).unwrap();
                }
                _ => panic!("seed {seed}: termination mismatch"),
            }
        }

        assert_eq!(game_v1.result(), game_v2.result());
        assert_eq!(game_v1.debug_rng_state(), game_v2.debug_rng_state());
    }

    assert_eq!(saw_directions, [true; 3]);
    assert!(saw_opening);
    assert!(saw_normal_draw);
    assert!(saw_replacement_draw);
    assert!(saw_after_peng);
    let _ = saw_kong_discard;
}

#[test]
fn external_client_adapter_works_without_game_and_supports_event_extension() {
    let my_hand = Hand::from_tiles(&[
        tile(Suit::Wan, 1),
        tile(Suit::Wan, 2),
        tile(Suit::Wan, 3),
        tile(Suit::Tong, 4),
        tile(Suit::Tong, 5),
        tile(Suit::Tong, 6),
        tile(Suit::Tong, 8),
        tile(Suit::Tong, 8),
        tile(Suit::Wan, 9),
        tile(Suit::Wan, 9),
        tile(Suit::Tiao, 1),
    ])
    .expect("valid hand");

    let client = ExternalClientDecision {
        my_seat: Seat::new(1).expect("seat 1"),
        my_hand,
        seat_concealed: [13, 11, 13, 13],
        seat_melds: [
            Vec::new(),
            vec![Meld::peng(tile(Suit::Wan, 5), Seat::DEALER)],
            Vec::new(),
            Vec::new(),
        ],
        seat_missing: [
            Some(Suit::Wan),
            Some(Suit::Tiao),
            Some(Suit::Tong),
            Some(Suit::Wan),
        ],
        seat_scores: [0, 0, 0, 0],
        seat_won: [false; PLAYER_COUNT],
        discard_log: vec![DiscardInfo::new(Seat::DEALER, tile(Suit::Wan, 5))],
        direction: ExchangeDirection::Clockwise,
        remaining_wall: 48,
        stage: DecisionStage::Turn,
        response: None,
        turn: Some(TurnContext {
            kind: TurnKind::AfterNormalDraw,
            drawn_tile: Some(tile(Suit::Tiao, 1)),
        }),
        pass_locked: false,
        exchange: Some(OwnExchange {
            given: [
                tile(Suit::Tiao, 2),
                tile(Suit::Tiao, 5),
                tile(Suit::Tiao, 8),
            ],
            received: [tile(Suit::Wan, 1), tile(Suit::Wan, 2), tile(Suit::Wan, 3)],
        }),
        events: vec![
            PublicEvent::ExchangeCompleted {
                direction: ExchangeDirection::Clockwise,
            },
            PublicEvent::MissingSuitsDeclared {
                suits: [Suit::Wan, Suit::Tiao, Suit::Tong, Suit::Wan],
            },
            PublicEvent::Discard {
                seat: Seat::DEALER,
                tile: tile(Suit::Wan, 5),
                after_kong: false,
            },
            PublicEvent::MeldDeclared {
                seat: Seat::new(1).expect("seat 1"),
                meld: Meld::peng(tile(Suit::Wan, 5), Seat::DEALER),
            },
            PublicEvent::Draw {
                seat: Seat::new(1).expect("seat 1"),
                replacement: false,
            },
        ],
        offered: vec![Action::Discard(tile(Suit::Tiao, 1))],
    };

    let dyn_decision: &dyn DecisionObservation = &client;
    assert_eq!(dyn_decision.actor(), Seat::new(1).expect("seat 1"));
    assert_eq!(dyn_decision.public_events().map(<[_]>::len), Some(5));
    assert_eq!(
        HeuristicPolicy::new().choose(&dyn_decision.to_v1_decision()),
        Action::Discard(tile(Suit::Tiao, 1))
    );
}
