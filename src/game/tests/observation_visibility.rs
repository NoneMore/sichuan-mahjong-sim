//! White-box information isolation and visibility contract tests.
//!
//! These tests directly perturb hidden fields of [`Game`] (opponent hands,
//! remaining wall order, PRNG state, opponents' pass locks, staged
//! simultaneous exchange/missing/response choices) and assert that the
//! player-visible observation contract remains bit-for-bit unchanged.

use super::super::*;
use super::fixtures::*;
use crate::observation::{DecisionObservation, PlayerObservation};

#[derive(Clone, PartialEq, Eq, Debug)]
struct CapturedPlayer {
    seat: Seat,
    concealed_count: usize,
    melds: Vec<Meld>,
    missing_suit: Option<Suit>,
    score: i32,
    has_won: bool,
}

/// Owned snapshot of everything exposed through [`DecisionObservation`] so
/// observations can be compared before and after mutating [`Game`].
#[derive(Clone, PartialEq, Eq, Debug)]
struct CapturedDecision {
    actor: Seat,
    own_hand: Hand,
    players: [CapturedPlayer; PLAYER_COUNT],
    discards: Vec<DiscardInfo>,
    exchange_direction: ExchangeDirection,
    wall_count: usize,
    stage: DecisionStage,
    response: Option<ResponseContext>,
    turn: Option<TurnContext>,
    own_pass_locked: bool,
    own_exchange: Option<OwnExchange>,
    public_events: Option<Vec<crate::observation::PublicEvent>>,
    legal_exchange: Option<[bool; 3]>,
    legal_actions: Option<Vec<Action>>,
}

impl CapturedDecision {
    fn from_decision(decision: &PlayerDecision<'_>) -> Self {
        let players = std::array::from_fn(|index| {
            let view = decision.player(seat(index));
            CapturedPlayer {
                seat: view.seat,
                concealed_count: view.concealed_count,
                melds: view.melds.to_vec(),
                missing_suit: view.missing_suit,
                score: view.score,
                has_won: view.has_won,
            }
        });
        let (legal_exchange, legal_actions) = match decision.legal_actions() {
            LegalActions::Exchange { eligible_suits } => (Some(eligible_suits), None),
            LegalActions::Actions(actions) => (None, Some(actions.to_vec())),
        };
        Self {
            actor: decision.actor(),
            own_hand: *decision.own_hand(),
            players,
            discards: decision.discards().to_vec(),
            exchange_direction: decision.exchange_direction(),
            wall_count: decision.wall_count(),
            stage: decision.stage(),
            response: decision.response_context(),
            turn: decision.turn_context(),
            own_pass_locked: decision.own_pass_locked(),
            own_exchange: decision.own_exchange(),
            public_events: decision.public_events().map(|slice| slice.to_vec()),
            legal_exchange,
            legal_actions,
        }
    }
}

#[test]
fn opponent_hands_wall_order_and_rng_never_leak_into_player_observation() {
    let mut game = Game::new(42);
    // Advance past exchange, missing suit, and several turns into mid-game.
    for _ in 0..16 {
        let (seat, action) = decide(&mut game).expect("active game");
        game.submit(seat, action).expect("legal action");
    }

    let before = CapturedDecision::from_decision(
        &game
            .next_player_decision()
            .expect("pending mid-game decision"),
    );
    let actor = before.actor;
    let opp_a = actor.next_clockwise();
    let opp_b = actor.opposite();

    // Swap a tile between two opponents' concealed hands without changing counts.
    let tile_a = game.hands[opp_a.index()]
        .tiles()
        .next()
        .expect("opponent A has tiles");
    let tile_b = game.hands[opp_b.index()]
        .tiles()
        .find(|&t| t != tile_a)
        .expect("opponent B has a distinct tile");
    game.hands[opp_a.index()].remove(tile_a).unwrap();
    game.hands[opp_b.index()].remove(tile_b).unwrap();
    game.hands[opp_a.index()].add(tile_b).unwrap();
    game.hands[opp_b.index()].add(tile_a).unwrap();

    // Swap a tile between opponent A and the remaining wall, and reverse wall order.
    let wall_tile = Tile::from_index(game.wall[game.wall_head]).expect("wall tile");
    let opp_tile = game.hands[opp_a.index()]
        .tiles()
        .find(|&t| t != wall_tile)
        .expect("opponent A has tile distinct from wall head");
    game.hands[opp_a.index()].remove(opp_tile).unwrap();
    game.hands[opp_a.index()].add(wall_tile).unwrap();
    game.wall[game.wall_head] = opp_tile.index();
    game.wall[game.wall_head..game.wall_tail].reverse();

    // Perturb internal PRNG state and opponents' pass locks.
    game.rng.state ^= 0xDEAD_BEEF_CAFE_BABEu64;
    for other in Seat::ALL {
        if other != actor {
            game.pass_lock[other.index()] = !game.pass_lock[other.index()];
        }
    }

    assert_valid(&game);
    let after = CapturedDecision::from_decision(
        &game
            .next_player_decision()
            .expect("pending mid-game decision"),
    );
    assert_eq!(after, before);

    // TrainingHiddenView DOES reflect the hidden hands, wall order, and pass locks.
    let hidden = game.training_hidden_view();
    assert_eq!(hidden.hand(opp_a), &game.hands[opp_a.index()]);
    assert_eq!(hidden.hand(opp_b), &game.hands[opp_b.index()]);
    assert_eq!(hidden.wall_remaining_len(), game.wall_tail - game.wall_head);
    assert_eq!(
        hidden
            .wall_remaining_tiles()
            .map(Tile::index)
            .collect::<Vec<_>>(),
        game.wall[game.wall_head..game.wall_tail]
    );
    assert_eq!(hidden.pass_locks(), game.pass_lock);
}

#[test]
fn staged_simultaneous_exchange_and_missing_choices_never_leak() {
    let mut game = Game::new(17);

    // Submit seat 0 and seat 1 exchanges; seat 2 is now pending.
    for expected in [seat(0), seat(1)] {
        let decision = game.next_player_decision().expect("exchange decision");
        assert_eq!(decision.actor(), expected);
        assert_eq!(decision.stage(), DecisionStage::Exchange);
        assert_eq!(decision.own_exchange(), None);
        assert_eq!(decision.turn_context(), None);
        let action = match decision.legal_actions() {
            LegalActions::Exchange { eligible_suits } => {
                exchange_action(decision.own_hand(), eligible_suits)
            }
            LegalActions::Actions(_) => panic!("expected exchange"),
        };
        game.submit(expected, action).unwrap();
    }

    // Staged choices must not leak into seat 2's observation or TrainingHiddenView.
    let seat2_before = CapturedDecision::from_decision(
        &game
            .next_player_decision()
            .expect("seat 2 exchange decision"),
    );
    assert_eq!(seat2_before.actor, seat(2));
    assert_eq!(seat2_before.own_exchange, None);
    assert_eq!(game.training_hidden_view().completed_exchanges(), None);

    // Perturb seat 0's staged exchange choice (different valid ordering/triple) and verify seat 2 is unaffected.
    let mut alt_game = game.clone();
    if let Some(mut staged) = alt_game.exchange_choices[0] {
        staged.reverse();
        alt_game.exchange_choices[0] = Some(staged);
    }
    let seat2_after = CapturedDecision::from_decision(
        &alt_game
            .next_player_decision()
            .expect("seat 2 exchange decision"),
    );
    assert_eq!(seat2_after, seat2_before);

    // Finish remaining exchange choices to enter MissingSuit.
    for expected in [seat(2), seat(3)] {
        let (s, action) = decide(&mut game).expect("exchange decision");
        assert_eq!(s, expected);
        game.submit(s, action).unwrap();
    }

    let direction = game.exchange_direction;
    let all_exchanges = game
        .training_hidden_view()
        .completed_exchanges()
        .expect("completed exchanges recorded");
    for s in Seat::ALL {
        let view = game.observe_seat(s).expect("active missing stage");
        let own_exchange = view
            .own_exchange()
            .expect("own exchange visible after exchange");
        assert_eq!(own_exchange.given, all_exchanges[s.index()]);
        assert_eq!(
            own_exchange.received,
            all_exchanges[direction.donor(s).index()]
        );
        assert!(own_exchange.given.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(own_exchange
            .received
            .windows(2)
            .all(|pair| pair[0] <= pair[1]));
    }

    // Changing another seat's completed exchange that neither gave to nor received
    // from seat 2 does not affect seat 2's own_exchange.
    let unrelated = Seat::ALL
        .into_iter()
        .find(|&s| s != seat(2) && s != direction.donor(seat(2)))
        .expect("at least two seats are neither actor nor donor");
    let seat2_missing_before = CapturedDecision::from_decision(
        &game
            .next_player_decision()
            .expect("seat 0 missing decision"),
    );
    assert_eq!(seat2_missing_before.actor, seat(0));
    let mut perturbed = game.clone();
    let mut completed = perturbed.completed_exchanges.expect("completed exchanges");
    let unrelated_for_0 = Seat::ALL
        .into_iter()
        .find(|&s| s != seat(0) && s != direction.donor(seat(0)))
        .expect("unrelated seat");
    let _ = unrelated;
    completed[unrelated_for_0.index()] = [w(1), w(2), w(3)];
    perturbed.completed_exchanges = Some(completed);
    let seat0_missing_after = CapturedDecision::from_decision(
        &perturbed
            .next_player_decision()
            .expect("seat 0 missing decision"),
    );
    assert_eq!(seat0_missing_after, seat2_missing_before);

    // Submit seat 0 and seat 1 missing-suit choices; seat 2 must see all missing_suit == None.
    submit_specific(&mut game, seat(0), Action::ChooseMissing(Suit::Wan));
    submit_specific(&mut game, seat(1), Action::ChooseMissing(Suit::Tong));
    let seat2_missing = CapturedDecision::from_decision(
        &game
            .next_player_decision()
            .expect("seat 2 missing decision"),
    );
    assert_eq!(seat2_missing.actor, seat(2));
    for player in &seat2_missing.players {
        assert_eq!(player.missing_suit, None);
    }

    let mut alt_missing = game.clone();
    alt_missing.missing_choices[0] = Some(Suit::Tiao);
    alt_missing.missing_choices[1] = Some(Suit::Wan);
    let seat2_missing_alt = CapturedDecision::from_decision(
        &alt_missing
            .next_player_decision()
            .expect("seat 2 missing decision"),
    );
    assert_eq!(seat2_missing_alt, seat2_missing);
}

#[test]
fn staged_response_choices_and_discarder_draw_never_leak() {
    let mut game = blank_game();
    game.hands[0] = hand(&[
        w(5),
        w(7),
        w(8),
        w(1),
        w(2),
        w(3),
        t(1),
        t(2),
        t(3),
        t(4),
        t(5),
        t(6),
        t(8),
        t(9),
    ]);
    game.hands[1] = hand(&[
        w(5),
        w(5),
        w(6),
        w(7),
        w(8),
        w(9),
        w(2),
        t(5),
        t(6),
        t(7),
        t(8),
        t(9),
        t(9),
    ]);
    game.hands[2] = hand(&[
        w(1),
        w(1),
        w(3),
        w(4),
        t(1),
        t(2),
        t(3),
        t(4),
        t(5),
        t(6),
        t(7),
        t(8),
        t(9),
    ]);
    game.stage = Stage::Action {
        seat: S0,
        kind: ActionKind::AfterDraw(DrawKind::Normal),
    };
    game.last_draw_tile = Some(w(7));
    refresh_wall(&mut game);

    // While it is seat 0's turn after drawing 7W, only seat 0 sees drawn_tile = Some(7W).
    let s0_turn = game.next_player_decision().expect("seat 0 turn");
    assert_eq!(
        s0_turn.turn_context(),
        Some(TurnContext {
            kind: TurnKind::AfterNormalDraw,
            drawn_tile: Some(w(7)),
        })
    );
    for other in [seat(1), seat(2), seat(3)] {
        let other_view = game.observe_seat(other).expect("active game");
        assert_eq!(other_view.turn_context(), None);
    }

    // Seat 0 discards 5W (not 7W); game.last_draw_tile still holds Some(7W).
    submit_specific(&mut game, S0, Action::Discard(w(5)));
    assert_eq!(game.last_draw_tile, Some(w(7)));

    // Seat 1 responds: must NOT see seat 0's drawn tile 7W.
    let s1_resp = game.next_player_decision().expect("seat 1 response");
    assert_eq!(s1_resp.actor(), seat(1));
    assert_eq!(s1_resp.turn_context(), None);
    assert_eq!(
        s1_resp.response_context(),
        Some(ResponseContext {
            source: S0,
            tile: w(5),
            kind: ResponseKind::Discard,
        })
    );

    // Seat 1 chooses Peng (staged). Seat 2's observation must NOT leak seat 1's staged choice.
    submit_specific(&mut game, seat(1), Action::Peng);
    let s2_before =
        CapturedDecision::from_decision(&game.next_player_decision().expect("seat 2 response"));
    assert_eq!(s2_before.actor, seat(2));
    assert_eq!(s2_before.turn, None);
    assert_eq!(s2_before.discards[0].meld_claim, None);
    assert!(s2_before.players[1].melds.is_empty());

    let mut alt_resp = game.clone();
    if let Stage::Response(ref mut stage) = alt_resp.stage {
        stage.choices[1] = Some(Action::Pass);
    }
    alt_resp.pass_lock[1] = true;
    let s2_after =
        CapturedDecision::from_decision(&alt_resp.next_player_decision().expect("seat 2 response"));
    assert_eq!(s2_after, s2_before);

    // If seat 2 passes, seat 1's Peng applies and seat 1's AfterPeng turn has drawn_tile == None.
    submit_specific(&mut game, seat(2), Action::Pass);
    let s1_after_peng = game.next_player_decision().expect("seat 1 after peng");
    assert_eq!(s1_after_peng.actor(), seat(1));
    assert_eq!(
        s1_after_peng.turn_context(),
        Some(TurnContext {
            kind: TurnKind::AfterPeng,
            drawn_tile: None,
        })
    );
}

#[test]
fn opening_replacement_kong_discard_robbing_and_pass_lock_contexts_match_rules() {
    // 1. Opening turn context has drawn_tile == None.
    let mut opening = Game::new(3);
    complete_exchange(&mut opening);
    for s in Seat::ALL {
        submit_specific(&mut opening, s, Action::ChooseMissing(Suit::Tiao));
    }
    let opening_decision = opening.next_player_decision().expect("dealer opening turn");
    assert_eq!(opening_decision.actor(), Seat::DEALER);
    assert_eq!(
        opening_decision.turn_context(),
        Some(TurnContext {
            kind: TurnKind::Opening,
            drawn_tile: None,
        })
    );
    assert!(!opening_decision.own_pass_locked());

    // 2. Concealed kong -> replacement draw -> KongDiscard response.
    let mut kong_game = blank_game();
    kong_game.hands[0] = hand(&[
        w(1),
        w(1),
        w(1),
        w(1),
        w(2),
        w(3),
        w(4),
        w(5),
        w(6),
        w(7),
        w(8),
        w(9),
        t(1),
        t(2),
    ]);
    kong_game.hands[1] = hand(&[
        w(2),
        w(2),
        w(3),
        w(4),
        t(1),
        t(2),
        t(3),
        t(4),
        t(5),
        t(6),
        t(7),
        t(8),
        t(9),
    ]);
    kong_game.stage = Stage::Action {
        seat: S0,
        kind: ActionKind::AfterDraw(DrawKind::Normal),
    };
    refresh_wall(&mut kong_game);
    // Place a non-missing tile at the wall tail so the replacement draw does
    // not force a missing-suit discard and seat 0 can discard 2W.
    let non_missing_pos = (kong_game.wall_head..kong_game.wall_tail)
        .find(|&pos| Tile::from_index(kong_game.wall[pos]).unwrap().suit() != Suit::Tiao)
        .expect("non-missing tile in wall");
    let tail = kong_game.wall_tail - 1;
    kong_game.wall.swap(non_missing_pos, tail);

    let expected_replacement = Tile::from_index(kong_game.wall[tail]).unwrap();
    submit_specific(&mut kong_game, S0, Action::ConcealedKong(w(1)));
    let after_repl = kong_game
        .next_player_decision()
        .expect("seat 0 after replacement draw");
    assert_eq!(
        after_repl.turn_context(),
        Some(TurnContext {
            kind: TurnKind::AfterReplacementDraw,
            drawn_tile: Some(expected_replacement),
        })
    );

    // Discard 2W immediately after replacement draw -> seat 1 sees KongDiscard.
    submit_specific(&mut kong_game, S0, Action::Discard(w(2)));
    let kong_discard_resp = kong_game
        .next_player_decision()
        .expect("seat 1 kong-discard response");
    assert_eq!(kong_discard_resp.actor(), seat(1));
    assert_eq!(kong_discard_resp.stage(), DecisionStage::DiscardResponse);
    assert_eq!(
        kong_discard_resp.response_context(),
        Some(ResponseContext {
            source: S0,
            tile: w(2),
            kind: ResponseKind::KongDiscard,
        })
    );
    assert_eq!(
        kong_discard_resp.response(),
        Some(ResponseView {
            source: S0,
            tile: w(2),
            robbing_added_kong: false,
        })
    );
    assert_eq!(kong_discard_resp.turn_context(), None);

    // 3. Added kong robbery context.
    let mut rob_game = added_kong_setup();
    submit_specific(&mut rob_game, S0, Action::AddedKong(w(5)));
    let rob_resp = rob_game
        .next_player_decision()
        .expect("seat 1 robbing-kong response");
    assert_eq!(rob_resp.stage(), DecisionStage::AddedKongResponse);
    assert_eq!(
        rob_resp.response_context(),
        Some(ResponseContext {
            source: S0,
            tile: w(5),
            kind: ResponseKind::RobbingAddedKong,
        })
    );
    assert_eq!(
        rob_resp.response(),
        Some(ResponseView {
            source: S0,
            tile: w(5),
            robbing_added_kong: true,
        })
    );

    // 4. Own pass_lock arms on declining Hu and clears on next draw; other seats never see it.
    let mut pass_game = peng_and_hu_setup();
    submit_specific(&mut pass_game, S0, Action::Discard(w(5)));
    let first_resp = pass_game
        .next_player_decision()
        .expect("seat 1 initial response");
    assert!(!first_resp.own_pass_locked());
    submit_specific(&mut pass_game, seat(1), Action::Pass);

    let follow_up = pass_game
        .next_player_decision()
        .expect("seat 1 follow-up response");
    assert!(follow_up.own_pass_locked());
    for other in [seat(0), seat(2), seat(3)] {
        assert!(!pass_game
            .observe_seat(other)
            .expect("active game")
            .own_pass_locked());
    }

    // Passing the follow-up lets seat 1 draw normally, clearing own_pass_locked.
    submit_specific(&mut pass_game, seat(1), Action::Pass);
    let after_draw = pass_game
        .next_player_decision()
        .expect("seat 1 turn after draw");
    assert_eq!(after_draw.actor(), seat(1));
    assert!(!after_draw.own_pass_locked());
    assert!(matches!(
        after_draw.turn_context(),
        Some(TurnContext {
            kind: TurnKind::AfterNormalDraw,
            drawn_tile: Some(_),
        })
    ));

    // Terminal game returns None from observe_seat.
    while let Some((seat, action)) = decide(&mut pass_game) {
        pass_game.submit(seat, action).unwrap();
    }
    for s in Seat::ALL {
        assert_eq!(pass_game.observe_seat(s), None);
    }
}
