//! Public and privileged views of the same live hand.

use sichuan_mahjong_sim::{
    Action, DecisionObservation, DecisionStage, FirstLegalPolicy, Game, LegalActions, OwnDraw,
    PlayerObservation, Policy, PublicEvent, Seat, TurnContext, TurnKind,
};

fn discard(legal: LegalActions<'_>) -> Action {
    let LegalActions::Actions(actions) = legal else {
        panic!("expected turn actions")
    };
    *actions
        .iter()
        .find(|a| matches!(a, Action::Discard(_)))
        .unwrap()
}

#[test]
fn draw_identity_stays_private_and_outlives_the_turn() {
    let mut game = Game::with_history(7);
    let initial = game.next_player_decision().unwrap();
    assert_eq!(initial.own_pass_locked(), Some(false));
    assert_eq!(initial.own_draws(), Some([].as_slice()));
    let legacy = initial.as_v1_decision();
    assert_eq!(legacy.own_pass_locked(), None);
    assert_eq!(legacy.own_draws(), None);
    let expected = game
        .training_hidden_view()
        .wall_remaining_tiles()
        .next()
        .unwrap();
    let mut policy = FirstLegalPolicy;

    // Discard on the opening turn and decline every claim to force a normal draw.
    loop {
        let player = game.next_player_decision().unwrap();
        let seat = player.actor();
        let action = match player.stage() {
            DecisionStage::Exchange | DecisionStage::MissingSuit => {
                policy.choose(&player.to_v1_decision())
            }
            DecisionStage::Turn if seat == Seat::DEALER => discard(player.legal_actions()),
            DecisionStage::DiscardResponse => Action::Pass,
            DecisionStage::Turn => break,
            DecisionStage::AddedKongResponse => unreachable!(),
        };
        game.submit(seat, action).unwrap();
    }

    let actor = Seat::DEALER.next_clockwise();
    let draw = TurnContext {
        kind: TurnKind::AfterNormalDraw,
        drawn_tile: Some(expected),
    };
    let player = game.next_player_decision().unwrap();
    assert_eq!(player.actor(), actor);
    assert_eq!(player.turn_context(), Some(draw));
    assert!(player.own_hand().contains(expected));
    let action = discard(player.legal_actions());
    let own = [OwnDraw {
        event_index: player.public_events().unwrap().len() - 1,
        tile: expected,
    }];
    assert_eq!(player.own_draws().unwrap(), own);
    for seat in Seat::ALL {
        let view: &dyn PlayerObservation = &game.observe_seat(seat).unwrap();
        assert_eq!(view.turn_context(), (seat == actor).then_some(draw));
        assert_eq!(
            view.public_events().unwrap()[own[0].event_index],
            PublicEvent::Draw {
                seat: actor,
                replacement: false
            }
        );
        assert_eq!(
            view.own_draws().unwrap(),
            if seat == actor { own.as_slice() } else { &[] }
        );
    }

    game.submit(actor, action).unwrap();
    let later = game.observe_seat(actor).unwrap();
    assert_eq!(later.turn_context(), None);
    assert_eq!(later.own_draws().unwrap(), own);
}
