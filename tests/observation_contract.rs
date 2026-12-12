//! Public and privileged views of the same live hand.

use sichuan_mahjong_sim::{
    Action, DecisionObservation, DecisionStage, FirstLegalPolicy, Game, LegalActions,
    PlayerObservation, Policy, Seat, TurnContext, TurnKind,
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
fn only_the_drawing_seat_sees_the_wall_head_and_only_on_its_turn() {
    let mut game = Game::new(7);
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
    for seat in Seat::ALL {
        let view: &dyn PlayerObservation = &game.observe_seat(seat).unwrap();
        assert_eq!(view.turn_context(), (seat == actor).then_some(draw));
    }
    let player = game.next_player_decision().unwrap();
    assert_eq!(player.actor(), actor);
    assert_eq!(player.turn_context(), Some(draw));
    assert!(player.own_hand().contains(expected));
    let action = discard(player.legal_actions());
    game.submit(actor, action).unwrap();
    assert_eq!(game.observe_seat(actor).unwrap().turn_context(), None);
}
