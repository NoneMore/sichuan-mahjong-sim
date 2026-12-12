//! Compatibility and decoupling contract tests for Encoding v1 over the
//! player-visible [`DecisionObservation`] interface.

use sichuan_mahjong_neural::encoding::{encode, encode_decision, sole_action, sole_action_for};
use sichuan_mahjong_sim::{
    Action, DecisionObservation, DecisionStage, DiscardInfo, ExchangeDirection, Game, Hand,
    HeuristicPolicy, LegalActions, Meld, OwnExchange, PlayerObservation, PlayerView, Policy,
    PublicEvent, ResponseContext, ResponseKind, Seat, Suit, Tile, TurnContext, TurnKind,
    PLAYER_COUNT,
};

/// Seed whose aggressive claim/kong script reaches every stage, including
/// `AddedKongResponse`.
const ALL_STAGES_SEED: u64 = 61;

fn tile(suit: Suit, rank: u8) -> Tile {
    Tile::from_suit_rank(suit, rank).expect("valid tile")
}

struct MockClientDecision {
    actor: Seat,
    own_hand: Hand,
    concealed: [usize; PLAYER_COUNT],
    melds: [Vec<Meld>; PLAYER_COUNT],
    missing: [Option<Suit>; PLAYER_COUNT],
    scores: [i32; PLAYER_COUNT],
    won: [bool; PLAYER_COUNT],
    discards: Vec<DiscardInfo>,
    direction: ExchangeDirection,
    wall_count: usize,
    stage: DecisionStage,
    response: Option<ResponseContext>,
    turn: Option<TurnContext>,
    own_pass_locked: bool,
    own_exchange: Option<OwnExchange>,
    events: Option<Vec<PublicEvent>>,
    legal_exchange: Option<[bool; 3]>,
    legal_actions: Vec<Action>,
}

impl MockClientDecision {
    fn snapshot_from(decision: &dyn DecisionObservation) -> Self {
        let mut concealed = [0; PLAYER_COUNT];
        let mut melds: [Vec<Meld>; PLAYER_COUNT] = std::array::from_fn(|_| Vec::new());
        let mut missing = [None; PLAYER_COUNT];
        let mut scores = [0; PLAYER_COUNT];
        let mut won = [false; PLAYER_COUNT];
        for seat in Seat::ALL {
            let idx = seat.index();
            let view = decision.player(seat);
            concealed[idx] = view.concealed_count;
            melds[idx] = view.melds.to_vec();
            missing[idx] = view.missing_suit;
            scores[idx] = view.score;
            won[idx] = view.has_won;
        }
        let (legal_exchange, legal_actions) = match decision.legal_actions() {
            LegalActions::Exchange { eligible_suits } => (Some(eligible_suits), Vec::new()),
            LegalActions::Actions(actions) => (None, actions.to_vec()),
        };
        Self {
            actor: decision.actor(),
            own_hand: *decision.own_hand(),
            concealed,
            melds,
            missing,
            scores,
            won,
            discards: decision.discards().to_vec(),
            direction: decision.exchange_direction(),
            wall_count: decision.wall_count(),
            stage: decision.stage(),
            response: decision.response_context(),
            turn: decision.turn_context(),
            own_pass_locked: decision.own_pass_locked(),
            own_exchange: decision.own_exchange(),
            events: decision.public_events().map(|slice| slice.to_vec()),
            legal_exchange,
            legal_actions,
        }
    }
}

impl PlayerObservation for MockClientDecision {
    fn actor(&self) -> Seat {
        self.actor
    }

    fn own_hand(&self) -> &Hand {
        &self.own_hand
    }

    fn player(&self, seat: Seat) -> PlayerView<'_> {
        let idx = seat.index();
        PlayerView {
            seat,
            concealed_count: self.concealed[idx],
            melds: &self.melds[idx],
            missing_suit: self.missing[idx],
            score: self.scores[idx],
            has_won: self.won[idx],
        }
    }

    fn discards(&self) -> &[DiscardInfo] {
        &self.discards
    }

    fn exchange_direction(&self) -> ExchangeDirection {
        self.direction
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
        self.events.as_deref()
    }
}

impl DecisionObservation for MockClientDecision {
    fn legal_actions(&self) -> LegalActions<'_> {
        match self.legal_exchange {
            Some(eligible_suits) => LegalActions::Exchange { eligible_suits },
            None => LegalActions::Actions(&self.legal_actions),
        }
    }
}

fn script_choice(decision: &dyn DecisionObservation) -> Action {
    match decision.legal_actions() {
        LegalActions::Exchange { eligible_suits } => {
            let suit = Suit::ALL
                .into_iter()
                .find(|suit| {
                    eligible_suits[suit.index()] && decision.own_hand().suit_count(*suit) >= 3
                })
                .expect("exchange triple exists");
            let mut tiles = decision
                .own_hand()
                .tiles()
                .filter(|tile| tile.suit() == suit);
            Action::Exchange([
                tiles.next().unwrap(),
                tiles.next().unwrap(),
                tiles.next().unwrap(),
            ])
        }
        LegalActions::Actions(actions) => {
            if let Some(&hu) = actions.iter().find(|action| matches!(action, Action::Hu)) {
                return hu;
            }
            if decision.stage() == DecisionStage::Turn {
                if let Some(&added) = actions
                    .iter()
                    .find(|action| matches!(action, Action::AddedKong(_)))
                {
                    return added;
                }
                if let Some(&concealed) = actions
                    .iter()
                    .find(|action| matches!(action, Action::ConcealedKong(_)))
                {
                    return concealed;
                }
            } else if decision.stage() == DecisionStage::DiscardResponse {
                if let Some(&peng) = actions.iter().find(|action| matches!(action, Action::Peng)) {
                    return peng;
                }
                if let Some(&kong) = actions
                    .iter()
                    .find(|action| matches!(action, Action::OpenKong))
                {
                    return kong;
                }
            }
            actions.first().copied().unwrap_or(Action::Pass)
        }
    }
}

#[test]
fn encode_decision_and_external_client_match_v1_encode_across_all_stages() {
    let mut saw_stages = [false; 5];

    for seed in [0u64, 1, 2, 7, ALL_STAGES_SEED] {
        let mut game = Game::new(seed);
        let mut teacher = HeuristicPolicy::new();

        while let Some(player_decision) = game.next_player_decision() {
            saw_stages[match player_decision.stage() {
                DecisionStage::Exchange => 0,
                DecisionStage::MissingSuit => 1,
                DecisionStage::Turn => 2,
                DecisionStage::DiscardResponse => 3,
                DecisionStage::AddedKongResponse => 4,
            }] = true;

            let v1_decision = player_decision.as_v1_decision();
            let encoded_v1 = encode(&v1_decision);
            let encoded_contract = encode_decision(&player_decision);
            let dyn_ref: &dyn DecisionObservation = &player_decision;
            let encoded_dyn = encode_decision(dyn_ref);

            assert_eq!(encoded_contract, encoded_v1);
            assert_eq!(encoded_dyn, encoded_v1);
            assert_eq!(sole_action_for(&player_decision), sole_action(&v1_decision));

            // An independent client adapter without Game encodes identically.
            let client = MockClientDecision::snapshot_from(&player_decision);
            assert_eq!(encode_decision(&client), encoded_v1);
            assert_eq!(sole_action_for(&client), sole_action(&v1_decision));

            let seat = player_decision.actor();
            let action = if seed == ALL_STAGES_SEED {
                script_choice(&player_decision)
            } else {
                teacher.choose(&v1_decision)
            };
            game.submit(seat, action).expect("legal action");
        }
    }

    assert_eq!(saw_stages, [true; 5], "must cover every decision stage");
}

#[test]
fn v2_extension_fields_do_not_change_frozen_v1_encoding() {
    let hand = Hand::from_tiles(&[
        tile(Suit::Wan, 1),
        tile(Suit::Wan, 2),
        tile(Suit::Wan, 3),
        tile(Suit::Tong, 5),
        tile(Suit::Tong, 5),
    ])
    .expect("valid hand");

    let base = MockClientDecision {
        actor: Seat::new(2).expect("seat 2"),
        own_hand: hand,
        concealed: [13, 10, 5, 13],
        melds: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        missing: [
            Some(Suit::Tiao),
            Some(Suit::Tiao),
            Some(Suit::Tiao),
            Some(Suit::Tiao),
        ],
        scores: [0, 0, 0, 0],
        won: [false; PLAYER_COUNT],
        discards: vec![DiscardInfo::new(Seat::DEALER, tile(Suit::Tong, 5))],
        direction: ExchangeDirection::Opposite,
        wall_count: 30,
        stage: DecisionStage::DiscardResponse,
        response: Some(ResponseContext {
            source: Seat::DEALER,
            tile: tile(Suit::Tong, 5),
            kind: ResponseKind::Discard,
        }),
        turn: None,
        own_pass_locked: false,
        own_exchange: None,
        events: None,
        legal_exchange: None,
        legal_actions: vec![Action::Peng, Action::Pass],
    };

    let enriched = MockClientDecision {
        response: Some(ResponseContext {
            source: Seat::DEALER,
            tile: tile(Suit::Tong, 5),
            kind: ResponseKind::KongDiscard,
        }),
        turn: Some(TurnContext {
            kind: TurnKind::AfterReplacementDraw,
            drawn_tile: Some(tile(Suit::Wan, 1)),
        }),
        own_pass_locked: true,
        own_exchange: Some(OwnExchange {
            given: [
                tile(Suit::Tiao, 1),
                tile(Suit::Tiao, 2),
                tile(Suit::Tiao, 3),
            ],
            received: [tile(Suit::Wan, 1), tile(Suit::Wan, 2), tile(Suit::Wan, 3)],
        }),
        events: Some(vec![
            PublicEvent::ExchangeCompleted {
                direction: ExchangeDirection::Opposite,
            },
            PublicEvent::Discard {
                seat: Seat::DEALER,
                tile: tile(Suit::Tong, 5),
                after_kong: true,
            },
        ]),
        ..MockClientDecision::snapshot_from(&base)
    };

    assert_eq!(encode_decision(&base), encode_decision(&enriched));
    assert_eq!(encode(&base.to_v1_decision()), encode_decision(&enriched));
}
