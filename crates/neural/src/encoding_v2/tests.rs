//! Unit tests for Encoding v2 integer ID domains, padding constructors, and
//! internal edge cases.

use super::*;
use sichuan_mahjong_sim::{Action, Suit, Tile};

#[test]
fn categorical_ids_match_the_frozen_v2_order() {
    macro_rules! check {
        ($code:ident: $($value:ident),+ $(,)?) => {{
            let codes = [$($code::$value),+];
            assert_eq!($code::VOCAB_SIZE, codes.len());
            for (id, code) in codes.into_iter().enumerate() {
                assert_eq!(code.id(), id as u8);
                assert_eq!($code::from_id(id as u8), Some(code));
            }
            assert_eq!($code::from_id(codes.len() as u8), None);
        }};
    }
    check!(BoolCode: KnownFalse, KnownTrue, NotApplicable, Unknown, Padding);
    check!(SuitCode: Wan, Tong, Tiao, NotApplicable, Unknown, Padding);
    check!(RelativeSeatCode: SelfSeat, NextClockwise, Opposite, PreviousClockwise, NotApplicable, Unknown, Padding);
    check!(ExchangeDirectionCode: Clockwise, CounterClockwise, Opposite, NotApplicable, Unknown, Padding);
    check!(StageCode: Exchange, MissingSuit, Turn, DiscardResponse, AddedKongResponse, Padding);
    check!(TurnKindCode: Opening, AfterNormalDraw, AfterReplacementDraw, AfterPeng, NotApplicable, Unknown, Padding);
    check!(ResponseKindCode: Discard, KongDiscard, RobbingAddedKong, UnclassifiedDiscard, NotApplicable, Unknown, Padding);
    check!(MeldKindCode: Peng, OpenKong, AddedKong, ConcealedKong, NotApplicable, Unknown, Padding);
    check!(WinMethodCode: Discard, SelfDraw, AfterKong, KongDiscard, RobbingKong, NotApplicable, Unknown, Padding);
    check!(HistoryEventKindCode: ExchangeCompleted, MissingSuitsDeclared, Draw, Discard, AddedKongProposed, MeldDeclared, Win, Unknown, Padding);
    check!(ActionKindCode: Exchange, ChooseMissing, Discard, Peng, OpenKong, ConcealedKong, AddedKong, Hu, Pass, Padding);
    check!(HistoryAvailability: Unavailable, Present);
    check!(ExchangeMemoryStatus: NotApplicable, Unknown, Known, Padding);
}

#[test]
fn numeric_sentinels_are_not_domain_values() {
    for raw in 0..TileCode::VOCAB_SIZE as u8 {
        let code = TileCode::from_id(raw).unwrap();
        assert_eq!(code.id(), raw);
        assert_eq!(code.as_tile(), Tile::from_index(raw));
    }
    assert_eq!(TileCode::from_id(30), None);
    assert_eq!(FanCode::from_id(9), None);
    assert_eq!(ExchangeTileCountCode::from_id(7), None);
    for tile in Tile::ALL {
        assert_eq!(TileCode::from_tile(tile).as_tile(), Some(tile));
    }
    for code in [
        TileCode::NOT_APPLICABLE,
        TileCode::UNKNOWN,
        TileCode::PADDING,
    ] {
        assert_eq!(code.as_tile(), None);
    }
    assert_eq!(FanCode::from_capped_fan(5).as_fan(), Some(5));
    assert_eq!(FanCode::from_capped_fan(6), FanCode::UNKNOWN);
    assert_eq!(FanCode::NOT_APPLICABLE.as_fan(), None);
    assert_eq!(ExchangeTileCountCode::from_count(3).as_count(), Some(3));
    assert_eq!(
        ExchangeTileCountCode::from_count(4),
        ExchangeTileCountCode::UNKNOWN
    );
    assert_eq!(ExchangeTileCountCode::NOT_APPLICABLE.as_count(), None);
}

#[test]
fn canonical_padding_constructors_use_padding_sentinels_everywhere() {
    let meld = MeldSlotV2::padding();
    assert!(meld.is_padding());
    assert_eq!(meld.kind, MeldKindCode::Padding);
    assert_eq!(meld.tile, TileCode::PADDING);
    assert_eq!(meld.source, RelativeSeatCode::Padding);

    let event = HistoryEventV2::padding();
    assert!(event.is_padding());
    assert_eq!(event.kind, HistoryEventKindCode::Padding);
    assert_eq!(event.actor_seat, RelativeSeatCode::Padding);
    assert_eq!(event.target_seat, RelativeSeatCode::Padding);
    assert_eq!(event.tile, TileCode::PADDING);
    assert_eq!(event.is_replacement_draw, BoolCode::Padding);
    assert_eq!(event.after_kong, BoolCode::Padding);
    assert_eq!(event.meld_kind, MeldKindCode::Padding);
    assert_eq!(event.win_method, WinMethodCode::Padding);
    assert_eq!(event.win_fan, FanCode::PADDING);
    assert_eq!(event.exchange_direction, ExchangeDirectionCode::Padding);
    assert_eq!(event.exchange_given, [TileCode::PADDING; 3]);
    assert_eq!(event.exchange_received, [TileCode::PADDING; 3]);
    assert_eq!(event.missing_suits, [SuitCode::Padding; PLAYER_TOKEN_COUNT]);

    let cand = CandidateFeaturesV2::padding();
    assert!(cand.is_padding());
    assert_eq!(cand.kind, ActionKindCode::Padding);
    assert_eq!(cand.tiles, [TileCode::PADDING; MAX_ACTION_TILES]);
    assert_eq!(cand.tile_count, 0);
    assert_eq!(cand.suit, SuitCode::Padding);
}

#[test]
fn candidate_features_canonicalize_all_nine_action_kinds() {
    let t1 = Tile::from_suit_rank(Suit::Wan, 1).unwrap();
    let t5 = Tile::from_suit_rank(Suit::Wan, 5).unwrap();
    let t9 = Tile::from_suit_rank(Suit::Wan, 9).unwrap();

    // Unsorted exchange triple is canonicalized into ascending tile order.
    let ex = CandidateFeaturesV2::from_action(Action::Exchange([t9, t1, t5]));
    assert_eq!(ex.kind, ActionKindCode::Exchange);
    assert_eq!(ex.tile_count, 3);
    assert_eq!(
        ex.tiles,
        [
            TileCode::from_tile(t1),
            TileCode::from_tile(t5),
            TileCode::from_tile(t9)
        ]
    );
    assert_eq!(ex.suit, SuitCode::NotApplicable);

    let miss = CandidateFeaturesV2::from_action(Action::ChooseMissing(Suit::Tiao));
    assert_eq!(miss.kind, ActionKindCode::ChooseMissing);
    assert_eq!(miss.tile_count, 0);
    assert_eq!(miss.tiles, [TileCode::NOT_APPLICABLE; 3]);
    assert_eq!(miss.suit, SuitCode::Tiao);

    for (action, expected_kind) in [
        (Action::Discard(t5), ActionKindCode::Discard),
        (Action::ConcealedKong(t5), ActionKindCode::ConcealedKong),
        (Action::AddedKong(t5), ActionKindCode::AddedKong),
    ] {
        let feat = CandidateFeaturesV2::from_action(action);
        assert_eq!(feat.kind, expected_kind);
        assert_eq!(feat.tile_count, 1);
        assert_eq!(
            feat.tiles,
            [
                TileCode::from_tile(t5),
                TileCode::NOT_APPLICABLE,
                TileCode::NOT_APPLICABLE,
            ]
        );
        assert_eq!(feat.suit, SuitCode::NotApplicable);
    }

    for (action, expected_kind) in [
        (Action::Peng, ActionKindCode::Peng),
        (Action::OpenKong, ActionKindCode::OpenKong),
        (Action::Hu, ActionKindCode::Hu),
        (Action::Pass, ActionKindCode::Pass),
    ] {
        let feat = CandidateFeaturesV2::from_action(action);
        assert_eq!(feat.kind, expected_kind);
        assert_eq!(feat.tile_count, 0);
        assert_eq!(feat.tiles, [TileCode::NOT_APPLICABLE; 3]);
        assert_eq!(feat.suit, SuitCode::NotApplicable);
    }
}
