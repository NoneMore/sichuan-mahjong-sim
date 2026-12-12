//! Unit tests for Encoding v2 integer ID domains, padding constructors, and
//! internal edge cases.

use super::*;
use sichuan_mahjong_sim::{Action, Suit, Tile};

#[test]
fn all_discrete_code_vocabularies_round_trip_and_reject_out_of_range() {
    for raw in 0..BoolCode::VOCAB_SIZE as u8 {
        let code = BoolCode::from_id(raw).expect("valid BoolCode id");
        assert_eq!(code.id(), raw);
    }
    assert_eq!(BoolCode::from_id(BoolCode::VOCAB_SIZE as u8), None);
    assert_ne!(BoolCode::KnownFalse.id(), BoolCode::NotApplicable.id());
    assert_ne!(BoolCode::KnownFalse.id(), BoolCode::Unknown.id());
    assert_ne!(BoolCode::KnownFalse.id(), BoolCode::Padding.id());
    assert_ne!(BoolCode::NotApplicable.id(), BoolCode::Unknown.id());
    assert_ne!(BoolCode::NotApplicable.id(), BoolCode::Padding.id());
    assert_ne!(BoolCode::Unknown.id(), BoolCode::Padding.id());

    for raw in 0..TileCode::VOCAB_SIZE as u8 {
        let code = TileCode::from_id(raw).expect("valid TileCode id");
        assert_eq!(code.id(), raw);
        assert_eq!(code.as_tile().is_some(), raw < 27);
    }
    assert_eq!(TileCode::from_id(TileCode::VOCAB_SIZE as u8), None);
    assert_eq!(TileCode::NOT_APPLICABLE.as_tile(), None);
    assert_eq!(TileCode::UNKNOWN.as_tile(), None);
    assert_eq!(TileCode::PADDING.as_tile(), None);
    assert!(TileCode::PADDING.is_padding());
    assert!(!TileCode::UNKNOWN.is_padding());
    assert!(!TileCode::NOT_APPLICABLE.is_padding());

    for raw in 0..SuitCode::VOCAB_SIZE as u8 {
        assert_eq!(SuitCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(SuitCode::from_id(SuitCode::VOCAB_SIZE as u8), None);

    for raw in 0..RelativeSeatCode::VOCAB_SIZE as u8 {
        assert_eq!(RelativeSeatCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        RelativeSeatCode::from_id(RelativeSeatCode::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..ExchangeDirectionCode::VOCAB_SIZE as u8 {
        assert_eq!(ExchangeDirectionCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        ExchangeDirectionCode::from_id(ExchangeDirectionCode::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..StageCode::VOCAB_SIZE as u8 {
        assert_eq!(StageCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(StageCode::from_id(StageCode::VOCAB_SIZE as u8), None);

    for raw in 0..TurnKindCode::VOCAB_SIZE as u8 {
        assert_eq!(TurnKindCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(TurnKindCode::from_id(TurnKindCode::VOCAB_SIZE as u8), None);

    for raw in 0..ResponseKindCode::VOCAB_SIZE as u8 {
        assert_eq!(ResponseKindCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        ResponseKindCode::from_id(ResponseKindCode::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..MeldKindCode::VOCAB_SIZE as u8 {
        assert_eq!(MeldKindCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(MeldKindCode::from_id(MeldKindCode::VOCAB_SIZE as u8), None);

    for raw in 0..WinMethodCode::VOCAB_SIZE as u8 {
        assert_eq!(WinMethodCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        WinMethodCode::from_id(WinMethodCode::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..HistoryEventKindCode::VOCAB_SIZE as u8 {
        assert_eq!(HistoryEventKindCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        HistoryEventKindCode::from_id(HistoryEventKindCode::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..ActionKindCode::VOCAB_SIZE as u8 {
        assert_eq!(ActionKindCode::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        ActionKindCode::from_id(ActionKindCode::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..FanCode::VOCAB_SIZE as u8 {
        let code = FanCode::from_id(raw).unwrap();
        assert_eq!(code.id(), raw);
        assert_eq!(code.as_fan().is_some(), raw <= FanCode::MAX_FAN);
    }
    assert_eq!(FanCode::from_id(FanCode::VOCAB_SIZE as u8), None);
    assert_eq!(FanCode::from_capped_fan(99), FanCode::UNKNOWN);

    for raw in 0..ExchangeTileCountCode::VOCAB_SIZE as u8 {
        let code = ExchangeTileCountCode::from_id(raw).unwrap();
        assert_eq!(code.id(), raw);
        assert_eq!(code.as_count().is_some(), raw <= 3);
    }
    assert_eq!(
        ExchangeTileCountCode::from_id(ExchangeTileCountCode::VOCAB_SIZE as u8),
        None
    );
    assert_eq!(
        ExchangeTileCountCode::from_count(4),
        ExchangeTileCountCode::UNKNOWN
    );

    for raw in 0..HistoryAvailability::VOCAB_SIZE as u8 {
        assert_eq!(HistoryAvailability::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        HistoryAvailability::from_id(HistoryAvailability::VOCAB_SIZE as u8),
        None
    );

    for raw in 0..ExchangeMemoryStatus::VOCAB_SIZE as u8 {
        assert_eq!(ExchangeMemoryStatus::from_id(raw).unwrap().id(), raw);
    }
    assert_eq!(
        ExchangeMemoryStatus::from_id(ExchangeMemoryStatus::VOCAB_SIZE as u8),
        None
    );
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
