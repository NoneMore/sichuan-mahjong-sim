//! Frozen v1 stage IDs, action kind IDs, and semantic wire action encoding.

use sichuan_mahjong_sim::{Action, DecisionStage, Suit, Tile};

use crate::encoding::{action_kind_code, stage_code, stage_from_code};

/// Stage numeric ID in encoding version 1.
pub fn stage_id(stage: DecisionStage) -> u8 {
    stage_code(stage)
}

/// Reverses [`stage_id`].
pub fn stage_from_id(id: u8) -> Option<DecisionStage> {
    stage_from_code(id)
}

/// Action kind numeric ID in encoding version 1.
pub fn action_kind_id(action: &Action) -> u8 {
    action_kind_code(action)
}

/// Stable action kind name in kind-ID order.
pub const ACTION_KIND_NAMES: [&str; 9] = [
    "exchange",
    "choose_missing",
    "discard",
    "peng",
    "open_kong",
    "concealed_kong",
    "added_kong",
    "hu",
    "pass",
];

/// Wire form `[kind_id, ...parameters]` with v1 parameter IDs.
pub fn encode_action(action: Action) -> Vec<u8> {
    let kind = action_kind_code(&action);
    match action {
        Action::Exchange(tiles) => {
            let mut tiles = tiles.map(|tile| tile.index());
            tiles.sort_unstable();
            vec![kind, tiles[0], tiles[1], tiles[2]]
        }
        Action::ChooseMissing(suit) => vec![kind, suit.index() as u8],
        Action::Discard(tile) | Action::ConcealedKong(tile) | Action::AddedKong(tile) => {
            vec![kind, tile.index()]
        }
        Action::Peng | Action::OpenKong | Action::Hu | Action::Pass => vec![kind],
    }
}

/// Decodes and canonicalizes a wire action.
pub fn decode_action(wire: &[u8]) -> Result<Action, String> {
    let (&kind, parameters) = wire
        .split_first()
        .ok_or_else(|| "empty action array".to_owned())?;
    match kind {
        0 => {
            if parameters.len() != 3 {
                return Err(format!(
                    "Exchange requires three tile parameters, got {}",
                    parameters.len()
                ));
            }
            let mut tiles = [Tile::ALL[0]; 3];
            for (slot, &value) in tiles.iter_mut().zip(parameters) {
                *slot = decode_tile(value)?;
            }
            if !(tiles[0] <= tiles[1] && tiles[1] <= tiles[2]) {
                return Err("Exchange tiles are not sorted in canonical order".to_owned());
            }
            if !(tiles[0].suit() == tiles[1].suit() && tiles[1].suit() == tiles[2].suit()) {
                return Err("Exchange tiles do not share one suit".to_owned());
            }
            Ok(Action::Exchange(tiles))
        }
        1 => {
            expect_parameters(kind, parameters, 1)?;
            let suit = Suit::from_index(usize::from(parameters[0]))
                .ok_or_else(|| format!("suit id {} outside 0..2", parameters[0]))?;
            Ok(Action::ChooseMissing(suit))
        }
        2 | 5 | 6 => {
            expect_parameters(kind, parameters, 1)?;
            let tile = decode_tile(parameters[0])?;
            Ok(match kind {
                2 => Action::Discard(tile),
                5 => Action::ConcealedKong(tile),
                _ => Action::AddedKong(tile),
            })
        }
        3 => no_parameters(kind, parameters, Action::Peng),
        4 => no_parameters(kind, parameters, Action::OpenKong),
        7 => no_parameters(kind, parameters, Action::Hu),
        8 => no_parameters(kind, parameters, Action::Pass),
        _ => Err(format!("unknown action kind id {kind}")),
    }
}

fn expect_parameters(kind: u8, parameters: &[u8], expected: usize) -> Result<(), String> {
    if parameters.len() != expected {
        return Err(format!(
            "action kind {kind} requires {expected} parameter(s), got {}",
            parameters.len()
        ));
    }
    Ok(())
}

fn no_parameters(kind: u8, parameters: &[u8], action: Action) -> Result<Action, String> {
    expect_parameters(kind, parameters, 0)?;
    Ok(action)
}

fn decode_tile(value: u8) -> Result<Tile, String> {
    Tile::from_index(value).ok_or_else(|| format!("tile id {value} outside 0..26"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sichuan_mahjong_sim::{FirstLegalPolicy, Game, Policy};

    #[test]
    fn action_wire_round_trips_and_kind_slots_match_ids() {
        let mut policy = FirstLegalPolicy::new();
        let mut seen_kinds = [false; 9];
        for seed in 0..50u64 {
            let mut game = Game::new(seed);
            let mut decisions = 0;
            loop {
                if game.result().is_some() {
                    break;
                }
                let Some(decision) = game.next_decision() else {
                    break;
                };
                let encoded = crate::encoding::encode(&decision);
                let stage_slot = usize::from(stage_id(decision.observation.stage));
                assert_eq!(encoded.state.context.stage[stage_slot], 1.0);
                for candidate in &encoded.candidates {
                    let wire = encode_action(candidate.action);
                    assert_eq!(decode_action(&wire), Ok(candidate.action));
                    let kind = usize::from(action_kind_id(&candidate.action));
                    seen_kinds[kind] = true;
                    assert_eq!(candidate.features.kind[kind], 1.0);
                }
                let action = policy.choose(&decision);
                let target = encoded
                    .target_index(&action)
                    .expect("baseline action is a candidate");
                let seat = decision.seat;
                game.submit(seat, encoded.candidates[target].action)
                    .expect("candidate accepted");
                decisions += 1;
                assert!(decisions < 10_000);
            }
            assert!(decisions > 0);
        }
        assert_eq!(seen_kinds, [true; 9], "expected every v1 action kind");
    }

    #[test]
    fn wire_validation_rejects_malformed_actions() {
        assert_eq!(decode_action(&[]), Err("empty action array".to_owned()));
        assert!(decode_action(&[9]).is_err());
        assert!(decode_action(&[2]).is_err());
        assert!(decode_action(&[2, 27]).is_err());
        assert!(decode_action(&[1, 3]).is_err());
        assert!(decode_action(&[0, 3, 2, 1]).is_err());
        assert!(decode_action(&[0, 0, 0, 9]).is_err());
    }

    #[test]
    fn stage_ids_are_frozen_v1() {
        let stages = [
            (DecisionStage::Exchange, 0),
            (DecisionStage::MissingSuit, 1),
            (DecisionStage::Turn, 2),
            (DecisionStage::DiscardResponse, 3),
            (DecisionStage::AddedKongResponse, 4),
        ];
        for (stage, id) in stages {
            assert_eq!(stage_id(stage), id);
            assert_eq!(stage_from_id(id), Some(stage));
        }
        assert_eq!(stage_from_id(5), None);
    }
}
