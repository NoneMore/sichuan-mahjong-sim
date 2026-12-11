//! Frozen v1 stage IDs, action kind IDs, and semantic wire action encoding.

use sichuan_mahjong_sim::{Action, DecisionStage};

use crate::encoding::{action_kind_code, stage_code};

/// Stage numeric ID in encoding version 1.
pub fn stage_id(stage: DecisionStage) -> u8 {
    stage_code(stage)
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

#[cfg(test)]
mod tests {
    use super::*;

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
        }
    }
}
