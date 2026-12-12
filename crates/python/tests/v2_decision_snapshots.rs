//! End-to-end Encoding v2 decision snapshot fixture shared by Rust and Python.
//!
//! Replays the deterministic aggressive claim/kong script on
//! `Game::with_history(61)` via `next_player_decision()`, covering all five
//! decision stages (`Exchange`, `MissingSuit`, `Turn`, `DiscardResponse`,
//! `AddedKongResponse`), empty opening history, forced single-candidate turns,
//! and post-winner progression.
//!
//! Every step records SHA-256 digests over the raw little-endian packed bytes
//! of every v2 array, and representative steps covering every stage plus
//! opening/post-winner/forced decisions record full exact byte payloads so
//! the standalone policy tests can train on real inputs without the extension.
//!
//! Regenerate deliberately with:
//! `UPDATE_V2_TRACE_FIXTURE=1 cargo test --manifest-path crates/python/Cargo.toml --test v2_decision_snapshots`

mod support;

use std::fmt::Write as _;

use serde_json::json;
use sichuan_mahjong_neural::encoding_v2::{
    encode_decision, PackedDecisionV2, CANDIDATE_FEATURE_WIDTH, ENCODING_V2_VERSION,
    GLOBAL_FEATURE_WIDTH, HISTORY_FEATURE_WIDTH, PLAYER_FEATURE_WIDTH, TENSOR_V2_CONTRACT_VERSION,
    TILE_FEATURE_WIDTH,
};
use sichuan_mahjong_sim::runner::DEFAULT_DECISION_LIMIT;
use sichuan_mahjong_sim::{
    Action, DecisionObservation, Game, LegalActions, PlayerDecision, PlayerObservation,
};

const SEED: u64 = 61;
const FORMAT: &str = "mahjong-eval-v2-trace-v1";
const FIXTURE_NAME: &str = "v2_trace_seed_61.json";

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut out, "{byte:02x}").expect("writing to a string");
    }
    out
}

fn i32_le_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn script_choice(decision: &PlayerDecision<'_>, first_candidate: Action) -> Action {
    match decision.legal_actions() {
        LegalActions::Exchange { .. } => first_candidate,
        // Preserve the original offer order for ties and ordinary discards.
        LegalActions::Actions(actions) => *actions
            .iter()
            .min_by_key(|action| match action {
                Action::Hu => 0,
                Action::AddedKong(_) => 1,
                Action::ConcealedKong(_) => 2,
                Action::Peng => 3,
                Action::OpenKong => 4,
                _ => 5,
            })
            .expect("at least one action"),
    }
}

#[test]
fn v2_trace_matches_checked_in_fixture() {
    let mut game = Game::with_history(SEED);
    let mut full_stage_captured = [false; 5];
    let mut forced_captured = false;
    let mut winner_captured = false;
    let mut decisions = Vec::new();
    let mut full_snapshots = Vec::new();

    while let Some(decision) = game.next_player_decision() {
        let stage = decision.stage();
        let stage_idx = usize::from(support::stage_code(stage));

        let encoded = encode_decision(&decision);
        let packed = PackedDecisionV2::from_encoded(&encoded);
        let chosen = script_choice(&decision, encoded.candidates[0].action);
        let chosen_index = encoded
            .target_index(&chosen)
            .unwrap_or_else(|error| panic!("scripted choice is not a candidate: {error}"));
        let action = encoded.candidates[chosen_index].action;

        let step_index = decisions.len();
        let decision_id = (1u64 << 32) | (step_index as u64 + 1);
        let scores_bytes = i32_le_bytes(&packed.observation.player_scores);
        let saw_winner = encoded
            .observation
            .players
            .iter()
            .any(|p| p.has_won == sichuan_mahjong_neural::encoding_v2::BoolCode::KnownTrue);
        let is_forced = packed.candidate_count == 1;

        decisions.push(json!({
            "step": step_index,
            "decision_id": decision_id,
            "actor_seat": decision.actor().index(),
            "stage": support::stage_code(stage),
            "candidate_count": packed.candidate_count,
            "history_len": packed.observation.history_len,
            "chosen_index": chosen_index,
            "tiles_sha256": support::hex_sha256(&packed.observation.tiles),
            "players_sha256": support::hex_sha256(&packed.observation.players),
            "player_scores_sha256": support::hex_sha256(&scores_bytes),
            "global_features_sha256": support::hex_sha256(&packed.observation.global_features),
            "history_sha256": support::hex_sha256(&packed.observation.history),
            "candidates_sha256": support::hex_sha256(&packed.candidates),
        }));

        let capture_full = !full_stage_captured[stage_idx]
            || (is_forced && !forced_captured)
            || (saw_winner && !winner_captured);
        if capture_full {
            full_stage_captured[stage_idx] = true;
            if is_forced {
                forced_captured = true;
            }
            if saw_winner {
                winner_captured = true;
            }
            full_snapshots.push(json!({
                "step": step_index,
                "decision_id": decision_id,
                "actor_seat": decision.actor().index(),
                "stage": support::stage_code(stage),
                "candidate_count": packed.candidate_count,
                "history_len": packed.observation.history_len,
                "tiles_hex": hex_bytes(&packed.observation.tiles),
                "players_hex": hex_bytes(&packed.observation.players),
                "player_scores_le_i32_hex": hex_bytes(&scores_bytes),
                "global_features_hex": hex_bytes(&packed.observation.global_features),
                "history_hex": hex_bytes(&packed.observation.history),
                "candidates_hex": hex_bytes(&packed.candidates),
            }));
        }

        let seat = decision.actor();
        game.submit(seat, action)
            .unwrap_or_else(|error| panic!("scripted action rejected: {error}"));
        assert!(decisions.len() < 2_000, "scripted game did not terminate");
    }

    let result = game.result().expect("scripted game reached settlement");
    let decision_count = decisions.len();
    assert_eq!(
        full_stage_captured, [true; 5],
        "v2 trace must cover every stage"
    );
    assert!(forced_captured, "v2 trace must include forced decisions");
    assert!(winner_captured, "v2 trace must continue after a winner");
    let expected = json!({
        "format": FORMAT,
        "seed": SEED,
        "decision_limit": DEFAULT_DECISION_LIMIT,
        "encoding_version": ENCODING_V2_VERSION,
        "contract_version": TENSOR_V2_CONTRACT_VERSION,
        "widths": {
            "tile": TILE_FEATURE_WIDTH,
            "player": PLAYER_FEATURE_WIDTH,
            "global": GLOBAL_FEATURE_WIDTH,
            "history": HISTORY_FEATURE_WIDTH,
            "candidate": CANDIDATE_FEATURE_WIDTH,
        },
        "decisions": decisions,
        "full_snapshots": full_snapshots,
        "terminal": {
            "decisions": decision_count,
            "scores": result.scores,
            "winners": result.winners,
            "end_reason": support::end_reason_name(result.end_reason),
        },
    });
    support::check_fixture("UPDATE_V2_TRACE_FIXTURE", FIXTURE_NAME, &expected);
}
