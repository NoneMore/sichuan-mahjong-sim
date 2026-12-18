//! Verification of `Game::training_belief_targets` semantics, rules reuse,
//! stage masks, seat rotation, suit equivariance, and information isolation.

use super::super::*;
use super::fixtures::*;

fn rel_slot(actor: Seat, target: Seat) -> usize {
    assert_ne!(actor, target);
    ((target.index() + PLAYER_COUNT - actor.index()) % PLAYER_COUNT) - 1
}

fn permute_suit(suit: Suit, perm: [usize; 3]) -> Suit {
    Suit::from_index(perm[suit.index()]).unwrap()
}

fn permute_tile(tile: Tile, perm: [usize; 3]) -> Tile {
    Tile::from_suit_rank(permute_suit(tile.suit(), perm), tile.rank()).unwrap()
}

fn permute_hand(h: &Hand, perm: [usize; 3]) -> Hand {
    let tiles: Vec<Tile> = h.tiles().map(|tile| permute_tile(tile, perm)).collect();
    Hand::from_tiles(&tiles).unwrap()
}

fn permute_meld(meld: Meld, perm: [usize; 3]) -> Meld {
    let tile = permute_tile(meld.tile(), perm);
    match meld.kind() {
        MeldKind::Peng => Meld::peng(tile, meld.from().unwrap()),
        MeldKind::OpenKong => Meld::open_kong(tile, meld.from().unwrap()),
        MeldKind::AddedKong => Meld::added_kong(tile, meld.from().unwrap()),
        MeldKind::ConcealedKong => Meld::concealed_kong(tile),
    }
}

fn rotate_seat(s: Seat, delta: usize) -> Seat {
    Seat::new((s.index() + delta) % PLAYER_COUNT).unwrap()
}

fn rotate_meld(meld: Meld, delta: usize) -> Meld {
    match meld.kind() {
        MeldKind::Peng => Meld::peng(meld.tile(), rotate_seat(meld.from().unwrap(), delta)),
        MeldKind::OpenKong => {
            Meld::open_kong(meld.tile(), rotate_seat(meld.from().unwrap(), delta))
        }
        MeldKind::AddedKong => {
            Meld::added_kong(meld.tile(), rotate_seat(meld.from().unwrap(), delta))
        }
        MeldKind::ConcealedKong => Meld::concealed_kong(meld.tile()),
    }
}

#[test]
fn exchange_and_missing_stages_mask_waits_and_hide_staged_choices() {
    let mut game = Game::with_history(11);
    let initial_hands = *game.training_hidden_view().hands();

    // During Exchange, staged choices of earlier seats must never alter later
    // seats' pre-exchange concealed hand counts or masks.
    for expected_index in 0..PLAYER_COUNT {
        let decision = game.next_player_decision().expect("exchange decision");
        let actor = decision.observation.actor;
        assert_eq!(actor.index(), expected_index);
        assert_eq!(decision.observation.stage, DecisionStage::Exchange);

        let targets = game
            .training_belief_targets(actor)
            .expect("active game yields belief targets");
        assert_eq!(targets.opponent_active_mask, [true; OPPONENT_COUNT]);
        assert_eq!(targets.opponent_wait_mask, [false; OPPONENT_COUNT]);
        assert_eq!(targets.opponent_shape_tenpai, [false; OPPONENT_COUNT]);
        assert_eq!(targets.opponent_legal_hu_ready, [false; OPPONENT_COUNT]);
        assert!(!targets.deal_in_danger_valid);
        assert_eq!(targets.tile_deal_in_danger, [false; TILE_KINDS]);
        assert_eq!(targets.tile_deal_in_count, [0; TILE_KINDS]);
        for opp in 0..OPPONENT_COUNT {
            let abs = (actor.index() + opp + 1) % PLAYER_COUNT;
            assert_eq!(
                targets.opponent_hand_counts[opp],
                *initial_hands[abs].counts()
            );
            assert_eq!(targets.opponent_shape_waits[opp], [false; TILE_KINDS]);
            assert_eq!(targets.opponent_legal_hu_waits[opp], [false; TILE_KINDS]);
        }

        let (seat, action) = decide(&mut game).expect("exchange action");
        game.submit(seat, action).expect("legal exchange");
    }

    // After exchange completes, MissingSuit reflects post-exchange hands and
    // keeps all wait/danger masks false while hiding staged missing picks.
    let post_exchange_hands = *game.training_hidden_view().hands();
    assert_ne!(post_exchange_hands, initial_hands);
    for expected_index in 0..PLAYER_COUNT {
        let decision = game.next_player_decision().expect("missing-suit decision");
        let actor = decision.observation.actor;
        assert_eq!(actor.index(), expected_index);
        assert_eq!(decision.observation.stage, DecisionStage::MissingSuit);

        let targets = game
            .training_belief_targets(actor)
            .expect("active game yields belief targets");
        assert_eq!(targets.opponent_active_mask, [true; OPPONENT_COUNT]);
        assert_eq!(targets.opponent_wait_mask, [false; OPPONENT_COUNT]);
        assert!(!targets.deal_in_danger_valid);
        assert_eq!(targets.opponent_shape_tenpai, [false; OPPONENT_COUNT]);
        assert_eq!(targets.opponent_legal_hu_ready, [false; OPPONENT_COUNT]);
        assert_eq!(targets.tile_deal_in_danger, [false; TILE_KINDS]);
        assert_eq!(targets.tile_deal_in_count, [0; TILE_KINDS]);
        for (opp, counts) in targets.opponent_hand_counts.iter().enumerate() {
            let abs = (actor.index() + opp + 1) % PLAYER_COUNT;
            assert_eq!(*counts, *post_exchange_hands[abs].counts());
        }

        let (seat, action) = decide(&mut game).expect("missing action");
        game.submit(seat, action).expect("legal missing suit");
    }

    // Once play enters Opening Turn, wait and deal-in masks activate.
    let opening = game.next_player_decision().expect("opening turn");
    assert_eq!(opening.observation.stage, DecisionStage::Turn);
    let opening_actor = opening.observation.actor;
    let targets = game
        .training_belief_targets(opening_actor)
        .expect("opening turn targets");
    assert_eq!(targets.opponent_active_mask, [true; OPPONENT_COUNT]);
    assert_eq!(targets.opponent_wait_mask, [true; OPPONENT_COUNT]);
    assert!(targets.deal_in_danger_valid);
    assert_valid(&game);
}

#[test]
fn distinguishes_shape_tenpai_from_missing_suit_and_pass_lock_and_multi_ron() {
    let mut game = blank_game();
    // Actor (Seat 0) holds 14 tiles including 5W and 9W.
    game.hands[0] = five_wan_source_hand();
    // Seat 1 (rel 0): missing Tiao, cleared missing suit, waits on 5W -> legal Hu!
    game.hands[1] = five_wan_waiter_hand(w(1));
    game.missing[1] = Some(Suit::Tiao);
    // Seat 2 (rel 1): missing Tong, holds Tong tiles (flower pig!), shape-waits on 5W -> shape only!
    game.hands[2] = five_wan_waiter_hand(w(2));
    game.missing[2] = Some(Suit::Tong);
    // Seat 3 (rel 2): missing Tiao, cleared missing suit, seven-pairs waiting on 9T, pass-locked!
    game.hands[3] = hand(&[
        w(5),
        w(5),
        w(6),
        w(6),
        w(6),
        w(6),
        w(7),
        w(7),
        w(8),
        w(8),
        w(9),
        w(9),
        t(9),
    ]);
    game.missing[3] = Some(Suit::Tiao);
    game.pass_lock[3] = true;
    set_normal_turn(&mut game, S0);
    refresh_wall(&mut game);
    assert_valid(&game);

    let targets = game.training_belief_targets(S0).expect("turn targets");
    assert_eq!(targets.opponent_active_mask, [true, true, true]);
    assert_eq!(targets.opponent_wait_mask, [true, true, true]);
    assert!(targets.deal_in_danger_valid);

    // All three opponents are shape-tenpai (Seat 3 is seven-pairs waiting on 9T).
    assert_eq!(targets.opponent_shape_tenpai, [true, true, true]);
    assert!(targets.opponent_shape_waits[0][w(5).index() as usize]);
    assert!(targets.opponent_shape_waits[1][w(5).index() as usize]);
    assert!(targets.opponent_shape_waits[2][t(9).index() as usize]);

    // Only Seat 1 is legally ready to Hu: Seat 2 holds missing suit, Seat 3 is pass-locked.
    assert_eq!(targets.opponent_legal_hu_ready, [true, false, false]);
    assert!(targets.opponent_legal_hu_waits[0][w(5).index() as usize]);
    assert_eq!(targets.opponent_legal_hu_waits[1], [false; TILE_KINDS]);
    assert_eq!(targets.opponent_legal_hu_waits[2], [false; TILE_KINDS]);
    assert!(targets.tile_deal_in_danger[w(5).index() as usize]);
    assert_eq!(targets.tile_deal_in_count[w(5).index() as usize], 1);
    assert!(!targets.tile_deal_in_danger[t(9).index() as usize]);
    assert_eq!(targets.tile_deal_in_count[t(9).index() as usize], 0);

    // Clearing Seat 3's pass lock turns 9T into a legal Hu wait (seven pairs!).
    game.pass_lock[3] = false;
    let unlocked = game.training_belief_targets(S0).expect("unlocked targets");
    assert_eq!(unlocked.opponent_legal_hu_ready, [true, false, true]);
    assert!(unlocked.opponent_legal_hu_waits[2][t(9).index() as usize]);
    assert!(unlocked.tile_deal_in_danger[t(9).index() as usize]);
    assert_eq!(unlocked.tile_deal_in_count[t(9).index() as usize], 1);

    // Changing Seat 2's missing suit to Tiao turns 5W into a double-ron (count = 2).
    game.missing[2] = Some(Suit::Tiao);
    let multi = game.training_belief_targets(S0).expect("multi-ron targets");
    assert_eq!(multi.opponent_legal_hu_ready, [true, true, true]);
    assert_eq!(multi.tile_deal_in_count[w(5).index() as usize], 2);
    assert!(multi.tile_deal_in_danger[w(5).index() as usize]);
}

#[test]
fn joint_response_does_not_leak_earlier_responders_declined_hu() {
    let mut game = blank_game();
    game.hands[0] = five_wan_source_hand();
    game.hands[1] = five_wan_waiter_hand(w(1));
    game.hands[2] = five_wan_waiter_hand(w(2));
    game.hands[3] = hand(&[
        b(1),
        b(4),
        b(7),
        w(1),
        w(4),
        w(7),
        t(2),
        t(5),
        t(8),
        w(8),
        w(9),
        b(2),
        b(9),
    ]);
    set_normal_turn(&mut game, S0);
    refresh_wall(&mut game);
    assert_valid(&game);

    // Seat 0 discards 5W, offering Hu to both Seat 1 and Seat 2.
    submit_specific(&mut game, S0, Action::Discard(w(5)));

    let before_s1_choice = game
        .training_belief_targets(seat(2))
        .expect("seat 2 targets before seat 1 acts");
    let s1_slot_for_s2 = rel_slot(seat(2), S1);
    assert!(before_s1_choice.opponent_wait_mask[s1_slot_for_s2]);
    assert!(before_s1_choice.opponent_legal_hu_waits[s1_slot_for_s2][w(5).index() as usize]);
    // During DiscardResponse, actor is not discarding -> deal_in_danger_valid is false.
    assert!(!before_s1_choice.deal_in_danger_valid);
    assert_eq!(before_s1_choice.tile_deal_in_danger, [false; TILE_KINDS]);
    assert_eq!(before_s1_choice.tile_deal_in_count, [0; TILE_KINDS]);

    // Seat 1 declines Hu (internally sets pass_lock[1] = true).
    submit_specific(&mut game, S1, Action::Pass);

    // Seat 2 is now deciding; sanitized pass_locks must keep Seat 1's target identical.
    let decision = game.next_player_decision().expect("seat 2 decision");
    assert_eq!(decision.observation.actor, seat(2));
    assert_eq!(decision.observation.stage, DecisionStage::DiscardResponse);
    let after_s1_pass = game
        .training_belief_targets(seat(2))
        .expect("seat 2 targets after seat 1 passed");
    assert_eq!(after_s1_pass, before_s1_choice);
    assert_valid(&game);
}

#[test]
fn already_won_opponent_is_masked_out_and_keeps_physical_hand_counts() {
    let mut game = single_waiter_setup();
    // Seat 0 discards 5W; Seat 1 wins by discard (its concealed hand stays 13 tiles).
    submit_specific(&mut game, S0, Action::Discard(w(5)));
    submit_specific(&mut game, S1, Action::Hu);
    assert!(game.winners[1]);
    assert_eq!(game.hands[1].total(), 13);

    let decision = game.next_player_decision().expect("next active turn");
    let actor = decision.observation.actor;
    assert_ne!(actor, S1);
    let s1_slot = rel_slot(actor, S1);
    let targets = game.training_belief_targets(actor).expect("targets");

    assert!(!targets.opponent_active_mask[s1_slot]);
    assert!(!targets.opponent_wait_mask[s1_slot]);
    assert!(!targets.opponent_shape_tenpai[s1_slot]);
    assert!(!targets.opponent_legal_hu_ready[s1_slot]);
    assert_eq!(targets.opponent_shape_waits[s1_slot], [false; TILE_KINDS]);
    assert_eq!(
        targets.opponent_legal_hu_waits[s1_slot],
        [false; TILE_KINDS]
    );
    // Concealed hand counts still match the physical concealed tiles for conservation.
    assert_eq!(
        targets.opponent_hand_counts[s1_slot],
        *game.training_hidden_view().hand(S1).counts()
    );
    assert!(!targets.tile_deal_in_danger[w(5).index() as usize]);
    assert_eq!(targets.tile_deal_in_count[w(5).index() as usize], 0);
    assert_valid(&game);
}

#[test]
fn added_kong_response_masks_declarer_and_keeps_other_active_opponent_valid() {
    let mut game = added_kong_setup();
    // Seat 2 is active and waiting on 9W (using 2W pair to stay within 4 copies);
    // Seat 0 proposes AddedKong(5W), Seat 1 is offered Hu.
    game.hands[2] = hand(&[
        w(7),
        w(8),
        w(2),
        w(2),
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
    refresh_wall(&mut game);
    assert_valid(&game);

    submit_specific(&mut game, S0, Action::AddedKong(w(5)));
    let decision = game.next_player_decision().expect("robbing kong offer");
    assert_eq!(decision.observation.actor, S1);
    assert_eq!(decision.observation.stage, DecisionStage::AddedKongResponse);

    let targets = game
        .training_belief_targets(S1)
        .expect("added kong targets");
    let declarer_slot = rel_slot(S1, S0);
    let waiter_slot = rel_slot(S1, seat(2));

    // Declarer (S0) holds 14 - 3*m tiles while added kong is pending -> active but not wait-valid.
    assert!(targets.opponent_active_mask[declarer_slot]);
    assert!(!targets.opponent_wait_mask[declarer_slot]);
    assert!(!targets.opponent_shape_tenpai[declarer_slot]);
    assert!(!targets.opponent_legal_hu_ready[declarer_slot]);
    assert_eq!(
        targets.opponent_shape_waits[declarer_slot],
        [false; TILE_KINDS]
    );
    assert_eq!(
        targets.opponent_legal_hu_waits[declarer_slot],
        [false; TILE_KINDS]
    );

    // Other active opponent (S2) holds 13 tiles and waits legally on 9W.
    assert!(targets.opponent_active_mask[waiter_slot]);
    assert!(targets.opponent_wait_mask[waiter_slot]);
    assert!(targets.opponent_shape_tenpai[waiter_slot]);
    assert!(targets.opponent_legal_hu_ready[waiter_slot]);
    assert!(targets.opponent_legal_hu_waits[waiter_slot][w(9).index() as usize]);

    // Deal-in danger is Turn-only.
    assert!(!targets.deal_in_danger_valid);
    assert_eq!(targets.tile_deal_in_danger, [false; TILE_KINDS]);
    assert_eq!(targets.tile_deal_in_count, [0; TILE_KINDS]);
    assert_valid(&game);
}

#[test]
fn open_melds_and_four_copy_exhaustion_match_eval_rules() {
    let mut game = blank_game();
    game.hands[0] = hand(&[
        w(1),
        w(2),
        w(4),
        w(5),
        w(6),
        w(7),
        w(8),
        w(9),
        t(1),
        t(2),
        t(3),
        t(4),
        t(5),
        t(6),
    ]);
    // Seat 1 has a concealed kong of 3W (all 4 copies used) and 12W + 456 789 99W:
    // cannot wait on a 5th 3W.
    game.melds[1] = vec![Meld::concealed_kong(w(3))];
    game.hands[1] = hand(&[w(1), w(2), w(4), w(5), w(6), w(7), w(8), w(9), w(9), w(9)]);
    // Seat 2 has two peng melds (7T, 8T) and 7 concealed tiles (123T 456T 7W) waiting on 7W.
    game.melds[2] = vec![Meld::peng(t(7), S0), Meld::peng(t(8), S0)];
    game.hands[2] = hand(&[t(1), t(2), t(3), t(4), t(5), t(6), w(7)]);
    set_normal_turn(&mut game, S0);
    refresh_wall(&mut game);
    assert_valid(&game);

    let targets = game.training_belief_targets(S0).expect("meld targets");
    assert!(!targets.opponent_shape_tenpai[0]);
    assert!(!targets.opponent_shape_waits[0][w(3).index() as usize]);
    assert!(!targets.opponent_legal_hu_ready[0]);

    assert!(targets.opponent_shape_tenpai[1]);
    assert!(targets.opponent_legal_hu_ready[1]);
    assert!(targets.opponent_shape_waits[1][w(7).index() as usize]);
    assert!(targets.opponent_legal_hu_waits[1][w(7).index() as usize]);
    assert!(targets.tile_deal_in_danger[w(7).index() as usize]);
    assert_eq!(targets.tile_deal_in_count[w(7).index() as usize], 1);
}

#[test]
fn seat_rotation_invariance_and_suit_equivariance() {
    let mut base = blank_game();
    base.hands[0] = five_wan_source_hand();
    base.hands[1] = five_wan_waiter_hand(w(1));
    base.missing[1] = Some(Suit::Tiao);
    // Seat 2 holds a peng of 1B and 10 concealed tiles (456W 789W 22B 33B -> waits on 2B/3B)
    // with missing suit Wan -> shape-tenpai only, not legal Hu.
    base.melds[2] = vec![Meld::peng(b(1), S0)];
    base.hands[2] = hand(&[w(4), w(5), w(6), w(7), w(8), w(9), b(2), b(2), b(3), b(3)]);
    base.missing[2] = Some(Suit::Wan);
    // Seat 3 waits on 9W with 2W pair (disjoint from Seat 0/1's 1W copies).
    base.hands[3] = hand(&[
        w(7),
        w(8),
        w(2),
        w(2),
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
    base.missing[3] = Some(Suit::Tiao);
    set_normal_turn(&mut base, S0);
    refresh_wall(&mut base);
    assert_valid(&base);

    let base_targets = base.training_belief_targets(S0).expect("base targets");

    // Seat rotation by +delta (mod 4) leaves actor-relative targets identical.
    for delta in 1..PLAYER_COUNT {
        let mut rotated = blank_game();
        for old_idx in 0..PLAYER_COUNT {
            let new_idx = (old_idx + delta) % PLAYER_COUNT;
            rotated.hands[new_idx] = base.hands[old_idx];
            rotated.melds[new_idx] = base.melds[old_idx]
                .iter()
                .map(|&m| rotate_meld(m, delta))
                .collect();
            rotated.missing[new_idx] = base.missing[old_idx];
            rotated.winners[new_idx] = base.winners[old_idx];
            rotated.pass_lock[new_idx] = base.pass_lock[old_idx];
        }
        let new_actor = rotate_seat(S0, delta);
        set_normal_turn(&mut rotated, new_actor);
        refresh_wall(&mut rotated);
        assert_valid(&rotated);

        let rot_targets = rotated
            .training_belief_targets(new_actor)
            .expect("rotated targets");
        assert_eq!(rot_targets, base_targets);
    }

    // All 6 S3 suit permutations commute with target computation.
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [0, 2, 1],
        [2, 1, 0],
        [1, 0, 2],
    ];
    for perm in perms {
        let mut permuted = blank_game();
        for seat_idx in 0..PLAYER_COUNT {
            permuted.hands[seat_idx] = permute_hand(&base.hands[seat_idx], perm);
            permuted.melds[seat_idx] = base.melds[seat_idx]
                .iter()
                .map(|&m| permute_meld(m, perm))
                .collect();
            permuted.missing[seat_idx] = base.missing[seat_idx].map(|s| permute_suit(s, perm));
            permuted.winners[seat_idx] = base.winners[seat_idx];
            permuted.pass_lock[seat_idx] = base.pass_lock[seat_idx];
        }
        set_normal_turn(&mut permuted, S0);
        refresh_wall(&mut permuted);
        assert_valid(&permuted);

        let perm_targets = permuted
            .training_belief_targets(S0)
            .expect("permuted targets");
        assert_eq!(
            perm_targets.opponent_active_mask,
            base_targets.opponent_active_mask
        );
        assert_eq!(
            perm_targets.opponent_wait_mask,
            base_targets.opponent_wait_mask
        );
        assert_eq!(
            perm_targets.opponent_shape_tenpai,
            base_targets.opponent_shape_tenpai
        );
        assert_eq!(
            perm_targets.opponent_legal_hu_ready,
            base_targets.opponent_legal_hu_ready
        );
        assert_eq!(
            perm_targets.deal_in_danger_valid,
            base_targets.deal_in_danger_valid
        );

        for old_tile in Tile::ALL {
            let old_idx = usize::from(old_tile.index());
            let new_idx = usize::from(permute_tile(old_tile, perm).index());
            assert_eq!(
                perm_targets.tile_deal_in_danger[new_idx],
                base_targets.tile_deal_in_danger[old_idx]
            );
            assert_eq!(
                perm_targets.tile_deal_in_count[new_idx],
                base_targets.tile_deal_in_count[old_idx]
            );
            for opp in 0..OPPONENT_COUNT {
                assert_eq!(
                    perm_targets.opponent_hand_counts[opp][new_idx],
                    base_targets.opponent_hand_counts[opp][old_idx]
                );
                assert_eq!(
                    perm_targets.opponent_shape_waits[opp][new_idx],
                    base_targets.opponent_shape_waits[opp][old_idx]
                );
                assert_eq!(
                    perm_targets.opponent_legal_hu_waits[opp][new_idx],
                    base_targets.opponent_legal_hu_waits[opp][old_idx]
                );
            }
        }
    }
}

#[test]
fn turn_legal_hu_waits_exactly_match_simulated_discard_hu_offers_across_seeded_games() {
    let mut checked_discards = 0usize;
    let mut positive_deal_ins = 0usize;

    for seed in 0..16u64 {
        let mut game = Game::with_history(seed);
        while let Some(decision) = game.next_player_decision() {
            let actor = decision.observation.actor;
            let stage = decision.observation.stage;
            let legal_discards: Vec<Tile> = match &decision.legal_actions {
                LegalActions::Actions(actions) => actions
                    .iter()
                    .filter_map(|action| match *action {
                        Action::Discard(tile) => Some(tile),
                        _ => None,
                    })
                    .collect(),
                LegalActions::Exchange { .. } => Vec::new(),
            };
            let targets = game
                .training_belief_targets(actor)
                .expect("non-terminal game has targets");

            assert_eq!(targets.deal_in_danger_valid, stage == DecisionStage::Turn);

            if stage == DecisionStage::Turn {
                for discard_tile in legal_discards {
                    let mut sim = game.clone();
                    sim.submit(actor, Action::Discard(discard_tile))
                        .expect("legal discard");
                    let mut expected_count = 0u8;
                    for (opp, legal_waits) in targets.opponent_legal_hu_waits.iter().enumerate() {
                        let abs = (actor.index() + opp + 1) % PLAYER_COUNT;
                        let offered_hu = match &sim.stage {
                            Stage::Response(response) => response.hu_offered[abs],
                            _ => false,
                        };
                        let tile_idx = usize::from(discard_tile.index());
                        assert_eq!(
                            legal_waits[tile_idx], offered_hu,
                            "seed {seed}, actor {actor}, discard {discard_tile}, opp_abs {abs}"
                        );
                        if offered_hu {
                            expected_count += 1;
                        }
                    }
                    let tile_idx = usize::from(discard_tile.index());
                    assert_eq!(targets.tile_deal_in_count[tile_idx], expected_count);
                    assert_eq!(targets.tile_deal_in_danger[tile_idx], expected_count > 0);
                    checked_discards += 1;
                    if expected_count > 0 {
                        positive_deal_ins += 1;
                    }
                }
            }

            let (seat, action) = decide(&mut game).expect("pending action");
            game.submit(seat, action).expect("legal action");
        }
        assert_eq!(game.training_belief_targets(S0), None);
    }

    assert!(checked_discards > 500);
    assert!(positive_deal_ins > 0);
}
