//! Perturb privileged state without changing the pending player's decision.

use super::super::*;
use super::fixtures::*;

#[test]
fn opponent_hands_wall_order_and_rng_never_leak_into_player_observation() {
    let mut game = Game::new(42);
    // Advance past exchange, missing suit, and several turns into mid-game.
    for _ in 0..16 {
        let (seat, action) = decide(&mut game).expect("active game");
        game.submit(seat, action).expect("legal action");
    }

    let mut baseline = game.clone();
    let before = baseline.next_player_decision().unwrap();
    let actor = before.observation.actor;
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
    assert_eq!(game.next_player_decision(), Some(before));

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
