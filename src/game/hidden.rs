use super::*;
use crate::eval;

/// Number of opponents relative to one acting seat.
pub const OPPONENT_COUNT: usize = PLAYER_COUNT - 1;

/// Training-only actor-relative belief supervision targets computed from
/// pre-decision hidden state.
///
/// Relative opponent slots `0..3` are ordered clockwise from the deciding
/// `actor`: `0 = NextClockwise`, `1 = Opposite`, `2 = PreviousClockwise`.
///
/// Reachable only from [`Game`] and never from [`Decision`],
/// [`PlayerDecision`], or [`crate::observation::PlayerObservation`]. Policies,
/// teachers, and inference encoders must never receive these targets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TrainingBeliefTargets {
    /// Concealed tile counts (`0..=4`) of the three opponents in relative seat
    /// order `[NextCW, Opposite, PrevCW]`. Preserves physical concealed hands
    /// even for already-won seats; combine with `opponent_active_mask` to
    /// restrict to active opponents.
    pub opponent_hand_counts: [[u8; TILE_KINDS]; OPPONENT_COUNT],
    /// Whether each opponent has not yet won (`!has_won`).
    pub opponent_active_mask: [bool; OPPONENT_COUNT],
    /// Whether each opponent is evaluable for tenpai and wait labels at this
    /// decision: play has started (missing suits declared), the opponent is
    /// active (`!has_won`), and their concealed hand has waiting size
    /// `13 - 3 * melds.len()`. False during `Exchange`, `MissingSuit`, for
    /// already-won opponents, and for the added-kong declarer during
    /// `AddedKongResponse`.
    pub opponent_wait_mask: [bool; OPPONENT_COUNT],
    /// Pure winning-shape tenpai (`eval::waiting_tiles` nonempty) per opponent,
    /// ignoring missing-suit and passed-Hu lock rules. Always `false` where
    /// `opponent_wait_mask` is `false`.
    pub opponent_shape_tenpai: [bool; OPPONENT_COUNT],
    /// Pure winning-shape waiting tiles per opponent (`eval::waiting_tiles`),
    /// ignoring missing-suit and passed-Hu lock rules. Always `false` where
    /// `opponent_wait_mask` is `false`.
    pub opponent_shape_waits: [[bool; TILE_KINDS]; OPPONENT_COUNT],
    /// Whether each opponent currently has at least one rule-legal Hu wait
    /// (active, waiting-size hand, missing suit cleared, not pass-locked).
    /// Always `false` where `opponent_wait_mask` is `false`.
    pub opponent_legal_hu_ready: [bool; OPPONENT_COUNT],
    /// Per-opponent, per-tile rule-legal Hu waits: `true` iff
    /// `opponent_wait_mask` is `true`, the opponent is not pass-locked (using
    /// sanitized [`TrainingHiddenView::pass_locks`]), and adding the tile
    /// satisfies [`rules::can_hu`]. Always a subset of `opponent_shape_waits`.
    pub opponent_legal_hu_waits: [[bool; TILE_KINDS]; OPPONENT_COUNT],
    /// Whether tile-level legal deal-in danger labels are valid at this
    /// decision (`true` only when `actor` is on `DecisionStage::Turn` and at
    /// least one opponent is wait-valid).
    pub deal_in_danger_valid: bool,
    /// Per-tile binary legal deal-in danger (`true` iff `deal_in_danger_valid`
    /// is `true` and at least one opponent can legally claim Hu on that tile).
    pub tile_deal_in_danger: [bool; TILE_KINDS],
    /// Number of opponents (`0..=3`) who can legally claim Hu on each tile kind
    /// if discarded or added-konged right now. Always `0` when
    /// `deal_in_danger_valid` is `false`.
    pub tile_deal_in_count: [u8; TILE_KINDS],
}

/// Read-only view of training-only hidden game facts.
///
/// Intended strictly for privileged training consumers (such as an asymmetric
/// critic or belief supervision). Policies, teachers, and inference encoders
/// must never receive this view; it is unreachable from [`Decision`],
/// [`PlayerDecision`], or [`crate::observation::PlayerObservation`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TrainingHiddenView<'a> {
    hands: &'a [Hand; PLAYER_COUNT],
    wall_remaining: &'a [u8],
    pass_locks: [bool; PLAYER_COUNT],
    completed_exchanges: Option<[[Tile; 3]; PLAYER_COUNT]>,
}

impl<'a> TrainingHiddenView<'a> {
    /// Concealed hands of all four seats, indexed by [`Seat::index`].
    pub const fn hands(&self) -> &'a [Hand; PLAYER_COUNT] {
        self.hands
    }

    /// Concealed hand of `seat`.
    pub const fn hand(&self, seat: Seat) -> &'a Hand {
        &self.hands[seat.index()]
    }

    /// Number of tiles still remaining in the wall.
    pub const fn wall_remaining_len(&self) -> usize {
        self.wall_remaining.len()
    }

    /// Remaining wall tiles in exact draw order: front is the next normal draw
    /// (`wall_head`) and back is the next kong replacement draw (`wall_tail - 1`).
    pub fn wall_remaining_tiles(
        &self,
    ) -> impl ExactSizeIterator<Item = Tile> + DoubleEndedIterator + 'a {
        self.wall_remaining
            .iter()
            .map(|&raw| Tile::from_index(raw).expect("wall tile index is in range"))
    }

    /// Passed-Hu locks by [`Seat::index`], excluding other seats' staged responses.
    pub const fn pass_locks(&self) -> [bool; PLAYER_COUNT] {
        self.pass_locks
    }

    /// All four seats' canonicalized exchange triples once the opening exchange
    /// has been applied, or `None` before exchange completion.
    pub const fn completed_exchanges(&self) -> Option<[[Tile; 3]; PLAYER_COUNT]> {
        self.completed_exchanges
    }
}

impl Game {
    /// Returns a read-only view of training-only hidden state.
    ///
    /// Never pass this view to a policy, teacher, or player-visible encoder.
    /// Uncommitted simultaneous choices (in-flight exchanges, missing-suit
    /// picks, and pending response choices) and PRNG state remain private to
    /// [`Game`] and are not exposed.
    pub fn training_hidden_view(&self) -> TrainingHiddenView<'_> {
        let mut pass_locks = self.pass_lock;
        if let Stage::Response(response) = &self.stage {
            // A declined Hu takes effect immediately for the same seat's follow-up
            // offer. Once that seat is done, revealing its new lock would tell
            // later responders whether it claimed Hu before joint resolution.
            for (i, locked) in pass_locks.iter_mut().enumerate() {
                if response.hu_offered[i] && !response.pending[i] {
                    *locked = false;
                }
            }
        }
        TrainingHiddenView {
            hands: &self.hands,
            wall_remaining: &self.wall[self.wall_head..self.wall_tail],
            pass_locks,
            completed_exchanges: self.completed_exchanges,
        }
    }

    /// Computes actor-relative belief supervision targets from pre-decision
    /// training-only hidden state, or `None` once the hand has ended.
    ///
    /// Reuses [`Game::training_hidden_view`], [`eval::waiting_tiles`], and
    /// [`rules::can_hu`] directly without duplicating game rules. Never pass
    /// these targets to a policy, teacher, or inference encoder. Uncommitted
    /// simultaneous choices (in-flight exchanges, missing-suit picks, and
    /// pending joint responses) are never leaked.
    pub fn training_belief_targets(&self, actor: Seat) -> Option<TrainingBeliefTargets> {
        if matches!(self.stage, Stage::Ended) {
            return None;
        }
        let hidden = self.training_hidden_view();
        let pass_locks = hidden.pass_locks();
        let actor_index = actor.index();
        let is_actor_turn = matches!(self.stage, Stage::Action { seat, .. } if seat == actor);

        let mut opponent_hand_counts = [[0u8; TILE_KINDS]; OPPONENT_COUNT];
        let mut opponent_active_mask = [false; OPPONENT_COUNT];
        let mut opponent_wait_mask = [false; OPPONENT_COUNT];
        let mut opponent_shape_tenpai = [false; OPPONENT_COUNT];
        let mut opponent_shape_waits = [[false; TILE_KINDS]; OPPONENT_COUNT];
        let mut opponent_legal_hu_ready = [false; OPPONENT_COUNT];
        let mut opponent_legal_hu_waits = [[false; TILE_KINDS]; OPPONENT_COUNT];
        let mut tile_deal_in_danger = [false; TILE_KINDS];
        let mut tile_deal_in_count = [0u8; TILE_KINDS];

        for opp_slot in 0..OPPONENT_COUNT {
            let absolute = (actor_index + opp_slot + 1) % PLAYER_COUNT;
            let seat = Seat::new(absolute).expect("relative opponent seat is in range");
            let hand = hidden.hand(seat);
            opponent_hand_counts[opp_slot] = *hand.counts();

            let active = !self.winners[absolute];
            opponent_active_mask[opp_slot] = active;
            if !active || self.missing[absolute].is_none() {
                continue;
            }
            let melds = &self.melds[absolute];
            let waiting_size = eval::expected_concealed_len(melds.len())
                .is_some_and(|expected| hand.total() + 1 == expected);
            if !waiting_size {
                continue;
            }
            opponent_wait_mask[opp_slot] = true;

            let waits = eval::waiting_tiles(hand, melds);
            if waits.is_empty() {
                continue;
            }
            opponent_shape_tenpai[opp_slot] = true;
            let pass_locked = pass_locks[absolute];
            for tile in waits {
                let tile_index = usize::from(tile.index());
                opponent_shape_waits[opp_slot][tile_index] = true;
                if !pass_locked && self.can_hu_on_tile(seat, tile) {
                    opponent_legal_hu_waits[opp_slot][tile_index] = true;
                    opponent_legal_hu_ready[opp_slot] = true;
                }
            }
        }

        let deal_in_danger_valid = is_actor_turn && opponent_wait_mask.iter().any(|&valid| valid);
        if deal_in_danger_valid {
            for tile_index in 0..TILE_KINDS {
                let mut count = 0u8;
                for waits in &opponent_legal_hu_waits {
                    if waits[tile_index] {
                        count += 1;
                    }
                }
                tile_deal_in_count[tile_index] = count;
                tile_deal_in_danger[tile_index] = count > 0;
            }
        }

        Some(TrainingBeliefTargets {
            opponent_hand_counts,
            opponent_active_mask,
            opponent_wait_mask,
            opponent_shape_tenpai,
            opponent_shape_waits,
            opponent_legal_hu_ready,
            opponent_legal_hu_waits,
            deal_in_danger_valid,
            tile_deal_in_danger,
            tile_deal_in_count,
        })
    }
}
