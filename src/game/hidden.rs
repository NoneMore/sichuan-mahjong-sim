//! Privileged training-only hidden state view for [`Game`].
//!
//! This view separates **training-only hidden information** (concealed opponent
//! hands, remaining wall order, all pass locks, and completed exchanges) from
//! both the **player-visible observation contract** ([`crate::observation`])
//! and **game internal mechanics** (PRNG state, pending decision buffers, and
//! uncommitted simultaneous choices).

use super::*;

/// Read-only view of training-only hidden game facts.
///
/// Intended strictly for privileged training consumers (such as an asymmetric
/// critic or belief supervision). Policies, teachers, and inference encoders
/// must never receive this view; it is unreachable from [`Decision`],
/// [`PlayerDecision`], or [`crate::observation::PlayerObservation`].
///
/// Simulator internals (`rng`, pending decision buffers, and uncommitted
/// simultaneous exchange, missing-suit, and response choices) are not exposed
/// here.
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

    /// Passed-Hu lock state for all four seats, indexed by [`Seat::index`].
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
        TrainingHiddenView {
            hands: &self.hands,
            wall_remaining: &self.wall[self.wall_head..self.wall_tail],
            pass_locks: self.pass_lock,
            completed_exchanges: self.completed_exchanges,
        }
    }
}
