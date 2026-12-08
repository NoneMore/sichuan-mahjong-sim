use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use sichuan_mahjong_neural::collection::stage_id;
use sichuan_mahjong_neural::encoding::canonicalize;
use sichuan_mahjong_sim::policy::{HeuristicCache, HeuristicPolicy, Policy};
use sichuan_mahjong_sim::runner::DEFAULT_DECISION_LIMIT;
use sichuan_mahjong_sim::{
    Action, Decision as GameDecision, Game, GameResult, LegalActions, Seat, Tile,
};

use crate::snapshot::{terminal_object, Decision, EncodedSnapshot, GameCounters, PendingDecision};
use crate::{
    CandidateIndexError, DecisionLimitError, EnvironmentStateError, GameRuleError,
    StaleDecisionError, TeacherCache, DECISION_ID_FIRST_SEQUENCE,
};

const MAX_TEACHER_MASK: u8 = 0b1111;

enum NativeError {
    MissingOpeningDecision,
    MissingPendingDecision,
    MissingTerminalResult,
    SequenceExhausted {
        seed: u64,
        accepted: u64,
    },
    Limit {
        seed: u64,
        limit: u64,
        accepted: u64,
        decision_id: u64,
    },
    Rule(String),
}

impl NativeError {
    fn into_py_err(self) -> PyErr {
        match self {
            NativeError::MissingOpeningDecision => {
                PyRuntimeError::new_err("fresh game produced no opening decision")
            }
            NativeError::MissingPendingDecision => {
                EnvironmentStateError::new_err("game has no pending decision")
            }
            NativeError::MissingTerminalResult => {
                EnvironmentStateError::new_err("terminal game has no result")
            }
            NativeError::SequenceExhausted { seed, accepted } => PyRuntimeError::new_err(format!(
                "environment decision sequence exhausted (seed {seed}, accepted {accepted})"
            )),
            NativeError::Limit {
                seed,
                limit,
                accepted,
                decision_id,
            } => limit_error(seed, limit, accepted, Some(decision_id)),
            NativeError::Rule(message) => GameRuleError::new_err(message),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum NextOutcome {
    Decision(EncodedSnapshot),
    Terminal(GameResult),
}

/// Returns the sole canonical legal action without encoding or heap allocation,
/// or `None` when more than one canonical candidate exists.
///
/// Semantics match `sichuan_mahjong_neural::encoding::encode(decision).candidates.len() == 1`
/// across both ordinary action lists and exchange-triple multisets (including a
/// single eligible suit holding four copies of one tile kind).
pub(super) fn sole_action(decision: &GameDecision<'_>) -> Option<Action> {
    match decision.legal_actions {
        LegalActions::Actions(offered) => {
            let (&first, rest) = offered.split_first()?;
            let sole = canonicalize(first);
            if rest.iter().all(|&action| canonicalize(action) == sole) {
                Some(sole)
            } else {
                None
            }
        }
        LegalActions::Exchange { eligible_suits } => {
            let own_hand = decision.observation.own_hand;
            let mut found: Option<Action> = None;
            for (suit_index, &eligible) in eligible_suits.iter().enumerate() {
                if !eligible {
                    continue;
                }
                let base = suit_index * 9;
                for low in 0..9 {
                    let tile_low = Tile::ALL[base + low];
                    if own_hand.count(tile_low) == 0 {
                        continue;
                    }
                    for middle in low..9 {
                        let tile_middle = Tile::ALL[base + middle];
                        if own_hand.count(tile_middle) == 0 {
                            continue;
                        }
                        for high in middle..9 {
                            let tiles = [tile_low, tile_middle, Tile::ALL[base + high]];
                            if own_hand.contains_tiles(&tiles) {
                                if found.is_some() {
                                    return None;
                                }
                                found = Some(Action::Exchange(tiles));
                            }
                        }
                    }
                }
            }
            found
        }
    }
}

/// One environment handle owning one game.
///
/// `reset(seed)` returns the first pending decision. `step(decision_id, index)`
/// commits exactly one cached canonical action and returns either the next
/// pending decision or a [`Terminal`](crate::snapshot::Terminal). Every rejection is raised
/// before authoritative game state changes.
///
/// Fast-forward callers may separate commit and progression with `reset_fast`,
/// `commit`, and `advance` so forced single-candidate turns and native Teacher
/// turns execute in Rust without feature encoding or NumPy allocation.
#[pyclass(module = "mahjong_eval._native")]
pub(super) struct Env {
    game: Option<Game>,
    decision_limit: u64,
    generation: u32,
    seed: u64,
    sequence: u32,
    accepted: u64,
    pending: Option<PendingDecision>,
    counters: GameCounters,
    teacher_cache: HeuristicCache,
}

impl Env {
    fn validate_pending(
        &self,
        decision_id: u64,
        candidate_index: usize,
    ) -> PyResult<(Seat, u8, Action, bool)> {
        let Some(game) = self.game.as_ref() else {
            return Err(EnvironmentStateError::new_err(
                "environment has no active game; call reset(seed) first",
            ));
        };
        if game.result().is_some() {
            return Err(EnvironmentStateError::new_err(
                "game is terminal; call reset(seed) to start another game",
            ));
        }
        let Some(pending) = self.pending.as_ref() else {
            return Err(EnvironmentStateError::new_err(
                "game has no pending decision",
            ));
        };
        if decision_id != pending.decision_id {
            return Err(StaleDecisionError::new_err(format!(
                "stale decision id {decision_id}: current pending decision is {} \
                 (seed {}, accepted {})",
                pending.decision_id, self.seed, self.accepted
            )));
        }
        if candidate_index >= pending.candidate_actions.len() {
            return Err(CandidateIndexError::new_err(format!(
                "candidate index {candidate_index} is out of range for {} candidates \
                 (decision {decision_id}, seed {}, accepted {})",
                pending.candidate_actions.len(),
                self.seed,
                self.accepted
            )));
        }
        if self.accepted >= self.decision_limit {
            return Err(limit_error(
                self.seed,
                self.decision_limit,
                self.accepted,
                Some(decision_id),
            ));
        }

        let action = pending.candidate_actions[candidate_index];
        let seat =
            Seat::new(usize::from(pending.actor_seat)).expect("snapshotted seat index is in range");
        let forced = pending.candidate_actions.len() == 1;
        Ok((seat, pending.stage, action, forced))
    }

    fn apply_validated_action(
        &mut self,
        decision_id: u64,
        candidate_index: usize,
        seat: Seat,
        stage: u8,
        action: Action,
        forced: bool,
    ) -> Result<(), NativeError> {
        let seed = self.seed;
        let accepted = self.accepted;
        let game = self.game.as_mut().expect("checked above");
        game.submit(seat, action).map_err(|error| {
            NativeError::Rule(format!(
                "game rejected canonical candidate {candidate_index} for decision \
                 {decision_id} (seed {seed}, accepted {accepted}): {error}"
            ))
        })?;
        self.accepted += 1;
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or(NativeError::SequenceExhausted {
                seed,
                accepted: self.accepted,
            })?;
        self.counters
            .record_decision(seat.index(), stage, &action, forced);
        self.pending = None;
        Ok(())
    }
}

#[pymethods]
impl Env {
    /// Creates a handle with a per-game decision safety bound.
    #[new]
    #[pyo3(signature = (decision_limit = DEFAULT_DECISION_LIMIT))]
    fn new(decision_limit: u64) -> Self {
        Self {
            game: None,
            decision_limit,
            generation: 0,
            seed: 0,
            sequence: 0,
            accepted: 0,
            pending: None,
            counters: GameCounters::default(),
            teacher_cache: HeuristicCache::default(),
        }
    }

    /// Per-game decision safety bound, counting accepted decisions.
    #[getter]
    fn decision_limit(&self) -> u64 {
        self.decision_limit
    }

    /// Starts a fresh seeded game, discarding any previous game, and returns its
    /// first pending decision.
    ///
    /// The reset generation advances so every identity from an earlier game
    /// becomes stale. A failed reset leaves the previous game untouched.
    #[pyo3(signature = (seed))]
    fn reset(&mut self, py: Python<'_>, seed: u64) -> PyResult<Decision> {
        if self.decision_limit == 0 {
            return Err(limit_error(seed, self.decision_limit, 0, None));
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("environment reset generation exhausted"))?;

        let (game, snapshot) = py
            .allow_threads(|| {
                let mut game = Game::new(seed);
                let first = game
                    .next_decision()
                    .ok_or(NativeError::MissingOpeningDecision)?;
                let snapshot = EncodedSnapshot::capture(
                    &first,
                    make_decision_id(generation, DECISION_ID_FIRST_SEQUENCE),
                );
                Ok::<_, NativeError>((game, snapshot))
            })
            .map_err(NativeError::into_py_err)?;

        let (pending, decision) = snapshot.into_python(py);

        // Replace (and thereby drop) any prior game only after the new opening
        // snapshot succeeds, keeping a failed reset from discarding old state.
        let previous = self.game.replace(game);
        drop(previous);
        self.generation = generation;
        self.seed = seed;
        self.sequence = DECISION_ID_FIRST_SEQUENCE;
        self.accepted = 0;
        self.counters = GameCounters::default();
        self.pending = Some(pending);
        Ok(decision)
    }

    /// Starts a fresh seeded game without encoding the opening decision.
    ///
    /// Call [`advance`](Self::advance) to progress forced and native Teacher
    /// turns to the first non-forced selector decision or terminal settlement.
    /// A failed reset leaves the previous game untouched.
    #[pyo3(signature = (seed))]
    fn reset_fast(&mut self, py: Python<'_>, seed: u64) -> PyResult<()> {
        if self.decision_limit == 0 {
            return Err(limit_error(seed, self.decision_limit, 0, None));
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("environment reset generation exhausted"))?;

        let game = py
            .allow_threads(|| {
                let mut game = Game::new(seed);
                if game.next_decision().is_none() {
                    return Err(NativeError::MissingOpeningDecision);
                }
                Ok(game)
            })
            .map_err(NativeError::into_py_err)?;

        let previous = self.game.replace(game);
        drop(previous);
        self.generation = generation;
        self.seed = seed;
        self.sequence = DECISION_ID_FIRST_SEQUENCE;
        self.accepted = 0;
        self.counters = GameCounters::default();
        self.pending = None;
        Ok(())
    }

    /// Commits one cached canonical action.
    ///
    /// `decision_id` must identify the current pending decision and
    /// `candidate_index` must address one of its canonical candidates. A stale
    /// identity or an out-of-range index is rejected without changing the game.
    #[allow(clippy::needless_pass_by_value)]
    fn step(
        &mut self,
        py: Python<'_>,
        decision_id: u64,
        candidate_index: usize,
    ) -> PyResult<Py<PyAny>> {
        let (seat, stage, action, forced) = self.validate_pending(decision_id, candidate_index)?;
        let outcome = py
            .allow_threads(|| {
                self.apply_validated_action(
                    decision_id,
                    candidate_index,
                    seat,
                    stage,
                    action,
                    forced,
                )?;
                let game = self.game.as_mut().expect("game is present");
                match game.next_decision() {
                    None => {
                        let result = *game.result().ok_or(NativeError::MissingTerminalResult)?;
                        Ok(NextOutcome::Terminal(result))
                    }
                    Some(next) => {
                        let snapshot = EncodedSnapshot::capture(
                            &next,
                            make_decision_id(self.generation, self.sequence),
                        );
                        Ok(NextOutcome::Decision(snapshot))
                    }
                }
            })
            .map_err(NativeError::into_py_err)?;

        match outcome {
            NextOutcome::Terminal(result) => {
                terminal_object(py, self.seed, self.accepted, &result, self.counters)
            }
            NextOutcome::Decision(snapshot) => {
                let (pending, decision) = snapshot.into_python(py);
                self.pending = Some(pending);
                Ok(Py::new(py, decision)?.into_any())
            }
        }
    }

    /// Commits one cached canonical action without encoding the next decision
    /// or advancing forced and native Teacher turns.
    ///
    /// Returns [`Terminal`](crate::snapshot::Terminal) if the committed action
    /// ended the game, or `None` when the game remains active and ready for
    /// [`advance`](Self::advance). Rejections leave the game untouched.
    #[allow(clippy::needless_pass_by_value)]
    fn commit(
        &mut self,
        py: Python<'_>,
        decision_id: u64,
        candidate_index: usize,
    ) -> PyResult<Py<PyAny>> {
        let (seat, stage, action, forced) = self.validate_pending(decision_id, candidate_index)?;
        let terminal = py
            .allow_threads(|| {
                self.apply_validated_action(
                    decision_id,
                    candidate_index,
                    seat,
                    stage,
                    action,
                    forced,
                )?;
                let game = self.game.as_mut().expect("game is present");
                if game.next_decision().is_none() {
                    let result = *game.result().ok_or(NativeError::MissingTerminalResult)?;
                    Ok(Some(result))
                } else {
                    Ok(None)
                }
            })
            .map_err(NativeError::into_py_err)?;

        match terminal {
            Some(result) => terminal_object(py, self.seed, self.accepted, &result, self.counters),
            None => Ok(py.None()),
        }
    }

    /// Advances through forced single-candidate turns and native Teacher turns
    /// in Rust without encoding or NumPy allocation, stopping at the next
    /// non-forced selector decision or terminal settlement.
    ///
    /// `teacher_mask` is a 4-bit mask where bit `seat` (`0..4`) marks a seat
    /// played by the native heuristic Teacher. Releases the GIL during
    /// progression and encoding.
    #[pyo3(signature = (teacher_mask, cache = None, measure_teacher = false))]
    fn advance(
        &mut self,
        py: Python<'_>,
        teacher_mask: u8,
        cache: Option<Py<TeacherCache>>,
        measure_teacher: bool,
    ) -> PyResult<Py<PyAny>> {
        if teacher_mask > MAX_TEACHER_MASK {
            return Err(PyValueError::new_err(format!(
                "teacher_mask {teacher_mask} must fit in four seat bits (0..=15)"
            )));
        }
        let Some(game) = self.game.as_ref() else {
            return Err(EnvironmentStateError::new_err(
                "environment has no active game; call reset(seed) first",
            ));
        };
        if game.result().is_some() {
            return Err(EnvironmentStateError::new_err(
                "game is terminal; call reset(seed) to start another game",
            ));
        }
        if self.pending.is_some() {
            return Err(EnvironmentStateError::new_err(
                "game already has a pending decision; call step or commit first",
            ));
        }
        let cache = match cache {
            Some(cache) => cache.borrow(py).inner.clone(),
            None => self.teacher_cache.clone(),
        };

        let outcome = py
            .allow_threads(|| {
                let mut teacher = HeuristicPolicy::with_cache(cache);
                loop {
                    let game = self.game.as_mut().expect("game is present");
                    let Some(decision) = game.next_decision() else {
                        let result = *game.result().ok_or(NativeError::MissingTerminalResult)?;
                        return Ok(NextOutcome::Terminal(result));
                    };
                    let decision_id = make_decision_id(self.generation, self.sequence);
                    if self.accepted >= self.decision_limit {
                        return Err(NativeError::Limit {
                            seed: self.seed,
                            limit: self.decision_limit,
                            accepted: self.accepted,
                            decision_id,
                        });
                    }
                    let seat = decision.seat;
                    let seat_idx = seat.index();
                    let stage = stage_id(decision.observation.stage);

                    if let Some(sole) = sole_action(&decision) {
                        game.submit(seat, sole).map_err(|error| {
                            NativeError::Rule(format!(
                                "game rejected forced candidate for decision {decision_id} \
                                 (seed {}, accepted {}): {error}",
                                self.seed, self.accepted
                            ))
                        })?;
                        self.accepted += 1;
                        self.sequence =
                            self.sequence
                                .checked_add(1)
                                .ok_or(NativeError::SequenceExhausted {
                                    seed: self.seed,
                                    accepted: self.accepted,
                                })?;
                        self.counters.record_decision(seat_idx, stage, &sole, true);
                        continue;
                    }

                    if (teacher_mask & (1u8 << seat_idx)) != 0 {
                        let (action, elapsed) = if measure_teacher {
                            let started = Instant::now();
                            let chosen = canonicalize(teacher.choose(&decision));
                            (chosen, started.elapsed().as_secs_f64())
                        } else {
                            (canonicalize(teacher.choose(&decision)), 0.0)
                        };
                        game.submit(seat, action).map_err(|error| {
                            NativeError::Rule(format!(
                                "game rejected native teacher action {action:?} for decision \
                                 {decision_id} (seed {}, accepted {}): {error}",
                                self.seed, self.accepted
                            ))
                        })?;
                        self.accepted += 1;
                        self.sequence =
                            self.sequence
                                .checked_add(1)
                                .ok_or(NativeError::SequenceExhausted {
                                    seed: self.seed,
                                    accepted: self.accepted,
                                })?;
                        self.counters.record_teacher(seat_idx, elapsed);
                        continue;
                    }

                    let snapshot = EncodedSnapshot::capture(&decision, decision_id);
                    return Ok(NextOutcome::Decision(snapshot));
                }
            })
            .map_err(NativeError::into_py_err)?;

        match outcome {
            NextOutcome::Terminal(result) => {
                terminal_object(py, self.seed, self.accepted, &result, self.counters)
            }
            NextOutcome::Decision(snapshot) => {
                let (pending, decision) = snapshot.into_python(py);
                self.pending = Some(pending);
                Ok(Py::new(py, decision)?.into_any())
            }
        }
    }

    /// Returns the teacher's canonical candidate index for the current pending
    /// decision without advancing the game.
    ///
    /// The teacher chooses on the original Rust `Decision`; the chosen action
    /// is canonicalized and resolved directly against the cached canonical
    /// candidate list without re-encoding state or candidate features.
    #[pyo3(signature = (cache = None))]
    fn teacher_index(
        &mut self,
        py: Python<'_>,
        cache: Option<Py<TeacherCache>>,
    ) -> PyResult<usize> {
        let cache = match cache {
            Some(cache) => cache.borrow(py).inner.clone(),
            None => self.teacher_cache.clone(),
        };
        let Some(game) = self.game.as_ref() else {
            return Err(EnvironmentStateError::new_err(
                "environment has no active game; call reset(seed) first",
            ));
        };
        if game.result().is_some() {
            return Err(EnvironmentStateError::new_err(
                "game is terminal; call reset(seed) to start another game",
            ));
        }
        if self.pending.is_none() {
            return Err(EnvironmentStateError::new_err(
                "game has no pending decision",
            ));
        }

        py.allow_threads(|| {
            let mut teacher = HeuristicPolicy::with_cache(cache);
            let game = self.game.as_mut().expect("game is present");
            let pending = self.pending.as_ref().expect("pending is present");
            let decision = game
                .next_decision()
                .ok_or(NativeError::MissingPendingDecision)?;
            let action = canonicalize(teacher.choose(&decision));
            pending
                .candidate_actions
                .iter()
                .position(|&candidate| candidate == action)
                .ok_or_else(|| {
                    NativeError::Rule(format!(
                        "teacher action {action:?} is not a candidate of decision {} \
                         (seed {}, accepted {})",
                        pending.decision_id, self.seed, self.accepted
                    ))
                })
        })
        .map_err(NativeError::into_py_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Env(started={}, decision_limit={}, seed={}, accepted={})",
            self.game.is_some(),
            self.decision_limit,
            self.seed,
            self.accepted
        )
    }
}

pub(super) fn limit_error(seed: u64, limit: u64, accepted: u64, next_id: Option<u64>) -> PyErr {
    let next = match next_id {
        Some(id) => format!(" before decision {id}"),
        None => String::new(),
    };
    DecisionLimitError::new_err(format!(
        "decision limit {limit} reached after {accepted} accepted decisions \
         (seed {seed}){next}"
    ))
}

pub(super) fn make_decision_id(generation: u32, sequence: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(sequence)
}

#[cfg(test)]
mod tests {
    use super::sole_action;
    use sichuan_mahjong_neural::encoding::encode;
    use sichuan_mahjong_sim::policy::{HeuristicPolicy, Policy};
    use sichuan_mahjong_sim::{
        Action, Decision, DecisionStage, ExchangeDirection, Game, Hand, LegalActions, Observation,
        PlayerView, Seat, Tile,
    };

    #[test]
    fn sole_action_matches_encoder_across_seeded_games() {
        let mut policy = HeuristicPolicy::new();
        let mut forced_seen = 0usize;
        let mut multi_seen = 0usize;
        for seed in 0..32u64 {
            let mut game = Game::new(seed);
            while let Some(decision) = game.next_decision() {
                let encoded = encode(&decision);
                let sole = sole_action(&decision);
                if encoded.candidates.len() == 1 {
                    forced_seen += 1;
                    assert_eq!(sole, Some(encoded.candidates[0].action));
                } else {
                    multi_seen += 1;
                    assert_eq!(sole, None);
                }
                let seat = decision.seat;
                let action = policy.choose(&decision);
                game.submit(seat, action).expect("teacher action is legal");
            }
        }
        assert!(forced_seen > 0);
        assert!(multi_seen > 0);
    }

    #[test]
    fn sole_action_handles_four_of_a_kind_exchange_and_duplicate_offered() {
        let wan1 = Tile::ALL[0];
        let wan2 = Tile::ALL[1];
        let tong1 = Tile::ALL[9];
        let tong2 = Tile::ALL[10];
        let tiao1 = Tile::ALL[18];
        let tiao2 = Tile::ALL[19];

        // Four copies of 1w, plus two copies each in other suits: only 1w is
        // eligible, and the sole unordered triple is [1w, 1w, 1w].
        let single_triple_hand =
            Hand::from_tiles(&[wan1, wan1, wan1, wan1, tong1, tong2, tiao1, tiao2])
                .expect("valid hand");
        let empty_players = std::array::from_fn(|idx| PlayerView {
            seat: Seat::new(idx).expect("valid seat"),
            concealed_count: 8,
            melds: &[],
            missing_suit: None,
            score: 0,
            has_won: false,
        });
        let single_decision = Decision {
            seat: Seat::new(0).expect("valid seat"),
            observation: Observation {
                own_hand: &single_triple_hand,
                own_melds: &[],
                players: empty_players,
                discards: &[],
                exchange_direction: ExchangeDirection::Clockwise,
                wall_count: 55,
                stage: DecisionStage::Exchange,
                response: None,
            },
            legal_actions: LegalActions::Exchange {
                eligible_suits: [true, false, false],
            },
        };
        let encoded = encode(&single_decision);
        assert_eq!(encoded.candidates.len(), 1);
        assert_eq!(
            sole_action(&single_decision),
            Some(Action::Exchange([wan1, wan1, wan1]))
        );

        // Adding one 2w yields two distinct triples ([1w,1w,1w] and [1w,1w,2w]).
        let mut two_triple_hand = single_triple_hand;
        two_triple_hand.add(wan2).expect("valid tile");
        let multi_decision = Decision {
            observation: Observation {
                own_hand: &two_triple_hand,
                ..single_decision.observation
            },
            ..single_decision
        };
        assert_eq!(encode(&multi_decision).candidates.len(), 2);
        assert_eq!(sole_action(&multi_decision), None);

        // Duplicate offered actions collapse to one canonical candidate.
        let offered = [Action::Pass, Action::Pass];
        let dup_decision = Decision {
            observation: Observation {
                stage: DecisionStage::DiscardResponse,
                ..single_decision.observation
            },
            legal_actions: LegalActions::Actions(&offered),
            ..single_decision
        };
        assert_eq!(encode(&dup_decision).candidates.len(), 1);
        assert_eq!(sole_action(&dup_decision), Some(Action::Pass));
    }
}
