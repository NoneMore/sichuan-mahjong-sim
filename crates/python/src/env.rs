use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use sichuan_mahjong_neural::collection::stage_id;
use sichuan_mahjong_neural::encoding::{canonicalize, ENCODING_VERSION};
use sichuan_mahjong_neural::encoding_v2::{sole_action_for, ENCODING_V2_VERSION};
use sichuan_mahjong_sim::policy::{HeuristicCache, HeuristicPolicy, Policy};
use sichuan_mahjong_sim::runner::DEFAULT_DECISION_LIMIT;
use sichuan_mahjong_sim::{Action, Game, GameResult, PlayerObservation, Seat};

use crate::snapshot::{terminal_object, EncodedSnapshot, GameCounters, PendingDecision};
use crate::{
    CandidateIndexError, DecisionLimitError, EnvironmentStateError, GameRuleError,
    StaleDecisionError, TeacherCache, DECISION_ID_FIRST_SEQUENCE,
};

const MAX_TEACHER_MASK: u8 = 0b1111;

fn validate_encoding_version(version: u32) -> PyResult<u32> {
    if version == ENCODING_VERSION || version == ENCODING_V2_VERSION {
        Ok(version)
    } else {
        Err(PyValueError::new_err(format!(
            "unsupported encoding_version {version}; supported versions are {ENCODING_VERSION} and {ENCODING_V2_VERSION}"
        )))
    }
}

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
    Unexposed,
}

/// One environment handle owning one game.
///
/// `reset(seed)` returns the first pending decision (`Decision` for Encoding v1,
/// `DecisionV2` for Encoding v2). `step(decision_id, index)` commits exactly
/// one cached canonical action and returns either the next pending decision or
/// a [`Terminal`](crate::snapshot::Terminal). Every rejection is raised before
/// authoritative game state changes.
///
/// Only games with v2 seats allocate history. Legacy seats and the Teacher
/// receive the same v1 projection as `Game::next_decision()`.
///
/// Fast-forward callers may separate commit and progression with `reset_fast`,
/// `commit`, and `advance` so forced single-candidate turns and native Teacher
/// turns execute in Rust without feature encoding or NumPy allocation.
#[pyclass(module = "mahjong_eval._native")]
pub(super) struct Env {
    game: Option<Game>,
    decision_limit: u64,
    seat_encodings: [u32; 4],
    paired: bool,
    generation: u32,
    seed: u64,
    sequence: u32,
    pending: Option<PendingDecision>,
    counters: GameCounters,
    teacher_cache: HeuristicCache,
}

impl Env {
    fn check_active(&self) -> PyResult<()> {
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
        Ok(())
    }

    fn accepted(&self) -> u64 {
        u64::from(self.sequence - DECISION_ID_FIRST_SEQUENCE)
    }

    fn validate_pending(
        &self,
        decision_id: u64,
        candidate_index: usize,
    ) -> PyResult<(Seat, u8, Action, bool)> {
        self.check_active()?;
        let accepted = self.accepted();
        let Some(pending) = self.pending.as_ref() else {
            return Err(EnvironmentStateError::new_err(
                "game has no pending decision",
            ));
        };
        if decision_id != pending.decision_id {
            return Err(StaleDecisionError::new_err(format!(
                "stale decision id {decision_id}: current pending decision is {} \
                 (seed {}, accepted {})",
                pending.decision_id, self.seed, accepted
            )));
        }
        if candidate_index >= pending.candidate_actions.len() {
            return Err(CandidateIndexError::new_err(format!(
                "candidate index {candidate_index} is out of range for {} candidates \
                 (decision {decision_id}, seed {}, accepted {})",
                pending.candidate_actions.len(),
                self.seed,
                accepted
            )));
        }
        if accepted >= self.decision_limit {
            return Err(limit_error(
                self.seed,
                self.decision_limit,
                accepted,
                Some(decision_id),
            ));
        }

        let action = pending.candidate_actions[candidate_index];
        let seat =
            Seat::new(usize::from(pending.actor_seat)).expect("snapshotted seat index is in range");
        let forced = pending.candidate_actions.len() == 1;
        Ok((seat, pending.stage, action, forced))
    }

    fn submit(
        &mut self,
        seat: Seat,
        stage: u8,
        action: Action,
        forced: bool,
    ) -> Result<(), NativeError> {
        let seed = self.seed;
        let accepted = self.accepted();
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or(NativeError::SequenceExhausted { seed, accepted })?;
        let game = self.game.as_mut().expect("checked above");
        game.submit(seat, action).map_err(|error| {
            let decision_id = make_decision_id(self.generation, self.sequence);
            NativeError::Rule(format!(
                "game rejected {action:?} for decision {decision_id} (seed {seed}, accepted {accepted}): {error}"
            ))
        })?;
        self.sequence = sequence;
        self.counters
            .record_decision(seat.index(), stage, &action, forced);
        self.pending = None;
        Ok(())
    }

    fn expose(&mut self, py: Python<'_>, outcome: NextOutcome) -> PyResult<Py<PyAny>> {
        match outcome {
            NextOutcome::Terminal(result) => {
                terminal_object(py, self.seed, self.accepted(), &result, self.counters)
            }
            NextOutcome::Decision(snapshot) => {
                let (pending, decision) = snapshot.into_python(py)?;
                self.pending = Some(pending);
                Ok(decision)
            }
            NextOutcome::Unexposed => Ok(py.None()),
        }
    }

    fn reset_game(
        &mut self,
        py: Python<'_>,
        seed: u64,
        expose_first: bool,
    ) -> PyResult<Option<Py<PyAny>>> {
        if self.decision_limit == 0 {
            return Err(limit_error(seed, self.decision_limit, 0, None));
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("environment reset generation exhausted"))?;
        let seat_encodings = self.seat_encodings;
        let paired = self.paired;
        let (game, opening) = py
            .allow_threads(|| {
                let mut game = if paired || seat_encodings.contains(&ENCODING_V2_VERSION) {
                    Game::with_history(seed)
                } else {
                    Game::new(seed)
                };
                let opening = if expose_first {
                    let decision_id = make_decision_id(generation, DECISION_ID_FIRST_SEQUENCE);
                    let decision = game
                        .next_player_decision()
                        .ok_or(NativeError::MissingOpeningDecision)?;
                    Some(
                        EncodedSnapshot::capture(&decision, decision_id, seat_encodings, paired)
                            .map_err(NativeError::Rule)?,
                    )
                } else {
                    None
                };
                Ok::<_, NativeError>((game, opening))
            })
            .map_err(NativeError::into_py_err)?;
        let (pending, decision) = match opening {
            Some(opening) => {
                let (pending, decision) = opening.into_python(py)?;
                (Some(pending), Some(decision))
            }
            None => (None, None),
        };
        self.game = Some(game);
        self.generation = generation;
        self.seed = seed;
        self.sequence = DECISION_ID_FIRST_SEQUENCE;
        self.counters = GameCounters::default();
        self.pending = pending;
        Ok(decision)
    }

    fn commit_pending(
        &mut self,
        py: Python<'_>,
        decision_id: u64,
        candidate_index: usize,
        expose_next: bool,
    ) -> PyResult<Py<PyAny>> {
        let (seat, stage, action, forced) = self.validate_pending(decision_id, candidate_index)?;
        let outcome = py
            .allow_threads(|| {
                self.submit(seat, stage, action, forced)?;
                let next_id = make_decision_id(self.generation, self.sequence);
                let game = self.game.as_mut().expect("game is present");
                match game.next_player_decision() {
                    Some(next) if expose_next => Ok(NextOutcome::Decision(
                        EncodedSnapshot::capture(&next, next_id, self.seat_encodings, self.paired)
                            .map_err(NativeError::Rule)?,
                    )),
                    Some(_) => Ok(NextOutcome::Unexposed),
                    None => game
                        .result()
                        .copied()
                        .map(NextOutcome::Terminal)
                        .ok_or(NativeError::MissingTerminalResult),
                }
            })
            .map_err(NativeError::into_py_err)?;
        self.expose(py, outcome)
    }
}

#[pymethods]
impl Env {
    /// Creates a handle with a per-game decision safety bound and explicit
    /// encoding version (`1` or `2`, per-seat `seat_encoding_versions`, or
    /// `paired=True` for simultaneous Encoding v1 + v2 snapshots).
    #[new]
    #[pyo3(signature = (
        decision_limit = DEFAULT_DECISION_LIMIT,
        encoding_version = ENCODING_VERSION,
        seat_encoding_versions = None,
        paired = false,
    ))]
    fn new(
        decision_limit: u64,
        encoding_version: u32,
        seat_encoding_versions: Option<[u32; 4]>,
        paired: bool,
    ) -> PyResult<Self> {
        let version = validate_encoding_version(encoding_version)?;
        if paired && (seat_encoding_versions.is_some() || encoding_version != ENCODING_VERSION) {
            return Err(PyValueError::new_err(
                "paired=True cannot be combined with seat_encoding_versions or a non-default encoding_version",
            ));
        }
        let seat_encodings = match seat_encoding_versions {
            Some(seats) => {
                for seat_version in seats {
                    validate_encoding_version(seat_version)?;
                }
                seats
            }
            None => [version; 4],
        };
        Ok(Self {
            game: None,
            decision_limit,
            seat_encodings,
            paired,
            generation: 0,
            seed: 0,
            sequence: DECISION_ID_FIRST_SEQUENCE,
            pending: None,
            counters: GameCounters::default(),
            teacher_cache: HeuristicCache::default(),
        })
    }

    /// Per-game decision safety bound, counting accepted decisions.
    #[getter]
    fn decision_limit(&self) -> u64 {
        self.decision_limit
    }

    /// Uniform encoding version (`1` or `2`), or `None` when seats mix versions or paired mode is active.
    #[getter]
    fn encoding_version(&self) -> Option<u32> {
        if self.paired {
            return None;
        }
        let first = self.seat_encodings[0];
        self.seat_encodings
            .iter()
            .all(|&v| v == first)
            .then_some(first)
    }

    /// Whether this handle emits paired Encoding v1 + v2 decisions.
    #[getter]
    fn paired(&self) -> bool {
        self.paired
    }

    /// Per-seat encoding versions in seat order `(seat0, seat1, seat2, seat3)`.
    #[getter]
    fn seat_encoding_versions(&self) -> (u32, u32, u32, u32) {
        (
            self.seat_encodings[0],
            self.seat_encodings[1],
            self.seat_encodings[2],
            self.seat_encodings[3],
        )
    }

    /// Starts a fresh seeded game, discarding any previous game, and returns its
    /// first pending decision (`Decision` for v1, `DecisionV2` for v2).
    ///
    /// The reset generation advances so every identity from an earlier game
    /// becomes stale. A failed reset leaves the previous game untouched.
    #[pyo3(signature = (seed))]
    fn reset(&mut self, py: Python<'_>, seed: u64) -> PyResult<Py<PyAny>> {
        Ok(self
            .reset_game(py, seed, true)?
            .expect("opening snapshot requested"))
    }

    /// Starts a fresh seeded game without encoding the opening decision.
    ///
    /// Call [`advance`](Self::advance) to progress forced and native Teacher
    /// turns to the first non-forced selector decision or terminal settlement.
    /// A failed reset leaves the previous game untouched.
    #[pyo3(signature = (seed))]
    fn reset_fast(&mut self, py: Python<'_>, seed: u64) -> PyResult<()> {
        self.reset_game(py, seed, false)?;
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
        self.commit_pending(py, decision_id, candidate_index, true)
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
        self.commit_pending(py, decision_id, candidate_index, false)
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
        self.check_active()?;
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
                    let accepted = self.accepted();
                    let decision_id = make_decision_id(self.generation, self.sequence);
                    let game = self.game.as_mut().expect("game is present");
                    let Some(decision) = game.next_player_decision() else {
                        return game
                            .result()
                            .copied()
                            .map(NextOutcome::Terminal)
                            .ok_or(NativeError::MissingTerminalResult);
                    };
                    if accepted >= self.decision_limit {
                        return Err(NativeError::Limit {
                            seed: self.seed,
                            limit: self.decision_limit,
                            accepted,
                            decision_id,
                        });
                    }
                    let seat = decision.actor();
                    let stage = stage_id(decision.stage());
                    if let Some(sole) = sole_action_for(&decision) {
                        self.submit(seat, stage, sole, true)?;
                        continue;
                    }
                    if (teacher_mask & (1 << seat.index())) != 0 {
                        let started = measure_teacher.then(Instant::now);
                        let legacy = decision.as_v1_decision();
                        let action = canonicalize(teacher.choose(&legacy));
                        let elapsed = started.map_or(0.0, |start| start.elapsed().as_secs_f64());
                        self.submit(seat, stage, action, false)?;
                        self.counters.record_teacher(seat.index(), elapsed);
                        continue;
                    }
                    return Ok(NextOutcome::Decision(
                        EncodedSnapshot::capture(
                            &decision,
                            decision_id,
                            self.seat_encodings,
                            self.paired,
                        )
                        .map_err(NativeError::Rule)?,
                    ));
                }
            })
            .map_err(NativeError::into_py_err)?;
        self.expose(py, outcome)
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
        self.check_active()?;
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
                        pending.decision_id,
                        self.seed,
                        self.accepted()
                    ))
                })
        })
        .map_err(NativeError::into_py_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Env(started={}, decision_limit={}, encoding_version={:?}, paired={}, seed={}, accepted={})",
            self.game.is_some(),
            self.decision_limit,
            self.encoding_version(),
            self.paired,
            self.seed,
            self.accepted()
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
    use sichuan_mahjong_neural::encoding::{encode, sole_action};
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

    #[test]
    fn paired_encoding_candidates_align_across_all_decision_stages() {
        use sichuan_mahjong_neural::collection::stage_id;
        use sichuan_mahjong_neural::encoding_v2::encode_decision as encode_decision_v2;
        use sichuan_mahjong_sim::DecisionObservation;
        use sichuan_mahjong_sim::PlayerObservation;

        use crate::snapshot::verify_paired_candidates;

        // Seed 61 with aggressive claim/kong script visits all five decision stages:
        // Exchange, MissingSuit, Turn, DiscardResponse, AddedKongResponse.
        let mut stages_seen = [0usize; 5];
        let mut total_decisions = 0usize;
        let mut non_forced_decisions = 0usize;
        let mut policy = HeuristicPolicy::new();

        for seed in [0u64, 7, 17, 61, 101] {
            let mut game = Game::with_history(seed);
            let mut seq = 1u64;
            while let Some(decision) = game.next_player_decision() {
                let stage_idx = usize::from(stage_id(decision.stage()));
                stages_seen[stage_idx] += 1;
                total_decisions += 1;

                let v1 = encode(&decision.as_v1_decision());
                let v2 = encode_decision_v2(&decision);
                verify_paired_candidates(&v1, &v2, seq)
                    .expect("paired v1 and v2 canonical candidates must align");
                if v1.candidates.len() > 1 {
                    non_forced_decisions += 1;
                }

                let action = if seed == 61 {
                    match decision.legal_actions() {
                        LegalActions::Exchange { .. } => v1.candidates[0].action,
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
                } else {
                    policy.choose(&decision.as_v1_decision())
                };
                let seat = decision.actor();
                game.submit(seat, action).expect("legal action");
                seq += 1;
            }
        }
        assert!(total_decisions > 0);
        assert!(non_forced_decisions > 0);
        for (stage, &count) in stages_seen.iter().enumerate() {
            assert!(
                count > 0,
                "expected to observe stage {stage} in paired candidate alignment test"
            );
        }
    }

    #[test]
    fn verify_paired_candidates_rejects_count_order_and_action_mismatches() {
        use sichuan_mahjong_neural::encoding_v2::encode_decision as encode_decision_v2;

        use crate::snapshot::verify_paired_candidates;

        let mut game = Game::with_history(7);
        let decision = game.next_player_decision().expect("opening decision");
        let v1 = encode(&decision.as_v1_decision());
        let v2 = encode_decision_v2(&decision);
        assert!(v1.candidates.len() >= 2);
        verify_paired_candidates(&v1, &v2, 1).expect("identical candidates pass");

        let mut truncated = v2.clone();
        truncated.candidates.pop();
        let err = verify_paired_candidates(&v1, &truncated, 1).unwrap_err();
        assert!(err.contains("count mismatch"), "unexpected error: {err}");

        let mut swapped = v2.clone();
        swapped.candidates.swap(0, 1);
        let err = verify_paired_candidates(&v1, &swapped, 1).unwrap_err();
        assert!(
            err.contains("candidate mismatch"),
            "unexpected error: {err}"
        );

        let mut empty_v1 = v1.clone();
        let mut empty_v2 = v2.clone();
        empty_v1.candidates.clear();
        empty_v2.candidates.clear();
        let err = verify_paired_candidates(&empty_v1, &empty_v2, 1).unwrap_err();
        assert!(err.contains("zero candidates"), "unexpected error: {err}");
    }
}
