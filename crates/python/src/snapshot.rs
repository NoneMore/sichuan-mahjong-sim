use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sichuan_mahjong_neural::collection::{
    action_kind_id, encode_action, stage_id, ACTION_KIND_NAMES,
};
use sichuan_mahjong_neural::encoding::{
    encode, Candidate, EncodedDecision, StateFeatures, ACTION_WIDTH, STATE_WIDTH,
};
use sichuan_mahjong_neural::encoding_v2::{
    encode_decision as encode_decision_v2, EncodedDecisionV2, PackedDecisionV2,
    CANDIDATE_FEATURE_WIDTH, ENCODING_V2_VERSION, HISTORY_FEATURE_WIDTH, PLAYER_FEATURE_WIDTH,
    PLAYER_TOKEN_COUNT, TILE_FEATURE_WIDTH, TILE_TOKEN_COUNT,
};
use sichuan_mahjong_sim::{
    Action, EndReason, Game, GameResult, PlayerDecision, PlayerObservation, Seat, OPPONENT_COUNT,
};

const STAGE_COUNT: usize = 5;
const ACTION_KIND_COUNT: usize = ACTION_KIND_NAMES.len();

/// Per-seat decision, forced-breakdown, and native-teacher counters owned by
/// one [`Env`](crate::env::Env) across a single game.
#[derive(Clone, Copy, Default)]
pub(super) struct GameCounters {
    decisions_by_seat: [u64; 4],
    teacher_queries_by_seat: [u64; 4],
    teacher_seconds_by_seat: [f64; 4],
    forced_stages_by_seat: [[u64; STAGE_COUNT]; 4],
    forced_action_kinds_by_seat: [[u64; ACTION_KIND_COUNT]; 4],
}

impl GameCounters {
    pub(super) fn record_decision(
        &mut self,
        seat: usize,
        stage: u8,
        action: &Action,
        forced: bool,
    ) {
        self.decisions_by_seat[seat] += 1;
        if forced {
            self.forced_stages_by_seat[seat][usize::from(stage)] += 1;
            self.forced_action_kinds_by_seat[seat][usize::from(action_kind_id(action))] += 1;
        }
    }

    pub(super) fn record_teacher(&mut self, seat: usize, elapsed_seconds: f64) {
        self.teacher_queries_by_seat[seat] += 1;
        self.teacher_seconds_by_seat[seat] += elapsed_seconds;
    }
}

/// Cached canonical actions and identity for the currently exposed pending
/// decision. Numeric feature buffers are written straight into NumPy arrays and
/// are not retained on the Rust handle.
pub(super) struct PendingDecision {
    pub(super) decision_id: u64,
    pub(super) actor_seat: u8,
    pub(super) stage: u8,
    pub(super) candidate_actions: Vec<Action>,
}

#[allow(clippy::large_enum_variant)]
enum EncodedPayload {
    V1(EncodedDecision),
    V2(PackedDecisionV2),
    Paired(EncodedDecision, PackedDecisionV2),
}

/// Verifies that Encoding v1 and Encoding v2 produced identical canonical
/// semantic candidates in the exact same local index order.
pub(super) fn verify_paired_candidates(
    v1: &EncodedDecision,
    v2: &EncodedDecisionV2,
    decision_id: u64,
) -> Result<(), String> {
    if v1.candidates.len() != v2.candidates.len() {
        return Err(format!(
            "paired encoding candidate count mismatch at decision {decision_id}: v1={}, v2={}",
            v1.candidates.len(),
            v2.candidates.len()
        ));
    }
    if v1.candidates.is_empty() {
        return Err(format!(
            "paired encoding produced zero candidates at decision {decision_id}"
        ));
    }
    for (index, (left, right)) in v1.candidates.iter().zip(v2.candidates.iter()).enumerate() {
        if left.action != right.action {
            return Err(format!(
                "paired encoding candidate mismatch at decision {decision_id}, index {index}: \
                 v1={:?}, v2={:?}",
                left.action, right.action
            ));
        }
    }
    Ok(())
}

/// Pure-Rust encoded snapshot built without holding the GIL, then materialized
/// directly into owned NumPy arrays under the GIL.
pub(super) struct EncodedSnapshot {
    pending: PendingDecision,
    payload: EncodedPayload,
}

impl EncodedSnapshot {
    pub(super) fn capture(
        decision: &PlayerDecision<'_>,
        decision_id: u64,
        seat_encodings: [u32; 4],
        paired: bool,
    ) -> Result<Self, String> {
        let actor = decision.actor().index();
        let (payload, candidate_actions) = if paired {
            let v1 = encode(&decision.as_v1_decision());
            let v2 = encode_decision_v2(decision);
            verify_paired_candidates(&v1, &v2, decision_id)?;
            let packed = PackedDecisionV2::from_encoded(&v2);
            let actions = v1.candidates.iter().map(|c| c.action).collect();
            (EncodedPayload::Paired(v1, packed), actions)
        } else if seat_encodings[actor] == ENCODING_V2_VERSION {
            let encoded = encode_decision_v2(decision);
            let packed = PackedDecisionV2::from_encoded(&encoded);
            let actions = encoded.candidates.into_iter().map(|c| c.action).collect();
            (EncodedPayload::V2(packed), actions)
        } else {
            let encoded = encode(&decision.as_v1_decision());
            let actions = encoded.candidates.iter().map(|c| c.action).collect();
            (EncodedPayload::V1(encoded), actions)
        };
        Ok(Self {
            pending: PendingDecision {
                decision_id,
                actor_seat: actor as u8,
                stage: stage_id(decision.stage()),
                candidate_actions,
            },
            payload,
        })
    }

    pub(super) fn into_python(self, py: Python<'_>) -> PyResult<(PendingDecision, Py<PyAny>)> {
        let pending = self.pending;
        let object = match self.payload {
            EncodedPayload::V1(encoded) => {
                Py::new(py, build_v1_decision(py, &pending, &encoded))?.into_any()
            }
            EncodedPayload::V2(packed) => {
                Py::new(py, build_v2_decision(py, &pending, &packed))?.into_any()
            }
            EncodedPayload::Paired(encoded, packed) => {
                let v1 = Py::new(py, build_v1_decision(py, &pending, &encoded))?;
                let v2 = Py::new(py, build_v2_decision(py, &pending, &packed))?;
                let decision = PairedDecision {
                    decision_id: pending.decision_id,
                    actor_seat: pending.actor_seat,
                    stage: pending.stage,
                    candidate_count: pending.candidate_actions.len(),
                    v1,
                    v2,
                };
                Py::new(py, decision)?.into_any()
            }
        };
        Ok((pending, object))
    }
}

fn build_v1_decision(
    py: Python<'_>,
    pending: &PendingDecision,
    encoded: &EncodedDecision,
) -> Decision {
    Decision {
        decision_id: pending.decision_id,
        actor_seat: pending.actor_seat,
        stage: pending.stage,
        candidate_count: pending.candidate_actions.len(),
        state: state_array(py, &encoded.state),
        candidate_features: candidate_array(py, &encoded.candidates),
    }
}

fn build_v2_decision(
    py: Python<'_>,
    pending: &PendingDecision,
    packed: &PackedDecisionV2,
) -> DecisionV2 {
    DecisionV2 {
        decision_id: pending.decision_id,
        actor_seat: pending.actor_seat,
        stage: pending.stage,
        candidate_count: packed.candidate_count,
        history_len: packed.observation.history_len,
        tiles: u8_2d_array(
            py,
            TILE_TOKEN_COUNT,
            TILE_FEATURE_WIDTH,
            &packed.observation.tiles,
        ),
        players: u8_2d_array(
            py,
            PLAYER_TOKEN_COUNT,
            PLAYER_FEATURE_WIDTH,
            &packed.observation.players,
        ),
        player_scores: PyArray1::from_slice(py, &packed.observation.player_scores).unbind(),
        global_features: PyArray1::from_slice(py, &packed.observation.global_features).unbind(),
        history: u8_2d_array(
            py,
            packed.observation.history_len as usize,
            HISTORY_FEATURE_WIDTH,
            &packed.observation.history,
        ),
        candidates: u8_2d_array(
            py,
            packed.candidate_count,
            CANDIDATE_FEATURE_WIDTH,
            &packed.candidates,
        ),
    }
}

/// Training-only privileged snapshot captured from [`Game::training_hidden_view`].
///
/// Arrays are relative to the deciding actor and contain only concealed hands,
/// passed-Hu locks, and completed exchange triples. They deliberately exclude
/// the ordered wall, future draws, and RNG state. Inference policies never
/// receive this object; it is delivered separately to training observers.
#[pyclass(module = "mahjong_eval._native", frozen)]
pub(super) struct TrainingHidden {
    /// Concealed hand counts, `uint8[4, 27]` in relative seat order.
    #[pyo3(get)]
    hand_counts: Py<PyArray2<u8>>,
    /// Passed-Hu lock flags, `uint8[4]` in relative seat order.
    #[pyo3(get)]
    pass_locks: Py<PyArray1<u8>>,
    /// Completed exchange triples in relative seat order, `uint8[4, 3]`.
    /// Entries are tile IDs `0..=26` or sentinel `27` before exchange completion.
    #[pyo3(get)]
    exchanges: Py<PyArray2<u8>>,
    /// Whether all four seats completed the opening exchange.
    #[pyo3(get)]
    exchange_complete: bool,
}

#[pymethods]
impl TrainingHidden {
    fn __repr__(&self) -> String {
        format!(
            "TrainingHidden(exchange_complete={})",
            self.exchange_complete
        )
    }
}

/// Snapshots training-only hidden facts for `actor` at the current decision.
///
/// Uses [`Game::training_hidden_view`] and exposes neither wall order nor any
/// future information. Seat-indexed fields are rotated into actor-relative order.
pub(super) fn capture_training_hidden(
    py: Python<'_>,
    game: &Game,
    actor: Seat,
) -> PyResult<Py<TrainingHidden>> {
    const SENTINEL: u8 = TILE_TOKEN_COUNT as u8;
    let hidden = game.training_hidden_view();
    let actor_index = actor.index();
    let pass_locks_raw = hidden.pass_locks();
    let exchanges_raw = hidden.completed_exchanges();
    let mut hand_counts = [0u8; PLAYER_TOKEN_COUNT * TILE_TOKEN_COUNT];
    let mut pass_locks = [0u8; PLAYER_TOKEN_COUNT];
    let mut exchanges = [SENTINEL; PLAYER_TOKEN_COUNT * 3];
    for relative in 0..PLAYER_TOKEN_COUNT {
        let absolute = (actor_index + relative) % PLAYER_TOKEN_COUNT;
        let seat = Seat::new(absolute).expect("relative seat stays in range");
        let start = relative * TILE_TOKEN_COUNT;
        hand_counts[start..start + TILE_TOKEN_COUNT].copy_from_slice(hidden.hand(seat).counts());
        pass_locks[relative] = u8::from(pass_locks_raw[absolute]);
        if let Some(completed) = exchanges_raw {
            for index in 0..3 {
                exchanges[relative * 3 + index] = completed[absolute][index].index();
            }
        }
    }
    let object = TrainingHidden {
        hand_counts: u8_2d_array(py, PLAYER_TOKEN_COUNT, TILE_TOKEN_COUNT, &hand_counts),
        pass_locks: PyArray1::from_slice(py, &pass_locks).unbind(),
        exchanges: u8_2d_array(py, PLAYER_TOKEN_COUNT, 3, &exchanges),
        exchange_complete: exchanges_raw.is_some(),
    };
    Py::new(py, object)
}

/// Training-only actor-relative belief supervision targets captured from
/// [`Game::training_belief_targets`].
///
/// Relative opponent axis `0..3` is ordered clockwise from the deciding actor:
/// `0 = NextClockwise`, `1 = Opposite`, `2 = PreviousClockwise`.
/// Inference policies never receive this object; it is delivered separately to
/// training belief observers.
#[pyclass(module = "mahjong_eval._native", frozen)]
pub(super) struct TrainingBeliefTargets {
    /// Opponents' concealed tile counts, `uint8[3, 27]`, values `0..=4`.
    #[pyo3(get)]
    opponent_hand_counts: Py<PyArray2<u8>>,
    /// Active (not-yet-won) opponent mask, `bool[3]`.
    #[pyo3(get)]
    opponent_active_mask: Py<PyArray1<bool>>,
    /// Wait/tenpai/Hu-target validity mask per opponent, `bool[3]`.
    #[pyo3(get)]
    opponent_wait_mask: Py<PyArray1<bool>>,
    /// Pure winning-shape tenpai flags per opponent, `bool[3]`.
    #[pyo3(get)]
    opponent_shape_tenpai: Py<PyArray1<bool>>,
    /// Pure winning-shape waits per opponent and tile, `bool[3, 27]`.
    #[pyo3(get)]
    opponent_shape_waits: Py<PyArray2<bool>>,
    /// Rule-legal Hu-ready flags per opponent, `bool[3]`.
    #[pyo3(get)]
    opponent_legal_hu_ready: Py<PyArray1<bool>>,
    /// Rule-legal Hu waits per opponent and tile, `bool[3, 27]`.
    #[pyo3(get)]
    opponent_legal_hu_waits: Py<PyArray2<bool>>,
    /// Whether tile-level legal deal-in danger labels are valid (`Turn` only).
    #[pyo3(get)]
    deal_in_danger_valid: bool,
    /// Per-tile binary legal deal-in danger, `bool[27]`.
    #[pyo3(get)]
    tile_deal_in_danger: Py<PyArray1<bool>>,
    /// Per-tile count of opponents who can legally Hu (`0..=3`), `uint8[27]`.
    #[pyo3(get)]
    tile_deal_in_count: Py<PyArray1<u8>>,
}

#[pymethods]
impl TrainingBeliefTargets {
    fn __repr__(&self) -> String {
        format!(
            "TrainingBeliefTargets(deal_in_danger_valid={})",
            self.deal_in_danger_valid
        )
    }
}

/// Snapshots training-only belief supervision targets for `actor` at the
/// current pending decision.
pub(super) fn capture_training_belief_targets(
    py: Python<'_>,
    game: &Game,
    actor: Seat,
) -> PyResult<Py<TrainingBeliefTargets>> {
    let targets = game.training_belief_targets(actor).ok_or_else(|| {
        crate::EnvironmentStateError::new_err("terminal game has no belief targets")
    })?;
    let mut hand_counts = [0u8; OPPONENT_COUNT * TILE_TOKEN_COUNT];
    let mut shape_waits = [false; OPPONENT_COUNT * TILE_TOKEN_COUNT];
    let mut legal_waits = [false; OPPONENT_COUNT * TILE_TOKEN_COUNT];
    for opp in 0..OPPONENT_COUNT {
        let start = opp * TILE_TOKEN_COUNT;
        let end = start + TILE_TOKEN_COUNT;
        hand_counts[start..end].copy_from_slice(&targets.opponent_hand_counts[opp]);
        shape_waits[start..end].copy_from_slice(&targets.opponent_shape_waits[opp]);
        legal_waits[start..end].copy_from_slice(&targets.opponent_legal_hu_waits[opp]);
    }
    let object = TrainingBeliefTargets {
        opponent_hand_counts: u8_2d_array(py, OPPONENT_COUNT, TILE_TOKEN_COUNT, &hand_counts),
        opponent_active_mask: PyArray1::from_slice(py, &targets.opponent_active_mask).unbind(),
        opponent_wait_mask: PyArray1::from_slice(py, &targets.opponent_wait_mask).unbind(),
        opponent_shape_tenpai: PyArray1::from_slice(py, &targets.opponent_shape_tenpai).unbind(),
        opponent_shape_waits: bool_2d_array(py, OPPONENT_COUNT, TILE_TOKEN_COUNT, &shape_waits),
        opponent_legal_hu_ready: PyArray1::from_slice(py, &targets.opponent_legal_hu_ready)
            .unbind(),
        opponent_legal_hu_waits: bool_2d_array(py, OPPONENT_COUNT, TILE_TOKEN_COUNT, &legal_waits),
        deal_in_danger_valid: targets.deal_in_danger_valid,
        tile_deal_in_danger: PyArray1::from_slice(py, &targets.tile_deal_in_danger).unbind(),
        tile_deal_in_count: PyArray1::from_slice(py, &targets.tile_deal_in_count).unbind(),
    };
    Py::new(py, object)
}

/// One pending Encoding v1 decision with an owned, player-visible numeric
/// snapshot.
///
/// `state` is a C-contiguous `float32` array of width `STATE_WIDTH`.
/// `candidate_features` is a C-contiguous `float32` array with one row per
/// canonical candidate and width [`CANDIDATE_WIDTH`]. Both arrays own their
/// data independently of the game; mutating them cannot change the game.
#[pyclass(module = "mahjong_eval._native", frozen)]
pub(super) struct Decision {
    /// Reset generation and decision sequence, packed into one nonnegative ID.
    #[pyo3(get)]
    decision_id: u64,
    /// Deciding seat in `0..=3`.
    #[pyo3(get)]
    actor_seat: u8,
    /// Frozen v1 stage code in `0..=4`.
    #[pyo3(get)]
    stage: u8,
    /// Number of canonical candidate rows.
    #[pyo3(get)]
    candidate_count: usize,
    state: Py<PyArray1<f32>>,
    candidate_features: Py<PyArray2<f32>>,
}

#[pymethods]
impl Decision {
    /// Encoded state of shape `(STATE_WIDTH,)`, dtype `float32`.
    #[getter]
    fn state(&self, py: Python<'_>) -> Py<PyArray1<f32>> {
        self.state.clone_ref(py)
    }

    /// Candidate features of shape `(candidate_count, CANDIDATE_WIDTH)`,
    /// dtype `float32`.
    #[getter]
    fn candidate_features(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.candidate_features.clone_ref(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "Decision(decision_id={}, actor_seat={}, stage={}, candidate_count={})",
            self.decision_id, self.actor_seat, self.stage, self.candidate_count
        )
    }
}

/// One pending Encoding v2 decision with owned, player-visible structured
/// integer NumPy arrays.
///
/// Every array is C-contiguous and owns its memory independently of the game;
/// mutating any array cannot change authoritative simulator state.
#[pyclass(module = "mahjong_eval._native", frozen)]
pub(super) struct DecisionV2 {
    /// Reset generation and decision sequence, packed into one nonnegative ID.
    #[pyo3(get)]
    decision_id: u64,
    /// Deciding seat in `0..=3`.
    #[pyo3(get)]
    actor_seat: u8,
    /// Frozen stage code in `0..=4`.
    #[pyo3(get)]
    stage: u8,
    /// Number of canonical candidate rows.
    #[pyo3(get)]
    candidate_count: usize,
    /// Number of chronological history event rows (`history.shape[0]`).
    #[pyo3(get)]
    history_len: i32,
    #[pyo3(get)]
    tiles: Py<PyArray2<u8>>,
    #[pyo3(get)]
    players: Py<PyArray2<u8>>,
    #[pyo3(get)]
    player_scores: Py<PyArray1<i32>>,
    #[pyo3(get)]
    global_features: Py<PyArray1<u8>>,
    #[pyo3(get)]
    history: Py<PyArray2<u8>>,
    #[pyo3(get)]
    candidates: Py<PyArray2<u8>>,
}

#[pymethods]
impl DecisionV2 {
    /// Encoding contract version (`2`).
    #[getter]
    fn encoding_version(&self) -> u32 {
        ENCODING_V2_VERSION
    }

    fn __repr__(&self) -> String {
        format!(
            "DecisionV2(decision_id={}, actor_seat={}, stage={}, candidate_count={}, history_len={})",
            self.decision_id,
            self.actor_seat,
            self.stage,
            self.candidate_count,
            self.history_len
        )
    }
}

/// One pending decision simultaneously encoded as both Encoding v1 and
/// Encoding v2 from the exact same `PlayerDecision`, with verified canonical
/// candidate alignment.
#[pyclass(module = "mahjong_eval._native", frozen)]
pub(super) struct PairedDecision {
    /// Reset generation and decision sequence, packed into one nonnegative ID.
    #[pyo3(get)]
    decision_id: u64,
    /// Deciding seat in `0..=3`.
    #[pyo3(get)]
    actor_seat: u8,
    /// Frozen v1 stage code in `0..=4`.
    #[pyo3(get)]
    stage: u8,
    /// Number of canonical candidate rows (identical across v1 and v2).
    #[pyo3(get)]
    candidate_count: usize,
    #[pyo3(get)]
    v1: Py<Decision>,
    #[pyo3(get)]
    v2: Py<DecisionV2>,
}

#[pymethods]
impl PairedDecision {
    fn __repr__(&self) -> String {
        format!(
            "PairedDecision(decision_id={}, actor_seat={}, stage={}, candidate_count={})",
            self.decision_id, self.actor_seat, self.stage, self.candidate_count
        )
    }
}

type StageRow = (u64, u64, u64, u64, u64);
type ActionKindRow = (u64, u64, u64, u64, u64, u64, u64, u64, u64);

fn stage_row(counts: [u64; STAGE_COUNT]) -> StageRow {
    (counts[0], counts[1], counts[2], counts[3], counts[4])
}

fn action_kind_row(counts: [u64; ACTION_KIND_COUNT]) -> ActionKindRow {
    (
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7],
        counts[8],
    )
}

/// Terminal settlement of one environment game.
#[pyclass(module = "mahjong_eval._native", frozen)]
pub(super) struct Terminal {
    /// Seed of the game that ended.
    #[pyo3(get)]
    seed: u64,
    /// Number of accepted decisions, including forced single-candidate choices.
    #[pyo3(get)]
    decisions: u64,
    /// Why the game ended: `three_winners` or `wall_exhausted`.
    #[pyo3(get)]
    end_reason: &'static str,
    scores: [i32; 4],
    winners: [bool; 4],
    counters: GameCounters,
}

#[pymethods]
impl Terminal {
    /// Net score by seat, summing to zero.
    #[getter]
    fn scores(&self) -> (i32, i32, i32, i32) {
        (
            self.scores[0],
            self.scores[1],
            self.scores[2],
            self.scores[3],
        )
    }

    /// Whether each seat won during the game.
    #[getter]
    fn winners(&self) -> (bool, bool, bool, bool) {
        (
            self.winners[0],
            self.winners[1],
            self.winners[2],
            self.winners[3],
        )
    }

    /// Accepted decisions by seat, including forced choices.
    #[getter]
    fn decisions_by_seat(&self) -> (u64, u64, u64, u64) {
        let d = self.counters.decisions_by_seat;
        (d[0], d[1], d[2], d[3])
    }

    /// Forced single-candidate decisions by seat.
    #[getter]
    fn forced_by_seat(&self) -> (u64, u64, u64, u64) {
        let [a, b, c, d] = self
            .counters
            .forced_stages_by_seat
            .map(|row| row.iter().sum());
        (a, b, c, d)
    }

    /// Non-forced native teacher decisions resolved inside `advance`, by seat.
    #[getter]
    fn teacher_queries_by_seat(&self) -> (u64, u64, u64, u64) {
        let q = self.counters.teacher_queries_by_seat;
        (q[0], q[1], q[2], q[3])
    }

    /// Native teacher `choose` wall seconds accumulated inside `advance`, by seat.
    #[getter]
    fn teacher_seconds_by_seat(&self) -> (f64, f64, f64, f64) {
        let s = self.counters.teacher_seconds_by_seat;
        (s[0], s[1], s[2], s[3])
    }

    /// Forced decisions by seat and v1 stage code (`0..5`).
    #[getter]
    fn forced_stages_by_seat(&self) -> (StageRow, StageRow, StageRow, StageRow) {
        let rows = self.counters.forced_stages_by_seat;
        (
            stage_row(rows[0]),
            stage_row(rows[1]),
            stage_row(rows[2]),
            stage_row(rows[3]),
        )
    }

    /// Forced decisions by seat and v1 action kind code (`0..9`).
    #[getter]
    fn forced_action_kinds_by_seat(
        &self,
    ) -> (ActionKindRow, ActionKindRow, ActionKindRow, ActionKindRow) {
        let rows = self.counters.forced_action_kinds_by_seat;
        (
            action_kind_row(rows[0]),
            action_kind_row(rows[1]),
            action_kind_row(rows[2]),
            action_kind_row(rows[3]),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "Terminal(seed={}, decisions={}, end_reason={}, scores={:?}, winners={:?})",
            self.seed, self.decisions, self.end_reason, self.scores, self.winners
        )
    }
}

/// Builds a terminal result object owned by Python.
pub(super) fn terminal_object(
    py: Python<'_>,
    seed: u64,
    decisions: u64,
    result: &GameResult,
    counters: GameCounters,
) -> PyResult<Py<PyAny>> {
    let terminal = Terminal {
        seed,
        decisions,
        end_reason: end_reason_name(result.end_reason),
        scores: result.scores,
        winners: result.winners,
        counters,
    };
    Ok(Py::new(py, terminal)?.into_any())
}

fn end_reason_name(reason: EndReason) -> &'static str {
    match reason {
        EndReason::ThreeWinners => "three_winners",
        EndReason::WallExhausted => "wall_exhausted",
    }
}

pub(super) fn action_dict(py: Python<'_>, action: Action) -> PyResult<Py<PyDict>> {
    let kind_id = action_kind_id(&action);
    let wire: Vec<i64> = encode_action(action).into_iter().map(i64::from).collect();
    let dict = PyDict::new(py);
    dict.set_item("kind", ACTION_KIND_NAMES[usize::from(kind_id)])?;
    dict.set_item("kind_id", kind_id)?;
    dict.set_item("wire", wire)?;
    Ok(dict.unbind())
}

pub(super) fn set_terminal_fields(
    dict: &Bound<'_, PyDict>,
    decisions: u64,
    result: &GameResult,
) -> PyResult<()> {
    dict.set_item("decisions", decisions)?;
    dict.set_item(
        "scores",
        (
            result.scores[0],
            result.scores[1],
            result.scores[2],
            result.scores[3],
        ),
    )?;
    dict.set_item(
        "winners",
        (
            result.winners[0],
            result.winners[1],
            result.winners[2],
            result.winners[3],
        ),
    )?;
    dict.set_item("end_reason", end_reason_name(result.end_reason))?;
    Ok(())
}

/// Writes state values directly into a NumPy-owned array (`OWNDATA`, `base is None`).
fn state_array(py: Python<'_>, state: &StateFeatures) -> Py<PyArray1<f32>> {
    let flat = state.flatten();
    let array = PyArray1::<f32>::zeros(py, [STATE_WIDTH], false);
    {
        let mut writable = array.readwrite();
        writable
            .as_slice_mut()
            .expect("new state array is contiguous")
            .copy_from_slice(&flat);
    }
    array.unbind()
}

/// Writes canonical candidate rows directly into a NumPy-owned C-contiguous array.
fn candidate_array(py: Python<'_>, candidates: &[Candidate]) -> Py<PyArray2<f32>> {
    let array = PyArray2::<f32>::zeros(py, [candidates.len(), ACTION_WIDTH], false);
    {
        let mut writable = array.readwrite();
        let slice = writable
            .as_slice_mut()
            .expect("new candidate array is contiguous");
        for (row, candidate) in slice.chunks_exact_mut(ACTION_WIDTH).zip(candidates.iter()) {
            row.copy_from_slice(&candidate.features.flatten());
        }
    }
    array.unbind()
}

fn u8_2d_array(py: Python<'_>, rows: usize, cols: usize, data: &[u8]) -> Py<PyArray2<u8>> {
    debug_assert_eq!(rows * cols, data.len());
    let array = PyArray2::<u8>::zeros(py, [rows, cols], false);
    if !data.is_empty() {
        let mut writable = array.readwrite();
        writable
            .as_slice_mut()
            .expect("new 2d u8 array is contiguous")
            .copy_from_slice(data);
    }
    array.unbind()
}

fn bool_2d_array(py: Python<'_>, rows: usize, cols: usize, data: &[bool]) -> Py<PyArray2<bool>> {
    debug_assert_eq!(rows * cols, data.len());
    let array = PyArray2::<bool>::zeros(py, [rows, cols], false);
    if !data.is_empty() {
        let mut writable = array.readwrite();
        writable
            .as_slice_mut()
            .expect("new 2d bool array is contiguous")
            .copy_from_slice(data);
    }
    array.unbind()
}
