use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sichuan_mahjong_neural::collection::{
    action_kind_id, encode_action, stage_id, ACTION_KIND_NAMES,
};
use sichuan_mahjong_neural::encoding::{
    encode, Candidate, EncodedDecision, StateFeatures, ACTION_WIDTH, STATE_WIDTH,
};
use sichuan_mahjong_neural::encoding_v2::{
    encode_decision as encode_decision_v2, pack_candidate_padding, pack_history_padding,
    PackedDecisionV2, CANDIDATE_FEATURE_WIDTH, CANDIDATE_FIELD_NAMES, ENCODING_V2_VERSION,
    GLOBAL_FEATURE_WIDTH, GLOBAL_FIELD_NAMES, HISTORY_FEATURE_WIDTH, HISTORY_FIELD_NAMES,
    MAX_ACTION_TILES, MELD_SLOT_COUNT, PLAYER_FEATURE_WIDTH, PLAYER_FIELD_NAMES,
    PLAYER_TOKEN_COUNT, TENSOR_V2_CONTRACT_VERSION, TILE_FEATURE_WIDTH, TILE_FIELD_NAMES,
    TILE_TOKEN_COUNT, VOCABULARY_CONTRACTS,
};
use sichuan_mahjong_sim::{
    Action, Decision as GameDecision, EndReason, GameResult, PlayerDecision, PlayerObservation,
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
}

/// Pure-Rust encoded snapshot built without holding the GIL, then materialized
/// directly into owned NumPy arrays under the GIL.
pub(super) struct EncodedSnapshot {
    pending: PendingDecision,
    payload: EncodedPayload,
}

impl EncodedSnapshot {
    pub(super) fn capture_v1(decision: &GameDecision<'_>, decision_id: u64) -> Self {
        let encoded = encode(decision);
        let candidate_actions = encoded
            .candidates
            .iter()
            .map(|candidate| candidate.action)
            .collect();
        let pending = PendingDecision {
            decision_id,
            actor_seat: decision.seat.index() as u8,
            stage: stage_id(decision.observation.stage),
            candidate_actions,
        };
        Self {
            pending,
            payload: EncodedPayload::V1(encoded),
        }
    }

    pub(super) fn capture_v2(decision: &PlayerDecision<'_>, decision_id: u64) -> Self {
        let encoded = encode_decision_v2(decision);
        let candidate_actions = encoded
            .candidates
            .iter()
            .map(|candidate| candidate.action)
            .collect();
        let packed = PackedDecisionV2::from_encoded(&encoded);
        let pending = PendingDecision {
            decision_id,
            actor_seat: decision.actor().index() as u8,
            stage: stage_id(decision.stage()),
            candidate_actions,
        };
        Self {
            pending,
            payload: EncodedPayload::V2(packed),
        }
    }

    pub(super) fn capture_for_seat(
        decision: &PlayerDecision<'_>,
        decision_id: u64,
        encoding_version: u32,
    ) -> Self {
        if encoding_version == ENCODING_V2_VERSION {
            Self::capture_v2(decision, decision_id)
        } else {
            let legacy = decision.as_v1_decision();
            Self::capture_v1(&legacy, decision_id)
        }
    }

    pub(super) fn into_python(self, py: Python<'_>) -> PyResult<(PendingDecision, Py<PyAny>)> {
        let object = match self.payload {
            EncodedPayload::V1(encoded) => {
                let decision = Decision {
                    decision_id: self.pending.decision_id,
                    actor_seat: self.pending.actor_seat,
                    stage: self.pending.stage,
                    candidate_count: self.pending.candidate_actions.len(),
                    state: state_array(py, &encoded.state),
                    candidate_features: candidate_array(py, &encoded.candidates),
                };
                Py::new(py, decision)?.into_any()
            }
            EncodedPayload::V2(packed) => {
                let decision = DecisionV2 {
                    decision_id: self.pending.decision_id,
                    actor_seat: self.pending.actor_seat,
                    stage: self.pending.stage,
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
                    player_scores: i32_1d_array(py, &packed.observation.player_scores),
                    global_features: u8_1d_array(py, &packed.observation.global_features),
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
                };
                Py::new(py, decision)?.into_any()
            }
        };
        Ok((self.pending, object))
    }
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
    tiles: Py<PyArray2<u8>>,
    players: Py<PyArray2<u8>>,
    player_scores: Py<PyArray1<i32>>,
    global_features: Py<PyArray1<u8>>,
    history: Py<PyArray2<u8>>,
    candidates: Py<PyArray2<u8>>,
}

#[pymethods]
impl DecisionV2 {
    /// Encoding contract version (`2`).
    #[getter]
    fn encoding_version(&self) -> u32 {
        ENCODING_V2_VERSION
    }

    /// Per-tile structured features of shape `(27, 27)`, dtype `uint8`.
    #[getter]
    fn tiles(&self, py: Python<'_>) -> Py<PyArray2<u8>> {
        self.tiles.clone_ref(py)
    }

    /// Per-player structured features of shape `(4, 21)`, dtype `uint8`.
    #[getter]
    fn players(&self, py: Python<'_>) -> Py<PyArray2<u8>> {
        self.players.clone_ref(py)
    }

    /// Exact unclipped net scores by relative seat of shape `(4,)`, dtype `int32`.
    #[getter]
    fn player_scores(&self, py: Python<'_>) -> Py<PyArray1<i32>> {
        self.player_scores.clone_ref(py)
    }

    /// Global structured features of shape `(20,)`, dtype `uint8`.
    #[getter]
    fn global_features(&self, py: Python<'_>) -> Py<PyArray1<u8>> {
        self.global_features.clone_ref(py)
    }

    /// Chronological player-visible history of shape `(history_len, 20)`, dtype `uint8`.
    #[getter]
    fn history(&self, py: Python<'_>) -> Py<PyArray2<u8>> {
        self.history.clone_ref(py)
    }

    /// Canonical candidate intent features of shape `(candidate_count, 6)`, dtype `uint8`.
    #[getter]
    fn candidates(&self, py: Python<'_>) -> Py<PyArray2<u8>> {
        self.candidates.clone_ref(py)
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

/// Builds the Encoding v2 tensor contract dictionary directly from Rust
/// definitions so Python callers can inspect or verify the live native schema.
pub(super) fn encoding_v2_contract_dict(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let root = PyDict::new(py);
    root.set_item("contract_version", TENSOR_V2_CONTRACT_VERSION)?;
    root.set_item("encoding_version", ENCODING_V2_VERSION)?;

    let counts = PyDict::new(py);
    counts.set_item("tile_tokens", TILE_TOKEN_COUNT)?;
    counts.set_item("player_tokens", PLAYER_TOKEN_COUNT)?;
    counts.set_item("meld_slots", MELD_SLOT_COUNT)?;
    counts.set_item("max_action_tiles", MAX_ACTION_TILES)?;
    counts.set_item("ranks", 9usize)?;
    counts.set_item("max_tile_copies", 4usize)?;
    counts.set_item("max_concealed_tiles", 14usize)?;
    counts.set_item("max_wall_tiles", 108usize)?;
    counts.set_item("max_discards", 108usize)?;
    root.set_item("counts", counts)?;

    let tensors = PyDict::new(py);

    let tiles = PyDict::new(py);
    tiles.set_item("dtype", "uint8")?;
    tiles.set_item("shape", vec![TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH])?;
    tiles.set_item("fields", TILE_FIELD_NAMES.to_vec())?;
    tensors.set_item("tiles", tiles)?;

    let players = PyDict::new(py);
    players.set_item("dtype", "uint8")?;
    players.set_item("shape", vec![PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH])?;
    players.set_item("fields", PLAYER_FIELD_NAMES.to_vec())?;
    tensors.set_item("players", players)?;

    let player_scores = PyDict::new(py);
    player_scores.set_item("dtype", "int32")?;
    player_scores.set_item("shape", vec![PLAYER_TOKEN_COUNT])?;
    tensors.set_item("player_scores", player_scores)?;

    let global_features = PyDict::new(py);
    global_features.set_item("dtype", "uint8")?;
    global_features.set_item("shape", vec![GLOBAL_FEATURE_WIDTH])?;
    global_features.set_item("fields", GLOBAL_FIELD_NAMES.to_vec())?;
    tensors.set_item("global_features", global_features)?;

    let history_len = PyDict::new(py);
    history_len.set_item("dtype", "int32")?;
    history_len.set_item("shape", Vec::<usize>::new())?;
    tensors.set_item("history_len", history_len)?;

    let history = PyDict::new(py);
    history.set_item("dtype", "uint8")?;
    history.set_item(
        "shape",
        PyList::new(
            py,
            [
                py.None(),
                HISTORY_FEATURE_WIDTH.into_pyobject(py)?.into_any().unbind(),
            ],
        )?,
    )?;
    history.set_item("fields", HISTORY_FIELD_NAMES.to_vec())?;
    history.set_item("padding_row", PyList::new(py, pack_history_padding())?)?;
    tensors.set_item("history", history)?;

    let history_mask = PyDict::new(py);
    history_mask.set_item("dtype", "bool")?;
    history_mask.set_item("shape", PyList::new(py, [py.None()])?)?;
    tensors.set_item("history_mask", history_mask)?;

    let candidates = PyDict::new(py);
    candidates.set_item("dtype", "uint8")?;
    candidates.set_item(
        "shape",
        PyList::new(
            py,
            [
                py.None(),
                CANDIDATE_FEATURE_WIDTH
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
            ],
        )?,
    )?;
    candidates.set_item("fields", CANDIDATE_FIELD_NAMES.to_vec())?;
    candidates.set_item("padding_row", PyList::new(py, pack_candidate_padding())?)?;
    tensors.set_item("candidates", candidates)?;

    let candidate_mask = PyDict::new(py);
    candidate_mask.set_item("dtype", "bool")?;
    candidate_mask.set_item("shape", PyList::new(py, [py.None()])?)?;
    tensors.set_item("candidate_mask", candidate_mask)?;

    root.set_item("tensors", tensors)?;

    let vocabularies = PyDict::new(py);
    for vocab in VOCABULARY_CONTRACTS {
        let entry = PyDict::new(py);
        entry.set_item("size", vocab.size)?;
        entry.set_item("real_count", vocab.real_count)?;
        entry.set_item("not_applicable", vocab.not_applicable)?;
        entry.set_item("unknown", vocab.unknown)?;
        entry.set_item("padding", vocab.padding)?;
        let values = PyDict::new(py);
        for &(name, id) in vocab.values {
            values.set_item(name, id)?;
        }
        entry.set_item("values", values)?;
        vocabularies.set_item(vocab.name, entry)?;
    }
    root.set_item("vocabularies", vocabularies)?;

    Ok(root.unbind())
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

fn u8_1d_array(py: Python<'_>, data: &[u8]) -> Py<PyArray1<u8>> {
    let array = PyArray1::<u8>::zeros(py, [data.len()], false);
    if !data.is_empty() {
        let mut writable = array.readwrite();
        writable
            .as_slice_mut()
            .expect("new u8 array is contiguous")
            .copy_from_slice(data);
    }
    array.unbind()
}

fn i32_1d_array(py: Python<'_>, data: &[i32]) -> Py<PyArray1<i32>> {
    let array = PyArray1::<i32>::zeros(py, [data.len()], false);
    if !data.is_empty() {
        let mut writable = array.readwrite();
        writable
            .as_slice_mut()
            .expect("new i32 array is contiguous")
            .copy_from_slice(data);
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
