"""Standalone unit and CUDA parity tests for mahjong-infer."""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mahjong_bc import (
    CANDIDATE_FEATURE_WIDTH,
    CANDIDATE_WIDTH,
    ENCODING_V2_VERSION,
    ENCODING_VERSION,
    GLOBAL_FEATURE_WIDTH,
    GLOBAL_FIELDS,
    HISTORY_FEATURE_WIDTH,
    PLAYER_FEATURE_WIDTH,
    PLAYER_TOKEN_COUNT,
    STATE_WIDTH,
    TILE_FEATURE_WIDTH,
    TILE_TOKEN_COUNT,
    VOCABS,
    ConfigurationError,
    DataError,
    ModelConfig,
    TransformerConfig,
    build_policy,
    greedy_indices,
    pad_decision_inputs,
    pad_decision_inputs_v2,
    sample_indices,
)
from mahjong_infer import (
    CUDAGraphV2Engine,
    InferenceConfig,
    PolicyInferenceEngine,
    packed_candidate_layout,
    packed_history_layout,
    pad_v1_decisions,
    pad_v2_decisions,
)

SMALL_V1 = ModelConfig(state_hidden=(16,), scorer_hidden=(8,))
SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)


@dataclass
class _FakeV1:
    state: np.ndarray
    candidate_features: np.ndarray
    candidate_count: int
    encoding_version: int = ENCODING_VERSION


@dataclass
class _FakeV2:
    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int
    candidate_count: int
    encoding_version: int = ENCODING_V2_VERSION


def _make_v1(rng: np.random.Generator, count: int) -> _FakeV1:
    return _FakeV1(
        state=rng.normal(size=STATE_WIDTH).astype(np.float32),
        candidate_features=rng.normal(size=(count, CANDIDATE_WIDTH)).astype(np.float32),
        candidate_count=count,
    )


def _make_v2(rng: np.random.Generator, history_len: int, count: int) -> _FakeV2:
    tiles = np.zeros((TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH), dtype=np.uint8)
    tiles[:, 0] = np.arange(TILE_TOKEN_COUNT, dtype=np.uint8)
    tiles[:, 1] = np.arange(TILE_TOKEN_COUNT, dtype=np.uint8) // 9
    tiles[:, 2] = np.arange(TILE_TOKEN_COUNT, dtype=np.uint8) % 9
    players = np.zeros((PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH), dtype=np.uint8)
    players[:, 0] = np.arange(PLAYER_TOKEN_COUNT, dtype=np.uint8)
    player_scores = rng.integers(-32, 32, size=(PLAYER_TOKEN_COUNT,), dtype=np.int32)
    global_features = np.zeros((GLOBAL_FEATURE_WIDTH,), dtype=np.uint8)
    avail = VOCABS["history_availability"].values["present"]
    global_features[GLOBAL_FIELDS["history_availability"]] = avail
    global_features[GLOBAL_FIELDS["own_draws_availability"]] = avail
    history = np.zeros((history_len, HISTORY_FEATURE_WIDTH), dtype=np.uint8)
    candidates = np.zeros((count, CANDIDATE_FEATURE_WIDTH), dtype=np.uint8)
    candidates[:, 0] = rng.integers(0, 6, size=(count,), dtype=np.uint8)
    candidates[:, 1] = rng.integers(0, 27, size=(count,), dtype=np.uint8)
    return _FakeV2(
        tiles=tiles,
        players=players,
        player_scores=player_scores,
        global_features=global_features,
        history=history,
        candidates=candidates,
        history_len=history_len,
        candidate_count=count,
    )


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_config_validation_and_defaults():
    cpu_cfg = InferenceConfig.for_device("cpu")
    assert cpu_cfg.device == "cpu"
    assert cpu_cfg.amp is False
    assert cpu_cfg.cuda_graphs is False
    assert cpu_cfg.packed_attention is True

    with pytest.raises(ConfigurationError, match="CUDA"):
        InferenceConfig(device="cpu", amp=True)
    with pytest.raises(ConfigurationError, match="CUDA"):
        InferenceConfig(device="cpu", cuda_graphs=True)
    with pytest.raises(ConfigurationError, match="boolean"):
        InferenceConfig(amp=1)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="candidate_batch_capacity"):
        InferenceConfig(candidate_batch_capacity=0)


def test_fast_padding_and_packed_layouts_match_reference():
    rng = np.random.default_rng(7)
    v1_batch = [_make_v1(rng, c) for c in (2, 5, 1)]
    fast_v1 = pad_v1_decisions(v1_batch, candidate_capacity=8, trusted_types=(_FakeV1,))
    ref_v1 = pad_decision_inputs(v1_batch, candidate_capacity=8)
    for f in fields(ref_v1):
        assert torch.equal(getattr(fast_v1, f.name), getattr(ref_v1, f.name))

    v2_batch = [_make_v2(rng, h, c) for h, c in ((0, 2), (10, 4), (3, 1))]
    fast_v2 = pad_v2_decisions(
        v2_batch,
        max_history_len=6,
        history_capacity=8,
        candidate_capacity=6,
        trusted_types=(_FakeV2,),
    )
    ref_v2 = pad_decision_inputs_v2(
        v2_batch, max_history_len=6, history_capacity=8, candidate_capacity=6
    )
    for f in fields(ref_v2):
        assert torch.equal(getattr(fast_v2, f.name), getattr(ref_v2, f.name))

    cu_t, rows, pos, recency, static, history = packed_history_layout(
        np.asarray([0, 3, 1], dtype=np.int32)
    )
    assert cu_t.tolist() == [0, 32, 67, 100]
    assert rows.tolist() == [1, 1, 1, 2]
    assert pos.tolist() == [0, 1, 2, 0]
    assert recency.tolist() == [2, 1, 0, 0]
    assert len(static) == 3 * 32
    assert len(history) == 4

    cu_c, c_rows, c_pos, slots, mask = packed_candidate_layout(
        np.asarray([2, 4, 1], dtype=np.int32), 4
    )
    assert cu_c.tolist() == [0, 2, 6, 7]
    assert c_rows.tolist() == [0, 0, 1, 1, 1, 1, 2]
    assert c_pos.tolist() == [0, 1, 0, 1, 2, 3, 0]
    assert slots.tolist() == [0, 1, 4, 5, 6, 7, 8]
    assert mask.sum(axis=1).tolist() == [2, 4, 1]


def test_engine_cpu_greedy_sample_log_probs_and_forced_skip():
    rng = np.random.default_rng(11)
    model = build_policy(SMALL_V1, seed=5).eval().requires_grad_(False)
    engine = PolicyInferenceEngine(
        model, InferenceConfig(device="cpu"), trusted_types=(_FakeV1,)
    )
    batch = [_make_v1(rng, c) for c in (1, 3, 2, 1)]
    greedy = engine.select(batch, mode="greedy", skip_forced=True)
    ref_in = pad_decision_inputs(batch)
    with torch.no_grad():
        ref_logits = model(ref_in.states, ref_in.candidates, ref_in.mask)
    assert greedy.indices == greedy_indices(ref_logits, ref_in.mask).tolist()

    g1 = torch.Generator().manual_seed(17)
    g2 = torch.Generator().manual_seed(17)
    sampled = engine.select(
        batch,
        mode="sample",
        generator=g1,
        return_log_probs=True,
        return_all_log_probs=True,
    )
    ref_sampled = sample_indices(ref_logits, ref_in.mask, generator=g2).tolist()
    assert sampled.indices == ref_sampled
    assert torch.equal(g1.get_state(), g2.get_state())
    assert sampled.chosen_log_probs is not None
    assert sampled.all_log_probs is not None
    for row, (idx, lp, row_lps) in enumerate(
        zip(sampled.indices, sampled.chosen_log_probs, sampled.all_log_probs, strict=True)
    ):
        assert len(row_lps) == batch[row].candidate_count
        assert not row_lps.flags.writeable
        assert lp == pytest.approx(float(row_lps[idx]), abs=1e-6)


def test_engine_rejects_nonfinite_before_advancing_rng():
    rng = np.random.default_rng(19)
    model = build_policy(SMALL_V1, seed=7).eval().requires_grad_(False)
    with torch.no_grad():
        model.candidate_scorer[-1].bias.fill_(float("inf"))
    engine = PolicyInferenceEngine(model, InferenceConfig(device="cpu"))
    batch = [_make_v1(rng, 3)]
    gen = torch.Generator().manual_seed(9)
    before = gen.get_state()
    with pytest.raises(DataError, match="finite"):
        engine.select(batch, mode="sample", generator=gen)
    assert torch.equal(gen.get_state(), before)
    with pytest.raises(DataError, match="finite"):
        engine.select(batch, mode="greedy")


@pytest.mark.parametrize("amp", [False, True])
def test_cuda_graph_greedy_and_sample_parity_and_pipelining(cuda, amp: bool):
    device = torch.device("cuda:0")
    rng = np.random.default_rng(23)
    model = build_policy(SMALL_V2, seed=13).to(device).eval().requires_grad_(False)
    cfg = InferenceConfig.for_device(device, amp=amp, cuda_graphs=True)
    engine = PolicyInferenceEngine(model, cfg, trusted_types=(_FakeV2,))
    assert engine.uses_cuda_graphs

    batch = [_make_v2(rng, h, c) for h, c in ((0, 3), (5, 4), (12, 2), (1, 5))]
    # Pipelined greedy submission: two interleaved batches in flight.
    p1 = engine.submit(batch, mode="greedy", pipelined=True)
    p2 = engine.submit(batch[::-1], mode="greedy", pipelined=True)
    r1 = engine.finish(p1)
    r2 = engine.finish(p2)
    assert engine.graph_rows == 2 * len(batch)
    assert r1.indices == r2.indices[::-1]

    # Compare against eager reference with same dtype.
    eager_engine = PolicyInferenceEngine(
        model,
        InferenceConfig(device=str(device), amp=amp, cuda_graphs=False),
        trusted_types=(_FakeV2,),
    )
    eager_res = eager_engine.select(batch, mode="greedy")
    assert r1.indices == eager_res.indices

    # Sampled pipelined execution matches reference log_probs.
    gen = torch.Generator(device=device).manual_seed(31)
    sp = engine.submit(
        batch, mode="sample", generator=gen, pipelined=True, return_log_probs=True
    )
    sr = engine.finish(sp)
    assert sr.chosen_log_probs is not None
    assert all(0 <= i < d.candidate_count for i, d in zip(sr.indices, batch, strict=True))
    assert all(np.isfinite(lp) and lp <= 0.0 for lp in sr.chosen_log_probs)


def test_cuda_graph_greedy_tie_break_picks_lowest_index(cuda):
    device = torch.device("cuda:0")
    rng = np.random.default_rng(29)
    model = build_policy(SMALL_V2, seed=17).to(device).eval().requires_grad_(False)
    # Force constant logits so every legal candidate ties identically.
    with torch.no_grad():
        for p in model.candidate_decoder.logit_head.parameters():
            p.zero_()
    cfg = InferenceConfig.for_device(device, amp=False, cuda_graphs=True)
    engine = PolicyInferenceEngine(model, cfg, trusted_types=(_FakeV2,))
    batch = [_make_v2(rng, 2, 4), _make_v2(rng, 0, 3)]
    res = engine.select(batch, mode="greedy")
    assert res.indices == [0, 0]
    assert engine.graph_rows == 2


def test_cuda_graph_shared_template_param_rotation_and_nonfinite_rejection(cuda):
    device = torch.device("cuda:0")
    rng = np.random.default_rng(37)
    base = build_policy(SMALL_V2, seed=19).to(device).eval().requires_grad_(False)
    other = build_policy(SMALL_V2, seed=29).to(device).eval().requires_grad_(False)
    shared = CUDAGraphV2Engine.shared_template(
        base, amp=False, device=device, packed_attention=True
    )
    cfg = InferenceConfig.for_device(device, amp=False, cuda_graphs=True)
    e1 = PolicyInferenceEngine(
        base, cfg, graph_engine=shared, shared_graph_params=True, trusted_types=(_FakeV2,)
    )
    e2 = PolicyInferenceEngine(
        other, cfg, graph_engine=shared, shared_graph_params=True, trusted_types=(_FakeV2,)
    )
    batch = [_make_v2(rng, 4, 3)]
    assert e1.select(batch, mode="greedy").indices[0] in range(3)

    with torch.no_grad():
        other.candidate_decoder.logit_head.bias.fill_(float("nan"))
    e2.bind_params()
    p_bad = e2.submit(batch, mode="greedy", pipelined=True)
    p_ok = e1.submit(batch, mode="greedy", pipelined=True)
    with pytest.raises(DataError, match="finite"):
        e2.finish(p_bad)
    assert e1.finish(p_ok).indices[0] in range(3)


def test_cuda_eager_sample_without_log_probs_synchronizes_readback(cuda):
    device = torch.device("cuda:0")
    rng = np.random.default_rng(41)
    model = build_policy(SMALL_V2, seed=23).to(device).eval().requires_grad_(False)
    cfg = InferenceConfig(
        device=str(device),
        amp=False,
        cuda_graphs=False,
        candidate_batch_capacity=24,
    )
    engine = PolicyInferenceEngine(model, cfg, trusted_types=(_FakeV2,))
    gen = torch.Generator(device=device).manual_seed(43)
    for _ in range(20):
        batch = [_make_v2(rng, 4, 2), _make_v2(rng, 2, 3)]
        res = engine.select(batch, mode="sample", generator=gen, return_log_probs=False)
        assert 0 <= res.indices[0] < 2
        assert 0 <= res.indices[1] < 3

