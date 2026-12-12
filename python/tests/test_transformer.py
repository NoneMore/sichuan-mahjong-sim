"""Comprehensive tests for Encoding v2 contract, Mahjong Transformer, and checkpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mahjong_bc import (
    CANDIDATE_FEATURE_WIDTH,
    CANDIDATE_FIELDS,
    CANDIDATE_PADDING_ROW,
    ENCODING_V2_VERSION,
    GLOBAL_FEATURE_WIDTH,
    GLOBAL_FIELDS,
    HISTORY_FEATURE_WIDTH,
    HISTORY_FIELDS,
    HISTORY_PADDING_ROW,
    PLAYER_FEATURE_WIDTH,
    PLAYER_FIELDS,
    PLAYER_TOKEN_COUNT,
    ROLE_BEST,
    ROLE_POLICY,
    TILE_FEATURE_WIDTH,
    TILE_FIELDS,
    TILE_TOKEN_COUNT,
    TRANSFORMER_ARCHITECTURE,
    TRANSFORMER_MODEL_FORMAT_VERSION,
    VOCABS,
    CheckpointError,
    ConfigurationError,
    DataError,
    DecisionInputsV2,
    MahjongStateEncoder,
    MahjongTransformerPolicy,
    MahjongValueHead,
    MahjongValueNetwork,
    ModelConfig,
    TransformerConfig,
    build_policy,
    encoding_v2_contract,
    greedy_indices,
    load_policy_checkpoint,
    masked_log_probs,
    model_config_from_dict,
    pad_decision_inputs_v2,
    sample_indices,
    save_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_TRACE_FIXTURE = (
    REPO_ROOT / "crates" / "python" / "tests" / "fixtures" / "v2_trace_seed_61.json"
)


@dataclass
class _FakeDecisionV2:
    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int | None = None
    encoding_version: int = ENCODING_V2_VERSION


def _make_sample(
    *,
    rng: np.random.Generator,
    history_len: int = 4,
    candidate_count: int = 5,
    history_available: bool = True,
    own_draws_available: bool = True,
    include_exchange: bool = False,
) -> _FakeDecisionV2:
    tiles = np.zeros((TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH), dtype=np.uint8)
    for idx in range(TILE_TOKEN_COUNT):
        tiles[idx, TILE_FIELDS["tile_id"]] = idx
        tiles[idx, TILE_FIELDS["suit"]] = idx // 9
        tiles[idx, TILE_FIELDS["rank"]] = idx % 9
        tiles[idx, TILE_FIELDS["own_hand_count"]] = int(rng.integers(0, 3))
        tiles[idx, TILE_FIELDS["public_visible_count"]] = int(rng.integers(0, 3))
        tiles[idx, TILE_FIELDS["actor_known_count"]] = int(rng.integers(0, 5))
        for seat in range(4):
            tiles[idx, TILE_FIELDS[f"meld_kind_seat_{seat}"]] = VOCABS[
                "meld_kind"
            ].not_applicable
        tiles[idx, TILE_FIELDS["is_drawn_tile"]] = VOCABS["bool"].values["known_false"]
        tiles[idx, TILE_FIELDS["is_response_tile"]] = VOCABS["bool"].not_applicable
        tiles[idx, TILE_FIELDS["is_own_missing_suit"]] = VOCABS["bool"].values[
            "known_false"
        ]
        tiles[idx, TILE_FIELDS["own_exchange_given_count"]] = 0
        tiles[idx, TILE_FIELDS["own_exchange_received_count"]] = 0

    players = np.zeros((PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH), dtype=np.uint8)
    for seat in range(PLAYER_TOKEN_COUNT):
        players[seat, PLAYER_FIELDS["relative_seat"]] = seat
        players[seat, PLAYER_FIELDS["concealed_count"]] = 13
        players[seat, PLAYER_FIELDS["missing_suit"]] = seat % 3
        players[seat, PLAYER_FIELDS["has_won"]] = VOCABS["bool"].values["known_false"]
        players[seat, PLAYER_FIELDS["pass_locked"]] = (
            VOCABS["bool"].values["known_false"]
            if seat == 0
            else VOCABS["bool"].unknown
        )
        players[seat, PLAYER_FIELDS["is_response_source"]] = VOCABS[
            "bool"
        ].not_applicable
        for slot in range(4):
            players[seat, PLAYER_FIELDS[f"meld_{slot}_kind"]] = VOCABS[
                "meld_kind"
            ].padding
            players[seat, PLAYER_FIELDS[f"meld_{slot}_tile"]] = VOCABS["tile"].padding
            players[seat, PLAYER_FIELDS[f"meld_{slot}_source"]] = VOCABS[
                "relative_seat"
            ].padding

    player_scores = rng.integers(-40, 41, size=(PLAYER_TOKEN_COUNT,), dtype=np.int32)

    global_features = np.zeros((GLOBAL_FEATURE_WIDTH,), dtype=np.uint8)
    global_features[GLOBAL_FIELDS["wall_count"]] = 42
    global_features[GLOBAL_FIELDS["active_player_count"]] = 4
    global_features[GLOBAL_FIELDS["total_discard_records"]] = 12
    global_features[GLOBAL_FIELDS["exchange_direction"]] = 0
    global_features[GLOBAL_FIELDS["stage"]] = (
        VOCABS["stage"].values["exchange"]
        if include_exchange
        else VOCABS["stage"].values["turn"]
    )
    global_features[GLOBAL_FIELDS["turn_kind"]] = VOCABS["turn_kind"].values[
        "after_normal_draw"
    ]
    global_features[GLOBAL_FIELDS["drawn_tile"]] = 5
    global_features[GLOBAL_FIELDS["response_kind"]] = VOCABS[
        "response_kind"
    ].not_applicable
    global_features[GLOBAL_FIELDS["response_tile"]] = VOCABS["tile"].not_applicable
    global_features[GLOBAL_FIELDS["response_source"]] = VOCABS[
        "relative_seat"
    ].not_applicable
    global_features[GLOBAL_FIELDS["own_pass_locked"]] = VOCABS["bool"].values[
        "known_false"
    ]
    global_features[GLOBAL_FIELDS["own_exchange_status"]] = VOCABS[
        "exchange_memory_status"
    ].values["known"]
    global_features[GLOBAL_FIELDS["own_exchange_given_0"]] = 0
    global_features[GLOBAL_FIELDS["own_exchange_given_1"]] = 1
    global_features[GLOBAL_FIELDS["own_exchange_given_2"]] = 2
    global_features[GLOBAL_FIELDS["own_exchange_received_0"]] = 9
    global_features[GLOBAL_FIELDS["own_exchange_received_1"]] = 10
    global_features[GLOBAL_FIELDS["own_exchange_received_2"]] = 11
    global_features[GLOBAL_FIELDS["history_availability"]] = (
        VOCABS["history_availability"].values["present"]
        if history_available
        else VOCABS["history_availability"].values["unavailable"]
    )
    global_features[GLOBAL_FIELDS["own_draws_availability"]] = (
        VOCABS["history_availability"].values["present"]
        if (history_available and own_draws_available)
        else VOCABS["history_availability"].values["unavailable"]
    )

    eff_hist_len = history_len if history_available else 0
    history = np.zeros((eff_hist_len, HISTORY_FEATURE_WIDTH), dtype=np.uint8)
    for t in range(eff_hist_len):
        is_draw = t % 2 == 0
        history[t, HISTORY_FIELDS["kind"]] = (
            VOCABS["history_event_kind"].values["draw"]
            if is_draw
            else VOCABS["history_event_kind"].values["discard"]
        )
        actor = t % 4
        history[t, HISTORY_FIELDS["actor_seat"]] = actor
        history[t, HISTORY_FIELDS["target_seat"]] = VOCABS[
            "relative_seat"
        ].not_applicable
        if is_draw:
            history[t, HISTORY_FIELDS["tile"]] = (
                int(rng.integers(0, 27))
                if (actor == 0 and own_draws_available)
                else VOCABS["tile"].unknown
            )
            history[t, HISTORY_FIELDS["is_replacement_draw"]] = VOCABS["bool"].values[
                "known_false"
            ]
            history[t, HISTORY_FIELDS["after_kong"]] = VOCABS["bool"].not_applicable
        else:
            history[t, HISTORY_FIELDS["tile"]] = int(rng.integers(0, 27))
            history[t, HISTORY_FIELDS["is_replacement_draw"]] = VOCABS[
                "bool"
            ].not_applicable
            history[t, HISTORY_FIELDS["after_kong"]] = VOCABS["bool"].values[
                "known_false"
            ]
        history[t, HISTORY_FIELDS["meld_kind"]] = VOCABS["meld_kind"].not_applicable
        history[t, HISTORY_FIELDS["win_method"]] = VOCABS["win_method"].not_applicable
        history[t, HISTORY_FIELDS["win_fan"]] = VOCABS["fan"].not_applicable
        history[t, HISTORY_FIELDS["exchange_direction"]] = VOCABS[
            "exchange_direction"
        ].not_applicable
        for slot in range(3):
            history[t, HISTORY_FIELDS[f"exchange_given_{slot}"]] = VOCABS[
                "tile"
            ].not_applicable
            history[t, HISTORY_FIELDS[f"exchange_received_{slot}"]] = VOCABS[
                "tile"
            ].not_applicable
        for seat in range(4):
            history[t, HISTORY_FIELDS[f"missing_suit_seat_{seat}"]] = VOCABS[
                "suit"
            ].not_applicable

    candidates = np.zeros((candidate_count, CANDIDATE_FEATURE_WIDTH), dtype=np.uint8)
    for c in range(candidate_count):
        if include_exchange:
            triple = sorted(int(x) for x in rng.integers(0, 9, size=3))
            candidates[c, CANDIDATE_FIELDS["kind"]] = VOCABS["action_kind"].values[
                "exchange"
            ]
            candidates[c, CANDIDATE_FIELDS["tile_0"]] = triple[0]
            candidates[c, CANDIDATE_FIELDS["tile_1"]] = triple[1]
            candidates[c, CANDIDATE_FIELDS["tile_2"]] = triple[2]
            candidates[c, CANDIDATE_FIELDS["tile_count"]] = 3
            candidates[c, CANDIDATE_FIELDS["suit"]] = VOCABS["suit"].not_applicable
        else:
            candidates[c, CANDIDATE_FIELDS["kind"]] = VOCABS["action_kind"].values[
                "discard"
            ]
            candidates[c, CANDIDATE_FIELDS["tile_0"]] = (c * 3) % 27
            candidates[c, CANDIDATE_FIELDS["tile_1"]] = VOCABS["tile"].not_applicable
            candidates[c, CANDIDATE_FIELDS["tile_2"]] = VOCABS["tile"].not_applicable
            candidates[c, CANDIDATE_FIELDS["tile_count"]] = 1
            candidates[c, CANDIDATE_FIELDS["suit"]] = VOCABS["suit"].not_applicable

    return _FakeDecisionV2(
        tiles=tiles,
        players=players,
        player_scores=player_scores,
        global_features=global_features,
        history=history,
        candidates=candidates,
        history_len=eff_hist_len,
    )


def _tiny_config() -> TransformerConfig:
    return TransformerConfig(
        d_model=32,
        layers=2,
        heads=4,
        ffn_hidden=64,
        decoder_layers=1,
        dropout=0.0,
    )


def test_default_small_transformer_config_and_validation() -> None:
    cfg = TransformerConfig()
    assert cfg.architecture == TRANSFORMER_ARCHITECTURE
    assert cfg.encoding_version == ENCODING_V2_VERSION == 2
    assert cfg.model_format_version == TRANSFORMER_MODEL_FORMAT_VERSION == 3
    assert cfg.d_model == 96
    assert cfg.layers == 6
    assert cfg.heads == 4
    assert cfg.ffn_hidden == 256
    assert cfg.decoder_layers == 1
    assert cfg.dropout == 0.0
    assert cfg.head_dim == 24
    assert TransformerConfig.from_dict(cfg.to_dict()) == cfg
    assert model_config_from_dict(cfg.to_dict()) == cfg

    # Architecture scale parameters are fully configurable.
    medium = TransformerConfig(
        d_model=192, layers=8, heads=6, ffn_hidden=512, decoder_layers=2, dropout=0.1
    )
    assert TransformerConfig.from_dict(medium.to_dict()) == medium

    with pytest.raises(ConfigurationError):
        TransformerConfig(encoding_version=1)
    with pytest.raises(ConfigurationError):
        TransformerConfig(architecture="mlp")
    with pytest.raises(ConfigurationError):
        TransformerConfig(d_model=95, heads=4)
    with pytest.raises(ConfigurationError):
        TransformerConfig(layers=0)
    with pytest.raises(ConfigurationError):
        TransformerConfig(decoder_layers=0)
    with pytest.raises(ConfigurationError):
        TransformerConfig(dropout=1.0)
    with pytest.raises(ConfigurationError):
        TransformerConfig(dropout=-0.1)


def test_encoding_v2_contract_consistency() -> None:
    contract = encoding_v2_contract()
    assert contract["encoding_version"] == 2
    assert len(contract["vocabularies"]) == 16
    assert len(HISTORY_PADDING_ROW) == HISTORY_FEATURE_WIDTH
    assert len(CANDIDATE_PADDING_ROW) == CANDIDATE_FEATURE_WIDTH
    assert HISTORY_PADDING_ROW[HISTORY_FIELDS["kind"]] == VOCABS["history_event_kind"].padding
    assert CANDIDATE_PADDING_ROW[CANDIDATE_FIELDS["kind"]] == VOCABS["action_kind"].padding
    assert CANDIDATE_PADDING_ROW[CANDIDATE_FIELDS["tile_count"]] == 0


def test_candidate_permutation_equivariance_and_exchange_multiset_invariance() -> None:
    rng = np.random.default_rng(101)
    policy = build_policy(_tiny_config(), seed=17).eval()

    d1 = _make_sample(rng=rng, history_len=6, candidate_count=5)
    d2 = _make_sample(rng=rng, history_len=2, candidate_count=3)
    batch = pad_decision_inputs_v2([d1, d2])

    with torch.no_grad():
        logits = policy(batch)
        for perm_list in ([4, 3, 2, 1, 0], [2, 0, 4, 1, 3], [1, 3, 0, 4, 2]):
            perm = torch.tensor(perm_list, dtype=torch.long)
            permuted = DecisionInputsV2(
                tiles=batch.tiles,
                players=batch.players,
                player_scores=batch.player_scores,
                global_features=batch.global_features,
                history_lengths=batch.history_lengths,
                history=batch.history,
                history_mask=batch.history_mask,
                candidates=batch.candidates[:, perm],
                candidate_mask=batch.candidate_mask[:, perm],
            )
            perm_logits = policy(permuted)
            expected = logits[:, perm]
            assert torch.allclose(
                perm_logits[permuted.candidate_mask],
                expected[permuted.candidate_mask],
                atol=1e-5,
            )

    # Exchange triple parameter order invariance AND multiset multiplicity sensitivity.
    ex = _make_sample(rng=rng, history_len=0, candidate_count=4, include_exchange=True)
    # Candidate 0: [1, 1, 4], Candidate 1: [4, 1, 1] (same multiset, permuted!)
    # Candidate 2: [1, 4, 4] (different multiset!), Candidate 3: [1, 1, 1]
    ex.candidates[0, 1:4] = [1, 1, 4]
    ex.candidates[1, 1:4] = [4, 1, 1]
    ex.candidates[2, 1:4] = [1, 4, 4]
    ex.candidates[3, 1:4] = [1, 1, 1]
    ex_batch = pad_decision_inputs_v2([ex])
    with torch.no_grad():
        ex_logits = policy(ex_batch)[0]
    assert torch.allclose(ex_logits[0], ex_logits[1], atol=1e-6)
    assert not torch.allclose(ex_logits[0], ex_logits[2], atol=1e-5)
    assert not torch.allclose(ex_logits[0], ex_logits[3], atol=1e-5)


def test_history_and_candidate_padding_invariance_and_temporal_sensitivity() -> None:
    rng = np.random.default_rng(202)
    policy = build_policy(_tiny_config(), seed=23).eval()
    value_net = MahjongValueNetwork.from_policy(policy, share_encoder=True).eval()

    short = _make_sample(rng=rng, history_len=3, candidate_count=2)
    long = _make_sample(rng=rng, history_len=14, candidate_count=7)

    solo_short = pad_decision_inputs_v2([short])
    paired = pad_decision_inputs_v2([short, long])

    with torch.no_grad():
        solo_state = policy.encode_state(solo_short)
        solo_logits = policy.score_encoded(
            solo_state, solo_short.candidates, solo_short.candidate_mask
        )
        solo_value = value_net(solo_short)

        paired_state = policy.encode_state(paired)
        paired_logits = policy.score_encoded(
            paired_state, paired.candidates, paired.candidate_mask
        )
        paired_value = value_net(paired)

        # Short sample inside a much more heavily padded batch must match running alone.
        assert torch.allclose(solo_state.pooled[0], paired_state.pooled[0], atol=1e-5)
        assert torch.allclose(solo_logits[0], paired_logits[0, :2], atol=1e-5)
        assert torch.allclose(solo_value[0], paired_value[0], atol=1e-5)

        # Corrupting padded history AND padded candidate rows with arbitrary valid IDs
        # must leave valid outputs unchanged.
        corrupted_hist = paired.history.clone()
        corrupted_hist[0, 3:] = 0  # valid non-padding IDs in masked-out slots
        corrupted_cands = paired.candidates.clone()
        corrupted_cands[0, 2:] = 2
        corrupted = DecisionInputsV2(
            tiles=paired.tiles,
            players=paired.players,
            player_scores=paired.player_scores,
            global_features=paired.global_features,
            history_lengths=paired.history_lengths,
            history=corrupted_hist,
            history_mask=paired.history_mask,
            candidates=corrupted_cands,
            candidate_mask=paired.candidate_mask,
        )
        corrupted_logits = policy(corrupted)
        corrupted_value = value_net(corrupted)
        assert torch.allclose(
            corrupted_logits[paired.candidate_mask],
            paired_logits[paired.candidate_mask],
            atol=1e-5,
        )
        assert torch.allclose(corrupted_value, paired_value, atol=1e-5)

        # Reversing chronological history must change encoded representation (temporal encoding active).
        reversed_short = _FakeDecisionV2(
            tiles=short.tiles.copy(),
            players=short.players.copy(),
            player_scores=short.player_scores.copy(),
            global_features=short.global_features.copy(),
            history=short.history[::-1].copy(),
            candidates=short.candidates.copy(),
            history_len=short.history_len,
        )
        rev_batch = pad_decision_inputs_v2([reversed_short])
        rev_state = policy.encode_state(rev_batch)
        assert not torch.allclose(solo_state.pooled[0], rev_state.pooled[0], atol=1e-5)


def test_empty_missing_partial_history_and_single_candidate() -> None:
    rng = np.random.default_rng(303)
    policy = build_policy(_tiny_config(), seed=31).eval()

    empty_present = _make_sample(
        rng=rng, history_len=0, candidate_count=1, history_available=True
    )
    missing = _FakeDecisionV2(
        tiles=empty_present.tiles.copy(),
        players=empty_present.players.copy(),
        player_scores=empty_present.player_scores.copy(),
        global_features=empty_present.global_features.copy(),
        history=np.zeros((0, HISTORY_FEATURE_WIDTH), dtype=np.uint8),
        candidates=empty_present.candidates.copy(),
        history_len=0,
    )
    missing.global_features[GLOBAL_FIELDS["history_availability"]] = VOCABS[
        "history_availability"
    ].values["unavailable"]
    missing.global_features[GLOBAL_FIELDS["own_draws_availability"]] = VOCABS[
        "history_availability"
    ].values["unavailable"]

    empty_batch = pad_decision_inputs_v2([empty_present])
    missing_batch = pad_decision_inputs_v2([missing])
    assert empty_batch.history.shape == (1, 0, HISTORY_FEATURE_WIDTH)
    assert empty_batch.history_mask.shape == (1, 0)
    assert empty_batch.candidates.shape == (1, 1, CANDIDATE_FEATURE_WIDTH)

    with torch.no_grad():
        empty_logits = policy(empty_batch)
        missing_logits = policy(missing_batch)
        assert torch.isfinite(empty_logits).all()
        assert torch.isfinite(missing_logits).all()
        # Unavailable history is distinguished from empty present history.
        assert not torch.allclose(
            policy.encode_state(empty_batch).pooled,
            policy.encode_state(missing_batch).pooled,
            atol=1e-5,
        )
        # Single candidate selection primitives work cleanly.
        log_probs = masked_log_probs(empty_logits, empty_batch.candidate_mask)
        assert torch.allclose(log_probs, torch.zeros_like(log_probs), atol=1e-6)
        assert greedy_indices(empty_logits, empty_batch.candidate_mask).tolist() == [0]
        gen = torch.Generator().manual_seed(7)
        assert sample_indices(
            empty_logits, empty_batch.candidate_mask, generator=gen
        ).tolist() == [0]

    # Partial history: public events without private draws AND recent-window truncation.
    public_only = _make_sample(
        rng=rng,
        history_len=8,
        candidate_count=4,
        history_available=True,
        own_draws_available=False,
    )
    windowed = pad_decision_inputs_v2([public_only], max_history_len=3)
    assert windowed.history.shape == (1, 3, HISTORY_FEATURE_WIDTH)
    assert windowed.history_lengths.tolist() == [8]
    assert windowed.history_mask.sum().item() == 3
    with torch.no_grad():
        win_logits = policy(windowed)
        assert torch.isfinite(win_logits).all()

    # Invalid boundary: Unavailable history cannot carry history events or nonzero history_len.
    bad_unavailable = _make_sample(rng=rng, history_len=2, candidate_count=2)
    bad_unavailable.global_features[GLOBAL_FIELDS["history_availability"]] = VOCABS[
        "history_availability"
    ].values["unavailable"]
    with pytest.raises(DataError, match="Unavailable"):
        pad_decision_inputs_v2([bad_unavailable])

    bad_len = _make_sample(rng=rng, history_len=3, candidate_count=2)
    bad_len.history_len = 2
    with pytest.raises(DataError, match="history_len"):
        pad_decision_inputs_v2([bad_len])


def test_cpu_default_small_forward_backward_and_value_head_smoke() -> None:
    rng = np.random.default_rng(404)
    config = TransformerConfig()  # Default Small config: d=96, L=6, H=4, FFN=256, dec=1
    policy = build_policy(config, seed=42)
    assert isinstance(policy, MahjongTransformerPolicy)
    value_head = MahjongValueHead(config)
    independent_critic = MahjongValueNetwork.from_policy(policy, share_encoder=False)

    decisions = [
        _make_sample(rng=rng, history_len=0, candidate_count=1, history_available=False),
        _make_sample(rng=rng, history_len=0, candidate_count=6, include_exchange=True),
        _make_sample(rng=rng, history_len=12, candidate_count=4),
        _make_sample(rng=rng, history_len=25, candidate_count=9, own_draws_available=False),
    ]
    batch = pad_decision_inputs_v2(decisions)
    targets = torch.tensor([0, 2, 1, 5], dtype=torch.long)
    returns = torch.tensor([0.5, -1.0, 0.25, 0.0], dtype=torch.float32)

    optimizer = torch.optim.AdamW(
        [*policy.parameters(), *value_head.parameters(), *independent_critic.parameters()],
        lr=1e-3,
    )
    optimizer.zero_grad(set_to_none=True)

    encoded = policy.encode_state(batch)
    logits = policy.score_encoded(encoded, batch.candidates, batch.candidate_mask)
    shared_values = value_head(encoded)
    indep_values = independent_critic(batch)

    assert logits.dtype == torch.float32
    assert logits.shape == (4, 9)
    assert torch.isfinite(logits[batch.candidate_mask]).all()
    assert torch.isfinite(shared_values).all()
    assert torch.isfinite(indep_values).all()

    log_probs = masked_log_probs(logits, batch.candidate_mask)
    policy_loss = F.nll_loss(log_probs, targets)
    value_loss = F.mse_loss(shared_values, returns) + F.mse_loss(indep_values, returns)
    total_loss = policy_loss + value_loss
    assert torch.isfinite(total_loss)

    total_loss.backward()
    grad_count = 0
    for name, param in [
        *policy.named_parameters(),
        *value_head.named_parameters(),
        *independent_critic.named_parameters(),
    ]:
        if param.grad is not None:
            grad_count += 1
            assert torch.isfinite(param.grad).all(), f"non-finite grad in {name}"
    assert grad_count > 0

    # Shared domain embeddings receive gradients from both state and candidate paths.
    assert policy.state_encoder.embeddings.tile.weight.grad is not None
    assert policy.state_encoder.embeddings.suit.weight.grad is not None
    assert policy.state_encoder.embeddings.seat.weight.grad is not None

    optimizer.step()
    # Padding embedding rows must remain exact zero.
    tile_pad = VOCABS["tile"].padding
    assert tile_pad is not None
    assert torch.all(policy.state_encoder.embeddings.tile.weight[tile_pad] == 0.0)


def test_transformer_checkpoint_roundtrip_and_version_isolation(tmp_path) -> None:
    rng = np.random.default_rng(505)
    config = TransformerConfig(
        d_model=64, layers=2, heads=4, ffn_hidden=128, decoder_layers=2, dropout=0.0
    )
    policy = build_policy(config, seed=19)
    assert isinstance(policy, MahjongTransformerPolicy)
    batch = pad_decision_inputs_v2(
        [_make_sample(rng=rng, history_len=5, candidate_count=4)]
    )
    policy.eval()
    with torch.no_grad():
        before = policy(batch)

    for role in (ROLE_POLICY, ROLE_BEST):
        path = tmp_path / f"transformer_{role}.pt"
        training = {"completed_epochs": 3, "device_type": "cpu"} if role == ROLE_BEST else None
        save_checkpoint(
            path, policy, role=role, training=training, metrics={"loss": 1.25}
        )
        loaded = load_policy_checkpoint(path)
        assert loaded.role == role
        assert loaded.encoding_version == ENCODING_V2_VERSION == 2
        assert loaded.model_config == config
        assert loaded.metadata()["model_format_version"] == TRANSFORMER_MODEL_FORMAT_VERSION
        assert loaded.metadata()["encoding_version"] == 2
        assert isinstance(loaded.model, MahjongTransformerPolicy)
        assert not loaded.model.training
        for key, value in policy.state_dict().items():
            assert torch.equal(loaded.model.state_dict()[key], value)
        with torch.no_grad():
            after = loaded.model(batch)
        assert torch.allclose(before, after, atol=1e-6)

    # Reject mismatched encoding_version or model_format_version in checkpoint payload.
    bad_path = tmp_path / "bad_encoding.pt"
    save_checkpoint(bad_path, policy, role=ROLE_POLICY)
    payload = torch.load(bad_path, map_location="cpu", weights_only=True)
    payload["encoding_version"] = 1
    torch.save(payload, bad_path)
    with pytest.raises(CheckpointError):
        load_policy_checkpoint(bad_path)

    bad_format = tmp_path / "bad_format.pt"
    payload["encoding_version"] = 2
    payload["model_format_version"] = 2
    torch.save(payload, bad_format)
    with pytest.raises(CheckpointError):
        load_policy_checkpoint(bad_format)

    # Legacy v1 checkpoint remains unaffected.
    v1_path = tmp_path / "legacy_v1.pt"
    v1_model = build_policy(
        ModelConfig(architecture="suit-rank-resnet", state_hidden=(16,), scorer_hidden=(8,)),
        seed=9,
    )
    save_checkpoint(v1_path, v1_model, role=ROLE_POLICY)
    v1_loaded = load_policy_checkpoint(v1_path)
    assert v1_loaded.encoding_version == 1
    assert isinstance(v1_loaded.model_config, ModelConfig)


def test_real_rust_golden_snapshots_across_all_stages() -> None:
    if not V2_TRACE_FIXTURE.is_file():
        pytest.skip("Rust golden fixture unavailable outside source checkout")
    fixture = json.loads(V2_TRACE_FIXTURE.read_text(encoding="utf-8"))
    snapshots = fixture["full_snapshots"]
    stages_seen: set[int] = set()
    decisions: list[_FakeDecisionV2] = []
    for item in snapshots:
        stages_seen.add(int(item["stage"]))
        tiles = np.frombuffer(bytes.fromhex(item["tiles_hex"]), dtype=np.uint8).reshape(
            TILE_TOKEN_COUNT, TILE_FEATURE_WIDTH
        )
        players = np.frombuffer(
            bytes.fromhex(item["players_hex"]), dtype=np.uint8
        ).reshape(PLAYER_TOKEN_COUNT, PLAYER_FEATURE_WIDTH)
        player_scores = np.frombuffer(
            bytes.fromhex(item["player_scores_le_i32_hex"]), dtype="<i4"
        ).reshape(PLAYER_TOKEN_COUNT)
        global_features = np.frombuffer(
            bytes.fromhex(item["global_features_hex"]), dtype=np.uint8
        ).reshape(GLOBAL_FEATURE_WIDTH)
        history = np.frombuffer(
            bytes.fromhex(item["history_hex"]), dtype=np.uint8
        ).reshape(int(item["history_len"]), HISTORY_FEATURE_WIDTH)
        candidates = np.frombuffer(
            bytes.fromhex(item["candidates_hex"]), dtype=np.uint8
        ).reshape(int(item["candidate_count"]), CANDIDATE_FEATURE_WIDTH)
        decisions.append(
            _FakeDecisionV2(
                tiles=tiles.copy(),
                players=players.copy(),
                player_scores=player_scores.copy(),
                global_features=global_features.copy(),
                history=history.copy(),
                candidates=candidates.copy(),
                history_len=int(item["history_len"]),
            )
        )
    assert stages_seen == {0, 1, 2, 3, 4}

    policy = build_policy(TransformerConfig(), seed=7).eval()
    batch = pad_decision_inputs_v2(decisions)
    with torch.no_grad():
        logits = policy(batch)
    assert torch.isfinite(logits[batch.candidate_mask]).all()
    log_probs = masked_log_probs(logits, batch.candidate_mask)
    assert torch.allclose(
        log_probs.exp().sum(dim=-1),
        torch.ones(len(decisions), dtype=torch.float32),
        atol=1e-5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_fp16_and_sdpa_compatibility() -> None:
    rng = np.random.default_rng(606)
    device = torch.device("cuda")
    config = TransformerConfig()  # Default Small config
    policy = build_policy(config, seed=77).to(device)
    value_head = MahjongValueHead(config).to(device)

    decisions = [
        _make_sample(rng=rng, history_len=0, candidate_count=1, history_available=False),
        _make_sample(rng=rng, history_len=0, candidate_count=8, include_exchange=True),
        _make_sample(rng=rng, history_len=19, candidate_count=5),
        _make_sample(rng=rng, history_len=45, candidate_count=12),
    ]
    batch = pad_decision_inputs_v2(decisions).to(device)
    targets = torch.tensor([0, 3, 2, 7], dtype=torch.long, device=device)
    returns = torch.tensor([0.2, -0.5, 1.0, -0.1], dtype=torch.float32, device=device)

    # 1. CUDA AMP FP16 forward + backward + GradScaler step (SDPA in FP16).
    optimizer = torch.optim.AdamW(
        [*policy.parameters(), *value_head.parameters()], lr=1e-3
    )
    scaler = torch.amp.GradScaler("cuda")
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        encoded = policy.encode_state(batch)
        logits = policy.score_encoded(encoded, batch.candidates, batch.candidate_mask)
        values = value_head(encoded)
        assert logits.dtype == torch.float16
        assert torch.isfinite(logits[batch.candidate_mask]).all()
        assert torch.isfinite(values).all()
        log_probs = masked_log_probs(logits.float(), batch.candidate_mask)
        loss = F.nll_loss(log_probs, targets) + F.mse_loss(values.float(), returns)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for name, param in [*policy.named_parameters(), *value_head.named_parameters()]:
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"non-finite CUDA FP16 grad in {name}"
    scaler.step(optimizer)
    scaler.update()

    # 2. Pure FP16 (.half()) eval forward + permutation equivariance + padding invariance.
    policy_fp16 = build_policy(_tiny_config(), seed=88).to(device=device, dtype=torch.float16).eval()
    sub_batch = pad_decision_inputs_v2(decisions[1:3]).to(device)
    with torch.no_grad():
        logits_fp16 = policy_fp16(sub_batch)
        assert logits_fp16.dtype == torch.float16
        assert torch.isfinite(logits_fp16[sub_batch.candidate_mask]).all()

        perm = torch.arange(sub_batch.candidate_count - 1, -1, -1, device=device)
        permuted = DecisionInputsV2(
            tiles=sub_batch.tiles,
            players=sub_batch.players,
            player_scores=sub_batch.player_scores,
            global_features=sub_batch.global_features,
            history_lengths=sub_batch.history_lengths,
            history=sub_batch.history,
            history_mask=sub_batch.history_mask,
            candidates=sub_batch.candidates[:, perm],
            candidate_mask=sub_batch.candidate_mask[:, perm],
        )
        perm_logits_fp16 = policy_fp16(permuted)
        assert torch.allclose(
            perm_logits_fp16[permuted.candidate_mask],
            logits_fp16[:, perm][permuted.candidate_mask],
            atol=1e-2,
            rtol=1e-2,
        )
