"""Transformer behavior on player-visible snapshots from the Rust trace."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from mahjong_bc import (
    CANDIDATE_FIELDS,
    CANDIDATE_PADDING_ROW,
    GLOBAL_FIELDS,
    HISTORY_FIELDS,
    HISTORY_PADDING_ROW,
    ROLE_BEST,
    VOCABS,
    CheckpointError,
    ConfigurationError,
    DataError,
    MahjongValueHead,
    MahjongValueNetwork,
    TransformerConfig,
    build_policy,
    encoding_v2_contract,
    load_policy_checkpoint,
    masked_log_probs,
    pad_decision_inputs_v2,
    save_checkpoint,
)

TRACE = (
    Path(__file__).resolve().parents[2]
    / "crates/python/tests/fixtures/v2_trace_seed_61.json"
)
SMALL = TransformerConfig(d_model=32, layers=2, heads=4, ffn_hidden=64)


@dataclass
class Snapshot:
    tiles: np.ndarray
    players: np.ndarray
    player_scores: np.ndarray
    global_features: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    history_len: int
    encoding_version: int


@pytest.fixture
def snapshots() -> list[Snapshot]:
    trace = json.loads(TRACE.read_text(encoding="utf-8"))
    tensors = encoding_v2_contract()["tensors"]
    result = []
    for item in trace["full_snapshots"]:
        arrays = {}
        for name in ("tiles", "players", "global_features", "history", "candidates"):
            shape = tuple(-1 if n is None else n for n in tensors[name]["shape"])
            data = bytearray.fromhex(item[f"{name}_hex"])
            arrays[name] = np.frombuffer(data, dtype=np.uint8).reshape(shape)
        scores = bytes.fromhex(item["player_scores_le_i32_hex"])
        result.append(
            Snapshot(
                **arrays,
                player_scores=np.frombuffer(scores, dtype="<i4").astype(np.int32),
                history_len=item["history_len"],
                encoding_version=trace["encoding_version"],
            )
        )
    return result


@pytest.mark.parametrize(
    "invalid",
    [
        {"encoding_version": 1},
        {"architecture": "mlp"},
        {"d_model": 95},
        {"layers": 0},
        {"decoder_layers": 0},
        {"dropout": 1.0},
        {"norm_eps": float("nan")},
    ],
)
def test_invalid_transformer_config(invalid):
    with pytest.raises(ConfigurationError):
        TransformerConfig(**invalid)


@torch.no_grad()
def test_candidate_permutation_and_exchange_multiplicity(snapshots):
    policy = build_policy(SMALL, seed=17).eval()
    batch = pad_decision_inputs_v2(snapshots)
    logits = policy(batch)
    perm = torch.randperm(batch.candidate_count)
    shuffled = replace(
        batch, candidates=batch.candidates[:, perm], candidate_mask=batch.mask[:, perm]
    )
    torch.testing.assert_close(
        policy(shuffled)[shuffled.mask], logits[:, perm][shuffled.mask]
    )

    exchange = snapshots[0]
    triples = [CANDIDATE_FIELDS[f"tile_{i}"] for i in range(3)]
    exchange.candidates[:3, triples] = [[1, 1, 4], [4, 1, 1], [1, 4, 4]]
    scores = policy(pad_decision_inputs_v2([exchange]))[0]
    torch.testing.assert_close(scores[0], scores[1])
    assert not torch.isclose(scores[0], scores[2])


@torch.no_grad()
def test_padding_is_inert_but_history_order_matters(snapshots):
    policy = build_policy(SMALL, seed=23).eval()
    critic = MahjongValueNetwork.from_policy(policy, share_encoder=True).eval()
    short = next(s for s in snapshots if len(s.candidates) == 1)
    solo = pad_decision_inputs_v2([short])
    batch = pad_decision_inputs_v2([short, snapshots[0], snapshots[-1]])
    assert batch.history[0, -1].tolist() == list(HISTORY_PADDING_ROW)
    assert batch.candidates[0, -1].tolist() == list(CANDIDATE_PADDING_ROW)
    torch.testing.assert_close(policy(solo)[0], policy(batch)[0, :1])
    torch.testing.assert_close(critic(solo)[0], critic(batch)[0])
    # Masked positions must be inert even when filled with other in-vocabulary IDs.
    batch.history[~batch.history_mask] = 0
    batch.candidates[~batch.mask] = 0
    torch.testing.assert_close(policy(solo)[0], policy(batch)[0, :1])
    torch.testing.assert_close(critic(solo)[0], critic(batch)[0])
    reversed_events = replace(solo, history=solo.history.flip(1))
    assert not torch.allclose(
        policy.encode_state(solo).pooled, policy.encode_state(reversed_events).pooled
    )


@torch.no_grad()
def test_history_availability_and_recent_window(snapshots):
    policy = build_policy(SMALL, seed=31).eval()
    public = GLOBAL_FIELDS["history_availability"]
    draws = GLOBAL_FIELDS["own_draws_availability"]
    unavailable = VOCABS["history_availability"].values["unavailable"]
    opening = snapshots[0]
    empty = pad_decision_inputs_v2([opening])
    opening.global_features[[public, draws]] = unavailable
    missing = pad_decision_inputs_v2([opening])
    assert not torch.allclose(
        policy.encode_state(empty).pooled, policy.encode_state(missing).pooled
    )

    sample = snapshots[-1]
    sample.global_features[draws] = unavailable
    is_draw = (
        sample.history[:, HISTORY_FIELDS["kind"]]
        == VOCABS["history_event_kind"].values["draw"]
    )
    sample.history[is_draw, HISTORY_FIELDS["tile"]] = VOCABS["tile"].unknown
    for size in (0, 3):
        window = pad_decision_inputs_v2([sample], max_history_len=size)
        assert window.history_lengths.item() == len(sample.history)
        torch.testing.assert_close(
            window.history[0],
            torch.from_numpy(sample.history[len(sample.history) - size :]),
        )
        assert torch.isfinite(policy(window)).all()

    with pytest.raises(DataError, match="history_len"):
        pad_decision_inputs_v2([replace(sample, history_len=1)], max_history_len=0)
    sample.global_features[public] = unavailable
    with pytest.raises(DataError, match="Unavailable"):
        pad_decision_inputs_v2([sample], max_history_len=0)
    missing.global_features[0, draws] = 255
    with pytest.raises(DataError, match="own_draws_availability"):
        policy(missing)
    # Static batch capacity pads inertly while preserving outputs.
    valid = snapshots[1]
    padded = pad_decision_inputs_v2(
        [valid], history_capacity=len(valid.history) + 4, candidate_capacity=16
    )
    assert padded.history_capacity == len(valid.history) + 4
    assert padded.candidate_count >= 16
    base = pad_decision_inputs_v2([valid])
    torch.testing.assert_close(
        policy(padded, validate=False)[0, : base.candidate_count],
        policy(base)[0],
    )


def test_policy_and_value_training_on_all_stages(snapshots):
    policy = build_policy(TransformerConfig(), seed=42)
    head = MahjongValueHead(policy.config)
    critic = MahjongValueNetwork.from_policy(policy)
    batch = pad_decision_inputs_v2(snapshots)
    encoded = policy.encode_state(batch)
    logits = policy.score_encoded(encoded, batch.candidates, batch.mask)
    log_probs = masked_log_probs(logits, batch.mask)
    torch.testing.assert_close(log_probs.exp().sum(1), torch.ones(batch.batch_size))
    loss = (
        -log_probs[:, 0].mean()
        + head(encoded).square().mean()
        + critic(batch).square().mean()
    )
    assert torch.isfinite(loss)
    loss.backward()
    for model in (policy, head, critic):
        for name, parameter in model.named_parameters():
            assert (
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
            ), name


def test_transformer_checkpoint_roundtrip_and_version_isolation(tmp_path, snapshots):
    config = replace(SMALL, decoder_layers=2, dropout=0.1, norm_eps=1e-5)
    policy = build_policy(config, seed=19).eval()
    # Derived index and scale buffers must not change the v3 checkpoint schema.
    assert set(policy.state_dict()) == set(dict(policy.named_parameters()))
    batch = pad_decision_inputs_v2(snapshots)
    path = tmp_path / "policy.pt"
    save_checkpoint(path, policy, role=ROLE_BEST, training={"completed_epochs": 3})
    loaded = load_policy_checkpoint(path)
    assert loaded.model_config == config
    with torch.no_grad():
        torch.testing.assert_close(loaded.model(batch), policy(batch))

    payload = torch.load(path, map_location="cpu", weights_only=True)
    for key, version in (("encoding_version", 1), ("model_format_version", 2)):
        torch.save({**payload, key: version}, path)
        with pytest.raises(CheckpointError):
            load_policy_checkpoint(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_fp16_and_sdpa_compatibility(snapshots):
    policy = build_policy(TransformerConfig(), seed=77).cuda()
    critic = MahjongValueNetwork.from_policy(policy, share_encoder=True)
    batch = pad_decision_inputs_v2(snapshots).to("cuda")
    optimizer = torch.optim.AdamW(
        [*policy.parameters(), *critic.value_head.parameters()]
    )
    scaler = torch.amp.GradScaler("cuda")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = policy(batch)
        values = critic(batch)
        assert logits.dtype == torch.float16
        log_probs = masked_log_probs(logits.float(), batch.mask)
        loss = -log_probs[:, 0].mean() + values.float().square().mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for param in optimizer.param_groups[0]["params"]:
        assert param.grad is not None and torch.isfinite(param.grad).all()
    scaler.step(optimizer)
    with torch.no_grad():
        policy.half().eval()
        values = MahjongValueNetwork.from_policy(policy).eval()(batch)
        assert torch.isfinite(values).all()
        assert torch.isfinite(policy(batch)[batch.mask]).all()


def test_rmsnorm_matches_fp32_formula_and_gradients():
    from mahjong_bc.transformer import RMSNorm

    norm = RMSNorm(32, eps=1e-6)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x_ref = torch.randn(4, 17, 32, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    y_opt = norm(x_opt)
    y_ref = x_ref * torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + norm.eps)
    y_ref = y_ref * norm.weight
    torch.testing.assert_close(y_opt, y_ref, atol=1e-6, rtol=1e-6)
    g_opt = torch.autograd.grad(y_opt.square().mean(), (x_opt, norm.weight))
    g_ref = torch.autograd.grad(y_ref.square().mean(), (x_ref, norm.weight))
    for a, b in zip(g_opt, g_ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def test_self_attention_matches_separate_projections_and_gradients():
    from mahjong_bc.transformer import MultiHeadAttention

    attn = MultiHeadAttention(32, heads=4, dropout=0.0)
    h_self = torch.randn(3, 11, 32, requires_grad=True)
    h_cross = h_self.detach().clone().requires_grad_(True)
    key_mask = torch.ones(3, 11, dtype=torch.bool)
    key_mask[0, -2:] = False
    out_fused = attn(h_self, h_self, key_mask=key_mask)
    out_sep = attn(h_cross, h_cross.clone(), key_mask=key_mask)
    torch.testing.assert_close(out_fused, out_sep, atol=1e-6, rtol=1e-6)
    params = tuple(attn.parameters())
    grads_fused = torch.autograd.grad(out_fused.square().mean(), (h_self, *params))
    grads_sep = torch.autograd.grad(out_sep.square().mean(), (h_cross, *params))
    for a, b in zip(grads_fused, grads_sep, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def test_critic_pooled_only_final_layer_matches_full_encoder_and_gradients(snapshots):
    policy = build_policy(SMALL, seed=23).eval()
    critic = MahjongValueNetwork.from_policy(policy).eval()
    batch = pad_decision_inputs_v2(snapshots)

    full_state = critic.state_encoder(batch, pooled_only=False)
    pooled_state = critic.state_encoder(batch, pooled_only=True)
    val_full = critic.value_head(full_state)
    val_pooled = critic.value_head(pooled_state)
    torch.testing.assert_close(val_pooled, val_full, atol=1e-6, rtol=1e-6)

    params = tuple(critic.parameters())
    g_full = torch.autograd.grad(val_full.square().mean(), params)
    g_pooled = torch.autograd.grad(val_pooled.square().mean(), params)
    for a, b in zip(g_pooled, g_full, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def test_history_temporal_cache_matches_sinusoidal_formula_including_long_and_gapped():
    from mahjong_bc.transformer import _HistoryTemporalEncoding, _sinusoidal_table

    enc = _HistoryTemporalEncoding(32)
    for h_len in (0, 5, 300):
        mask = torch.ones(2, h_len, dtype=torch.bool)
        if h_len >= 5:
            # Non-contiguous valid slots must produce identical pos/recency.
            mask[0, 1] = False
            mask[1, 3:] = False
        out_train = enc(mask, dtype=torch.float32)
        with torch.no_grad():
            out_eval = enc(mask, dtype=torch.float32)

        valid_int = mask.long()
        pos = (valid_int.cumsum(dim=1) - 1).clamp(min=0)
        total = valid_int.sum(dim=1, keepdim=True)
        rec = (total - 1 - pos).clamp(min=0)
        raw = torch.cat(
            (
                _sinusoidal_table(pos, 16, torch.float32),
                _sinusoidal_table(rec, 16, torch.float32),
            ),
            dim=-1,
        )
        expected = enc.proj(raw)
        torch.testing.assert_close(out_train, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_eval, expected, atol=1e-6, rtol=1e-6)
        if h_len == 0:
            # Even empty history must keep proj.weight in the autograd graph.
            grad = torch.autograd.grad(out_train.sum(), (enc.proj.weight,))[0]
            assert torch.equal(grad, torch.zeros_like(enc.proj.weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_packed_matches_padded_forward_and_gradients(snapshots):
    from mahjong_bc.transformer import PackedDecisionInputsV2

    device = torch.device("cuda:0")
    policy = build_policy(SMALL, seed=29).to(device).eval()
    critic = MahjongValueNetwork.from_policy(policy).to(device).eval()
    # Test both all-empty opening history (H=0) and mixed-length real snapshots.
    opening = [s for s in snapshots if len(s.history) == 0][:2]
    assert opening
    for subset in (opening, snapshots[:1], snapshots):
        padded = pad_decision_inputs_v2(subset).to(device)
        b = padded.batch_size
        h_counts = padded.history_mask.sum(dim=1).to(torch.int32)
        c_counts = padded.candidate_mask.sum(dim=1).to(torch.int32)
        cu_h = torch.zeros(b + 1, dtype=torch.int32, device=device)
        cu_h[1:] = h_counts.cumsum(0)
        cu_t = cu_h + torch.arange(b + 1, dtype=torch.int32, device=device) * 32
        cu_c = torch.zeros(b + 1, dtype=torch.int32, device=device)
        cu_c[1:] = c_counts.cumsum(0)
        tot_h = int(cu_h[-1].item())
        tot_c = int(cu_c[-1].item())
        max_h = int(h_counts.max().item())
        max_c = int(c_counts.max().item())
        static_idx = (
            cu_t[:-1, None] + torch.arange(32, dtype=torch.int32, device=device)
        ).reshape(-1).long()
        if tot_h > 0:
            h_rows = torch.repeat_interleave(
                torch.arange(b, dtype=torch.int32, device=device), h_counts
            )
            h_pos = torch.arange(tot_h, dtype=torch.int32, device=device) - cu_h[h_rows]
            h_rec = (h_counts[h_rows] - 1) - h_pos
            h_idx = (cu_t[h_rows] + 32 + h_pos).long()
            hist_flat = padded.history[padded.history_mask]
        else:
            h_pos = torch.empty((0,), dtype=torch.int32, device=device)
            h_rec = torch.empty((0,), dtype=torch.int32, device=device)
            h_idx = torch.empty((0,), dtype=torch.int64, device=device)
            hist_flat = padded.history.reshape(0, padded.history.shape[-1])
        c_rows = torch.repeat_interleave(
            torch.arange(b, dtype=torch.int32, device=device), c_counts
        )
        c_pos = torch.arange(tot_c, dtype=torch.int32, device=device) - cu_c[c_rows]
        c_slot = (c_rows.long() * max_c + c_pos.long())
        cand_flat = padded.candidates[padded.candidate_mask]

        packed = PackedDecisionInputsV2(
            tiles=padded.tiles,
            players=padded.players,
            player_scores=padded.player_scores,
            global_features=padded.global_features,
            history_lengths=padded.history_lengths,
            history=hist_flat,
            history_pos=h_pos,
            history_recency=h_rec,
            max_history_len=max_h,
            cu_seqlens_t=cu_t,
            max_seqlen_t=32 + max_h,
            static_indices=static_idx,
            history_indices=h_idx,
            cu_seqlens_pooled=torch.arange(b + 1, dtype=torch.int32, device=device),
            candidates=cand_flat,
            cu_seqlens_c=cu_c,
            max_seqlen_c=max_c,
            candidate_mask=padded.candidate_mask,
            candidate_slot_indices=c_slot,
        )

        # FP32 exact parity for Actor & Critic forward and gradients.
        logits_pad = policy(padded, validate=False)
        logits_pack = policy(packed, validate=False)
        torch.testing.assert_close(
            logits_pack[padded.mask], logits_pad[padded.mask], atol=1e-5, rtol=1e-5
        )
        val_pad = critic(padded, validate=False)
        val_pack = critic(packed, validate=False)
        torch.testing.assert_close(val_pack, val_pad, atol=1e-5, rtol=1e-5)

        a_params = tuple(policy.parameters())
        ga_pad = torch.autograd.grad(
            logits_pad[padded.mask].square().mean(), a_params
        )
        ga_pack = torch.autograd.grad(
            logits_pack[padded.mask].square().mean(), a_params
        )
        for a, p in zip(ga_pack, ga_pad, strict=True):
            torch.testing.assert_close(a, p, atol=1e-4, rtol=1e-4)

        c_params = tuple(critic.parameters())
        gc_pad = torch.autograd.grad(val_pad.square().mean(), c_params)
        gc_pack = torch.autograd.grad(val_pack.square().mean(), c_params)
        for a, p in zip(gc_pack, gc_pad, strict=True):
            torch.testing.assert_close(a, p, atol=1e-4, rtol=1e-4)
