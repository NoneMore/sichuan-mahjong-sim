"""Tests for Encoding v2 suit-permutation TTA in FrozenPolicy and Arena."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from _checkpoint_fixtures import build_checkpoint
from mahjong_bc import (
    ROLE_POLICY,
    SUIT_PERMUTATIONS,
    SUIT_TTA_PERMUTATIONS,
    TransformerConfig,
    build_policy,
    masked_log_probs,
    pad_decision_inputs_v2,
    permute_suits_v2,
    save_checkpoint,
)
from mahjong_bc.errors import ConfigurationError
from mahjong_bc.policy import score_policy
from mahjong_eval import arena, cli, execution
from mahjong_eval.inference import FrozenPolicy

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)


@pytest.fixture(scope="module")
def v2_checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tta-v2") / "policy-v2.pt"
    model = build_policy(SMALL_V2, seed=13).eval()
    save_checkpoint(path, model, role=ROLE_POLICY)
    return path


@pytest.fixture(scope="module")
def v1_checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tta-v1") / "policy-v1.pt"
    return build_checkpoint(path, role=ROLE_POLICY, hidden=8, model_seed=5).path


def _sample_v2_decisions(seed: int = 2, limit: int = 6):
    import mahjong_eval

    env = mahjong_eval.Env(encoding_version=2)
    pending = env.reset(seed)
    decisions = []
    while not isinstance(pending, mahjong_eval.Terminal) and len(decisions) < limit:
        if pending.candidate_count > 1:
            decisions.append(pending)
        pending = env.step(pending.decision_id, 0)
    assert decisions
    return decisions


def test_frozen_policy_suit_tta_validation(v1_checkpoint, v2_checkpoint):
    for bad in (0, 2, 4, True, "6"):
        with pytest.raises(ConfigurationError, match="suit_tta"):
            FrozenPolicy(v2_checkpoint, suit_tta=bad)  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError, match="Encoding v2"):
        FrozenPolicy(v1_checkpoint, suit_tta=3)

    policy = FrozenPolicy(v2_checkpoint, suit_tta=6)
    assert policy.suit_tta == 6


@pytest.mark.parametrize("tta", (3, 6))
def test_frozen_policy_tta_matches_manual_log_prob_average(v2_checkpoint, tta):
    decisions = _sample_v2_decisions(seed=2, limit=4)
    policy = FrozenPolicy(v2_checkpoint, suit_tta=tta)
    inputs = pad_decision_inputs_v2(decisions)

    actual_scores = policy._score(inputs)
    expected_views = []
    with torch.no_grad():
        for perm in SUIT_TTA_PERMUTATIONS[tta]:
            view = permute_suits_v2(inputs, perm)
            logits = score_policy(policy._model, view, validate=False)
            expected_views.append(masked_log_probs(logits, view.mask))
    valid = inputs.mask
    expected_mean = torch.stack(expected_views, dim=0).masked_fill(
        ~valid.unsqueeze(0), 0.0
    ).mean(dim=0)
    expected = torch.where(valid, expected_mean, float("-inf"))
    assert torch.allclose(actual_scores[valid], expected[valid], atol=1e-6)
    assert torch.equal(torch.isneginf(actual_scores), ~valid)


def test_tta6_is_strictly_suit_permutation_invariant(v2_checkpoint):
    decisions = _sample_v2_decisions(seed=2, limit=4)
    policy = FrozenPolicy(v2_checkpoint, suit_tta=6)
    base_inputs = pad_decision_inputs_v2(decisions)
    base_scores = policy._score(base_inputs)
    valid = base_inputs.mask

    for perm in SUIT_PERMUTATIONS[1:]:
        perm_inputs = permute_suits_v2(base_inputs, perm)
        perm_scores = policy._score(perm_inputs)
        assert torch.allclose(perm_scores[valid], base_scores[valid], atol=1e-5)


def test_arena_policy_spec_and_cli_parsing_with_tta(tmp_path):
    spec1 = arena.parse_policy_spec("base=checkpoint:C:\\models\\p.pt")
    assert spec1.suit_tta == 1
    assert spec1.checkpoint == Path("C:\\models\\p.pt")

    spec3 = arena.parse_policy_spec("tta3=checkpoint+tta3:C:\\models\\p.pt")
    assert spec3.suit_tta == 3
    assert spec3.checkpoint == Path("C:\\models\\p.pt")

    spec6 = arena.parse_policy_spec("tta6=checkpoint+tta6:models/p.pt")
    assert spec6.suit_tta == 6
    assert spec6.checkpoint == Path("models/p.pt")

    with pytest.raises(arena.ArenaError, match="modifier"):
        arena.parse_policy_spec("bad=checkpoint+tta2:models/p.pt")
    with pytest.raises(arena.ArenaError, match="suit_tta"):
        arena.PolicySpec("t", arena.POLICY_KIND_TEACHER, suit_tta=3)

    cfg_path = tmp_path / "arena.json"
    cfg_path.write_text(
        json.dumps(
            {
                "policies": {
                    "base": {"kind": "checkpoint", "checkpoint": "a.pt"},
                    "tta": {"kind": "checkpoint", "checkpoint": "a.pt", "suit_tta": 6},
                }
            }
        ),
        encoding="utf-8",
    )
    parsed = cli._parse_config_policies(
        json.loads(cfg_path.read_text(encoding="utf-8"))["policies"], tmp_path
    )
    assert [(s.policy_id, s.suit_tta) for s in parsed] == [("base", 1), ("tta", 6)]


def test_arena_end_to_end_tta6_vs_tta1(v2_checkpoint, tmp_path):
    out = tmp_path / "arena-tta"
    code = cli.main(
        [
            "arena",
            "--policy",
            f"tta6=checkpoint+tta6:{v2_checkpoint}",
            "--policy",
            f"base=checkpoint:{v2_checkpoint}",
            "--matchup",
            "2v2",
            "--split",
            "validation",
            "--seeds",
            "2",
            "--batch-size",
            "8",
            "--concurrent-games",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    plan = arena.read_arena_plan(out / "plan.json")
    assert plan.policies["tta6"]["suit_tta"] == 6
    assert "suit_tta" not in plan.policies["base"]
    summary = arena.finalize_arena_run(out)
    assert summary["games"] == 6
    assert execution.DEFAULT_BATCH_SIZE > 0
