"""Verify v1 RL rejects Encoding v2 Transformer checkpoints cleanly."""

from __future__ import annotations

import pytest
from mahjong_bc import ROLE_POLICY, TransformerConfig, build_policy, save_checkpoint
from mahjong_rl.recovery import read_bc


def test_v1_rl_read_bc_rejects_v2_transformer_checkpoint(tmp_path) -> None:
    path = tmp_path / "transformer.pt"
    model = build_policy(
        TransformerConfig(d_model=32, layers=1, heads=4, ffn_hidden=64, decoder_layers=1),
        seed=5,
    )
    save_checkpoint(path, model, role=ROLE_POLICY)
    with pytest.raises(ValueError, match="Encoding v1"):
        read_bc(path)
