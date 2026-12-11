from __future__ import annotations

import pytest
import torch

from mahjong_bc import (
    CheckpointError,
    ModelConfig,
    ROLE_BEST,
    ROLE_POLICY,
    build_policy,
    load_policy_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize("architecture", ("mlp", "suit-rank-resnet"))
def test_policy_checkpoint_roundtrip(tmp_path, architecture: str) -> None:
    config = ModelConfig(
        architecture=architecture, state_hidden=(32,), scorer_hidden=(16,)
    )
    model = build_policy(config, seed=5)
    path = tmp_path / f"{architecture}.pt"
    save_checkpoint(path, model, role=ROLE_POLICY, metrics={"score": 0.5})

    loaded = load_policy_checkpoint(path)
    assert loaded.role == ROLE_POLICY
    assert loaded.model_config == config
    assert loaded.training is None
    assert loaded.metrics == {"score": 0.5}
    assert not loaded.model.training
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[key], value)


def test_best_checkpoint_retains_json_safe_training_metadata(tmp_path) -> None:
    config = ModelConfig(architecture="suit-rank-resnet", state_hidden=(16,), scorer_hidden=(8,))
    model = build_policy(config, seed=3)
    path = tmp_path / "best.pt"
    save_checkpoint(
        path,
        model,
        role=ROLE_BEST,
        training={
            "completed_epochs": 5,
            "device_type": "cpu",
            "optimizer_state": {"ignored": True},
        },
    )
    loaded = load_policy_checkpoint(path)
    assert loaded.role == ROLE_BEST
    assert loaded.training == {"completed_epochs": 5, "device_type": "cpu"}
    assert loaded.metadata()["completed_epochs"] == 5


def test_checkpoint_rejects_unsupported_format_version(tmp_path) -> None:
    path = tmp_path / "old.pt"
    model = build_policy(ModelConfig(state_hidden=(16,), scorer_hidden=(8,)), seed=1)
    save_checkpoint(path, model, role=ROLE_POLICY)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["checkpoint_format_version"] = 2
    torch.save(payload, path)
    with pytest.raises(CheckpointError):
        load_policy_checkpoint(path)
