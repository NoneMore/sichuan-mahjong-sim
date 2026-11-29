import pytest
import torch
from mahjong_bc.checkpoint import save_checkpoint
from mahjong_bc.config import ModelConfig
from mahjong_bc.policy import build_policy


@pytest.fixture(autouse=True, scope="session")
def deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.set_num_threads(threads)


@pytest.fixture
def small_model():
    return build_policy(
        ModelConfig(
            architecture="suit-rank-resnet",
            state_hidden=(8,),
            scorer_hidden=(8,),
            activation="gelu",
        ),
        seed=23,
    )


@pytest.fixture
def bc_checkpoint(tmp_path, small_model):
    path = tmp_path / "bc.pt"
    save_checkpoint(path, small_model, role="policy")
    return path
