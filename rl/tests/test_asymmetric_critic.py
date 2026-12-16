"""Asymmetric privileged Critic, hidden channel isolation, and recovery tests."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mahjong_bc import TransformerConfig, build_policy, load_policy_checkpoint
from mahjong_rl import _optimize_runtime, rollout, run, training
from mahjong_rl.asymmetric import PRIVILEGED_SCHEMA_VERSION, PrivilegedInputs
from mahjong_rl.config import TrainConfig
from mahjong_rl.model import critic_values
from mahjong_rl.planning import Snapshot, build_plan
from mahjong_rl.profiling import ProfileOptions
from mahjong_rl.recovery import Models, read_commit, write_commit
from mahjong_rl.rollout import LearnerSelector

SMALL_V2 = TransformerConfig(
    d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
)
PRIVILEGED = dict(
    critic_architecture="privileged",
    critic_d_model=32,
    critic_layers=1,
    critic_heads=4,
    critic_ffn_hidden=64,
)


@pytest.fixture
def small_v2_model():
    return build_policy(SMALL_V2, seed=29)


def _privileged_inputs(batch: int = 3, *, seed: int = 0) -> PrivilegedInputs:
    gen = torch.Generator().manual_seed(seed)
    return PrivilegedInputs(
        tiles=torch.zeros((batch, 27, 27), dtype=torch.uint8),
        players=torch.zeros((batch, 4, 21), dtype=torch.uint8),
        player_scores=torch.randint(-32, 32, (batch, 4), generator=gen, dtype=torch.int32),
        global_features=torch.zeros((batch, 20), dtype=torch.uint8),
        hand_counts=torch.randint(0, 5, (batch, 4, 27), generator=gen, dtype=torch.uint8),
        pass_locks=torch.randint(0, 2, (batch, 4), generator=gen, dtype=torch.uint8),
        exchanges=torch.randint(
            0, 27, (batch, 4, 3), generator=gen, dtype=torch.uint8
        ),
        exchange_complete=torch.ones(batch, dtype=torch.uint8),
    )


def test_privileged_config_rejects_incompatible_models(tmp_path: Path, bc_checkpoint: Path):
    for change in (
        {"critic_architecture": "unknown"},
        {"actor_gradient_probe_interval": -1},
        {"critic_d_model": 33, "critic_heads": 4},
    ):
        with pytest.raises(ValueError):
            TrainConfig.from_dict(change)
    with pytest.raises(ValueError, match="Encoding v2"):
        run.train(
            bc_checkpoint,
            tmp_path / "v1-aac",
            config=TrainConfig(**PRIVILEGED),
        )


def test_critic_uses_hidden_facts_and_checks_exchange_completion(small_v2_model):
    assert TrainConfig(critic_architecture="privileged").critic_layers == 2
    models = Models.create(small_v2_model, TrainConfig(**PRIVILEGED))
    assert int(models.critic.privileged_spec[0].item()) == PRIVILEGED_SCHEMA_VERSION
    inputs = _privileged_inputs()
    values = models.critic(inputs)
    for changed in (
        replace(inputs, hand_counts=torch.flip(inputs.hand_counts, dims=[1])),
        replace(inputs, pass_locks=1 - inputs.pass_locks),
        replace(inputs, exchanges=(inputs.exchanges + 1) % 27),
    ):
        assert not torch.allclose(values, models.critic(changed))
    incomplete = replace(inputs, exchange_complete=torch.zeros_like(inputs.exchange_complete))
    with pytest.raises(ValueError, match="exchange"):
        models.critic(incomplete)
    with pytest.raises(ValueError, match="exchange"):
        models.critic(replace(inputs, exchanges=torch.full_like(inputs.exchanges, 27)))


def _plan(config: TrainConfig, snapshot: Snapshot):
    return build_plan(
        config,
        "aac-test",
        1,
        0,
        {"2N2P": 0, "2N2T": 0},
        (snapshot,),
        random.Random(7),
    )[0]


def test_privileged_collection_does_not_change_actor_sampling(small_v2_model):
    cfg = TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 0, 0),
        concurrent_games=2,
        batch_size=8,
    )
    plan = _plan(cfg, Snapshot("aac-rollout", 0, "0" * 64))

    def collect(config):
        learner = LearnerSelector(
            small_v2_model.eval(), torch.device("cpu"), torch.Generator().manual_seed(7), 1
        )
        collected, _ = rollout.collect(plan, learner, {}, config, "ppo", None)
        return training.rollout_rows(collected, 1)

    control = collect(cfg)
    privileged = collect(replace(cfg, **PRIVILEGED))
    for public, private in zip(control, privileged, strict=True):
        assert public.behavior == private.behavior
        assert public.privileged is None
        assert not private.privileged.hand_counts.flags.writeable


def test_gradient_variance_detects_opposite_equal_norm_vectors():
    vectors = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    stats = training.gradient_statistics(iter(vectors))
    assert stats["actor_gradient_variance"] == 2.0
    assert stats["actor_gradient_mean_norm_sq"] == 0
    assert stats["actor_gradient_noise_ratio"] is None
    vectors = torch.tensor([[1.0, 2.0], [-1.0, 1.0], [2.0, 3.0]])
    stats = training.gradient_statistics(iter(vectors))
    assert stats["actor_gradient_variance"] == pytest.approx(vectors.var(dim=0).sum().item())
    assert stats["actor_gradient_mean_norm_sq"] == pytest.approx(
        vectors.mean(0).square().sum().item()
    )


def test_pre_update_values_and_gradient_probe_preserve_ppo(small_v2_model):
    cfg = TrainConfig(
        length_bucketing=True,
        games_per_iteration=2,
        mode_weights=(100, 0, 0),
        concurrent_games=2,
        batch_size=8,
        minibatch_size=16,
        epochs=1,
        history_capacity=1,
        **PRIVILEGED,
    )
    models = Models.create(small_v2_model, cfg)
    snapshot = Snapshot("aac-values", 0, "0" * 64)
    plan = _plan(cfg, snapshot)
    learner = LearnerSelector(
        models.actor, torch.device("cpu"), torch.Generator().manual_seed(7), 1
    )
    collected, _ = rollout.collect(plan, learner, {}, cfg, "ppo", None)
    opt = _optimize_runtime.OptimizeRuntime(models, cfg)
    batches, targets, values = opt._prepare_batches(collected, 1, ppo=True)
    rows = targets.rows
    groups = training.gradient_probe_positions(rows, seed=cfg.run_seed, max_rows=16)
    assert len(groups) == 2 and all(len(g) == 16 for g in groups)
    game_sets = [{rows[i].behavior.key[0] for i in g.tolist()} for g in groups]
    assert game_sets[0].isdisjoint(game_sets[1])
    assert not training.gradient_probe_positions(rows[:1], seed=0, max_rows=16)
    rng = torch.get_rng_state()
    expected = opt._actor_gradient_probe(batches, targets, 0)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in models.actor.parameters())
    assert not models.actor_optimizer.state
    probed = _optimize_runtime.OptimizeRuntime(
        deepcopy(models), replace(cfg, actor_gradient_probe_interval=1)
    )
    assert not torch.equal(batches.eval_order, torch.arange(len(rows)))
    assert values.shape == (len(rows),)
    for index, row in enumerate(rows[:4]):
        solo = opt.adapter.pad_decisions([row])
        privileged = PrivilegedInputs(
            tiles=solo.tiles,
            players=solo.players,
            player_scores=solo.player_scores,
            global_features=solo.global_features,
            hand_counts=torch.tensor(row.privileged.hand_counts[None]),
            pass_locks=torch.tensor(row.privileged.pass_locks[None]),
            exchanges=torch.tensor(row.privileged.exchanges[None]),
            exchange_complete=torch.tensor(
                [int(row.privileged.exchange_complete)], dtype=torch.uint8
            ),
        )
        assert critic_values(models.critic, privileged)[0].item() == pytest.approx(
            values[index].item(), abs=2e-5
        )

    diagnostics = opt.optimize(
        collected, 1, torch.Generator().manual_seed(7), ppo_step=0
    )
    assert "actor_gradient_variance" not in diagnostics
    measured = probed.optimize(
        collected, 1, torch.Generator().manual_seed(7), ppo_step=0
    )
    assert expected["actor_gradient_variance"] > 0
    for key, value in expected.items():
        assert measured.pop(key) == value
    assert measured == diagnostics
    for a, b in zip(models.actor.parameters(), probed.models.actor.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert diagnostics["out_of_sample_explained_variance"] == pytest.approx(
        training.explained_variance(values, targets.mc)
    )


def test_aac_cpu_train_recovery_export_and_replay(tmp_path, small_v2_model, monkeypatch):
    config = TrainConfig(
        games_per_iteration=2,
        mode_weights=(1, 0, 0),
        concurrent_games=2,
        batch_size=8,
        epochs=1,
        minibatch_size=16,
        warmup_iterations=1,
        ppo_iterations=1,
        history_capacity=1,
        actor_gradient_probe_interval=1,
        **PRIVILEGED,
    )
    control = tmp_path / "control"
    interrupted = tmp_path / "interrupted"
    monkeypatch.setattr(run, "uuid4", lambda: SimpleNamespace(hex="c" * 32))
    result = run.train(None, control, config=config, model_config=SMALL_V2)
    assert result["progress"]["version"] == 2
    exported = tmp_path / "policy.pt"
    run.export_policy(control, exported)
    loaded = load_policy_checkpoint(exported)
    assert isinstance(loaded.model, type(small_v2_model))
    assert loaded.encoding_version == 2

    run.train(None, interrupted, config=config, model_config=SMALL_V2, iteration_limit=1)
    real_write = run.write_commit

    def fail_commit(path, state):
        if state["progress"]["version"] == 2:
            raise OSError("injected AAC commit failure")
        real_write(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(run, "write_commit", fail_commit)
        with pytest.raises(OSError, match="injected AAC commit failure"):
            run.resume(interrupted)
    replay = run.resume(interrupted)
    assert replay["progress"]["version"] == 2
    assert run.verify_history(interrupted)["verified_iterations"] == 2
    left, right = read_commit(control), read_commit(interrupted)
    for group in ("actor", "critic", "reference"):
        for key, value in left["models"][group].items():
            torch.testing.assert_close(value, right["models"][group][key], rtol=0, atol=0)
    assert left["last_diagnostics"] == right["last_diagnostics"]

    # Changing only heads leaves all parameter and optimizer shapes intact.
    right["config"]["critic_heads"] = 8
    write_commit(interrupted, right)
    with pytest.raises(ValueError, match="Critic architecture"):
        run.resume(interrupted, ppo_iterations=2)

    # Older privileged schema versions are rejected even if tensor keys match.
    stale_schema = read_commit(control)
    stale_schema["models"]["critic"]["privileged_spec"][0] = 1
    write_commit(control, stale_schema)
    with pytest.raises(ValueError, match="Critic architecture"):
        run.resume(control, ppo_iterations=2)


def test_aac_trace_preserves_training_channel(tmp_path):
    cfg = TrainConfig(games_per_iteration=1, mode_weights=(1, 0, 0), **PRIVILEGED)
    result = run.train(
        None, tmp_path / "trace-run", config=cfg, model_config=SMALL_V2,
        iteration_limit=1, profiling=ProfileOptions(tmp_path / "profile", trace=True),
    )
    assert result["progress"]["warmup"] == 1
    assert list((tmp_path / "profile").glob("*.trace.json.gz"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_aac_cuda_amp_cuda_graph_smoke(tmp_path):
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        config = TrainConfig(
            device="cuda:0",
            games_per_iteration=2,
            mode_weights=(1, 1, 1),
            concurrent_games=2,
            batch_size=16,
            epochs=1,
            minibatch_size=32,
            warmup_iterations=1,
            ppo_iterations=1,
            history_capacity=1,
            amp=True,
            length_bucketing=True,
            cuda_graphs=True,
            actor_gradient_probe_interval=1,
            **PRIVILEGED,
        )
        result = run.train(
            None, tmp_path / "aac-cuda", config=config, model_config=SMALL_V2
        )
        assert result["progress"]["ppo"] == 1
        diagnostics = result["last_diagnostics"]
        assert "out_of_sample_explained_variance" in diagnostics
        assert diagnostics["actor_gradient_variance"] > 0
        assert diagnostics["actor_grad_norm_variance"] is not None
        assert diagnostics["critic_grad_norm_variance"] is not None
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
