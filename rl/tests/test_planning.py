import random
from dataclasses import replace

import mahjong_eval
import pytest
from mahjong_rl.config import (
    MODES,
    U64_MAX,
    ScheduleConfig,
    TrainConfig,
    allocate_games,
)
from mahjong_rl.planning import (
    LEARNER,
    MIXED_MODES,
    PAIRS,
    Snapshot,
    build_plan,
    next_train_seed,
)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("run_seed", -1),
        ("train_seed_start", U64_MAX + 1),
        ("games_per_iteration", True),
        ("warmup_iterations", 0),
        ("ppo_iterations", 0),
        ("decision_limit", U64_MAX + 1),
        ("teacher_cache_bytes", 1),
        ("epochs", 0),
        ("minibatch_size", 2.5),
        ("history_capacity", 0),
        ("publication_interval", 0),
        ("device", "mps"),
        ("rollout_cuda_graphs", "false"),
        ("optimize_cuda", "auto"),
        ("gae_lambda", 1.1),
        ("clip_epsilon", 1),
        ("kl_coef", -0.01),
        ("huber_delta", float("inf")),
        ("entropy_coef", float("nan")),
        ("actor_max_grad_norm", 0),
        ("mode_weights", [0, 0, 0]),
        ("mode_weights", [0, 1, -1]),
        ("mode_weights", [0, float("inf"), 1]),
        ("mode_weights", [1, 2]),
        ("actor_optimizer", {"lr": 0}),
        ("critic_optimizer", {"betas": [0.9, 1]}),
        ("actor_optimizer", {"eps": 0}),
        ("critic_optimizer", {"weight_decay": -1}),
        ("actor_optimizer", {"fused": True}),
        ("actor_lr_schedule", {"kind": "exponential", "end_factor": 0.1, "horizon": 10}),
        ("actor_lr_schedule", {"kind": "constant", "end_factor": 0.5}),
        ("actor_lr_schedule", {"kind": "constant", "horizon": 10}),
        ("critic_lr_schedule", {"kind": "linear", "end_factor": 0.1}),
        ("critic_lr_schedule", {"kind": "linear", "end_factor": -0.1, "horizon": 10}),
        ("entropy_schedule", {"kind": "cosine", "end_factor": 0.0, "horizon": 0}),
        ("entropy_schedule", "linear"),
        ("unexpected", 1),
    ],
)
def test_invalid_configuration(key, value):
    with pytest.raises((ValueError, TypeError)):
        TrainConfig.from_dict({key: value})


def test_resolved_config_round_trips():
    config = TrainConfig.from_dict(
        {
            "critic_optimizer": {"amsgrad": True},
            "actor_lr_schedule": {"kind": "cosine", "end_factor": 0.1, "horizon": 100},
            "critic_lr_schedule": {"kind": "linear", "end_factor": 0.25, "horizon": 50},
            "entropy_schedule": {"kind": "linear", "end_factor": 0.0, "horizon": 80},
            "device": "cpu:0",
            "rollout_cuda_graphs": False,
        }
    )
    assert config.device == "cpu"
    assert config.concurrent_games == 64
    assert config.rollout_schedule == "fast_forward"
    assert config.rollout_cuda_graphs is False
    assert config.actor_lr_schedule == ScheduleConfig("cosine", 0.1, 100)
    assert config.critic_lr_schedule == ScheduleConfig("linear", 0.25, 50)
    assert config.entropy_schedule == ScheduleConfig("linear", 0.0, 80)
    assert TrainConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


def test_schedule_factors_and_clamping():
    const = ScheduleConfig()
    assert const.factor(0) == 1.0
    assert const.factor(999) == 1.0

    lin = ScheduleConfig("linear", end_factor=0.2, horizon=4)
    assert [lin.factor(step) for step in range(6)] == pytest.approx(
        [1.0, 0.8, 0.6, 0.4, 0.2, 0.2]
    )

    cos = ScheduleConfig("cosine", end_factor=0.0, horizon=4)
    assert cos.factor(0) == 1.0
    assert cos.factor(2) == pytest.approx(0.5)
    assert cos.factor(4) == 0.0
    assert cos.factor(10) == 0.0
    assert cos.value(0.002, 2) == pytest.approx(0.001)


@pytest.mark.parametrize("schedule", ["async", None, False, ["lockstep"]])
def test_invalid_rollout_schedule(schedule):
    with pytest.raises(ValueError, match="rollout_schedule"):
        TrainConfig(rollout_schedule=schedule)


def test_largest_remainder_uses_exact_weights_and_stable_ties():
    assert allocate_games(8, (50, 25, 25)) == dict(zip(MODES, (4, 2, 2)))
    assert allocate_games(2, (1, 1, 1)) == dict(zip(MODES, (1, 1, 0)))
    assert allocate_games(1, (1e308, 1e308, 0)) == dict(zip(MODES, (1, 0, 0)))
    assert allocate_games(1, (1, 1.0000000000000002, 0)) == dict(zip(MODES, (0, 1, 0)))


def test_uses_native_split_and_explicit_exhaustion(monkeypatch):
    expected = [seed for seed in range(40) if mahjong_eval.seed_split(seed) == "train"]
    cursor = 0
    for seed in expected:
        actual, cursor = next_train_seed(cursor)
        assert actual == seed
    assert len(expected) < 40
    monkeypatch.setattr(mahjong_eval, "seed_split", lambda seed: "train")
    assert next_train_seed(U64_MAX) == (U64_MAX, None)
    with pytest.raises(ValueError, match="exhausted"):
        next_train_seed(None)
    monkeypatch.setattr(mahjong_eval, "seed_split", lambda seed: "test")
    with pytest.raises(ValueError, match="exhausted"):
        next_train_seed(U64_MAX)


def test_plan_cycles_placements_separately_and_samples_in_insertion_order():
    run_id = "a" * 32
    pool = tuple(Snapshot(run_id, i, str(9 - i) * 64) for i in (1, 2))
    config = TrainConfig(games_per_iteration=6, mode_weights=(1, 3, 2))
    rng = random.Random(config.run_seed)
    expected_rng = random.Random(config.run_seed)
    cursor = config.train_seed_start
    placements = dict.fromkeys(MIXED_MODES, 0)
    by_mode = {mode: [] for mode in MIXED_MODES}
    seen = []
    for version in range(1, 4):
        plan, cursor, placements = build_plan(
            config, run_id, version, cursor, placements, pool, rng
        )
        assert [item.mode for item in plan] == [
            "4N",
            "2N2P",
            "2N2P",
            "2N2P",
            "2N2T",
            "2N2T",
        ]
        for position, item in enumerate(plan):
            spec = item.spec
            assert spec.game_id == f"{run_id}:{version}:{position}"
            assert mahjong_eval.seed_split(spec.seed) == "train"
            seen.append(spec.seed)
            if item.mode == "4N":
                assert spec.seat_policies == (LEARNER,) * 4
                continue
            by_mode[item.mode].append(
                tuple(
                    i
                    for i, policy in enumerate(spec.seat_policies)
                    if policy == LEARNER
                )
            )
            if item.mode == "2N2P":
                assert item.opponent == expected_rng.choice(pool)
                assert spec.seat_policies.count(item.opponent.policy_id) == 2
            else:
                assert item.opponent is None
                assert spec.seat_policies.count("T") == 2
    assert by_mode == {"2N2P": list(PAIRS + PAIRS[:3]), "2N2T": list(PAIRS)}
    assert seen == sorted(set(seen))
    all_historical = replace(config, mode_weights=(0, 1, 0), games_per_iteration=1)
    plan, *_ = build_plan(
        all_historical,
        run_id,
        1,
        0,
        dict.fromkeys(MIXED_MODES, 0),
        pool,
        random.Random(7),
    )
    changed_hashes = tuple(replace(snapshot, sha256="f" * 64) for snapshot in pool)
    replay, *_ = build_plan(
        all_historical,
        run_id,
        1,
        0,
        dict.fromkeys(MIXED_MODES, 0),
        changed_hashes,
        random.Random(7),
    )
    assert replay[0].spec == plan[0].spec
    assert replay[0].opponent.sha256 != plan[0].opponent.sha256
