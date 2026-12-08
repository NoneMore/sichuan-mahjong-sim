"""A complete CPU RL run through the real Env and ordinary compare CLI."""

import hashlib
import json

import mahjong_eval
import torch
from mahjong_bc.checkpoint import load_policy_checkpoint
from mahjong_bc.data import pad_decision_inputs
from mahjong_bc.policy import CandidatePolicy, greedy_indices
from mahjong_eval import cli as compare_cli
from mahjong_eval import records
from mahjong_eval.inference import FrozenPolicy
from mahjong_rl import cli, run
from mahjong_rl.recovery import SCHEMA_VERSION, read_commit


def assert_same_tensors(expected, actual):
    assert expected.keys() == actual.keys()
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)


def test_native_smoke_train_extend_export_and_compare(
    bc_checkpoint, small_model, tmp_path, capsys
):
    directory = tmp_path / "rl"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "games_per_iteration": 3,
                "mode_weights": [1, 1, 1],
                "concurrent_games": 2,
                "batch_size": 16,
                "minibatch_size": 64,
                "epochs": 1,
                "ppo_iterations": 1,
                "history_capacity": 1,
            }
        ),
        encoding="utf-8",
    )
    run_args = ["--run-dir", str(directory)]
    assert (
        cli.main(
            [
                "train",
                "--checkpoint",
                str(bc_checkpoint),
                "--config",
                str(config_path),
                "--iteration-limit",
                "1",
                *run_args,
            ]
        )
        == 0
    )
    warmup = read_commit(directory)
    assert warmup["progress"]["warmup"] == warmup["progress"]["version"] == 1
    assert warmup["progress"]["ppo"] == 0
    assert warmup["pool"][0]["publication_index"] == 0
    assert (
        warmup["initial_checkpoint"]["sha256"]
        == hashlib.sha256(bc_checkpoint.read_bytes()).hexdigest()
    )
    frozen_initial = small_model.state_dict()
    assert_same_tensors(frozen_initial, warmup["models"]["actor"])
    assert_same_tensors(frozen_initial, warmup["models"]["reference"])
    assert not warmup["optimizers"]["actor"]["state"]
    assert warmup["optimizers"]["critic"]["state"]
    assert any(
        not torch.equal(tensor, warmup["models"]["critic"][f"state_encoder.{name}"])
        for name, tensor in small_model.state_encoder.state_dict().items()
    )
    assert cli.main(["resume", *run_args]) == 0
    first = read_commit(directory)
    first_history = run.status(directory, include_games=True)["iterations"]
    assert first["schema_version"] == SCHEMA_VERSION
    assert first["progress"]["ppo"] == 1 and first["progress"]["version"] == 2
    assert [entry["publication_index"] for entry in first["pool"]] == [1]
    bc_checkpoint.unlink()
    assert cli.main(["resume", "--ppo-iterations", "2", *run_args]) == 0
    final = read_commit(directory)
    final_full = run.status(directory, include_games=True)
    assert [item["diagnostics"]["phase"] for item in final_full["iterations"]] == [
        "warmup",
        "ppo",
        "ppo",
    ]
    assert final["progress"]["ppo"] == 2 and final["progress"]["version"] == 3
    assert final_full["iterations"][:2] == first_history
    assert final["last_diagnostics"] == final_full["iterations"][-1]["diagnostics"]
    assert [entry["publication_index"] for entry in final["pool"]] == [2]
    assert_same_tensors(frozen_initial, final["models"]["reference"])
    assert any(
        not torch.equal(value, final["models"]["actor"][key])
        for key, value in frozen_initial.items()
    )
    for ordinal, iteration in enumerate(final_full["iterations"], 1):
        diagnostics = iteration["diagnostics"]
        assert diagnostics["collection_version"] == ordinal
        assert diagnostics["critic_grad_norms"]
        assert len(iteration["games"]) == 3
        for entry in iteration["games"]:
            assert entry["collection_version"] == ordinal and sum(entry["scores"]) == 0
            assert mahjong_eval.seed_split(int(entry["seed"], 16)) == "train"
            assert len(entry["non_forced_by_seat"]) == len(entry["forced_by_seat"]) == 4
        assert all(
            count["games"] == 1 and count["eligible"] > 0
            for count in diagnostics["mode_counts"].values()
        )
        if ordinal > 1:
            assert diagnostics["actor_grad_norms"]
            assert all(
                diagnostics[name] is not None
                for name in (
                    "reference_kl",
                    "entropy",
                    "clipping_fraction",
                    "approx_old_new_kl",
                )
            )

    export = tmp_path / "policy.pt"
    assert cli.main(["export", "--out", str(export), *run_args]) == 0
    assert cli.main(["export", "--out", str(directory / "rl_last.pt"), *run_args]) == 1
    exported = load_policy_checkpoint(export)
    assert exported.role == "policy" and exported.training is None
    assert exported.checkpoint_format_version == 3
    assert (
        exported.metrics["initial_checkpoint_sha256"]
        == final["initial_checkpoint"]["sha256"]
    )
    assert exported.metrics["iteration"] == 3
    assert_same_tensors(final["models"]["actor"], exported.model.state_dict())
    policy = FrozenPolicy(export)
    assert policy.role == "policy"
    committed_actor = CandidatePolicy(exported.model_config)
    committed_actor.load_state_dict(final["models"]["actor"])
    validation_seed = next(
        seed for seed in range(100) if mahjong_eval.seed_split(seed) == "validation"
    )
    decisions = [mahjong_eval.Env().reset(seed) for seed in (0, validation_seed)]
    inputs = pad_decision_inputs(decisions)
    with torch.no_grad():
        expected = greedy_indices(
            committed_actor(inputs.states, inputs.candidates, inputs.mask), inputs.mask
        )
    assert policy.select_indices(decisions) == expected.tolist()

    compare = tmp_path / "compare"
    assert (
        compare_cli.main(
            [
                "compare",
                "--checkpoint",
                str(export),
                "--split",
                "validation",
                "--seeds",
                str(validation_seed),
                "--out",
                str(compare),
                "--teacher-cache-bytes",
                "0",
                "--concurrent-games",
                "2",
            ]
        )
        == 0
    )
    paths = records.run_paths(compare)
    plan = records.read_plan(paths.plan)
    games = records.read_records(paths.records, plan, require_complete=True)
    assert plan.metadata["checkpoint"]["role"] == "policy"
    assert (
        plan.metadata["checkpoint"]["sha256"]
        == hashlib.sha256(export.read_bytes()).hexdigest()
    )
    assert len(games) == 6
    assert {game.neural_seats for game in games} == {
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    }
    assert all(game.seed == validation_seed and sum(game.scores) == 0 for game in games)
    capsys.readouterr()
    assert cli.main(["status", *run_args]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert "iterations" not in summary
    assert summary["progress"]["version"] == 3
    assert summary["last_diagnostics"]["collection_version"] == 3
    assert cli.main(["status", "--include-diagnostics", *run_args]) == 0
    diag_only = json.loads(capsys.readouterr().out)
    assert len(diag_only["iterations"]) == 3
    assert all("games" not in item for item in diag_only["iterations"])
    assert cli.main(["status", "--include-games", "--iteration", "2", *run_args]) == 0
    single = json.loads(capsys.readouterr().out)
    assert len(single["iterations"]) == 1
    assert single["iterations"][0]["diagnostics"]["collection_version"] == 2
    assert len(single["iterations"][0]["games"]) == 3
