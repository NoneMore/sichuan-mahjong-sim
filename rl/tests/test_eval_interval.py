"""Post-update evaluation must not change the training trajectory."""

import json
from dataclasses import replace

import torch
from mahjong_bc import TransformerConfig

from mahjong_rl import run
from mahjong_rl.config import TrainConfig
from mahjong_rl.recovery import read_commit


def test_sparse_evaluation_across_phases_and_resume(tmp_path):
    model = TransformerConfig(
        d_model=32, layers=2, heads=4, ffn_hidden=64, decoder_layers=1, dropout=0.0
    )
    config = TrainConfig(
        run_seed=11,
        games_per_iteration=2,
        # Teacher opponents give the warmup rollouts nonconstant returns.
        mode_weights=(0, 0, 1),
        concurrent_games=2,
        batch_size=8,
        warmup_iterations=2,
        ppo_iterations=7,
        epochs=1,
        minibatch_size=64,
        history_capacity=2,
        publication_interval=2,
        kl_coef=0.0,
    )
    every, sparse = tmp_path / "every", tmp_path / "sparse"
    run.train(None, every, config=config, model_config=model)
    run.train(
        None,
        sparse,
        config=replace(config, eval_interval=3, ppo_iterations=4),
        model_config=model,
    )
    run.resume(sparse, ppo_iterations=7)
    assert run.verify_history(sparse)["verified_iterations"] == 9

    baseline, resumed = read_commit(every), read_commit(sparse)
    assert "eval_interval" not in baseline["config"]
    assert resumed["config"]["eval_interval"] == 3
    for model_key in ("actor", "critic"):
        torch.testing.assert_close(
            baseline["models"][model_key], resumed["models"][model_key], rtol=0, atol=0
        )

    def diagnostics(directory):
        with (directory / "diagnostics.jsonl").open(encoding="utf-8") as rows:
            return [json.loads(row)["diagnostics"] for row in rows]

    # Warmup ends at 2. PPO evaluates at steps 3 and 6, plus both budget ends.
    fields = (
        "explained_variance", "reference_kl", "entropy", "clipping_fraction",
        "approx_old_new_kl",
    )
    pre_update = "out_of_sample_explained_variance"
    for expected, actual in zip(diagnostics(every), diagnostics(sparse), strict=True):
        assert actual[pre_update] == expected[pre_update]
        if expected["phase"] == "warmup":
            assert expected["explained_variance"] is not None
        else:
            assert expected["reference_kl"] is not None
        evaluated = actual["iteration"] in {2, 5, 6, 8, 9}
        for key in fields:
            assert actual[key] == (expected[key] if evaluated else None)
