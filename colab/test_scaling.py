"""Scaling, publication and reuse contracts without a Colab session."""

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import scaling


class ScalingPublicationTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(scaling, "CONTENT", root))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        (root / "drive/MyDrive").mkdir(parents=True)
        self.exp_id, self.run, self.drive = scaling.settings()
        (self.run / "snapshots").mkdir(parents=True)
        (self.run / "games").mkdir(parents=True)
        self.drive.mkdir(parents=True)
        (self.drive / "runtime.tar.gz").write_bytes(b"pinned bundle")

    def commit(self, ppo, *, variant="a"):
        data = f"policy {ppo}".encode()
        digest = hashlib.sha256(data).hexdigest()
        (self.run / "snapshots" / f"p{ppo}-{digest}.pt").write_bytes(data)
        (self.run / scaling.COMMIT).write_bytes(f"commit {ppo} {variant}".encode())
        version = 1 + ppo
        diag_lines = []
        digest_tip = hashlib.sha256(b"").hexdigest()
        for ordinal in range(1, version + 1):
            shard_name = f"iter-{ordinal:06d}.jsonl.gz"
            shard_bytes = f"games {ordinal} {variant if ordinal == version else 'a'}".encode()
            (self.run / "games" / shard_name).write_bytes(shard_bytes)
            entry = {
                "iteration": ordinal,
                "diagnostics": {
                    "iteration": ordinal,
                    "actor_loss": 0.1 * ordinal,
                    "critic_loss": 0.2 * ordinal,
                    "explained_variance": 0.5,
                    "reference_kl": 0.01,
                    "entropy": 1.2,
                    "clipping_fraction": 0.05,
                    "approx_old_new_kl": 0.002,
                    "actor_lr": 1e-4 / ordinal,
                    "critic_lr": 3e-4 / ordinal,
                    "entropy_coef": 0.002 / ordinal,
                },
                "games_sha256": hashlib.sha256(shard_bytes).hexdigest(),
                "previous_sha256": digest_tip,
            }
            line = (json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8")
            diag_lines.append(line)
            digest_tip = hashlib.sha256(line).hexdigest()
        diag_bytes = b"".join(diag_lines)
        (self.run / scaling.DIAGNOSTICS).write_bytes(diag_bytes)
        return {
            "schema_version": 2,
            "run_id": "same run",
            "config": {"device": "cpu", "warmup_iterations": 1, "ppo_iterations": max(1, ppo), "publication_interval": 1},
            "progress": {"version": version, "ppo": ppo},
            "pool": [{"publication_index": ppo, "sha256": digest}],
            "last_diagnostics": json.loads(diag_lines[-1])["diagnostics"],
            "history": {
                "diagnostics_bytes": len(diag_bytes),
                "last_diagnostics_offset": len(diag_bytes) - len(diag_lines[-1]),
                "diagnostics_chain_sha256": digest_tip,
            },
        }

    def test_failed_publication_leaves_a_restorable_boundary_and_retry_publishes(self):
        old_state = self.commit(0)
        first = [{"from_version": 0, "to_version": 1, "elapsed_seconds": 60}]
        old = scaling.publish_run(self.run, self.drive, old_state, first, None)
        new_state = self.commit(1, variant="stale")
        timing = [*first, {"from_version": 1, "to_version": 2, "elapsed_seconds": 30}]
        scaling.write_timing(self.run, timing)
        add = tarfile.TarFile.add

        def interrupt(archive, path, *, arcname):
            if arcname == scaling.COMMIT:
                raise OSError("interrupted Drive write")
            return add(archive, path, arcname=arcname)

        with patch.object(tarfile.TarFile, "add", interrupt), self.assertRaisesRegex(OSError, "interrupted"):
            scaling.publish_run(self.run, self.drive, new_state, timing, old)

        # Loose Drive game shard from failed publish is ignored on restore.
        self.assertTrue((self.drive / "games" / "iter-000002.jsonl.gz").is_file())
        restored = self.run.with_name("fresh-vm")
        scaling.restore_run(restored, self.drive)
        self.assertEqual((restored / scaling.COMMIT).read_bytes(), b"commit 0 a")
        self.assertEqual(scaling.read_timing(restored), first)
        self.assertEqual({p.name for p in (restored / "snapshots").iterdir()}, set(old["snapshots"]))
        self.assertEqual({p.name for p in (restored / "games").iterdir()}, {"iter-000001.jsonl.gz"})
        self.assertEqual(
            (restored / scaling.DIAGNOSTICS).stat().st_size,
            old_state["history"]["diagnostics_bytes"],
        )

        # Re-publishing with different bytes for shard 2 overwrites the loose Drive file.
        retry_state = self.commit(1, variant="final")
        with (
            patch.object(scaling, "status", return_value=retry_state),
            patch.object(scaling, "cli", side_effect=AssertionError("budget is exhausted")),
        ):
            scaling.train(self.run, self.drive)
        published = scaling.read_recovery(self.drive)
        self.assertEqual(published["status"]["progress"], retry_state["progress"])
        self.assertEqual(published["timing"], timing)
        self.assertEqual(
            (self.drive / "games" / "iter-000002.jsonl.gz").read_bytes(),
            b"games 2 final",
        )
        with patch.object(scaling, "status", return_value=old_state), self.assertRaisesRegex(ValueError, "ahead"):
            scaling.coordinate_run(restored, self.drive)
        self.assertEqual((restored / scaling.COMMIT).read_bytes(), b"commit 0 a")

    def test_incremental_upload_and_lightweight_recovery_archive(self):
        copied = []
        real_copy = scaling.atomic_copy

        def spy_copy(source, target, **options):
            copied.append((source.parent.name, source.name))
            return real_copy(source, target, **options)

        with patch.object(scaling, "atomic_copy", side_effect=spy_copy):
            state0 = self.commit(0)
            pub0 = scaling.publish_run(self.run, self.drive, state0, [], None)
            self.assertCountEqual(copied, [("snapshots", pub0["snapshots"][0]), ("games", "iter-000001.jsonl.gz")])
            copied.clear()

            # Append uncommitted trailing garbage to local diagnostics.jsonl before chunk 2 publish.
            state1 = self.commit(1)
            expected_diag = (self.run / scaling.DIAGNOSTICS).read_bytes()
            with (self.run / scaling.DIAGNOSTICS).open("ab") as handle:
                handle.write(b'{"uncommitted":true}\n')
            pub1 = scaling.publish_run(self.run, self.drive, state1, [], pub0)
            # Only the new snapshot and new game shard are uploaded; shard 1 is never re-copied.
            self.assertCountEqual(copied, [("snapshots", pub1["snapshots"][1]), ("games", "iter-000002.jsonl.gz")])

        # recovery.tar contains lightweight report.json + rl_last.pt + exact committed diagnostics.jsonl.
        with tarfile.open(self.drive / scaling.RECOVERY, "r:") as archive:
            self.assertEqual(set(archive.getnames()), {"report.json", scaling.COMMIT, scaling.DIAGNOSTICS})
            report = json.load(archive.extractfile("report.json"))
            self.assertNotIn("iterations", report["status"])
            archived_diag = archive.extractfile(scaling.DIAGNOSTICS).read()
            self.assertEqual(archived_diag, expected_diag)

    def test_restore_includes_frozen_opponents_but_milestones_do_not(self):
        state = self.commit(0)
        data = b"external opponent"
        digest = hashlib.sha256(data).hexdigest()
        state["frozen_opponents"] = [{"index": 0, "sha256": digest}]
        name = f"f0-{digest}.pt"
        (self.run / "snapshots" / name).write_bytes(data)
        report = scaling.publish_run(self.run, self.drive, state, [], None)
        self.assertNotIn(name, report["snapshots"])
        restored = self.run.with_name("fresh-vm")
        scaling.restore_run(restored, self.drive)
        self.assertEqual((restored / "snapshots" / name).read_bytes(), data)

    def test_divergent_local_history_cannot_replace_published_boundary(self):
        prior = scaling.publish_run(self.run, self.drive, self.commit(0, variant="other"), [], None)
        archive = self.drive / scaling.RECOVERY
        published = archive.read_bytes()
        next_state = self.commit(1)
        with self.assertRaisesRegex(ValueError, "diagnostics histories disagree"):
            scaling.publish_run(self.run, self.drive, next_state, [], prior)
        self.assertEqual(archive.read_bytes(), published)
        self.assertEqual((self.drive / "games" / "iter-000001.jsonl.gz").read_bytes(), b"games 1 other")

    def test_corrupt_games_are_rejected_on_publish_and_restore(self):
        previous = scaling.publish_run(self.run, self.drive, self.commit(0), [], None)
        next_state = self.commit(1)
        (self.run / "games" / "iter-000002.jsonl.gz").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "shard integrity"):
            scaling.publish_run(self.run, self.drive, next_state, [], previous)
        self.assertEqual(scaling.read_recovery(self.drive), previous)

        (self.drive / "games" / "iter-000001.jsonl.gz").write_bytes(b"damaged")
        restored = self.run.with_name("fresh-vm")
        with self.assertRaisesRegex(ValueError, "shard integrity"):
            scaling.restore_run(restored, self.drive)
        self.assertFalse(restored.exists())

    def test_v2_archive_requires_committed_diagnostics(self):
        state = self.commit(0)
        scaling.publish_run(self.run, self.drive, state, [], None)
        recovery = self.drive / scaling.RECOVERY
        incomplete = recovery.with_suffix(".incomplete")
        with tarfile.open(recovery) as source, tarfile.open(incomplete, "w:") as target:
            for name in ("report.json", scaling.COMMIT):
                with source.extractfile(name) as stream:
                    target.addfile(source.getmember(name), stream)
        incomplete.replace(recovery)
        with self.assertRaisesRegex(ValueError, "missing diagnostics.jsonl"):
            scaling.read_recovery(self.drive, include_diagnostics=True)
        restored = self.run.with_name("fresh-vm")
        with self.assertRaisesRegex(ValueError, "missing diagnostics.jsonl"):
            scaling.restore_run(restored, self.drive)
        self.assertFalse(restored.exists())

    def test_default_eval_seeds_without_seed_file(self):
        import mahjong_eval

        seeds = scaling.eval_seeds("validation")
        self.assertEqual(len(seeds), 512)
        self.assertEqual(seeds, [s for s in range(seeds[-1] + 1) if mahjong_eval.seed_split(s) == "validation"])

    def test_eval_reuses_completed_runs_and_reads_committed_diagnostics(self):
        state0 = self.commit(0)
        pub0 = scaling.publish_run(self.run, self.drive, state0, [], None)
        state1 = self.commit(1)
        scaling.publish_run(
            self.run,
            self.drive,
            state1,
            [{"from_version": 0, "to_version": 2, "elapsed_seconds": 3600}],
            pub0,
        )
        shutil.rmtree(self.run)
        compared = []

        def run_cli(module, command, *options, output=None):
            if command == "analyze":
                out = options[options.index("--out") + 1]
                out.write_text(
                    json.dumps(
                        {
                            "series": {"p1": {"gain_vs_baseline": {"mean": 0.05}}},
                            "comparability": {"ok": True},
                        }
                    )
                )
            elif command == "arena":
                out = options[options.index("--out") + 1]
                out.mkdir()
                if "teacher=native_teacher" in options:
                    compared.append(options[options.index("--seeds") + 1])
                    policy = next(
                        arg.split("=", 1)[0]
                        for arg in options
                        if isinstance(arg, str) and "=checkpoint:" in arg
                    )
                    (out / "summary.json").write_text(
                        json.dumps({"policies": {policy: {"deal_mean": 0.1, "deal_se": 0.2}}})
                    )
                else:
                    (out / "summary.json").write_text(
                        json.dumps(
                            {
                                "pairwise": [
                                    {"policy_a": "p1", "policy_b": "p0", "head_to_head": {"mean": 0.04}}
                                ]
                            }
                        )
                    )

        def evaluate(seeds):
            with patch.object(scaling, "eval_seeds", return_value=seeds):
                scaling.evaluate(self.exp_id, self.run, self.drive)

        with (
            patch.object(scaling, "cli", side_effect=run_cli),
            patch.object(scaling, "eval_identity", return_value={}),
            patch.dict(os.environ, {"MAHJONG_EVAL_DEVICE": "cpu", "MAHJONG_EVAL_MILESTONES": "1"}),
        ):
            evaluate([2, 10])
            shutil.rmtree(scaling.CONTENT / "eval")
            evaluate([2, 10])
            evaluate([10, 22])
        self.assertEqual(compared, ["2,10", "2,10", "10,22", "10,22"])
        summaries = list(self.drive.glob("eval/*/scaling_summary.json"))
        self.assertEqual({tuple(json.loads(path.read_text())["seeds"]) for path in summaries}, {(2, 10), (10, 22)})
        p1_row = [
            row
            for row in json.loads(summaries[0].read_text())["milestones"]
            if row["ppo_iteration"] == 1
        ][0]
        self.assertEqual(p1_row["actor_loss"], 0.2)
        self.assertEqual(p1_row["explained_variance"], 0.5)
        self.assertAlmostEqual(p1_row["actor_lr"], 5e-5)
        self.assertAlmostEqual(p1_row["critic_lr"], 1.5e-4)
        self.assertAlmostEqual(p1_row["entropy_coef"], 0.001)

        (self.run / "snapshots").mkdir(parents=True)
        (self.run / "games").mkdir()
        self.commit(0)
        with (
            patch.object(scaling, "status", return_value=self.commit(1)),
            patch.object(scaling, "cli", side_effect=run_cli),
            patch.object(scaling, "eval_identity", return_value={}),
            patch.object(scaling, "eval_seeds", return_value=[2, 10]),
            patch.dict(os.environ, {"MAHJONG_EVAL_DEVICE": "cpu", "MAHJONG_EVAL_MILESTONES": "1"}),
        ):
            scaling.evaluate(self.exp_id, self.run, None)
        local_summary = next((scaling.CONTENT / "eval" / self.exp_id).glob("*/scaling_summary.json"))
        self.assertEqual(json.loads(local_summary.read_text())["milestones"],
                         json.loads(summaries[0].read_text())["milestones"])

    def test_legacy_recovery_is_never_consumed_or_overwritten(self):
        recovery = self.drive / scaling.RECOVERY
        fresh = self.run.with_name("fresh-vm")
        for state in ({"iterations": []}, {"schema_version": 1}, {"schema_version": 3}):
            with self.subTest(state=state):
                data = json.dumps({"status": state}).encode()
                with tarfile.open(recovery, "w:") as archive:
                    member = tarfile.TarInfo("report.json")
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
                original = recovery.read_bytes()
                for op in (
                    lambda: scaling.read_recovery(self.drive),
                    lambda: scaling.train(fresh, self.drive),
                    lambda: scaling.evaluate(self.exp_id, fresh, self.drive),
                    lambda: scaling.publish_run(self.run, self.drive, state, [], None),
                ):
                    with self.assertRaisesRegex(ValueError, "historical .*pinned runtime"):
                        op()
                with patch.object(scaling, "cli", return_value=json.dumps(state)):
                    with self.assertRaisesRegex(ValueError, "historical .*pinned runtime"):
                        scaling.status(self.run)
                self.assertFalse(fresh.exists())
                self.assertEqual(recovery.read_bytes(), original)

    def test_new_run_requires_config_and_preserves_orphaned_files(self):
        fresh = self.run.with_name("fresh")
        with self.assertRaisesRegex(ValueError, "MAHJONG_RL_CONFIG_JSON"):
            scaling.train(fresh, self.drive)
        self.assertEqual((self.drive / "runtime.tar.gz").read_bytes(), b"pinned bundle")
        fresh.mkdir()
        orphan = fresh / "opponent.pt"
        orphan.touch()
        with self.assertRaisesRegex(ValueError, "move .* aside"):
            scaling.train(fresh, None)
        self.assertTrue(orphan.exists())

    def setup_cpu_run(self, ppo):
        from mahjong_bc import ModelConfig

        model = scaling.CONTENT / "model.json"
        model.write_text(json.dumps(ModelConfig(state_hidden=(16,), scorer_hidden=(8,)).to_dict()))
        config = scaling.CONTENT / "training.json"
        config.write_text(json.dumps(dict(run_seed=17, ppo_iterations=ppo, games_per_iteration=1, epochs=1)))
        os.environ.update(MAHJONG_RL_CONFIG_JSON=str(config), MAHJONG_MODEL_CONFIG_JSON=str(model))
        (scaling.CONTENT / ".mahjong-runtime.tar.gz").write_bytes(b"pinned bundle")
        shutil.rmtree(self.run)
        return config, model

    def test_explicit_config_then_restore_resume_and_extend_without_inputs(self):
        from mahjong_rl import cli

        def invoke(module, *args, output=None):
            self.assertEqual(module, "mahjong_rl")
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli.main(list(map(str, args))), 0)
            return stdout.getvalue()

        config, model = self.setup_cpu_run(1)
        os.environ.update(MAHJONG_RL_CHUNK_ITERS="1", MAHJONG_RL_MAX_CHUNKS="1")
        with patch.object(scaling, "cli", invoke):
            scaling.train(self.run, self.drive)
            config.unlink()
            model.unlink()
            shutil.rmtree(self.run)
            scaling.train(self.run, self.drive)
            os.environ["MAHJONG_RL_PPO_ITERS"] = "2"
            scaling.train(self.run, self.drive)
            scaling.train(self.run, self.drive)
            state = scaling.status(self.run)
        self.assertEqual(state, scaling.read_recovery(self.drive)["status"])
        self.assertEqual(state["config"]["run_seed"], 17)
        self.assertEqual(state["progress"]["ppo"], 2)
        self.assertEqual([e["new_total"] for e in state["budget_extensions"]], [2])
        self.assertEqual([row["to_version"] for row in scaling.read_timing(self.run)], [1, 2, 3])

    def test_time_limit_and_profile_across_publications(self):
        from mahjong_rl.run import status

        self.setup_cpu_run(4)
        os.environ.update(MAHJONG_RL_CHUNK_ITERS="1", MAHJONG_RL_PROFILE="1",
                          MAHJONG_RL_PROFILE_SKIP="1", MAHJONG_RL_PROFILE_ITERS="2",
                          MAHJONG_RL_MAX_CHUNKS="3")
        scaling.train(self.run, self.drive)
        saved = scaling.read_recovery(self.drive)
        self.assertEqual([r["profiled"] for r in saved["timing"]], [False, True, True])
        self.assertEqual(len(list((self.drive / "profiles").rglob("iteration-*.json"))), 2)
        self.assertEqual(saved["timing"], scaling.read_timing(self.run))
        self.assertIsNotNone(scaling.gpu_hours(2, 1, saved["timing"]))
        (self.drive / "publication.json").write_text("corrupt")
        self.assertIsNone(scaling.gpu_hours(2, 1, scaling.read_recovery(self.drive)["timing"]))
        os.environ.update(MAHJONG_RL_PROFILE="0", MAHJONG_RL_MAX_MINUTES="0.000001")
        with patch.object(scaling, "status", status):
            scaling.train(self.run, self.drive)
        self.assertEqual(status(self.run)["progress"]["version"], 4)

    def test_one_invocation_publishes_periodically_and_stops_on_failure(self):
        from mahjong_rl import cli
        from mahjong_rl.run import status

        self.setup_cpu_run(4)
        os.environ["MAHJONG_RL_CHUNK_ITERS"] = "2"
        publish = scaling.publish_run

        def fail_second(run, drive, state, timing, previous):
            if state["progress"]["version"] == 4:
                raise OSError("Drive unavailable")
            return publish(run, drive, state, timing, previous)

        with patch.object(cli, "main", wraps=cli.main) as main, patch.object(scaling, "publish_run", fail_second):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                scaling.train(self.run, self.drive)
            main.assert_called_once()
        saved = scaling.read_recovery(self.drive)
        self.assertEqual(saved["status"]["progress"]["version"], 2)
        self.assertGreater(saved["timing"][-1]["publication_seconds"], 0)
        self.assertEqual(status(self.run)["progress"]["version"], 4)
        with patch.object(scaling, "status", status):
            scaling.train(self.run, self.drive)
        saved = scaling.read_recovery(self.drive)
        self.assertEqual(saved["status"]["progress"]["version"], 5)
        self.assertIsNone(scaling.gpu_hours(4, 1, saved["timing"]))


class ScalingTimingTest(unittest.TestCase):
    def test_gpu_hours_include_startup_once_and_publication_at_its_boundary(self):
        timing = [
            dict(from_version=0, to_version=1, elapsed_seconds=100, iteration_seconds=10, publication_seconds=0),
            dict(from_version=1, to_version=2, elapsed_seconds=20, iteration_seconds=20, publication_seconds=6),
        ]
        self.assertEqual(scaling.gpu_hours(1, 0, timing), 100 / 3600)
        self.assertEqual(scaling.gpu_hours(2, 0, timing), 126 / 3600)

    def test_gpu_hours_do_not_discount_an_unmeasured_chunk(self):
        timing = [
            {"from_version": 0, "to_version": 4, "elapsed_seconds": 3600},
            {"from_version": 6, "to_version": 8, "elapsed_seconds": 1200},
        ]
        self.assertEqual(scaling.gpu_hours(1, 2, timing), 0.75)
        self.assertIsNone(scaling.gpu_hours(6, 2, timing))
