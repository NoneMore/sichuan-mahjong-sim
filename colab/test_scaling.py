"""Publication and reuse contracts independent of Colab and the native runtime."""

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scaling


class ScalingPublicationTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(scaling, "CONTENT", root))
        self.enterContext(patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "rl"), *sys.path]))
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
            if command == "compare":
                compared.append(options[options.index("--seeds") + 1])
                out = options[options.index("--out") + 1]
                out.mkdir()
                (out / "summary.json").write_text(json.dumps({"neural_mean": 0.1, "neural_mean_se": 0.2}))
            elif command == "analyze":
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

    def test_restores_and_reads_original_v1_archive(self):
        state = self.commit(0)
        del state["schema_version"], state["history"], state["last_diagnostics"]
        state["iterations"] = [{"diagnostics": {"iteration": 1, "actor_loss": 0.33}}]
        scaling.publish_run(self.run, self.drive, state, [], None)
        with tarfile.open(self.drive / scaling.RECOVERY) as archive:
            self.assertNotIn(scaling.DIAGNOSTICS, archive.getnames())
        read = scaling.read_recovery(self.drive, include_diagnostics=True)
        self.assertEqual(read["iterations"], state["iterations"])
        restored = self.run.with_name("fresh-vm")
        scaling.restore_run(restored, self.drive)
        self.assertEqual((restored / scaling.COMMIT).read_bytes(), b"commit 0 a")
        self.assertFalse((restored / scaling.GAMES).exists())


class ScalingTimingTest(unittest.TestCase):
    def test_initial_config_supports_schedule_and_pool_env_overrides(self):
        env = {
            "MAHJONG_RL_HISTORY_CAPACITY": "8",
            "MAHJONG_RL_PUBLICATION_INTERVAL": "8",
            "MAHJONG_RL_ACTOR_LR_SCHEDULE": '{"kind":"cosine","end_factor":0.1,"horizon":512}',
            "MAHJONG_RL_ENTROPY_SCHEDULE": '{"kind":"linear","end_factor":0.0,"horizon":320}',
        }
        with patch.dict(os.environ, env, clear=True), patch.object(scaling, "device", return_value="cpu"):
            cfg = scaling.initial_config(512, False)
        self.assertEqual(cfg["concurrent_games"], 64)
        self.assertEqual(cfg["history_capacity"], 8)
        self.assertEqual(cfg["publication_interval"], 8)
        self.assertEqual(cfg["actor_lr_schedule"], {"kind": "cosine", "end_factor": 0.1, "horizon": 512})
        self.assertEqual(cfg["entropy_schedule"], {"kind": "linear", "end_factor": 0.0, "horizon": 320})
        self.assertNotIn("critic_lr_schedule", cfg)

    def test_gpu_hours_do_not_discount_an_unmeasured_chunk(self):
        timing = [
            {"from_version": 0, "to_version": 4, "elapsed_seconds": 3600},
            {"from_version": 6, "to_version": 8, "elapsed_seconds": 1200},
        ]
        self.assertEqual(scaling.gpu_hours(1, 2, timing), 0.75)
        self.assertIsNone(scaling.gpu_hours(6, 2, timing))
