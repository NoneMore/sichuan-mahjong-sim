"""Publication and reuse contracts independent of Colab and the native runtime."""

import hashlib
import json
import os
import shutil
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
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        (root / "drive/MyDrive").mkdir(parents=True)
        self.exp_id, self.run, self.drive = scaling.settings()
        (self.run / "snapshots").mkdir(parents=True)
        self.drive.mkdir(parents=True)
        (self.drive / "runtime.tar.gz").write_bytes(b"pinned bundle")

    def commit(self, ppo):
        data = f"policy {ppo}".encode()
        digest = hashlib.sha256(data).hexdigest()
        (self.run / "snapshots" / f"p{ppo}-{digest}.pt").write_bytes(data)
        (self.run / scaling.COMMIT).write_bytes(f"commit {ppo}".encode())
        return {
            "run_id": "same run",
            "config": {"device": "cpu", "warmup_iterations": 1, "ppo_iterations": 1, "publication_interval": 1},
            "progress": {"version": 1 + ppo, "ppo": ppo},
            "pool": [{"publication_index": ppo, "sha256": digest}],
        }

    def test_failed_publication_leaves_a_restorable_boundary_and_retry_publishes(self):
        old_state = self.commit(0)
        first = [{"from_version": 0, "to_version": 1, "elapsed_seconds": 60}]
        old = scaling.publish_run(self.run, self.drive, old_state, first, None)
        new_state = self.commit(1)
        timing = [*first, {"from_version": 1, "to_version": 2, "elapsed_seconds": 30}]
        scaling.write_timing(self.run, timing)
        add = tarfile.TarFile.add

        def interrupt(archive, path, *, arcname):
            if arcname == scaling.COMMIT:
                raise OSError("interrupted Drive write")
            return add(archive, path, arcname=arcname)

        with patch.object(tarfile.TarFile, "add", interrupt), self.assertRaisesRegex(OSError, "interrupted"):
            scaling.publish_run(self.run, self.drive, new_state, timing, old)

        restored = self.run.with_name("fresh-vm")
        scaling.restore_run(restored, self.drive)
        self.assertEqual((restored / scaling.COMMIT).read_bytes(), b"commit 0")
        self.assertEqual(scaling.read_timing(restored), first)
        self.assertEqual({p.name for p in (restored / "snapshots").iterdir()}, set(old["snapshots"]))

        with (
            patch.object(scaling, "status", return_value=new_state),
            patch.object(scaling, "cli", side_effect=AssertionError("budget is exhausted")),
        ):
            scaling.train(self.run, self.drive)
        published = scaling.read_recovery(self.drive)
        self.assertEqual(published["status"]["progress"], new_state["progress"])
        self.assertEqual(published["timing"], timing)
        with patch.object(scaling, "status", return_value=old_state), self.assertRaisesRegex(ValueError, "ahead"):
            scaling.coordinate_run(restored, self.drive)
        self.assertEqual((restored / scaling.COMMIT).read_bytes(), b"commit 0")

    def test_eval_reuses_completed_runs_but_not_for_a_different_equal_size_cohort(self):
        state = self.commit(0)
        scaling.publish_run(self.run, self.drive, state, [], None)
        shutil.rmtree(self.run)
        compared = []

        def compare(module, command, *options):
            self.assertEqual((module, command), ("mahjong_eval", "compare"))
            compared.append(options[options.index("--seeds") + 1])
            out = options[options.index("--out") + 1]
            out.mkdir()
            (out / "summary.json").write_text(json.dumps({"neural_mean": 0.1, "neural_mean_se": 0.2}))

        def evaluate(seeds):
            with patch.object(scaling, "eval_seeds", return_value=seeds):
                scaling.evaluate(self.exp_id, self.run, self.drive)

        with (
            patch.object(scaling, "cli", side_effect=compare),
            patch.object(scaling, "eval_identity", return_value={}),
            patch.dict(os.environ, {"MAHJONG_EVAL_DEVICE": "cpu"}),
        ):
            evaluate([2, 10])
            shutil.rmtree(scaling.CONTENT / "eval")
            evaluate([2, 10])
            evaluate([10, 22])
        self.assertEqual(compared, ["2,10", "10,22"])
        summaries = self.drive.glob("eval/*/scaling_summary.json")
        self.assertEqual({tuple(json.loads(path.read_text())["seeds"]) for path in summaries}, {(2, 10), (10, 22)})


class ScalingTimingTest(unittest.TestCase):
    def test_gpu_hours_do_not_discount_an_unmeasured_chunk(self):
        timing = [
            {"from_version": 0, "to_version": 4, "elapsed_seconds": 3600},
            {"from_version": 6, "to_version": 8, "elapsed_seconds": 1200},
        ]
        self.assertEqual(scaling.gpu_hours(1, 2, timing), 0.75)
        self.assertIsNone(scaling.gpu_hours(6, 2, timing))
