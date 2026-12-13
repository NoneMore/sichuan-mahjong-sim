"""Deployment contracts that do not require a Colab session or GPU."""

import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bootstrap
import distill_gpu_smoke
import rl_train_arena


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.content = self.root / "content"
        self.content.mkdir()
        self.drive = self.root / "drive"
        self.drive.mkdir()
        self.runtime = self.content / ".mahjong-runtime.tar.gz"
        self.state = self.content / "mahjong-state.tar.gz"
        self.enterContext(patch.multiple(
            bootstrap, CONTENT=self.content,
            REPO_DIR=self.content / "sichuan-mahjong-sim", DRIVE_MOUNT=self.drive, DRIVE=self.drive,
            LOCAL=self.content / bootstrap.ASSET, RUNTIME=self.runtime, STATE=self.state, TAG="auto",
        ))
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def legacy_bundle(self, archive, commit):
        with tempfile.TemporaryDirectory(dir=self.root) as work, tarfile.open(archive, "w:gz") as tar:
            files = {}
            names = ["bin/bc-collect", "bin/bc-prepare"]
            names.extend(f"wheels/{pkg}-1-py3-none-any.whl"
                         for pkg in ("mahjong_bc", "mahjong_eval", "mahjong_rl"))
            for name in names:
                data = Path(work) / Path(name).name
                data.write_text(name, encoding="utf-8")
                files[name] = {"sha256": bootstrap.digest(data)}
                tar.add(data, arcname=name)
            manifest = {"schema_version": 1, "platform": "linux-x86_64", "commit": commit, "files": files}
            encoded = json.dumps(manifest).encode()
            entry = tarfile.TarInfo("manifest.json")
            entry.size = len(encoded)
            tar.addfile(entry, io.BytesIO(encoded))
        return manifest

    def test_offline_snapshot_restores_original_bundle_and_run(self):
        commit = "1" * 40
        original = self.root / "original.tar.gz"
        manifest = self.legacy_bundle(original, commit)
        cached = bootstrap.cache_path(f"prebuilt-{commit[:12]}")
        cached.parent.mkdir()
        cached.write_bytes(b"interrupted download")
        checkpoint = self.content / "rl-run-smoke/rl_last.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"committed weights")
        real_run = bootstrap.run

        def run(cmd, **kwargs):
            if cmd[0] == "tar":
                real_run(cmd, **kwargs)

        published = f"prebuilt-{commit[:12]}"
        assets = [{"name": name} for name in (bootstrap.ASSET, "manifest.json")]
        releases = [
            {"tag_name": "prebuilt-000000000000", "published_at": "2025-01-01T00:00:00Z", "assets": assets},
            {"tag_name": published, "published_at": "2025-01-02T00:00:00Z", "assets": assets},
        ]

        def serve_release(url, timeout, *, api=False):
            if api:
                return io.BytesIO(json.dumps(releases).encode())
            self.assertIn(f"/download/{published}/", url)
            if url.endswith("/manifest.json"):
                return io.BytesIO(json.dumps(manifest).encode())
            return original.open("rb")

        with patch.object(bootstrap, "run", side_effect=run):
            with patch.object(bootstrap, "fetch", side_effect=serve_release):
                bootstrap.bootstrap()
            self.assertEqual(cached.read_bytes(), original.read_bytes())
            bootstrap.snapshot()
            self.state.unlink()  # restore from Drive on a fresh VM
            checkpoint.unlink()
            checkpoint.parent.rmdir()
            self.runtime.unlink()
            cached.unlink()
            with patch.object(bootstrap, "fetch", side_effect=AssertionError("restore must not query GitHub")):
                bootstrap.restore()
                self.assertEqual(self.runtime.read_bytes(), original.read_bytes())
                self.assertEqual(checkpoint.read_bytes(), b"committed weights")
                checkpoint.write_bytes(b"new commit")
                with self.assertRaisesRegex(ValueError, "would overwrite"):
                    bootstrap.restore()
                self.assertEqual(checkpoint.read_bytes(), b"new commit")

    def test_failed_archive_does_not_replace_previous_snapshot(self):
        self.runtime.touch()
        (self.content / "bc-cache").mkdir()
        self.state.write_bytes(b"previous snapshot")

        def interrupted_tar(cmd):
            Path(cmd[2]).write_bytes(b"partial archive")
            raise subprocess.CalledProcessError(1, cmd)

        with patch.object(bootstrap, "run", side_effect=interrupted_tar), self.assertRaises(subprocess.CalledProcessError):
            bootstrap.snapshot()
        self.assertEqual(self.state.read_bytes(), b"previous snapshot")

    def test_restore_rejects_corrupt_snapshot_before_installing(self):
        self.runtime.touch()
        cache = self.content / "bc-cache"
        cache.mkdir()
        bootstrap.snapshot()
        cache.rmdir()
        broken = bytearray(self.state.read_bytes())
        broken[-8] ^= 1  # gzip checksum; uncompressed tar members are still readable
        self.state.write_bytes(broken)
        with patch.object(bootstrap, "install") as install, self.assertRaises(OSError):
            bootstrap.restore()
        install.assert_not_called()
        self.assertFalse(cache.exists())

    def test_missing_recovery_commit_does_not_delete_run(self):
        run = self.content / "rl-run-smoke"
        run.mkdir()
        orphan = run / "opponent.pt"
        orphan.touch()
        with (patch.object(rl_train_arena, "RL_RUN", run), patch.dict(os.environ, MAHJONG_RL_RESUME="1"),
              self.assertRaisesRegex(SystemExit, "no RL recovery commit")):
            rl_train_arena.main()
        self.assertTrue(orphan.exists())

    def test_distill_smoke_teacher_resolution_contract(self):
        work = self.content / "distill-work"
        work.mkdir()
        with self.assertRaisesRegex(SystemExit, "MAHJONG_DISTILL_TEACHER"):
            distill_gpu_smoke._resolve_teacher(work)
        with patch.dict(os.environ, MAHJONG_SYNTHETIC_TEACHER="1"):
            synthetic = distill_gpu_smoke._resolve_teacher(work)
            self.assertTrue(synthetic.is_file())


if __name__ == "__main__":
    unittest.main()
