from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import mahjong_bc
import mahjong_eval
import mahjong_infer
from mahjong_eval.records import collect_python_source, hash_source_directory


def _write_package(root: Path, name: str) -> Path:
    package = root / name
    (package / "sub").mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"value = 1\n")
    (package / "sub" / "module.py").write_bytes(b"value = 2\n")
    return package


def _git(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(root: Path) -> None:
    _git(root, "init")
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.name=Source Test",
        "-c",
        "user.email=source-test@example.invalid",
        "commit",
        "-m",
        "initial",
    )


def test_source_hash_preserves_v1_identity_when_package_is_relocated(tmp_path):
    package = _write_package(tmp_path, "mahjong_eval")
    ignored = package / "__pycache__"
    ignored.mkdir()
    (ignored / "ignored.py").write_bytes(b"ignored = True\n")
    # Digest from the former mahjong_bc implementation for these relative paths and bytes.
    expected = "5b4f9c6c77423b80cb2917e098bd7500cb21919d76d7860c6e1b1a5ffc0af49a"
    assert hash_source_directory(package) == expected

    # Only caches inside the package are excluded from its identity.
    relocated = _write_package(tmp_path / "__pycache__", "mahjong_eval")
    assert hash_source_directory(str(relocated)) == expected

    (relocated / "_encoding_v2_contract.json").write_text("{}", encoding="utf-8")
    assert hash_source_directory(relocated) != expected

    module = package / "sub" / "module.py"
    module.rename(module.with_name("renamed.py"))
    assert hash_source_directory(package) != expected


def test_collect_python_source_uses_imported_packages_not_cwd(tmp_path, monkeypatch):
    eval_dir = Path(mahjong_eval.__file__).parent
    bc_dir = Path(mahjong_bc.__file__).parent
    infer_dir = Path(mahjong_infer.__file__).parent
    monkeypatch.chdir(tmp_path)

    records = collect_python_source()
    assert records["online_evaluator"]["hash"] == hash_source_directory(eval_dir)
    assert records["offline_policy"]["hash"] == hash_source_directory(bc_dir)
    assert records["inference"]["hash"] == hash_source_directory(infer_dir)


def test_git_metadata_is_anchored_to_the_module_path(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    online_pkg = _write_package(tmp_path / "online", "mahjong_eval")
    offline_pkg = _write_package(tmp_path / "python", "mahjong_bc")
    infer_pkg = _write_package(tmp_path / "infer", "mahjong_infer")
    _init_repo(tmp_path)
    expected_revision = _git(tmp_path, "rev-parse", "HEAD").stdout.strip()
    clean = collect_python_source(
        online_directory=online_pkg,
        offline_directory=offline_pkg,
        infer_directory=infer_pkg,
    )
    for record in clean.values():
        assert record["revision"] == expected_revision
        assert record["dirty"] is False

    (offline_pkg / "sub" / "module.py").write_bytes(b"value = 3\n")
    dirty = collect_python_source(
        online_directory=online_pkg,
        offline_directory=offline_pkg,
        infer_directory=infer_pkg,
    )
    assert dirty["offline_policy"]["hash"] != clean["offline_policy"]["hash"]
    assert dirty["online_evaluator"]["hash"] == clean["online_evaluator"]["hash"]
    assert dirty["inference"]["hash"] == clean["inference"]["hash"]
    for record in dirty.values():
        assert record["revision"] == expected_revision
        assert record["dirty"] is True

    site_packages = tmp_path / "venv" / "site-packages"
    wheel = collect_python_source(
        online_directory=_write_package(site_packages, "mahjong_eval"),
        offline_directory=_write_package(site_packages, "mahjong_bc"),
        infer_directory=_write_package(site_packages, "mahjong_infer"),
    )
    for key, record in wheel.items():
        assert record["hash"] == clean[key]["hash"]
        assert record["revision"] is None
        assert record["dirty"] is None


def test_missing_git_still_reports_a_source_hash(tmp_path):
    package = _write_package(tmp_path, "mahjong_eval")
    record = collect_python_source(
        online_directory=package,
        include_offline=False,
        git_executable="definitely-not-a-real-git-command",
    )["online_evaluator"]
    assert record["hash"] == hash_source_directory(package)
    assert record["revision"] is None
    assert record["dirty"] is None
