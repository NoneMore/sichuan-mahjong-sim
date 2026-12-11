from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

import mahjong_bc
import mahjong_eval
from mahjong_eval.records import collect_python_source, hash_source_directory

_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _write_package(root: Path, name: str, *, contents: str = "value = 1\n") -> Path:
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(contents, encoding="utf-8")
    (package / "module.py").write_text("value = 2\n", encoding="utf-8")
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


def test_source_hash_is_stable_filename_sensitive_and_excludes_pycache(
    tmp_path, monkeypatch
):
    package = _write_package(tmp_path / "first", "mahjong_eval")
    ignored = package / "__pycache__"
    ignored.mkdir()
    (ignored / "ignored.py").write_text("ignored = True\n", encoding="utf-8")
    first = hash_source_directory(package)
    assert _HEX_SHA256.fullmatch(first)

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert hash_source_directory(package) == first
    assert hash_source_directory(tmp_path / "first" / "mahjong_eval") == first

    (ignored / "ignored.py").write_text("ignored = False\n", encoding="utf-8")
    assert hash_source_directory(package) == first

    copy = _write_package(tmp_path / "copy", "mahjong_eval")
    assert hash_source_directory(copy) == first

    (package / "__init__.py").write_text("value = 99\n", encoding="utf-8")
    assert hash_source_directory(package) != first


def test_collect_python_source_reports_packages_and_optional_offline(
    tmp_path, monkeypatch
):
    eval_dir = Path(mahjong_eval.__file__).resolve().parent
    bc_dir = Path(mahjong_bc.__file__).resolve().parent
    monkeypatch.chdir(tmp_path)

    full = collect_python_source(include_offline=True)
    assert set(full) == {"online_evaluator", "offline_policy"}
    online = full["online_evaluator"]
    offline = full["offline_policy"]
    for record, pkg, directory in (
        (online, "mahjong-eval", eval_dir),
        (offline, "mahjong-bc", bc_dir),
    ):
        assert set(record) == {
            "package",
            "package_version",
            "hash",
            "revision",
            "dirty",
        }
        assert record["package"] == pkg
        assert _HEX_SHA256.fullmatch(record["hash"])
        assert record["hash"] == hash_source_directory(directory)
        assert record["revision"] is None or re.fullmatch(
            r"[0-9a-f]{40}", record["revision"]
        )
        assert record["dirty"] is None or isinstance(record["dirty"], bool)

    native_only = collect_python_source(include_offline=False)
    assert native_only["online_evaluator"] == online
    assert native_only["offline_policy"] is None


def test_git_metadata_is_anchored_to_the_module_path(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")

    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "README.md").write_text("outer\n", encoding="utf-8")
    _init_repo(outer)
    wheel_online = _write_package(
        outer / "venv" / "lib" / "site-packages", "mahjong_eval"
    )
    wheel_offline = _write_package(
        outer / "venv" / "lib" / "site-packages", "mahjong_bc"
    )
    wheel_record = collect_python_source(
        online_directory=wheel_online,
        offline_directory=wheel_offline,
        git_executable=git,
    )
    for key in ("online_evaluator", "offline_policy"):
        assert wheel_record[key]["revision"] is None
        assert wheel_record[key]["dirty"] is None
        assert _HEX_SHA256.fullmatch(wheel_record[key]["hash"])

    repo = tmp_path / "repo"
    online_pkg = _write_package(repo / "online", "mahjong_eval")
    offline_pkg = _write_package(repo / "python", "mahjong_bc")
    _init_repo(repo)
    expected_revision = _git(repo, "rev-parse", "HEAD").stdout.strip()
    record = collect_python_source(
        online_directory=online_pkg,
        offline_directory=offline_pkg,
        git_executable=git,
    )
    for key in ("online_evaluator", "offline_policy"):
        assert record[key]["revision"] == expected_revision
        assert record[key]["dirty"] is False

    (offline_pkg / "module.py").write_text("value = 3\n", encoding="utf-8")
    dirty_record = collect_python_source(
        online_directory=online_pkg,
        offline_directory=offline_pkg,
        git_executable=git,
    )
    assert dirty_record["offline_policy"]["revision"] == expected_revision
    assert dirty_record["offline_policy"]["dirty"] is True
    assert dirty_record["offline_policy"]["hash"] != record["offline_policy"]["hash"]
    assert dirty_record["online_evaluator"]["dirty"] is True


def test_git_failure_and_non_repo_paths_still_report_a_source_hash(tmp_path):
    eval_dir = Path(mahjong_eval.__file__).resolve().parent
    missing_git = collect_python_source(
        online_directory=eval_dir,
        include_offline=False,
        git_executable="definitely-not-a-real-git-command",
    )["online_evaluator"]
    assert _HEX_SHA256.fullmatch(missing_git["hash"])
    assert missing_git["hash"] == hash_source_directory(eval_dir)
    assert missing_git["revision"] is None
    assert missing_git["dirty"] is None

    plain_pkg = _write_package(tmp_path / "plain", "mahjong_eval")
    plain = collect_python_source(
        online_directory=plain_pkg, include_offline=False
    )["online_evaluator"]
    assert _HEX_SHA256.fullmatch(plain["hash"])
    assert plain["revision"] is None
    assert plain["dirty"] is None
