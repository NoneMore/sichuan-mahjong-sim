"""Install the Colab runtime or save/restore it together with experiment state."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

CONTENT = Path("/content")
REPO = os.environ.get("MAHJONG_REPO", "NoneMore/sichuan-mahjong-sim")
REPO_DIR = CONTENT / "sichuan-mahjong-sim"
ASSET = "mahjong-prebuilt-linux-x86_64.tar.gz"
RUNTIME = CONTENT / ".mahjong-runtime.tar.gz"
LOCAL = Path(os.environ.get("MAHJONG_PREBUILT", CONTENT / ASSET))
STATE = Path(os.environ.get("MAHJONG_STATE", CONTENT / "mahjong-state.tar.gz"))
DRIVE_MOUNT = CONTENT / "drive/MyDrive"
DRIVE = Path(os.environ.get("MAHJONG_DRIVE_DIR", DRIVE_MOUNT / "mahjong-colab"))
BIN = CONTENT / "bin"
SYSTEM_BIN = Path("/usr/local/bin")
TAG = os.environ.get("MAHJONG_PREBUILT_TAG", "").strip() or "auto"
RELEASE_TAG = re.compile(r"prebuilt-[0-9a-f]{12}|v[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?")
BINARIES = {"bin/bc-collect", "bin/bc-prepare"}
PACKAGES = {"mahjong_bc", "mahjong_eval", "mahjong_rl"}
NETWORK_ERRORS = (OSError, ValueError, http.client.HTTPException)


class BundleError(ValueError):
    """An archive is not a usable runtime bundle."""


def enabled(name: str) -> bool:
    return os.environ.get(name) == "1"


def run(cmd, **kwargs) -> None:
    print("\n$ " + " ".join(map(str, cmd)), flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", **kwargs) as process:
        for line in process.stdout:
            print(line.rstrip("\n"), flush=True)
        if code := process.wait():
            raise subprocess.CalledProcessError(code, cmd)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        temporary = Path(work) / destination.name
        shutil.copyfile(source, temporary)
        temporary.replace(destination)


def drive_available() -> bool:
    return DRIVE_MOUNT.is_dir()


def cache_path(tag: str) -> Path:
    return DRIVE / "prebuilt" / f"mahjong-prebuilt-{tag}.tar.gz"


def cached_candidates():
    if not drive_available():
        return []
    if TAG != "auto":
        return [cache_path(TAG)]
    prefix, suffix = "mahjong-prebuilt-", ".tar.gz"
    candidates = []
    for path in (DRIVE / "prebuilt").glob(f"{prefix}*{suffix}"):
        tag = path.name[len(prefix):-len(suffix)]
        if RELEASE_TAG.fullmatch(tag) or re.fullmatch(r"source-[0-9a-f]{12}", tag):
            candidates.append(path)
    return sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)


def fetch(url: str, timeout: int, *, api: bool = False):
    request = urllib.request.Request(url, headers={"User-Agent": "mahjong-colab"})
    if api:
        request.add_header("Accept", "application/vnd.github+json")
        if token := os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"):
            request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=timeout)


def latest_release() -> str | None:
    with fetch(f"https://api.github.com/repos/{REPO}/releases?per_page=20", 10, api=True) as response:
        releases = json.load(response)
    if not isinstance(releases, list):
        raise ValueError("expected a GitHub release list")
    candidates = []
    for release in releases:
        tag = release.get("tag_name", "")
        published = release.get("published_at")
        assets = {asset["name"] for asset in release.get("assets", [])}
        if published and not release.get("draft") and RELEASE_TAG.fullmatch(tag) and {ASSET, "manifest.json"} <= assets:
            candidates.append((published, tag))
    return max(candidates)[1] if candidates else None


def download_release(tag: str, archive: Path) -> dict:
    url = f"https://github.com/{REPO}/releases/download/{tag}"
    with fetch(f"{url}/manifest.json", 15) as response:
        manifest = json.load(response)
    # Do not download older BC-only bundles that cannot run PPO.
    wheel_paths(manifest)
    with fetch(f"{url}/{ASSET}", 180) as response, archive.open("wb") as target:
        shutil.copyfileobj(response, target)
    return manifest


def wheel_paths(manifest: dict) -> list[str]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("platform") != "linux-x86_64":
        raise BundleError("expected a Linux x86_64 prebuilt manifest (schema 1)")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("commit"))):
        raise BundleError("bundle manifest has no valid commit")
    files = manifest.get("files")
    if not isinstance(files, dict) or not BINARIES <= files.keys():
        raise BundleError("bundle is missing collector or preparer")
    wheels = sorted(files.keys() - BINARIES)
    packages = {Path(path).name.split("-", 1)[0] for path in wheels
                if re.fullmatch(r"wheels/[^/]+\.whl", path)}
    if len(wheels) != len(PACKAGES) or packages != PACKAGES:
        raise BundleError("bundle must contain the BC, evaluation and RL wheels")
    return wheels


def unpack_runtime(archive: Path, stage: Path, tag: str | None, expected: dict | None) -> tuple[dict, list[str]]:
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(stage, filter="data")
        manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
        wheels = wheel_paths(manifest)
        if expected is not None and manifest != expected:
            raise BundleError("archive manifest differs from the release manifest")
        if tag and tag.startswith("prebuilt-") and not manifest["commit"].startswith(tag.removeprefix("prebuilt-")):
            raise BundleError(f"bundle commit does not match {tag}")
        for rel, entry in manifest["files"].items():
            path = stage / rel
            if not isinstance(entry, dict) or path.is_symlink() or digest(path) != entry.get("sha256"):
                raise BundleError(f"invalid checksum for {rel}")
    except (OSError, EOFError, tarfile.TarError, ValueError) as error:
        raise BundleError(f"{archive}: {error}") from error
    return manifest, wheels


def install(archive: Path, *, tag: str | None = None, expected: dict | None = None) -> None:
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work)
        manifest, wheels = unpack_runtime(archive, stage, tag, expected)
        print(f"installing {manifest['commit']} from {archive}", flush=True)
        if archive.resolve() == RUNTIME.resolve():
            temporary = stage / ASSET
            shutil.copyfile(archive, temporary)
            archive = temporary
        # A failed reinstall must not let a later snapshot claim the old runtime is active.
        RUNTIME.unlink(missing_ok=True)
        paths = [stage / wheel for wheel in wheels]
        if uv := shutil.which("uv"):
            run([uv, "pip", "install", "--python", sys.executable, "--no-deps", "--reinstall", *paths])
        else:
            run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *paths])
        # Probe a fresh interpreter: the notebook kernel can hold old Python or native modules.
        run([sys.executable, "-c", """
import sys
import torch
import mahjong_eval
from mahjong_eval import arena
from mahjong_rl.cli import main

source = mahjong_eval.compiled_source()['extension']
if not source['source_complete'] or source['git_dirty'] or source['git_commit'] != sys.argv[1]:
    raise RuntimeError(f'Unexpected native build: {source}')
if not mahjong_eval.Env().reset(0).candidate_count:
    raise RuntimeError('Native Env.reset returned no candidates')
print(f'BC, Arena and RL available; PyTorch {torch.__version__}; CUDA: {torch.cuda.is_available()}')
""", manifest["commit"]])
        BIN.mkdir(exist_ok=True)
        for rel in sorted(BINARIES):
            binary = BIN / Path(rel).name
            shutil.copyfile(stage / rel, binary)
            binary.chmod(0o755)
            link = SYSTEM_BIN / binary.name
            link.unlink(missing_ok=True)
            link.symlink_to(binary)
        atomic_copy(archive, RUNTIME)


def install_cached(path: Path, tag: str | None = None) -> bool:
    if path.is_file():
        try:
            install(path, tag=tag)
            return True
        except BundleError as error:
            print(f"skipping cached runtime: {error}", flush=True)
    return False


def install_drive_cache(tried: set[Path]) -> bool:
    for path in cached_candidates():
        if path not in tried:
            tried.add(path)
            tag = path.name.removeprefix("mahjong-prebuilt-").removesuffix(".tar.gz")
            if install_cached(path, tag):
                return True
    return False


def save_cache(archive: Path, tag: str) -> None:
    if drive_available():
        try:
            atomic_copy(archive, cache_path(tag))
        except OSError as error:
            print(f"could not update Drive runtime cache: {error}", flush=True)


def build_runtime(work: Path, archive: Path) -> str:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo/bin'}{os.pathsep}{env['PATH']}"
    env["CARGO_TARGET_DIR"] = str(CONTENT / "cargo-target")
    if not (REPO_DIR / ".git").exists():
        bundle = Path(os.environ.get("MAHJONG_BUNDLE", CONTENT / "repo.bundle"))
        if bundle.is_file():
            run(["git", "clone", "--branch", "main", bundle, REPO_DIR])
        else:
            run(["git", "clone", "--depth", "1", f"https://github.com/{REPO}.git", REPO_DIR])
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_DIR, text=True).strip():
        raise ValueError(f"source build requires a clean checkout: {REPO_DIR}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
    if not shutil.which("cargo", path=env["PATH"]):
        run(["bash", "-o", "pipefail", "-c",
             "curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs | "
             "sh -s -- -y --profile minimal --default-toolchain stable"], env=env)
    pip = [sys.executable, "-m", "pip"]
    run([*pip, "install", "maturin>=1.16,<2", "wheel", "setuptools>=68"])
    stage = work / "stage"
    (stage / "bin").mkdir(parents=True)
    (stage / "wheels").mkdir()
    run(["cargo", "build", "--release", "--locked", "-p", "sichuan-mahjong-neural",
         "--bin", "bc-collect", "--bin", "bc-prepare"], cwd=REPO_DIR, env=env)
    for rel in sorted(BINARIES):
        shutil.copyfile(Path(env["CARGO_TARGET_DIR"]) / "release" / Path(rel).name, stage / rel)
    run([sys.executable, "-m", "maturin", "build", "--release", "--locked", "--out", stage / "wheels"],
        cwd=REPO_DIR / "online", env=env)
    # setuptools leaves build metadata in the wheel input directories.
    for package in ("python", "rl"):
        shutil.copytree(REPO_DIR / package, work / package)
    run([*pip, "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", stage / "wheels",
         work / "python", work / "rl"])
    files = {path.relative_to(stage).as_posix(): {"size": path.stat().st_size, "sha256": digest(path)}
             for path in sorted(stage.glob("*/*"))}
    manifest = {"schema_version": 1, "platform": "linux-x86_64", "commit": commit, "files": files}
    (stage / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("bin", "wheels", "manifest.json"):
            tar.add(stage / name, arcname=name)
    return f"source-{commit[:12]}"


def bootstrap() -> None:
    force_build = enabled("MAHJONG_FORCE_BUILD")
    offline = enabled("MAHJONG_OFFLINE")
    if force_build and offline:
        raise ValueError("unset MAHJONG_OFFLINE to force a source build")
    if TAG != "auto" and (not RELEASE_TAG.fullmatch(TAG) or force_build):
        raise ValueError("use a commit-addressed/versioned release tag, or 'auto' for a source build")
    if not force_build and LOCAL.is_file():
        install(LOCAL, tag=TAG)
        return
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        archive = work / ASSET
        tried: set[Path] = set()
        if not force_build and enabled("MAHJONG_DRIVE_PREFER_CACHE") and install_drive_cache(tried):
            return
        if not force_build and not offline:
            try:
                tag = latest_release() if TAG == "auto" else TAG
                if tag:
                    cached = cache_path(tag)
                    if drive_available() and cached not in tried:
                        tried.add(cached)
                        if install_cached(cached, tag):
                            return
                    install(archive, tag=tag, expected=download_release(tag, archive))
                    save_cache(archive, tag)
                    return
            except NETWORK_ERRORS as error:
                print(f"release runtime unavailable: {error}", flush=True)
        if not force_build and install_drive_cache(tried):
            return
        if TAG != "auto" or offline:
            raise ValueError("no usable runtime for this selection; upload a compatible bundle or check the Drive cache")
        tag = build_runtime(work, archive)
        install(archive)
        save_cache(archive, tag)


def snapshot() -> None:
    if not RUNTIME.is_file():
        raise ValueError("install the runtime before taking a snapshot")
    names = ["bc-cache", REPO_DIR.name, "runs", "checkpoints"]
    for pattern in ("bc-run-*", "rl-run-*", "rl-profile-*", "rl-policy*.pt", "online-eval-*", "arena-*"):
        names.extend(path.name for path in sorted(CONTENT.glob(pattern)))
    items = [name for name in names if (CONTENT / name).exists()]
    if not items:
        raise ValueError(f"no experiment state to archive in {CONTENT}")
    excludes = [f"{REPO_DIR.name}/target", "__pycache__", "*.egg-info", "*.so", "*.pyc"]
    with tempfile.TemporaryDirectory(dir=STATE.parent) as work:
        archive = Path(work) / STATE.name
        # GNU tar reports input changes; leave the previous snapshot intact on failure.
        run(["tar", "-czf", archive, "-C", CONTENT, *(f"--exclude={pattern}" for pattern in excludes),
             "--", RUNTIME.name, *items])
        archive.replace(STATE)
    print(f"saved {STATE}", flush=True)
    if os.environ.get("MAHJONG_DRIVE_SYNC", "1") != "0" and drive_available():
        destination = DRIVE / "snapshots" / STATE.name
        atomic_copy(STATE, destination)
        print(f"mirrored snapshot to {destination}", flush=True)


def restore() -> None:
    archive = STATE
    if not archive.is_file() and drive_available():
        archive = DRIVE / "snapshots" / STATE.name
    with tempfile.TemporaryDirectory(dir=CONTENT) as work:
        stage = Path(work)
        with gzip.open(archive, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r:") as tar:
            tar.extractall(stage, filter="data")
            # tar stops at its end marker; read through the gzip checksum before publishing state.
            while compressed.read(1 << 20):
                pass
        runtime = stage / RUNTIME.name
        if not runtime.is_file():
            raise ValueError("snapshot has no saved runtime; see the legacy snapshot instructions")
        items = [item for item in sorted(stage.iterdir()) if item != runtime]
        for item in items:
            destination = CONTENT / item.name
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"restore would overwrite {destination}; use a fresh VM")
        install(runtime)
        for item in items:
            item.rename(CONTENT / item.name)
    print(f"restored {archive}", flush=True)


def main() -> None:
    action = os.environ.pop("MAHJONG_ACTION", "bootstrap")
    actions = {"bootstrap": bootstrap, "snapshot": snapshot, "restore": restore}
    if action not in actions:
        raise SystemExit(f"unknown MAHJONG_ACTION: {action}")
    try:
        actions[action]()
    except (OSError, EOFError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"{action}: {error}") from error


if __name__ == "__main__":
    main()
