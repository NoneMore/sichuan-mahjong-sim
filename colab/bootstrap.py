"""Provision a Colab VM quickly via prebuilt artifacts + optional Google Drive cache.

Fast path (~5-15 s, no Rust install, no compilation, no git clone, no kernel restart):
1. Resolve `mahjong-prebuilt-linux-x86_64.tar.gz` in priority order:
   - Explicit/uploaded local archive (`MAHJONG_PREBUILT` or `/content/mahjong-prebuilt-linux-x86_64.tar.gz`)
   - Google Drive cache (`/content/drive/MyDrive/mahjong-colab/prebuilt/...`, if Drive is mounted)
   - GitHub Release (`MAHJONG_PREBUILT_TAG`, or automatically the latest `prebuilt-*` / `v*` release)
2. Verify SHA-256 checksums, cache to Google Drive when mounted, extract `bc-collect` and
   `bc-prepare` into `/content/bin` (symlinked into `/usr/local/bin`), and install the
   non-editable wheels (`mahjong_bc`, `mahjong_eval`, `mahjong_rl`) via `uv` or `pip --no-deps`.
3. Refresh `importlib.invalidate_caches()` so subsequent `colab exec` calls import all
   packages immediately without `colab restart-kernel`.

Fallback path (if no prebuilt archive is available or `MAHJONG_FORCE_BUILD=1`):
- Runs `rustup` and `git clone` in parallel, builds binaries and wheels cleanly with an
  external `CARGO_TARGET_DIR`, packages a prebuilt archive (saving it into Google Drive
  if mounted so future VMs take the fast path), and installs from it.

Run with `colab exec --timeout 900 -s <name> -f colab/bootstrap.py`.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_SLUG = os.environ.get("MAHJONG_REPO", "NoneMore/sichuan-mahjong-sim")
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
REPO_DIR = "/content/sichuan-mahjong-sim"
BUNDLE = os.environ.get("MAHJONG_BUNDLE", "/content/repo.bundle")

ASSET_NAME = "mahjong-prebuilt-linux-x86_64.tar.gz"
PREBUILT_TAG = os.environ.get("MAHJONG_PREBUILT_TAG", "").strip() or "auto"
LOCAL_PREBUILT = os.environ.get("MAHJONG_PREBUILT", f"/content/{ASSET_NAME}")
FORCE_BUILD = os.environ.get("MAHJONG_FORCE_BUILD", "0") == "1"
OFFLINE = os.environ.get("MAHJONG_OFFLINE", "0") == "1"
DRIVE_PREFER_CACHE = os.environ.get("MAHJONG_DRIVE_PREFER_CACHE", "0") == "1"

DRIVE_MOUNT = Path("/content/drive/MyDrive")
DRIVE_DIR = Path(os.environ.get("MAHJONG_DRIVE_DIR", str(DRIVE_MOUNT / "mahjong-colab")))
BIN_DIR = Path("/content/bin")
STAGE_EXTRACT = Path("/content/.mahjong-prebuilt")


def drive_available() -> bool:
    return DRIVE_MOUNT.is_dir() and os.access(DRIVE_MOUNT, os.W_OK)


def release_url(tag: str, filename: str) -> str:
    return f"https://github.com/{REPO_SLUG}/releases/download/{tag}/{filename}"


def github_headers(*, api: bool = False) -> dict[str, str]:
    headers = {"User-Agent": "mahjong-colab-bootstrap/2"}
    if api:
        headers["Accept"] = "application/vnd.github+json"
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def fetch_bytes(url: str, timeout: int = 15, *, api: bool = False) -> bytes:
    request = urllib.request.Request(url, headers=github_headers(api=api))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_file(url: str, dst: Path, timeout: int = 120) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    request = urllib.request.Request(url, headers=github_headers())
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    os.replace(tmp, dst)


def run(cmd: list[str], **kwargs) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, **kwargs
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip("\n"), flush=True)
    code = process.wait()
    if code != 0:
        print(f"FAILED ({code}): {' '.join(cmd)}", flush=True)
        sys.exit(code)
    return code


def env_with_cargo() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + os.pathsep + env["PATH"]
    return env


def has_cargo(env: dict[str, str]) -> bool:
    try:
        return (
            subprocess.run(["cargo", "--version"], env=env, capture_output=True).returncode == 0
        )
    except FileNotFoundError:
        return False


def resolve_remote_release() -> tuple[str, dict] | None:
    if OFFLINE:
        return None
    if PREBUILT_TAG != "auto":
        try:
            raw = fetch_bytes(release_url(PREBUILT_TAG, "manifest.json"), timeout=10)
            return PREBUILT_TAG, json.loads(raw.decode("utf-8"))
        except Exception as error:
            print(f"remote manifest unavailable ({PREBUILT_TAG}): {error}", flush=True)
            return None

    try:
        raw = fetch_bytes(
            f"https://api.github.com/repos/{REPO_SLUG}/releases?per_page=20",
            timeout=10,
            api=True,
        )
        releases = json.loads(raw.decode("utf-8"))
    except Exception as error:
        print(f"remote release listing unavailable: {error}", flush=True)
        return None

    fallback_tag: str | None = None
    selected_tag: str | None = None
    for rel in releases:
        if rel.get("draft"):
            continue
        tag = rel.get("tag_name") or ""
        asset_names = {asset.get("name") for asset in rel.get("assets", [])}
        if ASSET_NAME not in asset_names:
            continue
        if tag == "prebuilt-latest":
            fallback_tag = fallback_tag or tag
            continue
        if tag.startswith("prebuilt-") or tag.startswith("v"):
            selected_tag = tag
            break

    chosen = selected_tag or fallback_tag
    if chosen is None:
        print("no GitHub Release contains", ASSET_NAME, flush=True)
        return None

    try:
        meta = json.loads(fetch_bytes(release_url(chosen, "manifest.json"), timeout=10).decode("utf-8"))
        return chosen, meta
    except Exception as error:
        print(f"remote manifest unavailable ({chosen}): {error}", flush=True)
        return None


def drive_cache_paths(tag: str) -> tuple[Path, Path]:
    cache_dir = DRIVE_DIR / "prebuilt"
    return (
        cache_dir / f"mahjong-prebuilt-{tag}.tar.gz",
        cache_dir / f"mahjong-prebuilt-{tag}.manifest.json",
    )


def find_latest_drive_cache() -> tuple[Path, Path] | None:
    cache_dir = DRIVE_DIR / "prebuilt"
    if not drive_available() or not cache_dir.is_dir():
        return None
    candidates = sorted(
        cache_dir.glob("mahjong-prebuilt-*.tar.gz"),
        key=lambda p: (p.name != "mahjong-prebuilt-prebuilt-latest.tar.gz", p.stat().st_mtime),
        reverse=True,
    )
    if not candidates:
        return None
    archive = candidates[0]
    manifest = archive.with_name(archive.name[:-len(".tar.gz")] + ".manifest.json")
    return archive, manifest


def read_cached_commit(manifest_path: Path) -> str | None:
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8")).get("commit")
    except Exception:
        return None


def cache_archive_to_drive(archive: Path, tag: str, manifest: dict | None = None) -> None:
    if not drive_available():
        return
    try:
        drive_archive, drive_manifest = drive_cache_paths(tag)
        atomic_copy(archive, drive_archive)
        if manifest is not None:
            tmp = drive_manifest.with_name(f".{drive_manifest.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, drive_manifest)
        print(f"cached prebuilt bundle to Google Drive: {drive_archive}", flush=True)
    except Exception as error:
        print(f"warning: failed to update Drive cache: {error}", flush=True)


def resolve_prebuilt_archive() -> tuple[Path, str] | None:
    local_path = Path(LOCAL_PREBUILT)
    if local_path.is_file():
        return local_path, "local archive"

    if PREBUILT_TAG == "auto":
        cached = find_latest_drive_cache()
        if cached is not None and (OFFLINE or DRIVE_PREFER_CACHE):
            drive_archive, drive_manifest = cached
            commit = read_cached_commit(drive_manifest)
            return drive_archive, f"Google Drive cache ({commit[:7] if commit else drive_archive.name})"

        remote = resolve_remote_release()
        if remote is None:
            if cached is not None:
                drive_archive, drive_manifest = cached
                commit = read_cached_commit(drive_manifest)
                return drive_archive, f"Google Drive cache (offline fallback, {commit[:7] if commit else 'cached'})"
            return None

        resolved_tag, meta = remote
        drive_archive, drive_manifest = drive_cache_paths(resolved_tag)
        if drive_available() and drive_archive.is_file():
            cached_commit = read_cached_commit(drive_manifest)
            if cached_commit and meta.get("commit") == cached_commit:
                return drive_archive, f"Google Drive cache ({resolved_tag} @ {cached_commit[:7]})"
    else:
        drive_archive, drive_manifest = drive_cache_paths(PREBUILT_TAG)
        has_drive_cache = drive_available() and drive_archive.is_file()
        cached_commit = read_cached_commit(drive_manifest) if has_drive_cache else None
        if has_drive_cache and (OFFLINE or DRIVE_PREFER_CACHE or PREBUILT_TAG != "prebuilt-latest"):
            return drive_archive, f"Google Drive cache ({cached_commit[:7] if cached_commit else 'cached'})"

        remote = resolve_remote_release()
        if remote is None:
            if has_drive_cache:
                return drive_archive, f"Google Drive cache (offline fallback, {cached_commit[:7] if cached_commit else 'cached'})"
            return None

        resolved_tag, meta = remote
        if has_drive_cache and cached_commit and meta.get("commit") == cached_commit:
            return drive_archive, f"Google Drive cache (up to date @ {cached_commit[:7]})"

    target = Path(f"/content/{ASSET_NAME}")
    print(f"downloading {release_url(resolved_tag, ASSET_NAME)} ...", flush=True)
    try:
        download_file(release_url(resolved_tag, ASSET_NAME), target, timeout=180)
        try:
            expected_line = (
                fetch_bytes(release_url(resolved_tag, f"{ASSET_NAME}.sha256"), timeout=15)
                .decode("utf-8")
                .strip()
            )
            expected_sha = expected_line.split()[0].lower()
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                target.unlink(missing_ok=True)
                print(f"FAILED: sha256 mismatch ({actual_sha} != {expected_sha})", flush=True)
                return None
            print(f"verified sha256: {actual_sha[:16]}...", flush=True)
        except Exception as error:
            print(f"note: .sha256 sidecar check skipped ({error}); verifying inner manifest instead", flush=True)
    except Exception as error:
        print(f"download failed: {error}", flush=True)
        return None

    cache_archive_to_drive(target, resolved_tag, meta)
    return target, f"GitHub Release {resolved_tag} @ {str(meta.get('commit', '?'))[:7]}"


def install_wheels(wheel_paths: list[Path]) -> None:
    wheels = [str(path) for path in sorted(wheel_paths)]
    if not wheels:
        print("FAILED: prebuilt archive contains no wheels", flush=True)
        sys.exit(2)

    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "pip", "install", "--python", sys.executable, "--no-deps", "--reinstall", *wheels]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *wheels]
    run(cmd)


def install_from_archive(archive: Path) -> dict:
    if STAGE_EXTRACT.exists():
        shutil.rmtree(STAGE_EXTRACT)
    STAGE_EXTRACT.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(STAGE_EXTRACT, filter="data")

    manifest_path = STAGE_EXTRACT / "manifest.json"
    if not manifest_path.is_file():
        print(f"FAILED: {archive} is missing manifest.json", flush=True)
        sys.exit(2)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for rel, info in manifest.get("files", {}).items():
        file_path = STAGE_EXTRACT / rel
        if not file_path.is_file():
            print(f"FAILED: archive missing {rel}", flush=True)
            sys.exit(2)
        actual = sha256_file(file_path)
        expected = info.get("sha256")
        if expected and actual != expected:
            print(f"FAILED: checksum mismatch for {rel} ({actual} != {expected})", flush=True)
            sys.exit(2)

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    for binary in ("bc-collect", "bc-prepare"):
        src = STAGE_EXTRACT / "bin" / binary
        dst = BIN_DIR / binary
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        link = Path("/usr/local/bin") / binary
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(dst)
    shutil.copy2(manifest_path, BIN_DIR / "manifest.json")

    install_wheels(list((STAGE_EXTRACT / "wheels").glob("*.whl")))
    importlib.invalidate_caches()
    return manifest


def build_prebuilt_from_source() -> Path:
    print("\n== fallback: building prebuilt bundle from source ==", flush=True)
    env = env_with_cargo()

    rust_proc: subprocess.Popen[str] | None = None
    if not has_cargo(env):
        print("\n$ [parallel] install rustup minimal toolchain", flush=True)
        rust_proc = subprocess.Popen(
            [
                "bash",
                "-lc",
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
                " | sh -s -- -y --profile minimal --default-toolchain stable",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        try:
            run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], env=env)
        except SystemExit:
            if not os.path.exists(BUNDLE):
                raise
            print(f"ADAPTATION: clone failed; falling back to {BUNDLE}", flush=True)
            run(["git", "clone", "--branch", "main", BUNDLE, REPO_DIR], env=env)

    if rust_proc is not None:
        assert rust_proc.stdout is not None
        for line in rust_proc.stdout:
            print(line.rstrip("\n"), flush=True)
        code = rust_proc.wait()
        if code != 0:
            print(f"FAILED ({code}): rustup install", flush=True)
            sys.exit(code)

    run(["cargo", "--version"], env=env)
    commit = subprocess.check_output(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", REPO_DIR, "status", "--porcelain", "--untracked-files=normal"], text=True
    ).strip()
    print("commit:", commit, "| dirty:", bool(dirty), flush=True)

    uv = shutil.which("uv")
    if uv:
        run([uv, "pip", "install", "--python", sys.executable, "maturin>=1.16,<2", "wheel", "setuptools>=68"], env=env)
    else:
        run([sys.executable, "-m", "pip", "install", "-q", "maturin>=1.16,<2", "wheel", "setuptools>=68"], env=env)

    stage = Path(tempfile.mkdtemp(prefix="mahjong-stage-"))
    (stage / "bin").mkdir()
    (stage / "wheels").mkdir()

    # Keep Cargo target directories outside the git tree so provenance stays clean.
    cargo_env = env.copy()
    cargo_env["CARGO_TARGET_DIR"] = "/content/cargo-target"
    run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "-p",
            "sichuan-mahjong-neural",
            "--bin",
            "bc-collect",
            "--bin",
            "bc-prepare",
        ],
        cwd=REPO_DIR,
        env=cargo_env,
    )
    shutil.copy2("/content/cargo-target/release/bc-collect", stage / "bin" / "bc-collect")
    shutil.copy2("/content/cargo-target/release/bc-prepare", stage / "bin" / "bc-prepare")

    py_cargo_env = env.copy()
    py_cargo_env["CARGO_TARGET_DIR"] = "/content/cargo-target-python"
    run(
        [
            sys.executable,
            "-m",
            "maturin",
            "build",
            "--release",
            "--locked",
            "--out",
            str(stage / "wheels"),
        ],
        cwd=os.path.join(REPO_DIR, "online"),
        env=py_cargo_env,
    )

    wheel_targets = ["./python"]
    if os.path.isfile(os.path.join(REPO_DIR, "rl", "pyproject.toml")):
        wheel_targets.append("./rl")
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(stage / "wheels"),
            *wheel_targets,
        ],
        cwd=REPO_DIR,
        env=env,
    )

    rustc = subprocess.check_output(["rustc", "--version"], env=env, text=True).strip()
    glibc = subprocess.check_output(["ldd", "--version"], text=True).splitlines()[0].strip()
    files: dict[str, dict[str, object]] = {}
    for path in sorted(stage.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(stage).as_posix()
        files[rel] = {"size": path.stat().st_size, "sha256": sha256_file(path)}

    manifest = {
        "schema_version": 1,
        "platform": "linux-x86_64",
        "commit": commit,
        "short_commit": commit[:7],
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rustc": rustc,
        "glibc": glibc,
        "files": files,
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    archive = Path(f"/content/{ASSET_NAME}")
    with tarfile.open(archive, "w:gz") as tar:
        for item in ("bin", "wheels", "manifest.json"):
            tar.add(stage / item, arcname=item)
    shutil.rmtree(stage, ignore_errors=True)

    cache_tag = PREBUILT_TAG if PREBUILT_TAG != "auto" else f"prebuilt-{commit[:12]}"
    cache_archive_to_drive(archive, cache_tag, manifest)
    return archive


def verify_environment() -> None:
    import numpy
    import torch
    import mahjong_bc
    import mahjong_eval

    print(
        f"numpy {numpy.__version__} | torch {torch.__version__} {torch.version.cuda} "
        f"| cuda {torch.cuda.is_available()}",
        flush=True,
    )
    ext = mahjong_eval.compiled_source()["extension"]
    probe = mahjong_eval.Env().reset(0)
    arena_ready = hasattr(mahjong_eval, "arena")
    rl_status = "missing"
    try:
        import mahjong_rl  # noqa: F401
        from mahjong_rl.config import TrainConfig

        rl_status = f"ok (default ppo_iterations={TrainConfig().ppo_iterations})"
    except Exception as error:
        rl_status = f"unavailable ({error})"

    print(
        f"mahjong_bc {mahjong_bc.__version__} | mahjong_eval {mahjong_eval.__version__} "
        f"(arena={arena_ready}) | mahjong_rl={rl_status} "
        f"| env reset ok (candidates={probe.candidate_count})",
        flush=True,
    )
    print(
        f"extension provenance: commit={ext.get('git_commit', '')[:7]} "
        f"dirty={ext.get('git_dirty')} complete={ext.get('source_complete')}",
        flush=True,
    )
    print(
        f"binaries: bc-collect={shutil.which('bc-collect')} | bc-prepare={shutil.which('bc-prepare')}",
        flush=True,
    )


def main() -> int:
    started = time.perf_counter()

    print("python:", sys.version.split()[0], "(online package needs >= 3.12)", flush=True)
    if sys.version_info < (3, 12):
        print("FAILED: the online PyO3 package requires Python 3.12+", flush=True)
        return 1
    include = sysconfig.get_paths()["include"]
    print("python headers:", os.path.exists(os.path.join(include, "Python.h")), flush=True)
    print("google drive:", f"mounted ({DRIVE_DIR})" if drive_available() else "not mounted", flush=True)

    resolved = None if FORCE_BUILD else resolve_prebuilt_archive()
    if resolved is not None:
        archive, source_label = resolved
        print(f"using prebuilt bundle from {source_label}: {archive}", flush=True)
    else:
        archive = build_prebuilt_from_source()
        source_label = "fresh source build"

    manifest = install_from_archive(archive)
    print(
        f"installed commit {manifest.get('commit', '?')[:7]} "
        f"(built {manifest.get('built_at_utc', '?')}, {manifest.get('glibc', '?')})",
        flush=True,
    )
    verify_environment()

    elapsed = time.perf_counter() - started
    print(f"\nbootstrap wall time: {elapsed:.1f}s ({source_label})", flush=True)
    print("ready: no kernel restart required", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
