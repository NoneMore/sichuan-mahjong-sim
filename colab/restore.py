"""Restore VM state and runtime quickly from prebuilt artifacts + Google Drive.

1. Extracts `mahjong-state.tar.gz` from `/content/mahjong-state.tar.gz` (or
   automatically from Google Drive `MAHJONG_DRIVE_DIR/snapshots/mahjong-state.tar.gz`
   when Drive is mounted).
2. Installs `bc-collect`, `bc-prepare`, `mahjong_bc`, `mahjong_eval`, and `mahjong_rl`
   from the prebuilt bundle (local archive -> Google Drive cache -> GitHub Release) in
   seconds, with no Rust install, no compilation, and no kernel restart.

Run with `colab exec --timeout 900 -s <name> -f colab/restore.py`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO_SLUG = os.environ.get("MAHJONG_REPO", "NoneMore/sichuan-mahjong-sim")
ASSET_NAME = "mahjong-prebuilt-linux-x86_64.tar.gz"
PREBUILT_TAG = os.environ.get("MAHJONG_PREBUILT_TAG", "").strip() or "auto"
LOCAL_PREBUILT = Path(os.environ.get("MAHJONG_PREBUILT", f"/content/{ASSET_NAME}"))
LOCAL_STATE = Path(os.environ.get("MAHJONG_STATE", "/content/mahjong-state.tar.gz"))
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
    headers = {"User-Agent": "mahjong-colab-restore/2"}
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


def download_file(url: str, dst: Path, timeout: int = 180) -> None:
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


def resolve_state_archive() -> Path:
    if LOCAL_STATE.is_file():
        return LOCAL_STATE
    drive_state = DRIVE_DIR / "snapshots" / LOCAL_STATE.name
    if drive_available() and drive_state.is_file():
        print(f"restoring state archive from Google Drive: {drive_state}", flush=True)
        return drive_state
    print(
        f"FAILED: missing {LOCAL_STATE} (and no Drive snapshot at {drive_state}); "
        "upload it or mount Google Drive first",
        flush=True,
    )
    sys.exit(2)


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
        return None
    try:
        meta = json.loads(fetch_bytes(release_url(chosen, "manifest.json"), timeout=10).decode("utf-8"))
        return chosen, meta
    except Exception as error:
        print(f"remote manifest unavailable ({chosen}): {error}", flush=True)
        return None


def resolve_prebuilt_archive() -> tuple[Path, str]:
    if LOCAL_PREBUILT.is_file():
        return LOCAL_PREBUILT, "local archive"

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
            print(
                "FAILED: no prebuilt bundle found locally, in Google Drive, or on GitHub Releases. "
                "Run colab/bootstrap.py first.",
                flush=True,
            )
            sys.exit(2)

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
            print(
                "FAILED: no prebuilt bundle found locally, in Google Drive, or on GitHub Releases. "
                "Run colab/bootstrap.py first.",
                flush=True,
            )
            sys.exit(2)

        resolved_tag, meta = remote
        if has_drive_cache and cached_commit and meta.get("commit") == cached_commit:
            return drive_archive, f"Google Drive cache (up to date @ {cached_commit[:7]})"

    target = Path(f"/content/{ASSET_NAME}")
    print(f"downloading {release_url(resolved_tag, ASSET_NAME)} ...", flush=True)
    download_file(release_url(resolved_tag, ASSET_NAME), target, timeout=180)
    try:
        expected_sha = (
            fetch_bytes(release_url(resolved_tag, f"{ASSET_NAME}.sha256"), timeout=15)
            .decode("utf-8")
            .strip()
            .split()[0]
            .lower()
        )
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            target.unlink(missing_ok=True)
            print(f"FAILED: sha256 mismatch ({actual_sha} != {expected_sha})", flush=True)
            sys.exit(2)
    except Exception as error:
        print(f"note: .sha256 sidecar skipped ({error}); verifying inner manifest", flush=True)

    if drive_available():
        try:
            atomic_copy(target, drive_archive)
            tmp = drive_manifest.with_name(f".{drive_manifest.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, drive_manifest)
        except Exception as error:
            print(f"warning: failed to cache prebuilt bundle to Drive: {error}", flush=True)

    return target, f"GitHub Release {resolved_tag} @ {str(meta.get('commit', '?'))[:7]}"


def install_from_archive(archive: Path) -> dict:
    if STAGE_EXTRACT.exists():
        shutil.rmtree(STAGE_EXTRACT)
    STAGE_EXTRACT.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(STAGE_EXTRACT, filter="data")

    manifest_path = STAGE_EXTRACT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, info in manifest.get("files", {}).items():
        file_path = STAGE_EXTRACT / rel
        if not file_path.is_file():
            print(f"FAILED: archive missing {rel}", flush=True)
            sys.exit(2)
        expected = info.get("sha256")
        if expected and sha256_file(file_path) != expected:
            print(f"FAILED: checksum mismatch for {rel}", flush=True)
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

    wheels = [str(p) for p in sorted((STAGE_EXTRACT / "wheels").glob("*.whl"))]
    uv = shutil.which("uv")
    if uv:
        run([uv, "pip", "install", "--python", sys.executable, "--no-deps", "--reinstall", *wheels])
    else:
        run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *wheels])
    importlib.invalidate_caches()
    return manifest


def main() -> int:
    started = time.perf_counter()

    state_archive = resolve_state_archive()
    run(["tar", "-xzf", str(state_archive), "-C", "/content"])

    prebuilt_archive, source_label = resolve_prebuilt_archive()
    print(f"installing runtime from {source_label}: {prebuilt_archive}", flush=True)
    manifest = install_from_archive(prebuilt_archive)

    print(
        f"\nrestore wall time: {time.perf_counter() - started:.1f}s "
        f"(commit {manifest.get('commit', '?')[:7]})",
        flush=True,
    )
    print("next: colab exec --timeout 400 -s <name> -f colab/verify_restore.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
