"""Archive VM experiment state to `/content` and optionally mirror to Google Drive.

Prebuilt binaries/wheels and build directories (`target/`, `*.so`, caches) are excluded
because `restore.py` reinstalls them in seconds from the prebuilt bundle. Only artifacts
that a fresh VM cannot recreate without recomputing -- prepared caches, BC/RL training
runs, exported checkpoints, and online/Arena comparison records -- are archived.

If Google Drive is mounted at `/content/drive/MyDrive`, the archive is also copied
atomically to `MAHJONG_DRIVE_DIR/snapshots/mahjong-state.tar.gz` (set
`MAHJONG_DRIVE_SYNC=0` to disable).

Run with `colab exec --timeout 600 -s <name> -f colab/snapshot.py`.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

STATE = Path(os.environ.get("MAHJONG_STATE", "/content/mahjong-state.tar.gz"))
DRIVE_MOUNT = Path("/content/drive/MyDrive")
DRIVE_DIR = Path(os.environ.get("MAHJONG_DRIVE_DIR", str(DRIVE_MOUNT / "mahjong-colab")))
DRIVE_SYNC = os.environ.get("MAHJONG_DRIVE_SYNC", "1") != "0"

FIXED = ["bc-cache", "sichuan-mahjong-sim", "runs", "checkpoints"]
GLOB_PATTERNS = [
    "/content/bc-run-*",
    "/content/rl-run-*",
    "/content/rl-profile-*",
    "/content/rl-policy*.pt",
    "/content/online-eval-*",
    "/content/arena-*",
]
EXCLUDES = [
    "sichuan-mahjong-sim/target",
    "__pycache__",
    "*.egg-info",
    "*.so",
    "*.pyc",
]


def drive_available() -> bool:
    return DRIVE_MOUNT.is_dir() and os.access(DRIVE_MOUNT, os.W_OK)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def collect_items() -> list[str]:
    candidates = list(FIXED)
    for pattern in GLOB_PATTERNS:
        candidates.extend(os.path.basename(path) for path in sorted(glob.glob(pattern)))
    seen: set[str] = set()
    items: list[str] = []
    for item in candidates:
        if item not in seen and os.path.exists(os.path.join("/content", item)):
            seen.add(item)
            items.append(item)
    return items


def main() -> int:
    items = collect_items()
    if not items:
        print("FAILED: nothing to archive in /content", flush=True)
        return 2

    if STATE.exists():
        STATE.unlink()
    cmd = ["tar", "-czf", str(STATE), "-C", "/content"]
    cmd += [f"--exclude={pattern}" for pattern in EXCLUDES]
    cmd += items
    print("$ " + " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        return 1

    size = STATE.stat().st_size / 2**20
    with tarfile.open(STATE, "r:gz") as tar:
        entries = len(tar.getmembers())
    print(f"{STATE}: {size:.1f} MiB, {entries} entries", flush=True)

    if DRIVE_SYNC and drive_available():
        drive_dst = DRIVE_DIR / "snapshots" / STATE.name
        atomic_copy(STATE, drive_dst)
        print(f"mirrored snapshot to Google Drive: {drive_dst}", flush=True)
        print("next on a fresh VM (with Drive mounted): colab exec -s <new> -f colab/restore.py", flush=True)
    else:
        print(
            f"next: colab download -s <name> content/{STATE.name} {STATE.name}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
