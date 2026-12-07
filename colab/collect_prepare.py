"""Collect teacher episodes and prepare the NumPy cache on the Colab VM.

Uses the release binaries installed by `bootstrap.py`.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

WORK_DIR = "/content"
GAMES = int(os.environ.get("MAHJONG_GAMES", "200"))
DATA = "/content/bc-data"
CACHE = "/content/bc-cache"


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    with subprocess.Popen(cmd, cwd=WORK_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(line.rstrip("\n"), flush=True)
        if code := process.wait():
            raise SystemExit(code)


def main() -> int:
    if Path(CACHE).exists():
        raise SystemExit(f"prepared cache already exists: {CACHE}")
    run(
        [
            "/content/bin/bc-collect",
            "collect",
            "--root",
            DATA,
            "--games",
            str(GAMES),
            "--seed-start",
            "0",
            "--shard-games",
            "100",
            "--cache-bytes",
            "0",
        ]
    )
    run(["/content/bin/bc-prepare", "prepare", "--corpus", DATA, "--out", CACHE])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
