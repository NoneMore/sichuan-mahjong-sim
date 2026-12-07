"""Collect teacher episodes and prepare the NumPy cache on the Colab VM.

Uses the prebuilt (or source-built) release binaries installed by `bootstrap.py`.
`bc-collect` publishes only after its compiled provenance validates, so this step
fails loudly if the binary was built from a dirty tree.

Run with `colab exec --timeout 900 -s <name> -f colab/collect_prepare.py`.
`MAHJONG_GAMES` overrides the game count (default 200, about 12 s on a T4 VM).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

WORK_DIR = "/content"
GAMES = int(os.environ.get("MAHJONG_GAMES", "200"))
DATA = "/content/bc-data"
CACHE = "/content/bc-cache"


def find_binary(name: str) -> str:
    for candidate in (
        f"/content/bin/{name}",
        shutil.which(name),
        f"/content/sichuan-mahjong-sim/target/release/{name}",
    ):
        if candidate and os.path.isfile(candidate):
            return candidate
    print(f"FAILED: {name} not found; run colab/bootstrap.py first", flush=True)
    sys.exit(2)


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


def main() -> int:
    collect = find_binary("bc-collect")
    prepare = find_binary("bc-prepare")
    run(
        [
            collect,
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
        ],
        cwd=WORK_DIR,
    )
    run([collect, "verify", "--root", DATA], cwd=WORK_DIR)
    # --out must not exist: pick a fresh directory for every new corpus.
    run([prepare, "prepare", "--corpus", DATA, "--out", CACHE], cwd=WORK_DIR)
    run([prepare, "verify", "--cache", CACHE], cwd=WORK_DIR)
    print("\ncollect+prepare ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
