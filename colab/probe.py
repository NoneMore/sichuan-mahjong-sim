"""Report what the rented VM provides before adapting anything.

Run with `colab exec -s <name> -f colab/probe.py`.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig


def main() -> int:
    print("python:", sys.version.replace("\n", " "))
    print("platform:", platform.platform())
    print("cpu count:", os.cpu_count())
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    print(f"ram GiB: {memory:.1f}")
    usage = shutil.disk_usage("/content")
    print(f"/content: total {usage.total / 2**30:.1f} GiB, free {usage.free / 2**30:.1f} GiB")

    try:
        import numpy

        print("numpy:", numpy.__version__)
    except ImportError as error:
        print("numpy unavailable:", error)

    try:
        import torch

        print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            print(
                f"gpu: {torch.cuda.get_device_name(0)}, "
                f"{properties.total_memory / 2**30:.1f} GiB"
            )
    except (ImportError, RuntimeError, OSError) as error:
        print("torch probe failed:", error)

    include = sysconfig.get_paths()["include"]
    print("python headers:", os.path.exists(os.path.join(include, "Python.h")), f"({include})")
    for tool in ("git", "cargo", "cc", "gcc", "python3-config"):
        print(f"{tool}: {shutil.which(tool)}")

    if nvidia_smi := shutil.which("nvidia-smi"):
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total,driver_version", "--format=csv"],
            capture_output=True,
            text=True,
        )
        print((result.stdout or result.stderr).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
