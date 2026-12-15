#!/usr/bin/env python3
"""Generate or verify the pre-registered AAC validation/experiment protocol manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mahjong_rl.protocol import PROTOCOL_MANIFEST, build_aac_protocol_manifest
from mahjong_rl.validation import sha256_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="write the generated manifest to a new or identical file",
    )
    parser.add_argument(
        "--check",
        type=Path,
        nargs="?",
        const=PROTOCOL_MANIFEST,
        help="verify a checked-in manifest matches the generated protocol",
    )
    args = parser.parse_args(argv)
    manifest = build_aac_protocol_manifest()
    encoded = __import__("json").dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        if args.out.exists():
            existing = args.out.read_text(encoding="utf-8")
            if existing != encoded:
                parser.error(f"refusing to overwrite differing manifest: {args.out}")
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(encoded, encoding="utf-8")
    if args.check is not None:
        if not args.check.is_file():
            print(f"missing protocol manifest: {args.check}", file=sys.stderr)
            return 1
        existing = args.check.read_text(encoding="utf-8")
        if existing != encoded:
            print(
                f"protocol manifest differs: {args.check} "
                f"(generated sha256 {sha256_json(manifest)})",
                file=sys.stderr,
            )
            return 1
    if args.out is None and args.check is None:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
