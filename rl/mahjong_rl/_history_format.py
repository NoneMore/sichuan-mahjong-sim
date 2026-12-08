"""Wire format shared by local RL recovery and Colab publication."""

import hashlib
import json
import re

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def history_anchor(commit: dict) -> dict:
    anchor = commit["history"]
    if not isinstance(anchor, dict) or anchor.keys() != {
        "diagnostics_bytes", "last_diagnostics_offset", "diagnostics_chain_sha256"
    }:
        raise ValueError("invalid RL history anchor")
    end = anchor["diagnostics_bytes"]
    start = anchor["last_diagnostics_offset"]
    digest = anchor["diagnostics_chain_sha256"]
    if type(start) is not int or type(end) is not int or not _is_sha256(digest):
        raise ValueError("invalid RL history boundary")
    if commit["progress"]["version"]:
        valid = 0 <= start < end
    else:
        valid = start == end == 0 and digest == EMPTY_SHA256
    if not valid:
        raise ValueError("invalid RL history boundary")
    return anchor


def _diagnostics_entry(line: bytes, ordinal: int) -> dict:
    if not line.endswith(b"\n"):
        raise ValueError("RL diagnostics log entry is not newline-terminated")
    entry = json.loads(line)
    if (
        not isinstance(entry, dict)
        or type(entry.get("iteration")) is not int
        or entry["iteration"] != ordinal
        or not isinstance(entry.get("diagnostics"), dict)
        or not _is_sha256(entry.get("games_sha256"))
        or not _is_sha256(entry.get("previous_sha256"))
    ):
        raise ValueError(f"invalid diagnostics log entry at iteration {ordinal}")
    return entry


def _check_last_diagnostics(entry: dict | None, commit: dict) -> None:
    if (entry["diagnostics"] if entry is not None else None) != commit["last_diagnostics"]:
        raise ValueError("RL last_diagnostics disagrees with committed diagnostics log")


def verify_boundary(line: bytes, commit: dict, anchor: dict) -> dict | None:
    """Authenticate one record with the checkpoint's chain tip, without replaying its links."""
    if (
        len(line) != anchor["diagnostics_bytes"] - anchor["last_diagnostics_offset"]
        or hashlib.sha256(line).hexdigest() != anchor["diagnostics_chain_sha256"]
    ):
        raise ValueError("RL diagnostics boundary integrity check failed")
    entry = _diagnostics_entry(line, commit["progress"]["version"]) if line else None
    _check_last_diagnostics(entry, commit)
    return entry


def verify_diagnostics(data: bytes, commit: dict) -> list[dict]:
    anchor = history_anchor(commit)
    if len(data) != anchor["diagnostics_bytes"]:
        raise ValueError("RL diagnostics log length disagrees with committed offset")
    digest = EMPTY_SHA256
    offset = last_offset = 0
    entries = []
    for ordinal, line in enumerate(data.splitlines(keepends=True), 1):
        entry = _diagnostics_entry(line, ordinal)
        if entry["previous_sha256"] != digest:
            raise ValueError(f"RL diagnostics chain integrity check failed at iteration {ordinal}")
        digest = hashlib.sha256(line).hexdigest()
        last_offset = offset
        offset += len(line)
        entries.append(entry)
    if (
        len(entries) != commit["progress"]["version"]
        or last_offset != anchor["last_diagnostics_offset"]
        or digest != anchor["diagnostics_chain_sha256"]
    ):
        raise ValueError("RL diagnostics chain disagrees with committed boundary")
    _check_last_diagnostics(entries[-1] if entries else None, commit)
    return entries
