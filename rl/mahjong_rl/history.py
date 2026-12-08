"""Append-only iteration diagnostics and immutable gzip game shards."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

from mahjong_bc.checkpoint import atomic_write_bytes

from .config import integer

DIAGNOSTICS_LOG = "diagnostics.jsonl"
GAMES_DIR = "games"
_SHARD = re.compile(r"iter-([0-9]{6,})\.jsonl\.gz")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def games_shard_name(ordinal: int) -> str:
    return f"iter-{ordinal:06d}.jsonl.gz"


def _json_line(value: dict) -> bytes:
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def read_committed_entries(directory: Path, commit: dict) -> tuple[list[dict], HistoryWriter]:
    anchor = commit["history"]
    if not isinstance(anchor, dict) or anchor.keys() != {"diagnostics_bytes", "diagnostics_sha256"}:
        raise ValueError("invalid RL history anchor")
    offset = integer(anchor["diagnostics_bytes"], "diagnostics offset", 0)
    path = directory / DIAGNOSTICS_LOG
    try:
        with path.open("rb") as handle:
            prefix = handle.read(min(offset, os.fstat(handle.fileno()).st_size))
    except FileNotFoundError as exc:
        raise ValueError(f"missing RL diagnostics log: {path}") from exc
    if len(prefix) != offset:
        raise ValueError("RL diagnostics log is shorter than committed offset")
    hasher = hashlib.sha256(prefix)
    if hasher.hexdigest() != anchor["diagnostics_sha256"]:
        raise ValueError("RL diagnostics log integrity check failed")

    version = commit["progress"]["version"]
    lines = prefix.splitlines()
    if len(lines) != version or (prefix and not prefix.endswith(b"\n")):
        raise ValueError("diagnostics log framing disagrees with committed version")
    entries = []
    for ordinal, line in enumerate(lines, 1):
        entry = json.loads(line)
        if (
            not isinstance(entry, dict)
            or type(entry.get("iteration")) is not int
            or entry["iteration"] != ordinal
            or not isinstance(entry.get("diagnostics"), dict)
            or not isinstance(entry.get("games_sha256"), str)
            or not _SHA256.fullmatch(entry["games_sha256"])
        ):
            raise ValueError(f"invalid diagnostics log entry at iteration {ordinal}")
        entries.append(entry)
    if (entries[-1]["diagnostics"] if entries else None) != commit["last_diagnostics"]:
        raise ValueError("RL last_diagnostics disagrees with committed diagnostics log")
    return entries, HistoryWriter(directory, offset, hasher)


def _read_games_bytes(directory: Path, entry: dict) -> bytes:
    path = directory / GAMES_DIR / games_shard_name(entry["iteration"])
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"missing committed RL games shard: {path}") from exc
    if hashlib.sha256(data).hexdigest() != entry["games_sha256"]:
        raise ValueError(f"RL games shard integrity check failed: {path}")
    return data


def _decode_games(data: bytes, count: int) -> list[dict]:
    try:
        lines = gzip.decompress(data).splitlines()
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"cannot decompress RL games shard: {exc}") from exc
    if len(lines) != count:
        raise ValueError("RL games shard count disagrees with training configuration")
    games = [json.loads(line) for line in lines]
    if not all(isinstance(game, dict) for game in games):
        raise ValueError("RL games shard entry must be a JSON object")
    return games


def read_iteration_games(directory: Path, entry: dict, count: int) -> list[dict]:
    return _decode_games(_read_games_bytes(directory, entry), count)


def verify_history(directory: Path, commit: dict) -> tuple[HistoryWriter, str | None]:
    """Verify before cleanup; only the boundary shard affects future collection."""
    entries, writer = read_committed_entries(directory, commit)
    if not (directory / GAMES_DIR).is_dir():
        raise ValueError(f"missing RL games directory: {directory / GAMES_DIR}")
    if not entries:
        return writer, None
    for entry in entries[:-1]:
        _read_games_bytes(directory, entry)
    games = read_iteration_games(directory, entries[-1], commit["config"]["games_per_iteration"])
    seed = games[-1].get("seed")
    if not isinstance(seed, str) or not re.fullmatch(r"[0-9a-f]{16}", seed):
        raise ValueError("invalid last committed seed")
    return writer, seed


class HistoryWriter:
    def __init__(self, directory: Path, offset: int = 0, hasher=None) -> None:
        self.directory = directory
        self.offset = offset
        self.hasher = hashlib.sha256() if hasher is None else hasher

    @classmethod
    def initialize(cls, directory: Path) -> HistoryWriter:
        log = directory / DIAGNOSTICS_LOG
        games = directory / GAMES_DIR
        if any(path.exists() or path.is_symlink() for path in (log, games)):
            raise ValueError("RL history already exists; move the run directory aside before training")
        games.mkdir(parents=True)
        atomic_write_bytes(log, b"")
        return cls(directory)

    def anchor(self) -> dict:
        return {"diagnostics_bytes": self.offset, "diagnostics_sha256": self.hasher.hexdigest()}

    def discard_uncommitted(self, version: int) -> None:
        log = self.directory / DIAGNOSTICS_LOG
        if log.stat().st_size > self.offset:
            with log.open("r+b") as handle:
                handle.truncate(self.offset)
                handle.flush()
                os.fsync(handle.fileno())
        for path in (self.directory / GAMES_DIR).iterdir():
            match = _SHARD.fullmatch(path.name)
            if path.is_file() and (
                (match and int(match[1]) > version)
                or (path.name.startswith(".iter-") and path.suffix == ".tmp")
            ):
                path.unlink()

    def append(self, ordinal: int, diagnostics: dict, games: list[dict]) -> dict:
        # The caller stops on failure; only the checkpoint publishes these writes.
        data = gzip.compress(b"".join(map(_json_line, games)), compresslevel=6, mtime=0)
        line = _json_line({
            "iteration": ordinal,
            "diagnostics": diagnostics,
            "games_sha256": hashlib.sha256(data).hexdigest(),
        })
        atomic_write_bytes(self.directory / GAMES_DIR / games_shard_name(ordinal), data)
        with (self.directory / DIAGNOSTICS_LOG).open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() != self.offset:
                raise ValueError("RL diagnostics log offset diverged before appending iteration")
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self.offset += len(line)
        self.hasher.update(line)
        return self.anchor()
