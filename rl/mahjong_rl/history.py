"""Append-only iteration diagnostics and immutable gzip game shards."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

from mahjong_bc.checkpoint import _fsync_directory, atomic_write_bytes

from ._history_format import EMPTY_SHA256, history_anchor, verify_boundary, verify_diagnostics

DIAGNOSTICS_LOG = "diagnostics.jsonl"
GAMES_DIR = "games"
PENDING_SHARD = ".pending"


def games_shard_name(ordinal: int) -> str:
    return f"iter-{ordinal:06d}.jsonl.gz"


def _json_line(value: dict) -> bytes:
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _read_diagnostics(directory: Path, start: int, end: int) -> bytes:
    path = directory / DIAGNOSTICS_LOG
    try:
        with path.open("rb") as handle:
            if os.fstat(handle.fileno()).st_size < end:
                raise ValueError("RL diagnostics log is shorter than committed offset")
            handle.seek(start)
            return handle.read(end - start)
    except FileNotFoundError as exc:
        raise ValueError(f"missing RL diagnostics log: {path}") from exc


def read_committed_entries(directory: Path, commit: dict) -> list[dict]:
    anchor = history_anchor(commit)
    data = _read_diagnostics(directory, 0, anchor["diagnostics_bytes"])
    return verify_diagnostics(data, commit)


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


def verify_committed_history(directory: Path, commit: dict) -> None:
    for entry in read_committed_entries(directory, commit):
        _read_games_bytes(directory, entry)


def restore_history(directory: Path, commit: dict) -> tuple[HistoryWriter, str | None]:
    """Authenticate the boundary before cleanup; older shards are reports, not recovery state."""
    anchor = history_anchor(commit)
    line = _read_diagnostics(directory, anchor["last_diagnostics_offset"], anchor["diagnostics_bytes"])
    entry = verify_boundary(line, commit, anchor)
    writer = HistoryWriter(directory, anchor)
    if not (directory / GAMES_DIR).is_dir():
        raise ValueError(f"missing RL games directory: {directory / GAMES_DIR}")
    if entry is None:
        return writer, None
    games = read_iteration_games(directory, entry, commit["config"]["games_per_iteration"])
    seed = games[-1].get("seed")
    if not isinstance(seed, str) or not re.fullmatch(r"[0-9a-f]{16}", seed):
        raise ValueError("invalid last committed seed")
    return writer, seed


class HistoryWriter:
    def __init__(self, directory: Path, anchor: dict) -> None:
        self.directory = directory
        self.anchor = anchor

    @classmethod
    def initialize(cls, directory: Path) -> HistoryWriter:
        log = directory / DIAGNOSTICS_LOG
        games = directory / GAMES_DIR
        if any(path.exists() or path.is_symlink() for path in (log, games)):
            raise ValueError("RL history already exists; move the run directory aside before training")
        games.mkdir(parents=True)
        atomic_write_bytes(log, b"")
        return cls(directory, {
            "diagnostics_bytes": 0,
            "last_diagnostics_offset": 0,
            "diagnostics_chain_sha256": EMPTY_SHA256,
        })

    def discard_uncommitted(self, version: int) -> None:
        log = self.directory / DIAGNOSTICS_LOG
        offset = self.anchor["diagnostics_bytes"]
        if log.stat().st_size > offset:
            with log.open("r+b") as handle:
                handle.truncate(offset)
                handle.flush()
                os.fsync(handle.fileno())
        # A single writer can only leave its pending file or the next iteration's shard.
        games = self.directory / GAMES_DIR
        (games / PENDING_SHARD).unlink(missing_ok=True)
        (games / games_shard_name(version + 1)).unlink(missing_ok=True)

    def append(self, ordinal: int, diagnostics: dict, games: list[dict]) -> dict:
        # The caller stops on failure; only the checkpoint publishes these writes.
        data = gzip.compress(b"".join(map(_json_line, games)), compresslevel=6, mtime=0)
        line = _json_line({
            "iteration": ordinal,
            "diagnostics": diagnostics,
            "games_sha256": hashlib.sha256(data).hexdigest(),
            "previous_sha256": self.anchor["diagnostics_chain_sha256"],
        })
        directory = self.directory / GAMES_DIR
        pending = directory / PENDING_SHARD
        with pending.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(directory / games_shard_name(ordinal))
        _fsync_directory(directory)

        offset = self.anchor["diagnostics_bytes"]
        with (self.directory / DIAGNOSTICS_LOG).open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() != offset:
                raise ValueError("RL diagnostics log offset diverged before appending iteration")
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self.anchor = {
            "diagnostics_bytes": offset + len(line),
            "last_diagnostics_offset": offset,
            "diagnostics_chain_sha256": hashlib.sha256(line).hexdigest(),
        }
        return self.anchor
