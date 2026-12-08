"""Append-only iteration diagnostics and immutable gzip game shards."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mahjong_bc.checkpoint import _fsync_directory, atomic_write_bytes

from .config import U64_MAX, TrainConfig, integer

DIAGNOSTICS_LOG = "diagnostics.jsonl"
GAMES_DIR = "games"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

HISTORY_ANCHOR_FIELDS = {
    "diagnostics_file",
    "diagnostics_bytes",
    "diagnostics_sha256",
    "games_dir",
    "games_count",
    "games_chain_sha256",
    "last_games_file",
    "last_games_sha256",
    "last_seed",
}
DIAGNOSTICS_ENTRY_FIELDS = {"iteration", "diagnostics", "games"}
GAMES_REF_FIELDS = {"file", "sha256", "count", "last_seed"}

GAMES_SHARD_PATTERN = re.compile(r"iter-([0-9]{6,})\.jsonl\.gz")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX16 = re.compile(r"[0-9a-f]{16}")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _is_seed_hex(value: object) -> bool:
    return isinstance(value, str) and _HEX16.fullmatch(value) is not None


def _require_keys(value: object, keys: set[str], label: str) -> None:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"invalid {label} fields in RL history")


def games_shard_name(ordinal: int) -> str:
    integer(ordinal, "iteration ordinal")
    return f"iter-{ordinal:06d}.jsonl.gz"


def parse_games_shard_ordinal(name: str) -> int | None:
    match = GAMES_SHARD_PATTERN.fullmatch(name)
    if match is None:
        return None
    ordinal = int(match.group(1))
    if ordinal < 1 or games_shard_name(ordinal) != name:
        return None
    return ordinal


def advance_games_chain(
    previous: str, ordinal: int, games_file: str, games_sha256: str
) -> str:
    payload = f"{previous}:{ordinal}:{games_file}:{games_sha256}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def empty_history_anchor() -> dict:
    return {
        "diagnostics_file": DIAGNOSTICS_LOG,
        "diagnostics_bytes": 0,
        "diagnostics_sha256": EMPTY_SHA256,
        "games_dir": GAMES_DIR,
        "games_count": 0,
        "games_chain_sha256": EMPTY_SHA256,
        "last_games_file": None,
        "last_games_sha256": None,
        "last_seed": None,
    }


def validate_history_anchor(
    anchor: object, version: int, train_seed_start: int
) -> dict:
    _require_keys(anchor, HISTORY_ANCHOR_FIELDS, "history anchor")
    assert isinstance(anchor, dict)
    if anchor["diagnostics_file"] != DIAGNOSTICS_LOG or anchor["games_dir"] != GAMES_DIR:
        raise ValueError("unsupported RL history paths")
    diagnostics_bytes = integer(anchor["diagnostics_bytes"], "diagnostics offset", 0)
    games_count = integer(anchor["games_count"], "committed games count", 0, 2 * U64_MAX)
    if games_count != version:
        raise ValueError("committed history count disagrees with progress version")
    if not _is_sha256(anchor["diagnostics_sha256"]) or not _is_sha256(
        anchor["games_chain_sha256"]
    ):
        raise ValueError("invalid RL history hash in commit anchor")
    if version == 0:
        if (
            diagnostics_bytes != 0
            or anchor["diagnostics_sha256"] != EMPTY_SHA256
            or anchor["games_chain_sha256"] != EMPTY_SHA256
            or anchor["last_games_file"] is not None
            or anchor["last_games_sha256"] is not None
            or anchor["last_seed"] is not None
        ):
            raise ValueError("initial RL history anchor must be empty")
    else:
        if (
            diagnostics_bytes <= 0
            or anchor["last_games_file"] != games_shard_name(version)
            or not _is_sha256(anchor["last_games_sha256"])
            or not _is_seed_hex(anchor["last_seed"])
            or int(anchor["last_seed"], 16) < train_seed_start
        ):
            raise ValueError("invalid RL history boundary anchor")
    return anchor


def encode_games_shard(games: Sequence[dict]) -> bytes:
    if not games:
        raise ValueError("iteration games shard cannot be empty")
    lines = "".join(
        json.dumps(game, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
        for game in games
    )
    return gzip.compress(lines.encode("utf-8"), compresslevel=6, mtime=0)


def decode_games_shard(data: bytes, *, expected_sha256: str, expected_count: int) -> list[dict]:
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("RL games shard integrity check failed")
    try:
        text = gzip.decompress(data).decode("utf-8")
    except Exception as exc:
        raise ValueError(f"cannot decompress RL games shard: {exc}") from exc
    if not text or not text.endswith("\n"):
        raise ValueError("malformed RL games shard framing")
    games = []
    for raw_line in text.splitlines():
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed RL games shard JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError("RL games shard entry must be a JSON object")
        games.append(row)
    if len(games) != expected_count:
        raise ValueError("RL games shard count disagrees with committed metadata")
    return games


def encode_diagnostics_entry(
    ordinal: int,
    diagnostics: dict,
    games_file: str,
    games_sha256: str,
    games_count: int,
    last_seed: str,
) -> bytes:
    entry = {
        "iteration": ordinal,
        "diagnostics": diagnostics,
        "games": {
            "file": games_file,
            "sha256": games_sha256,
            "count": games_count,
            "last_seed": last_seed,
        },
    }
    return (
        json.dumps(entry, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def parse_diagnostics_entries(
    prefix: bytes,
    *,
    expected_version: int,
    expected_games_per_iteration: int | None = None,
    expected_chain_sha256: str | None = None,
) -> list[dict]:
    if expected_version == 0:
        if prefix:
            raise ValueError("initial diagnostics log must be empty")
        if expected_chain_sha256 is not None and expected_chain_sha256 != EMPTY_SHA256:
            raise ValueError("initial games chain hash must be empty")
        return []
    if not prefix or not prefix.endswith(b"\n"):
        raise ValueError("committed diagnostics log is truncated or malformed")
    try:
        lines = prefix.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in diagnostics log: {exc}") from exc
    if len(lines) != expected_version:
        raise ValueError("diagnostics log line count disagrees with committed version")

    entries = []
    chain = EMPTY_SHA256
    for ordinal, raw_line in enumerate(lines, 1):
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in diagnostics log line {ordinal}: {exc}") from exc
        _require_keys(entry, DIAGNOSTICS_ENTRY_FIELDS, "diagnostics log entry")
        if type(entry["iteration"]) is not int or entry["iteration"] != ordinal:
            raise ValueError("diagnostics log iteration sequence is invalid")
        if not isinstance(entry["diagnostics"], dict):
            raise ValueError("diagnostics log payload must be an object")
        games_ref = entry["games"]
        _require_keys(games_ref, GAMES_REF_FIELDS, "diagnostics games reference")
        expected_file = games_shard_name(ordinal)
        count = integer(games_ref["count"], "games shard count")
        if (
            games_ref["file"] != expected_file
            or not _is_sha256(games_ref["sha256"])
            or not _is_seed_hex(games_ref["last_seed"])
            or (
                expected_games_per_iteration is not None
                and count != expected_games_per_iteration
            )
        ):
            raise ValueError(f"invalid games shard metadata at iteration {ordinal}")
        chain = advance_games_chain(chain, ordinal, expected_file, games_ref["sha256"])
        entries.append(entry)

    if expected_chain_sha256 is not None and chain != expected_chain_sha256:
        raise ValueError("committed games chain hash disagrees with diagnostics log")
    return entries


def read_committed_diagnostics_prefix(directory: Path, anchor: dict) -> tuple[bytes, int]:
    """Read the exact committed prefix of diagnostics.jsonl and verify its hash."""
    path = directory / DIAGNOSTICS_LOG
    if not path.is_file():
        raise ValueError(f"missing RL diagnostics log: {path}")
    committed_bytes = anchor["diagnostics_bytes"]
    actual_size = path.stat().st_size
    if actual_size < committed_bytes:
        raise ValueError("RL diagnostics log is shorter than committed offset")
    with path.open("rb") as handle:
        prefix = handle.read(committed_bytes)
    if len(prefix) != committed_bytes:
        raise ValueError("RL diagnostics log could not be read up to committed offset")
    if hashlib.sha256(prefix).hexdigest() != anchor["diagnostics_sha256"]:
        raise ValueError("RL diagnostics log integrity check failed")
    return prefix, actual_size


def read_committed_entries(
    directory: Path,
    commit: dict,
    *,
    expected_games_per_iteration: int | None = None,
) -> list[dict]:
    version = commit["progress"]["version"]
    anchor = validate_history_anchor(
        commit["history"], version, commit["config"]["train_seed_start"]
    )
    prefix, _ = read_committed_diagnostics_prefix(directory, anchor)
    entries = parse_diagnostics_entries(
        prefix,
        expected_version=version,
        expected_games_per_iteration=expected_games_per_iteration,
        expected_chain_sha256=anchor["games_chain_sha256"],
    )
    if version > 0:
        last_entry = entries[-1]
        if (
            last_entry["diagnostics"] != commit["last_diagnostics"]
            or last_entry["games"]["file"] != anchor["last_games_file"]
            or last_entry["games"]["sha256"] != anchor["last_games_sha256"]
            or last_entry["games"]["last_seed"] != anchor["last_seed"]
        ):
            raise ValueError("RL history anchor disagrees with committed diagnostics log")
    return entries


def read_iteration_games(directory: Path, games_ref: dict) -> list[dict]:
    path = directory / GAMES_DIR / games_ref["file"]
    if not path.is_file():
        raise ValueError(f"missing RL games shard: {path}")
    games = decode_games_shard(
        path.read_bytes(),
        expected_sha256=games_ref["sha256"],
        expected_count=games_ref["count"],
    )
    if games[-1].get("seed") != games_ref["last_seed"]:
        raise ValueError(f"RL games shard boundary seed mismatch in {path}")
    return games


@dataclass(frozen=True)
class VerifiedHistory:
    diagnostics_bytes: int
    diagnostics_file_size: int
    diagnostics_sha256_prefix: bytes
    games_count: int
    games_chain_sha256: str
    orphan_game_files: tuple[Path, ...]


def verify_history(directory: Path, commit: dict, config: TrainConfig) -> VerifiedHistory:
    """Read-only verification of committed diagnostics log and game shards."""
    version = commit["progress"]["version"]
    anchor = validate_history_anchor(
        commit["history"], version, config.train_seed_start
    )
    prefix, actual_size = read_committed_diagnostics_prefix(directory, anchor)
    entries = parse_diagnostics_entries(
        prefix,
        expected_version=version,
        expected_games_per_iteration=config.games_per_iteration,
        expected_chain_sha256=anchor["games_chain_sha256"],
    )
    if version > 0:
        last_entry = entries[-1]
        if (
            last_entry["diagnostics"] != commit["last_diagnostics"]
            or last_entry["games"]["file"] != anchor["last_games_file"]
            or last_entry["games"]["sha256"] != anchor["last_games_sha256"]
            or last_entry["games"]["last_seed"] != anchor["last_seed"]
        ):
            raise ValueError("RL history anchor disagrees with committed diagnostics log")

    games_dir = directory / GAMES_DIR
    if not games_dir.is_dir():
        raise ValueError(f"missing RL games directory: {games_dir}")

    present: set[str] = set()
    orphans: list[Path] = []
    with os.scandir(games_dir) as listing:
        for item in listing:
            if not item.is_file():
                continue
            name = item.name
            ordinal = parse_games_shard_ordinal(name)
            if ordinal is not None:
                if ordinal <= version:
                    present.add(name)
                else:
                    orphans.append(Path(item.path))
            elif name.startswith(".iter-") and name.endswith(".tmp"):
                orphans.append(Path(item.path))

    for entry in entries:
        games_ref = entry["games"]
        filename = games_ref["file"]
        if filename not in present:
            raise ValueError(f"missing committed RL games shard: {games_dir / filename}")
        shard_path = games_dir / filename
        digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
        if digest != games_ref["sha256"]:
            raise ValueError(f"RL games shard integrity check failed: {shard_path}")

    if version > 0:
        read_iteration_games(directory, entries[-1]["games"])

    return VerifiedHistory(
        diagnostics_bytes=anchor["diagnostics_bytes"],
        diagnostics_file_size=actual_size,
        diagnostics_sha256_prefix=prefix,
        games_count=version,
        games_chain_sha256=anchor["games_chain_sha256"],
        orphan_game_files=tuple(sorted(orphans)),
    )


@dataclass(frozen=True)
class StagedHistoryCommit:
    anchor: dict
    next_diagnostics_bytes: int
    next_diagnostics_hasher: object
    next_games_count: int
    next_games_chain_sha256: str


class HistoryWriter:
    """Strictly O(1) per-iteration writer for append-only diagnostics and game shards."""

    def __init__(
        self,
        directory: Path,
        *,
        diagnostics_bytes: int,
        diagnostics_hasher,
        games_count: int,
        games_chain_sha256: str,
    ) -> None:
        self.directory = directory
        self.diagnostics_bytes = diagnostics_bytes
        self.diagnostics_hasher = diagnostics_hasher
        self.games_count = games_count
        self.games_chain_sha256 = games_chain_sha256

    @classmethod
    def initialize(cls, directory: Path) -> HistoryWriter:
        directory.mkdir(parents=True, exist_ok=True)
        games_dir = directory / GAMES_DIR
        games_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(directory / DIAGNOSTICS_LOG, b"")
        _fsync_directory(games_dir)
        return cls(
            directory,
            diagnostics_bytes=0,
            diagnostics_hasher=hashlib.sha256(),
            games_count=0,
            games_chain_sha256=EMPTY_SHA256,
        )

    @classmethod
    def reconcile(cls, directory: Path, verified: VerifiedHistory) -> HistoryWriter:
        diagnostics_path = directory / DIAGNOSTICS_LOG
        if verified.diagnostics_file_size > verified.diagnostics_bytes:
            with diagnostics_path.open("r+b") as handle:
                handle.truncate(verified.diagnostics_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_directory(directory)
        if verified.orphan_game_files:
            for orphan in verified.orphan_game_files:
                try:
                    orphan.unlink()
                except FileNotFoundError:
                    pass
            _fsync_directory(directory / GAMES_DIR)
        return cls(
            directory,
            diagnostics_bytes=verified.diagnostics_bytes,
            diagnostics_hasher=hashlib.sha256(verified.diagnostics_sha256_prefix),
            games_count=verified.games_count,
            games_chain_sha256=verified.games_chain_sha256,
        )

    def stage(
        self, ordinal: int, diagnostics: dict, games: Sequence[dict]
    ) -> StagedHistoryCommit:
        """Persist immutable games shard and append diagnostics before checkpoint rename."""
        if ordinal != self.games_count + 1:
            raise ValueError(
                f"expected next history iteration {self.games_count + 1}, got {ordinal}"
            )
        if not games:
            raise ValueError("cannot commit an iteration with no game records")
        last_seed = games[-1]["seed"]
        if not _is_seed_hex(last_seed):
            raise ValueError("invalid boundary game seed")

        games_file = games_shard_name(ordinal)
        games_bytes = encode_games_shard(games)
        games_sha256 = hashlib.sha256(games_bytes).hexdigest()
        atomic_write_bytes(self.directory / GAMES_DIR / games_file, games_bytes)

        line_bytes = encode_diagnostics_entry(
            ordinal, diagnostics, games_file, games_sha256, len(games), last_seed
        )
        diagnostics_path = self.directory / DIAGNOSTICS_LOG
        with diagnostics_path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() != self.diagnostics_bytes:
                raise ValueError(
                    "RL diagnostics log offset diverged before staging iteration"
                )
            handle.write(line_bytes)
            handle.flush()
            os.fsync(handle.fileno())

        next_hasher = self.diagnostics_hasher.copy()
        next_hasher.update(line_bytes)
        next_bytes = self.diagnostics_bytes + len(line_bytes)
        next_chain = advance_games_chain(
            self.games_chain_sha256, ordinal, games_file, games_sha256
        )
        anchor = {
            "diagnostics_file": DIAGNOSTICS_LOG,
            "diagnostics_bytes": next_bytes,
            "diagnostics_sha256": next_hasher.hexdigest(),
            "games_dir": GAMES_DIR,
            "games_count": ordinal,
            "games_chain_sha256": next_chain,
            "last_games_file": games_file,
            "last_games_sha256": games_sha256,
            "last_seed": last_seed,
        }
        return StagedHistoryCommit(
            anchor=anchor,
            next_diagnostics_bytes=next_bytes,
            next_diagnostics_hasher=next_hasher,
            next_games_count=ordinal,
            next_games_chain_sha256=next_chain,
        )

    def mark_committed(self, staged: StagedHistoryCommit) -> None:
        self.diagnostics_bytes = staged.next_diagnostics_bytes
        self.diagnostics_hasher = staged.next_diagnostics_hasher
        self.games_count = staged.next_games_count
        self.games_chain_sha256 = staged.next_games_chain_sha256
