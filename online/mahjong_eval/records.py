"""Shared crash-safe persistence, checkpoint identity, and provenance helpers.

Used by :mod:`mahjong_eval.arena` and :mod:`mahjong_eval.analysis`, plus RL
checkpoint loading. One Arena run directory holds ``state.json``,
``plan.json``, ``games.jsonl``, ``costs.json``, and ``summary.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, TypeVar

from ._terminal import END_REASONS, SEAT_COUNT

STATE_FILENAME = "state.json"
PLAN_FILENAME = "plan.json"
RECORDS_FILENAME = "games.jsonl"
SUMMARY_FILENAME = "summary.json"
COSTS_FILENAME = "costs.json"

STATE_FORMAT = "mahjong-python-eval-run-state"
STATE_FORMAT_VERSION = 1
STATE_INCOMPLETE = "incomplete"
STATE_COMPLETE = "complete"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_STATE_KEYS = frozenset({"format", "format_version", "status"})
_CHECKPOINT_KEYS = frozenset(
    {
        "sha256",
        "size_bytes",
        "role",
        "package_version",
        "checkpoint_format_version",
        "model_format_version",
        "encoding_version",
        "model_config",
        "has_training_state",
        "metrics",
    }
)
_SOURCE_RECORD_KEYS = frozenset(
    {"package", "package_version", "hash", "revision", "dirty"}
)
_SOURCE_HASH_DOMAIN = b"mahjong-bc-python-source-v1\0"

__all__ = [
    "COSTS_FILENAME",
    "END_REASONS",
    "PLAN_FILENAME",
    "RECORDS_FILENAME",
    "RecordError",
    "RunPaths",
    "SEAT_COUNT",
    "STATE_COMPLETE",
    "STATE_FILENAME",
    "STATE_FORMAT",
    "STATE_FORMAT_VERSION",
    "STATE_INCOMPLETE",
    "SUMMARY_FILENAME",
    "collect_python_source",
    "hash_source_directory",
    "load_checkpoint_with_identity",
    "run_paths",
]


class RecordError(ValueError):
    """An invalid plan, terminal record, or inconsistent record set."""


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RecordError(f"{label} must be a JSON object")
    return value


def _require_int(
    value: Any,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RecordError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise RecordError(f"{label} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise RecordError(f"{label} must be at most {maximum}, got {value}")
    return value


def _require_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise RecordError(f"{label} must be a nonempty string")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise RecordError(f"{label} must be 64 lowercase hexadecimal characters")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: frozenset[str], label: str
) -> None:
    actual = set(value)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    details = []
    if missing:
        details.append(f"missing {missing}")
    if extra:
        details.append(f"unknown {extra}")
    raise RecordError(f"{label} has invalid keys: {', '.join(details)}")


def _reject_json_constant(value: str) -> None:
    raise RecordError(f"non-finite JSON number {value!r} is not allowed")


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise RecordError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _loads_json(text: str, label: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_object_pairs,
        )
    except json.JSONDecodeError as exc:
        raise RecordError(
            f"{label} is not valid JSON: {exc.msg} "
            f"(line {exc.lineno} column {exc.colno})"
        ) from exc


def _validate_checkpoint_identity(value: Any) -> Mapping[str, Any]:
    checkpoint = _require_mapping(value, "metadata.checkpoint")
    missing = sorted(_CHECKPOINT_KEYS - set(checkpoint))
    if missing:
        raise RecordError(f"metadata.checkpoint is missing keys: {missing}")
    _require_sha256(checkpoint["sha256"], "metadata.checkpoint.sha256")
    _require_int(
        checkpoint["size_bytes"], "metadata.checkpoint.size_bytes", minimum=1
    )
    _require_str(checkpoint["role"], "metadata.checkpoint.role")
    _require_str(
        checkpoint["package_version"], "metadata.checkpoint.package_version"
    )
    _require_int(
        checkpoint["checkpoint_format_version"],
        "metadata.checkpoint.checkpoint_format_version",
        minimum=1,
    )
    _require_int(
        checkpoint["model_format_version"],
        "metadata.checkpoint.model_format_version",
        minimum=1,
    )
    _require_int(
        checkpoint["encoding_version"],
        "metadata.checkpoint.encoding_version",
        minimum=1,
    )
    model_config = _require_mapping(
        checkpoint["model_config"], "metadata.checkpoint.model_config"
    )
    if "encoding_version" in model_config and (
        model_config["encoding_version"] != checkpoint["encoding_version"]
    ):
        raise RecordError(
            "metadata.checkpoint.model_config encoding_version differs from "
            "the checkpoint encoding_version"
        )
    if not isinstance(checkpoint["has_training_state"], bool):
        raise RecordError("metadata.checkpoint.has_training_state must be a boolean")
    metrics = checkpoint["metrics"]
    if metrics is not None:
        _require_mapping(metrics, "metadata.checkpoint.metrics")
    return checkpoint


def _validate_source_record(value: Any, label: str) -> Mapping[str, Any]:
    source = _require_mapping(value, label)
    missing = sorted(_SOURCE_RECORD_KEYS - set(source))
    if missing:
        raise RecordError(f"{label} is missing keys: {missing}")
    _require_str(source["package"], f"{label}.package")
    version = source["package_version"]
    if version is not None:
        _require_str(version, f"{label}.package_version")
    _require_sha256(source["hash"], f"{label}.hash")
    revision = source["revision"]
    if revision is not None:
        _require_str(revision, f"{label}.revision")
    dirty = source["dirty"]
    if dirty is not None and not isinstance(dirty, bool):
        raise RecordError(f"{label}.dirty must be a boolean or null")
    return source


def load_checkpoint_with_identity(
    path: Path | str,
    *,
    device: Any = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """Load and hash the same bytes even if the path is later replaced."""
    source = Path(path).resolve()
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise RecordError(f"cannot read checkpoint {source}: {exc}") from exc
    return load_checkpoint_bytes_with_identity(data, source, device=device)


def load_checkpoint_bytes_with_identity(
    data: bytes, source: Path, *, device: Any = "cpu"
) -> tuple[Any, dict[str, Any]]:
    """Identify the exact checkpoint bytes used for loading and persistence."""
    from mahjong_bc.checkpoint import load_checkpoint_bytes

    loaded = load_checkpoint_bytes(data, path=source, device=device)
    return loaded, {
        "path": str(source),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "role": loaded.role,
        "package_version": loaded.package_version,
        "checkpoint_format_version": loaded.checkpoint_format_version,
        "model_format_version": loaded.model_config.model_format_version,
        "encoding_version": loaded.encoding_version,
        "model_config": loaded.model_config.to_dict(),
        "has_training_state": loaded.training is not None,
        "metrics": loaded.metrics,
    }


def _git_output(
    directory: Path, arguments: Sequence[str], *, git_executable: str
) -> str | None:
    try:
        completed = subprocess.run(
            [git_executable, "-C", str(directory), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _git_source_identity(
    directory: Path,
    *,
    repository_package: Path,
    git_executable: str,
) -> tuple[str | None, bool | None]:
    root_text = _git_output(
        directory, ["rev-parse", "--show-toplevel"], git_executable=git_executable
    )
    if root_text is None:
        return None, None
    try:
        root = Path(root_text.strip()).resolve()
    except OSError:
        return None, None
    if (root / repository_package).resolve() != directory:
        return None, None
    revision_text = _git_output(
        root, ["rev-parse", "HEAD"], git_executable=git_executable
    )
    status_text = _git_output(
        root, ["status", "--porcelain"], git_executable=git_executable
    )
    revision = None
    if revision_text is not None:
        candidate = revision_text.strip()
        if candidate:
            revision = candidate
    dirty = None if status_text is None else bool(status_text.strip())
    return revision, dirty


def hash_source_directory(directory: Path | str) -> str:
    """Hash the package sources, including the field layout read by v2 models."""

    root = Path(directory)
    contract = root / "_encoding_v2_contract.json"
    files = [contract.name] if contract.is_file() else []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if "__pycache__" not in relative.parts and path.is_file():
            files.append(relative.as_posix())
    files.sort()

    digest = hashlib.sha256()
    digest.update(_SOURCE_HASH_DOMAIN)
    digest.update(len(files).to_bytes(8, "big"))
    for relative in files:
        name = relative.encode("utf-8")
        contents = (root / relative).read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest()


def _package_source_record(
    directory: Path | str,
    *,
    package: str,
    package_version: str | None,
    repository_package: Path,
    git_executable: str,
) -> dict[str, Any]:
    resolved = Path(directory).resolve()
    if not resolved.is_dir():
        raise RecordError(f"Python package directory does not exist: {resolved}")
    try:
        digest = hash_source_directory(resolved)
    except OSError as exc:
        raise RecordError(f"cannot hash Python package {resolved}: {exc}") from exc
    revision, dirty = _git_source_identity(
        resolved,
        repository_package=repository_package,
        git_executable=git_executable,
    )
    return {
        "package": package,
        "package_version": package_version,
        "hash": digest,
        "revision": revision,
        "dirty": dirty,
    }


def _online_package_version() -> str | None:
    try:
        from importlib import metadata

        return metadata.version("mahjong-eval")
    except Exception:
        return None


def collect_python_source(
    *,
    offline_directory: Path | str | None = None,
    online_directory: Path | str | None = None,
    infer_directory: Path | str | None = None,
    offline_package_version: str | None = None,
    online_package_version: str | None = None,
    infer_package_version: str | None = None,
    git_executable: str = "git",
    include_offline: bool = True,
) -> dict[str, Any]:
    """Identify the executing online evaluator and optional policy/inference sources."""

    offline: dict[str, Any] | None = None
    inference: dict[str, Any] | None = None
    if include_offline:
        if offline_directory is None:
            import mahjong_bc

            offline_directory = Path(mahjong_bc.__file__).resolve().parent
            if offline_package_version is None:
                offline_package_version = mahjong_bc.__version__
        offline = _package_source_record(
            offline_directory,
            package="mahjong-bc",
            package_version=offline_package_version,
            repository_package=Path("python") / "mahjong_bc",
            git_executable=git_executable,
        )
        if infer_directory is None:
            import mahjong_infer

            infer_directory = Path(mahjong_infer.__file__).resolve().parent
            if infer_package_version is None:
                infer_package_version = mahjong_infer.__version__
        inference = _package_source_record(
            infer_directory,
            package="mahjong-infer",
            package_version=infer_package_version,
            repository_package=Path("infer") / "mahjong_infer",
            git_executable=git_executable,
        )

    explicit_online_directory = online_directory is not None
    if online_directory is None:
        online_directory = Path(__file__).resolve().parent
    if online_package_version is None and not explicit_online_directory:
        online_package_version = _online_package_version()
    online = _package_source_record(
        online_directory,
        package="mahjong-eval",
        package_version=online_package_version,
        repository_package=Path("online") / "mahjong_eval",
        git_executable=git_executable,
    )
    return {
        "online_evaluator": online,
        "offline_policy": offline,
        "inference": inference,
    }


@contextmanager
def _atomic_text_writer(destination: Path) -> Iterator[TextIO]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, destination)
    except BaseException:
        with suppress(OSError):
            os.unlink(handle.name)
        raise


def _atomic_write_json(path: Path | str, value: Any) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with _atomic_text_writer(Path(path)) as handle:
        handle.write(payload)


def run_paths(directory: Path | str) -> "RunPaths":
    """Return the artifact paths inside one run directory."""

    root = Path(directory)
    return RunPaths(
        directory=root,
        plan=root / PLAN_FILENAME,
        records=root / RECORDS_FILENAME,
        summary=root / SUMMARY_FILENAME,
    )


@dataclass(frozen=True)
class RunPaths:
    directory: Path
    plan: Path
    records: Path
    summary: Path

    @property
    def state(self) -> Path:
        return self.directory / STATE_FILENAME

    @property
    def costs(self) -> Path:
        return self.directory / COSTS_FILENAME

    @property
    def artifacts(self) -> tuple[Path, ...]:
        return self.state, self.plan, self.records, self.costs, self.summary


def _state_document(status: str) -> dict[str, Any]:
    return {
        "format": STATE_FORMAT,
        "format_version": STATE_FORMAT_VERSION,
        "status": status,
    }


def _write_run_state(path: Path | str, status: str) -> None:
    try:
        _atomic_write_json(path, _state_document(status))
    except (OSError, TypeError, ValueError) as exc:
        raise RecordError(f"failed to write run state {path}: {exc}") from exc


def _read_run_state(path: Path | str) -> str:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise RecordError(f"cannot read run state {source}: {exc}") from exc
    state = _require_mapping(_loads_json(text, f"run state {source}"), "run state")
    _require_exact_keys(state, _STATE_KEYS, "run state")
    if state["format"] != STATE_FORMAT:
        raise RecordError(
            f"unsupported run state format {state['format']!r}; "
            f"expected {STATE_FORMAT!r}"
        )
    format_version = _require_int(
        state["format_version"], "run state format_version", minimum=1
    )
    if format_version != STATE_FORMAT_VERSION:
        raise RecordError(
            f"unsupported run state format version {format_version!r}; "
            f"expected {STATE_FORMAT_VERSION}"
        )
    status = _require_str(state["status"], "run state status")
    if status not in (STATE_INCOMPLETE, STATE_COMPLETE):
        raise RecordError(f"unsupported run state status {status!r}")
    return status


def _require_complete_run_state(path: Path | str) -> None:
    source = Path(path)
    try:
        status = _read_run_state(source)
    except RecordError as exc:
        raise RecordError(
            f"run is incomplete: cannot verify run state {source}: {exc}"
        ) from exc
    if status != STATE_COMPLETE:
        raise RecordError(
            f"run is incomplete (state {status!r}); refusing to publish a summary"
        )


def _write_plan_document(path: Path | str, document: Mapping[str, Any]) -> None:
    try:
        _atomic_write_json(path, document)
    except (OSError, TypeError, ValueError) as exc:
        raise RecordError(f"failed to write plan {path}: {exc}") from exc


def _append_line(handle: Any, line: str) -> None:
    handle.write(line)
    handle.flush()
    os.fsync(handle.fileno())


def _open_records_file(path: Path) -> Any:
    return path.open("x", encoding="utf-8", newline="\n")


def _prepare_run_directory(
    directory: Path | str, document: Mapping[str, Any]
) -> tuple[RunPaths, TextIO]:
    """Create a fresh run directory, publish incomplete state + plan, open JSONL."""

    paths = run_paths(directory)
    try:
        paths.directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RecordError(
            f"cannot create run directory {paths.directory}: {exc}"
        ) from exc
    existing = [
        path.name
        for path in paths.artifacts
        if path.exists() or path.is_symlink()
    ]
    if existing:
        raise RecordError(
            f"run directory {paths.directory} already contains {existing}; "
            "choose a fresh directory"
        )
    _write_run_state(paths.state, STATE_INCOMPLETE)
    _write_plan_document(paths.plan, document)
    try:
        handle = _open_records_file(paths.records)
    except OSError as exc:
        raise RecordError(f"failed to open {paths.records}: {exc}") from exc
    return paths, handle


_Record = TypeVar("_Record")


def _read_jsonl_records(
    path: Path | str, parse_record: Callable[[Any], _Record]
) -> list[_Record]:
    source = Path(path)
    parsed = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    parsed.append(
                        parse_record(_loads_json(line, f"records line {line_number}"))
                    )
                except RecordError as exc:
                    raise RecordError(f"{source}: line {line_number}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise RecordError(f"cannot read records {source}: {exc}") from exc
    return parsed


def _finish_counts(records: Sequence[Any]) -> dict[str, int]:
    counts = {reason: 0 for reason in END_REASONS}
    for record in records:
        counts[record.end_reason] += 1
    return counts


def _decision_counts(records: Sequence[Any]) -> dict[str, Any]:
    values = [record.decisions for record in records]
    return {
        "total": sum(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def _sample_sd(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def _read_plan_json(path: Path | str) -> Any:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise RecordError(f"cannot read plan {source}: {exc}") from exc
    return _loads_json(text, f"plan {source}")
