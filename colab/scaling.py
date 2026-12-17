"""Run PPO with periodic publication or evaluate its published milestones (see colab/README.md)."""

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from itertools import count, islice
from pathlib import Path

CONTENT = Path("/content")
COMMIT = "rl_last.pt"
DIAGNOSTICS = "diagnostics.jsonl"
GAMES = "games"
RECOVERY = "recovery.tar"
SNAPSHOT = re.compile(r"p(\d+)-([0-9a-f]{64})\.pt")


def settings() -> tuple[str, Path, Path | None]:
    exp_id = os.environ.get("MAHJONG_EXP_ID", "rl-scaling-seed7").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", exp_id) or exp_id in {".", ".."}:
        raise ValueError(f"invalid MAHJONG_EXP_ID: {exp_id!r}")
    mount = CONTENT / "drive/MyDrive"
    drive = None
    if os.environ.get("MAHJONG_REQUIRE_DRIVE", "1") != "0":
        if not mount.is_dir():
            raise ValueError("mount Google Drive first, or set MAHJONG_REQUIRE_DRIVE=0 for local-only use")
        drive = Path(os.environ.get("MAHJONG_DRIVE_DIR", mount / "mahjong-colab")) / "scaling" / exp_id
        if (drive / COMMIT).exists():
            raise ValueError(f"legacy scaling layout in {drive}; use the historical script and pinned runtime")
    return exp_id, CONTENT / "runs" / exp_id, drive


def number(name, default, minimum=0, *, parse=int):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = parse(raw)
    if value < minimum or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return value


def document(data) -> str:
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


def copy_file(source: Path, target: Path, *, sha256: str | None = None) -> None:
    if sha256 is None:
        shutil.copyfile(source, target)
        return
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        kind = "games shard" if source.parent.name == GAMES else "frozen opponent"
        raise ValueError(f"RL {kind} integrity check failed: {source}")
    target.write_bytes(data)


def atomic_copy(source: Path, target: Path, *, sha256: str | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        copy_file(source, staged, sha256=sha256)
        staged.replace(target)


def atomic_text(target: Path, data: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.write_text(data, encoding="utf-8")
        staged.replace(target)


def cli(module: str, *args, output=subprocess.DEVNULL):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    if output != subprocess.PIPE:
        print(f"$ {module} {args[0]}", flush=True)
    return subprocess.run(
        cmd, cwd=CONTENT, check=True, stdout=output, text=True, encoding="utf-8",
        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
    ).stdout


def require_v2(state: dict) -> None:
    # Original Schema v1 status reports omitted the version.
    version = state.get("schema_version", 1)
    if version != 2:
        raise ValueError(
            f"unsupported RL recovery Schema v{version}; leave the run intact and use "
            "the historical colab/scaling.py and its pinned runtime"
        )


def status(run: Path) -> dict:
    state = json.loads(cli("mahjong_rl", "status", "--run-dir", run, output=subprocess.PIPE))
    require_v2(state)
    return state


def committed_diagnostics(run: Path, state: dict) -> bytes:
    from mahjong_rl._history_format import history_anchor

    end = history_anchor(state)["diagnostics_bytes"]
    with (run / DIAGNOSTICS).open("rb") as handle:
        return handle.read(min(end, os.fstat(handle.fileno()).st_size))


def diagnostics_entries(data: bytes, state: dict) -> list[dict]:
    from mahjong_rl._history_format import verify_diagnostics

    return verify_diagnostics(data, state)


def game_shard(ordinal: int) -> str:
    return f"iter-{ordinal:06d}.jsonl.gz"


def frozen_snapshots(state: dict):
    # Fixed opponents are recovery dependencies, not learner milestones.
    for index, entry in enumerate(state.get("frozen_opponents", ())):
        digest = entry["sha256"]
        if entry["index"] != index or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid frozen opponent identity")
        yield f"f{index}-{digest}.pt", digest


def snapshot_index(run: Path, state: dict, published=()) -> dict[int, Path]:
    interval = state["config"]["publication_interval"]
    last = state["progress"]["ppo"] // interval
    directory = run / "snapshots"
    names = {}
    for name in published:
        names[int(SNAPSHOT.fullmatch(name)[1])] = name
    for entry in state["pool"]:
        index = entry["publication_index"]
        name = f"p{index}-{entry['sha256']}.pt"
        if index in names and names[index] != name:
            raise ValueError(f"local and Drive histories disagree at PPO {index * interval}")
        names[index] = name

    unknown = set(range(last + 1)) - names.keys()
    candidates = {}
    if unknown:
        for path in directory.glob("p*-*.pt"):
            match = SNAPSHOT.fullmatch(path.name)
            if match and (index := int(match[1])) in unknown:
                if index in candidates:
                    raise ValueError(f"ambiguous historical snapshots at PPO {index * interval} in {directory}")
                candidates[index] = path.name
    names.update(candidates)
    snapshots = {}
    for index in range(last + 1):
        if index not in names or not (path := directory / names[index]).is_file():
            raise ValueError(f"missing committed snapshot at PPO {index * interval} in {directory}")
        snapshots[index * interval] = path
    return snapshots


def read_timing(run: Path) -> list[dict]:
    path = run / "timing.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def write_timing(run: Path, timing: list[dict]) -> None:
    atomic_text(run / "timing.jsonl", "".join(json.dumps(row) + "\n" for row in timing))


def apply_publication_time(drive: Path, report: dict) -> None:
    # The archive cannot contain the duration of its own atomic replacement.
    # A stale or unreadable receipt must never prevent recovery.
    if not report["timing"]:
        return
    last = report["timing"][-1]
    if last.get("publication_seconds", 0) is not None:
        return
    try:
        saved = json.loads((drive / "publication.json").read_text(encoding="utf-8"))
        seconds = saved["seconds"]
        if (saved["run_id"] == report["status"]["run_id"]
                and saved["utc_start"] == last["utc_start"]
                and saved["version"] == last["to_version"]
                and math.isfinite(seconds) and seconds >= 0):
            last["publication_seconds"] = seconds
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return


def read_recovery(
    drive: Path, restore_to: Path | None = None, *, include_diagnostics: bool = False
) -> dict:
    with tarfile.open(drive / RECOVERY, "r:") as archive:
        with archive.extractfile("report.json") as stream:
            report = json.load(stream)
        state = report["status"]
        require_v2(state)
        apply_publication_time(drive, report)
        if restore_to is None and not include_diagnostics:
            return report

        try:
            stream = archive.extractfile(DIAGNOSTICS)
        except KeyError as exc:
            raise ValueError(f"missing {DIAGNOSTICS} in {drive / RECOVERY}") from exc
        with stream:
            data = stream.read()
        entries = diagnostics_entries(data, state)
        if restore_to is not None:
            (restore_to / DIAGNOSTICS).write_bytes(data)
            (restore_to / GAMES).mkdir()
            for ordinal, entry in enumerate(entries, 1):
                name = game_shard(ordinal)
                copy_file(
                    drive / GAMES / name, restore_to / GAMES / name,
                    sha256=entry["games_sha256"],
                )

        if restore_to is not None:
            with archive.extractfile(COMMIT) as stream, (restore_to / COMMIT).open("wb") as target:
                shutil.copyfileobj(stream, target)
        if include_diagnostics:
            report["iterations"] = [{"diagnostics": entry["diagnostics"]} for entry in entries]
    return report


def restore_run(run: Path, drive: Path) -> dict:
    if run.exists() and any(run.iterdir()):
        raise ValueError(f"move {run} aside before restoring; it has files but no {COMMIT}")
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        report = read_recovery(drive, staged)
        (staged / "snapshots").mkdir()
        for name in report["snapshots"]:
            if not SNAPSHOT.fullmatch(name):
                raise ValueError(f"invalid published snapshot name: {name!r}")
            shutil.copyfile(drive / "snapshots" / name, staged / "snapshots" / name)
        for name, digest in frozen_snapshots(report["status"]):
            copy_file(drive / "snapshots" / name, staged / "snapshots" / name, sha256=digest)
        write_timing(staged, report["timing"])
        if run.is_dir():
            run.rmdir()
        staged.replace(run)
    print(f"Restored {run} from {drive / RECOVERY}", flush=True)
    return report


def publish_run(run: Path, drive: Path, state: dict, timing: list[dict], previous: dict | None) -> dict:
    require_v2(state)
    if previous is not None:
        require_v2(previous["status"])
    from mahjong_rl._history_format import history_anchor, verify_boundary

    diagnostics = committed_diagnostics(run, state)
    entries = diagnostics_entries(diagnostics, state)
    published_version = 0
    if previous is not None:
        saved = previous["status"]
        # The verified local chain makes its matching saved boundary a prefix proof.
        anchor = history_anchor(saved)
        if anchor != state["history"]:
            try:
                line = diagnostics[anchor["last_diagnostics_offset"]:anchor["diagnostics_bytes"]]
                verify_boundary(line, saved, anchor)
            except ValueError as exc:
                raise ValueError(f"local and Drive diagnostics histories disagree: {run} and {drive}") from exc
        published_version = saved["progress"]["version"]
    for ordinal, entry in enumerate(entries, 1):
        name = game_shard(ordinal)
        target = drive / GAMES / name
        if ordinal > published_version or not target.is_file():
            atomic_copy(run / GAMES / name, target, sha256=entry["games_sha256"])

    snapshots = snapshot_index(run, state, previous["snapshots"] if previous else ())
    for source in snapshots.values():
        target = drive / "snapshots" / source.name
        if not target.is_file():
            atomic_copy(source, target)
    for name, digest in frozen_snapshots(state):
        target = drive / "snapshots" / name
        if not target.is_file():
            atomic_copy(run / "snapshots" / name, target, sha256=digest)
    report = {"status": state, "timing": timing, "snapshots": [p.name for p in snapshots.values()]}
    # Only the archive publishes a new recovery point; loose files are not authoritative.
    with tempfile.TemporaryDirectory(dir=drive) as temp:
        staged = Path(temp) / RECOVERY
        with tarfile.open(staged, "w:") as archive:
            for name, data in (
                ("report.json", document(report).encode("utf-8")),
                (DIAGNOSTICS, diagnostics),
            ):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
            archive.add(run / COMMIT, arcname=COMMIT)
        staged.replace(drive / RECOVERY)
    return report


def coordinate_run(run: Path, drive: Path | None) -> tuple[dict | None, dict | None]:
    local = (run / COMMIT).is_file()
    if drive is None:
        return (status(run) if local else None), None

    saved_runtime = drive / "runtime.tar.gz"
    published = (drive / RECOVERY).is_file()
    if not local and not published:
        return None, None
    if not saved_runtime.is_file():
        raise ValueError(f"missing pinned runtime at {saved_runtime}; use the original run location")
    if not local and published:
        previous = restore_run(run, drive)
        return previous["status"], previous
    state = status(run) if local else None
    previous = read_recovery(drive) if published else None
    if previous is not None:
        saved = previous["status"]
        if saved["run_id"] != state["run_id"]:
            raise ValueError(f"different RL runs share {run} and {drive}; move the local directory aside")
        if (saved["progress"]["version"] > state["progress"]["version"]
                or saved["config"]["ppo_iterations"] > state["config"]["ppo_iterations"]):
            raise ValueError(f"Drive recovery is ahead of {run}; move the stale local directory aside")
        if saved["progress"]["version"] == state["progress"]["version"] and (
            saved["pool"] != state["pool"]
            or saved["history"] != state["history"]
        ):
            raise ValueError(f"different RL histories share {run} and {drive}; move the local directory aside")
    return state, previous


def eval_device() -> str:
    if explicit := os.environ.get("MAHJONG_EVAL_DEVICE", "").strip():
        return explicit
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def initial_args(temp: Path, budget: int | None) -> list:
    path = os.environ.get("MAHJONG_RL_CONFIG_JSON")
    if not path:
        raise ValueError("new runs require MAHJONG_RL_CONFIG_JSON pointing to a TrainConfig JSON file")
    config = Path(path).resolve(strict=True)
    if budget is not None:
        values = json.loads(config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"{path} must contain a JSON object")
        config = temp / "config.json"
        config.write_text(document({**values, "ppo_iterations": budget}), encoding="utf-8")
    args = ["train", "--config", config]
    if model := os.environ.get("MAHJONG_MODEL_CONFIG_JSON"):
        if os.environ.get("MAHJONG_BC_CHECKPOINT"):
            raise ValueError("choose MAHJONG_BC_CHECKPOINT or MAHJONG_MODEL_CONFIG_JSON, not both")
        return [*args, "--model-config", model]
    return [*args, "--checkpoint", os.environ.get("MAHJONG_BC_CHECKPOINT", CONTENT / "checkpoints/bc.pt")]


def train(run: Path, drive: Path | None) -> None:
    chunk_size = number("MAHJONG_RL_CHUNK_ITERS", 16, 1)
    max_chunks = number("MAHJONG_RL_MAX_CHUNKS", 0)
    max_minutes = number("MAHJONG_RL_MAX_MINUTES", 0, parse=float)
    budget = number("MAHJONG_RL_PPO_ITERS", None, 1)
    profile = os.environ.get("MAHJONG_RL_PROFILE") == "1"
    started = time.monotonic()
    utc_start = datetime.now(timezone.utc).isoformat()
    state, previous = coordinate_run(run, drive)
    timing = read_timing(run)
    if drive is not None and state is not None and (
        previous is None or any(state[key] != previous["status"][key] for key in ("progress", "config"))
    ):
        # Retry after interruption or a failed copy, even at the budget limit.
        previous = publish_run(run, drive, state, timing, previous)

    with tempfile.TemporaryDirectory() as temp:
        if state is None:
            if run.exists() and any(run.iterdir()):
                raise ValueError(f"move {run} aside before starting; it has files but no {COMMIT}")
            args = initial_args(Path(temp), budget)
            if drive is not None:
                runtime = CONTENT / ".mahjong-runtime.tar.gz"
                if not runtime.is_file():
                    raise ValueError("run colab/bootstrap.py before starting a Drive-backed experiment")
                atomic_copy(runtime, drive / "runtime.tar.gz")
            before = 0
        else:
            warmup = state["config"]["warmup_iterations"]
            ppo = state["config"]["ppo_iterations"]
            before = state["progress"]["version"]
            if before == warmup + max(ppo, budget or ppo):
                print(f"Reached the requested budget ({ppo} PPO iterations)", flush=True)
                return
            args = ["resume"]
            if budget is not None and budget > ppo:
                args.extend(["--ppo-iterations", budget])
        args.extend(["--run-dir", run])
        profile_out = None
        profile_window = range(0)
        if profile:
            profile_skip = number("MAHJONG_RL_PROFILE_SKIP", 1)
            profile_count = number("MAHJONG_RL_PROFILE_ITERS", 3, 1)
            profile_window = range(profile_skip + 1, profile_skip + profile_count + 1)
            profiles = CONTENT / "profiles"
            profiles.mkdir(exist_ok=True)
            profile_out = Path(tempfile.mkdtemp(prefix=f"{run.name}-", dir=profiles))
            args.extend([
                "--profile-out", profile_out / "profile",
                "--profile-skip", profile_skip,
                "--profile-iterations", profile_count,
            ])

        from mahjong_rl import cli as rl_cli

        chunk = 0
        tick = started

        def publish(state: dict, seconds: float) -> bool:
            nonlocal previous, chunk, tick, utc_start, profile_out
            now = time.monotonic()
            version = state["progress"]["version"]
            config = state["config"]
            completed = version - before
            final = version == config["warmup_iterations"] + config["ppo_iterations"]
            row = {
                "utc_start": utc_start, "from_version": version - 1, "to_version": version,
                "elapsed_seconds": now - tick, "iteration_seconds": seconds,
                "profiled": completed in profile_window,
                "publication_seconds": 0.0,
            }
            if completed == 1:
                row["startup_and_overhead_seconds"] = now - tick - seconds
            timing.append(row)
            if completed % chunk_size and not final:
                tick = now
                utc_start = datetime.now(timezone.utc).isoformat()
                return False

            chunk += 1
            if drive is not None:
                row["publication_seconds"] = None
                write_timing(run, timing)
                previous = publish_run(run, drive, state, timing, previous)
                row["publication_seconds"] = time.monotonic() - now
                try:
                    atomic_text(drive / "publication.json", document({
                        "run_id": state["run_id"], "utc_start": row["utc_start"],
                        "version": version, "seconds": row["publication_seconds"],
                    }))
                except OSError as exc:
                    # Recovery is already published. Only its timing is incomplete.
                    print(f"Could not save publication time: {exc}", file=sys.stderr)
            write_timing(run, timing)
            print(f"Chunk {chunk}: PPO {state['progress']['ppo']}/{config['ppo_iterations']}; "
                  f"publication {row['publication_seconds']:.2f}s", flush=True)
            tick = now + row["publication_seconds"]
            utc_start = datetime.now(timezone.utc).isoformat()
            stop = bool((max_chunks and chunk >= max_chunks)
                        or (max_minutes and time.monotonic() - started >= 60 * max_minutes))
            if drive is not None and profile_out is not None:
                # Publish once, even when the profile spans multiple chunks.
                if completed >= profile_window.stop - 1 or stop or final:
                    publish_directory(profile_out, drive / "profiles" / profile_out.name)
                    profile_out = None
            return stop

        if rl_cli.main(list(map(str, args)), post_commit=publish):
            raise RuntimeError(f"training failed; check the local commit at {run}")


def gpu_hours(ppo: int, warmup: int, timing: list[dict]) -> float | None:
    if ppo == 0:
        return 0.0
    target = warmup + ppo
    seconds, covered = 0.0, 0
    for row in timing:
        start, end = row["from_version"], row["to_version"]
        if start != covered or end <= start:
            break
        covered = min(end, target)
        publication = row.get("publication_seconds", 0.0)
        if publication is None:
            return None
        seconds += publication
        seconds += row["elapsed_seconds"] * (covered - start) / (end - start)
        if covered == target:
            return seconds / 3600
    return None


def selection(available: set[int]) -> tuple[list[int], list[tuple[int, int]]]:
    spec = os.environ.get("MAHJONG_EVAL_MILESTONES", "auto").strip().lower()
    if spec == "auto":
        step = number("MAHJONG_EVAL_STEP", 32, 1)
        milestones = {ppo for ppo in available if ppo % step == 0} | {max(available)}
    else:
        milestones = {0, *(int(token) for token in spec.split(","))}
    ordered = sorted(milestones)

    spec = os.environ.get("MAHJONG_EVAL_ARENA_PAIRS", "auto").strip().lower()
    pairs = []
    if spec == "auto":
        latest = ordered[-1]
        pairs = list(dict.fromkeys(
            (latest, other) for other in (0, *ordered[-2:-1], 128)
            if latest != other and other in milestones
        ))
    elif spec != "none":
        for item in spec.split(","):
            left, right = map(int, item.split(":"))
            if left == right:
                raise ValueError(f"Arena needs distinct milestones: {item}")
            pairs.append((left, right))
        pairs = list(dict.fromkeys(pairs))

    missing = (milestones | {p for pair in pairs for p in pair}) - available
    if missing:
        raise ValueError(f"no committed snapshot for PPO iterations {sorted(missing)}")
    return ordered, pairs


def eval_seeds(split: str) -> list[int]:
    import mahjong_eval
    from mahjong_eval.arena import ArenaError, parse_seeds_file

    if path := os.environ.get("MAHJONG_EVAL_SEEDS_FILE"):
        try:
            return parse_seeds_file(Path(path))
        except ArenaError as error:
            raise ValueError(str(error)) from error
    total = number("MAHJONG_EVAL_SEEDS", 512, 1)
    start = number("MAHJONG_EVAL_SEED_START", 0)
    return list(islice((seed for seed in count(start) if mahjong_eval.seed_split(seed) == split), total))


def eval_identity(device_name: str) -> dict:
    import mahjong_eval
    import numpy as np
    import torch
    from mahjong_eval.records import collect_python_source

    return {
        "native": mahjong_eval.compiled_source(),
        "python_source": collect_python_source(),
        "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device_name) if device_name.startswith("cuda") else None,
    }


def key(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def publish_directory(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "run"
        shutil.copytree(source, staged)
        staged.replace(target)


def eval_job(kind, models, options, local, remote, staging) -> Path:
    job = "-".join(models) + "-" + key([path.name for path in models.values()])
    out = local / kind / job
    saved = remote / kind / job if remote is not None else None
    if not out.is_dir():
        if saved is not None and saved.is_dir():
            publish_directory(saved, out)
        else:
            checkpoints = {}
            for label, path in models.items():
                staged = staging / path.name
                if not staged.is_file():
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != SNAPSHOT.fullmatch(path.name)[2]:
                        raise ValueError(f"snapshot checksum mismatch: {path}")
                    staged.write_bytes(data)
                checkpoints[label] = staged
            args = ["--matchup", "2v2"]
            for label, path in checkpoints.items():
                args.extend(["--policy", f"{label}=checkpoint:{path}"])
            if kind == "vs-teacher":
                args.extend(["--policy", "teacher=native_teacher"])
            out.parent.mkdir(parents=True, exist_ok=True)
            # Evaluator output is reusable only once its whole directory has been published.
            with tempfile.TemporaryDirectory(dir=out.parent) as temp:
                work = Path(temp) / "run"
                cli("mahjong_eval", "arena", *args, *options, "--out", work)
                work.replace(out)
    if saved is not None and not saved.is_dir():
        publish_directory(out, saved)
    return out


def evaluate(exp_id: str, run: Path, drive: Path | None) -> None:
    if drive is not None:
        if not (drive / RECOVERY).is_file():
            raise ValueError(f"no published recovery at {drive / RECOVERY}")
        report = read_recovery(drive, include_diagnostics=True)
        state, timing, iterations = report["status"], report["timing"], report["iterations"]
        interval = state["config"]["publication_interval"]
        snapshots = {
            int(SNAPSHOT.fullmatch(name)[1]) * interval: drive / "snapshots" / name
            for name in report["snapshots"]
        }
    else:
        state, timing = status(run), read_timing(run)
        iterations = diagnostics_entries(committed_diagnostics(run, state), state)
        snapshots = snapshot_index(run, state)
    milestones, pairs = selection(set(snapshots))
    split = os.environ.get("MAHJONG_EVAL_SPLIT", "validation").strip()
    if split not in {"validation", "test"}:
        raise ValueError("MAHJONG_EVAL_SPLIT must be validation or test")
    seeds = eval_seeds(split)
    device_name = eval_device()
    options = [
        "--split", split, "--seeds", ",".join(map(str, seeds)), "--device", device_name,
        "--batch-size", str(number("MAHJONG_EVAL_BATCH_SIZE", 64, 1)),
        "--concurrent-games", str(number("MAHJONG_EVAL_CONCURRENT_GAMES", 64, 1)),
    ]
    cache_bytes = number("MAHJONG_EVAL_TEACHER_CACHE_BYTES", None)
    compare_options = options if cache_bytes is None else [*options, "--teacher-cache-bytes", str(cache_bytes)]
    scope = f"{split}-{len(seeds)}-" + key([state["run_id"], compare_options, eval_identity(device_name)])
    local = CONTENT / "eval" / exp_id / scope
    remote = drive / "eval" / scope if drive is not None else None
    local.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=local) as temp:
        staging = Path(temp)
        comparisons = {
            ppo: eval_job("vs-teacher", {f"p{ppo}": snapshots[ppo]}, compare_options, local, remote, staging)
            for ppo in milestones
        }
        gains = {}
        comparability = None
        if len(comparisons) > 1:
            args = ["--baseline", f"p0={comparisons[0]}"]
            for ppo, path in comparisons.items():
                if ppo != 0:
                    args.extend(["--run", f"p{ppo}={path}"])
            analysis = staging / "analysis.json"
            cli("mahjong_eval", "analyze", *args, "--out", analysis)
            paired = json.loads(analysis.read_text(encoding="utf-8"))
            gains = paired["series"]
            comparability = paired["comparability"]

        arenas = []
        for left, right in pairs:
            out = eval_job("arena", {f"p{p}": snapshots[p] for p in (left, right)}, options, local, remote, staging)
            pair = json.loads((out / "summary.json").read_text(encoding="utf-8"))["pairwise"][0]
            arenas.append({"policy_a": pair["policy_a"], "policy_b": pair["policy_b"], **pair["head_to_head"]})

        warmup = state["config"]["warmup_iterations"]
        cuda_training = state["config"]["device"].startswith("cuda")
        rows = []
        for ppo, path in comparisons.items():
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            policy_summary = summary["policies"][f"p{ppo}"]
            gain = gains[f"p{ppo}"]["gain_vs_baseline"] if ppo else {"mean": 0.0}
            hours = gpu_hours(ppo, warmup, timing) if cuda_training else None
            diag = iterations[warmup + ppo - 1]["diagnostics"] if ppo else {}
            rows.append({
                "ppo_iteration": ppo, "checkpoint": snapshots[ppo].name, "gpu_hours": hours,
                "vs_teacher_mean": policy_summary["deal_mean"], "vs_teacher_se": policy_summary["deal_se"],
                "gain_vs_p0": gain["mean"], "gain_vs_p0_se": gain.get("deal_se"),
                "gain_vs_p0_ci95_low": gain.get("deal_ci95_low"), "gain_vs_p0_ci95_high": gain.get("deal_ci95_high"),
                "gain_per_gpu_hour": gain["mean"] / hours if hours else None,
                **{field: diag.get(field) for field in (
                    "explained_variance", "reference_kl", "entropy", "clipping_fraction",
                    "approx_old_new_kl", "actor_loss", "critic_loss",
                    "actor_lr", "critic_lr", "entropy_coef",
                )},
            })

        data = {
            "exp_id": exp_id, "run_id": state["run_id"], "split": split, "seeds": seeds,
            "device": device_name, "progress": state["progress"], "config": state["config"],
            "milestones": rows, "arena": arenas, "comparability": comparability,
        }
        (staging / "scaling_summary.json").write_text(document(data), encoding="utf-8")
        with (staging / "scaling_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for name in ("scaling_summary.json", "scaling_summary.csv"):
            if remote is not None:
                atomic_copy(staging / name, remote / name)
            (staging / name).replace(local / name)
    print(f"Saved scaling report to {remote or local}", flush=True)


def main() -> None:
    action = os.environ.get("MAHJONG_SCALING_ACTION", "train")
    exp_id, run, drive = settings()
    if action == "train":
        train(run, drive)
    elif action == "eval":
        evaluate(exp_id, run, drive)
    else:
        raise ValueError("MAHJONG_SCALING_ACTION must be train or eval")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        raise SystemExit(f"scaling: {error}") from None
