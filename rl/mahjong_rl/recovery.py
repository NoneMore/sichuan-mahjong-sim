"""Versioned iteration commits and immutable v3 history artifacts."""

from __future__ import annotations

import hashlib
import io
import os
import random
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import mahjong_bc
import mahjong_eval
import torch
from mahjong_bc._source import hash_source_directory
from mahjong_bc.checkpoint import atomic_torch_save, atomic_write_bytes, build_payload
from mahjong_bc.config import ModelConfig, collect_dependency_versions
from mahjong_bc.constants import (
    CANDIDATE_WIDTH,
    CHECKPOINT_FORMAT_VERSION,
    ENCODING_VERSION,
    ROLE_BEST,
    ROLE_POLICY,
    SPLIT_ALGORITHM,
    STATE_WIDTH,
)
from mahjong_bc.policy import CandidatePolicy
from mahjong_eval.records import load_checkpoint_with_identity
from torch import nn

from .config import U64_MAX, TrainConfig, allocate_games, integer
from .history import (
    read_committed_entries,
    read_iteration_games,
    validate_history_anchor,
)
from .model import Critic, frozen, make_optimizer
from .planning import MIXED_MODES, PAIRS, Snapshot
from .training import finite_state

COMMIT_NAME = "rl_last.pt"
SNAPSHOT_DIR = "snapshots"
KIND = "mahjong-rl-recovery"
LEGACY_SCHEMA_VERSION = 1
SCHEMA_VERSION = 2

COMMIT_FIELDS = {
    "kind",
    "schema_version",
    "run_id",
    "config",
    "initial_checkpoint",
    "compatibility",
    "seed_split",
    "progress",
    "pool",
    "last_diagnostics",
    "history",
    "budget_extensions",
    "rng",
    "models",
    "optimizers",
}
COMMIT_FIELDS_V1 = {
    "kind",
    "schema_version",
    "run_id",
    "config",
    "initial_checkpoint",
    "compatibility",
    "seed_split",
    "progress",
    "pool",
    "iterations",
    "budget_extensions",
    "rng",
    "models",
    "optimizers",
}
INITIAL_FIELDS = {
    "path",
    "sha256",
    "size_bytes",
    "role",
    "package_version",
    "checkpoint_format_version",
    "model_format_version",
    "encoding_version",
    "model_config",
}


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def require_keys(value: object, keys: set[str], label: str) -> None:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"invalid {label} fields in RL recovery state")


def compatibility(config: TrainConfig) -> dict:
    """Compatibility uses imported content, with runtime settings checked separately."""
    package_dirs = {
        "rl": Path(__file__).resolve().parent,
        "bc": Path(mahjong_bc.__file__).resolve().parent,
        "eval": Path(mahjong_eval.__file__).resolve().parent,
    }
    sources = {}
    for name, directory in package_dirs.items():
        if not (directory / "__init__.py").is_file():
            raise ValueError(f"imported {name} source is unavailable at {directory}")
        sources[name] = hash_source_directory(directory)

    native = mahjong_eval.compiled_source()
    extension = native["extension"]
    if (
        native["encoding_version"] != ENCODING_VERSION
        or extension["source_complete"] is not True
        or not is_sha256(extension["source_sha256"])
        or not extension["source_identity"]
        or not extension["source_scope"]
        or mahjong_eval.STATE_WIDTH != STATE_WIDTH
        or mahjong_eval.CANDIDATE_WIDTH != CANDIDATE_WIDTH
    ):
        raise ValueError("native build requires a complete Encoding v1 source identity")
    sources["native"] = {
        "format": native["format"],
        "scheme": extension["source_identity"],
        "scope": extension["source_scope"],
        "sha256": extension["source_sha256"],
    }

    device = torch.device(config.device)
    runtime = {
        "device": str(device),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "deterministic_fill": torch.utils.deterministic.fill_uninitialized_memory,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "default_dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "mkldnn_deterministic": torch.backends.mkldnn.deterministic,
        "native_build": {
            name: extension[name]
            for name in (
                "package_version",
                "rustc_version",
                "profile",
                "opt_level",
                "target",
                "debug_assertions",
            )
        },
    }
    if device.type == "cuda":
        runtime["cuda"] = {
            "device_name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_benchmark_limit": torch.backends.cudnn.benchmark_limit,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "matmul_fp16_reduced_precision": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            "matmul_bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        }
    dependencies = {
        **collect_dependency_versions().to_dict(),
        **{
            name: version(name) for name in ("mahjong-rl", "mahjong-bc", "mahjong-eval")
        },
    }
    return {"source": sources, "dependencies": dependencies, "runtime": runtime}


@dataclass
class Streams:
    plan: random.Random
    sample: torch.Generator
    shuffle: torch.Generator

    @classmethod
    def create(cls, config: TrainConfig) -> Streams:
        return cls(
            random.Random(config.run_seed),
            torch.Generator(device=config.device).manual_seed(config.run_seed),
            torch.Generator(device="cpu").manual_seed(
                config.run_seed ^ 0x9E3779B97F4A7C15
            ),
        )

    def state(self) -> dict:
        return {
            "plan": self.plan.getstate(),
            "sample": self.sample.get_state(),
            "shuffle": self.shuffle.get_state(),
        }

    def restore(self, rng: dict) -> None:
        require_keys(rng, {"plan", "sample", "shuffle"}, "RNG")
        self.plan.setstate(rng["plan"])
        self.sample.set_state(rng["sample"])
        self.shuffle.set_state(rng["shuffle"])


@dataclass
class Models:
    actor: CandidatePolicy
    critic: Critic
    reference: CandidatePolicy
    actor_optimizer: torch.optim.AdamW
    critic_optimizer: torch.optim.AdamW

    @classmethod
    def create(cls, actor: CandidatePolicy, config: TrainConfig) -> Models:
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(config.run_seed)
            critic = Critic(actor).to(config.device)
        actor.to(config.device).eval().requires_grad_(True)
        reference = frozen(actor)
        if config.fast_optimize:
            for model in (actor, critic, reference):
                model.state_encoder.ranks.to(memory_format=torch.contiguous_format)
        return cls(
            actor,
            critic.eval(),
            reference,
            make_optimizer(actor, config.resolved_optimizer("actor_optimizer")),
            make_optimizer(critic, config.resolved_optimizer("critic_optimizer")),
        )

    def capture(self, commit: dict) -> None:
        commit["models"] = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "reference": self.reference.state_dict(),
        }
        commit["optimizers"] = {
            "actor": self.actor_optimizer.state_dict(),
            "critic": self.critic_optimizer.state_dict(),
        }

    @classmethod
    def restore(cls, commit: dict, config: TrainConfig) -> Models:
        actor = build_actor(commit)
        models = cls.create(actor, config)
        states = commit["models"]
        require_keys(states, {"actor", "critic", "reference"}, "models")
        load_model_state(models.critic, states["critic"], "Critic")
        load_model_state(models.reference, states["reference"], "reference")
        optimizers = commit["optimizers"]
        require_keys(optimizers, {"actor", "critic"}, "optimizers")
        validate_optimizer(
            models.actor_optimizer, optimizers["actor"], commit["progress"]["ppo"] > 0
        )
        validate_optimizer(
            models.critic_optimizer,
            optimizers["critic"],
            commit["progress"]["version"] > 0,
        )
        return models


def validate_optimizer(
    optimizer: torch.optim.AdamW, payload: dict, stepped: bool
) -> None:
    require_keys(payload, {"state", "param_groups"}, "optimizer")
    expected_groups = optimizer.state_dict()["param_groups"]
    if payload["param_groups"] != expected_groups:
        raise ValueError("recovery optimizer options or parameter groups differ")
    slots = payload["state"]
    expected_ids = set(expected_groups[0]["params"]) if stepped else set()
    if not isinstance(slots, dict) or slots.keys() != expected_ids:
        raise ValueError("recovery optimizer has incomplete or unexpected state slots")
    finite_state(payload, "optimizer")
    if stepped:
        for identifier, parameter in zip(
            expected_groups[0]["params"],
            optimizer.param_groups[0]["params"],
            strict=True,
        ):
            state = slots[identifier]
            keys = {"step", "exp_avg", "exp_avg_sq"}
            if optimizer.defaults["amsgrad"]:
                keys.add("max_exp_avg_sq")
            require_keys(state, keys, "AdamW slot")
            step = state["step"]
            if (
                not isinstance(step, torch.Tensor)
                or step.ndim
                or not step.is_floating_point()
                or step.item() < 1
            ):
                raise ValueError("invalid AdamW step")
            for name in keys - {"step"}:
                tensor = state[name]
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.shape != parameter.shape
                    or tensor.dtype != parameter.dtype
                    or tensor.layout != torch.strided
                ):
                    raise ValueError(f"incompatible AdamW slot {name}")
    optimizer.load_state_dict(payload)


def load_model_state(model: nn.Module, state: dict, label: str) -> None:
    expected = model.state_dict()
    require_keys(state, set(expected), label)
    for name, template in expected.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != template.shape
            or value.dtype != template.dtype
            or value.layout != template.layout
        ):
            raise ValueError(f"incompatible {label} tensor {name}")
    finite_state(state, label)
    model.load_state_dict(state, strict=True)


def read_bc(path: Path):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        loaded, identity = load_checkpoint_with_identity(path)
    if (
        loaded.role not in (ROLE_BEST, ROLE_POLICY)
        or loaded.model_config.architecture != "suit-rank-resnet"
    ):
        raise ValueError("RL requires a suit-rank-resnet BC best or policy checkpoint")
    finite_state(loaded.model.state_dict(), "BC weights")
    return loaded, identity


def initial_identity(identity: dict) -> dict:
    return {name: identity[name] for name in sorted(INITIAL_FIELDS)}


def build_actor(commit: dict) -> CandidatePolicy:
    initial = commit["initial_checkpoint"]
    require_keys(initial, INITIAL_FIELDS, "BC initialization identity")
    integer(initial["size_bytes"], "initial checkpoint size")
    config = ModelConfig.from_dict(initial["model_config"])
    if (
        config.architecture != "suit-rank-resnet"
        or not is_sha256(initial["sha256"])
        or initial["role"] not in (ROLE_BEST, ROLE_POLICY)
        or initial["encoding_version"] != config.encoding_version
        or initial["model_format_version"] != config.model_format_version
        or initial["checkpoint_format_version"] not in (2, 3)
        or not isinstance(initial["package_version"], str)
        or not initial["package_version"]
        or not isinstance(initial["path"], str)
        or not initial["path"]
    ):
        raise ValueError("incompatible initial checkpoint identity")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        actor = CandidatePolicy(config).eval()
    load_model_state(actor, commit["models"]["actor"], "Actor")
    return actor


def policy_metrics(commit: dict) -> dict:
    progress = commit["progress"]
    return {
        "run_id": commit["run_id"],
        "iteration": progress["version"],
        "warmup_iterations": progress["warmup"],
        "ppo_iterations": progress["ppo"],
        "initial_checkpoint_sha256": commit["initial_checkpoint"]["sha256"],
    }


def publish_snapshot(
    directory: Path, actor: CandidatePolicy, commit: dict, index: int
) -> Snapshot:
    payload = build_payload(
        actor,
        role=ROLE_POLICY,
        metrics={
            **policy_metrics(commit),
            "publication_index": index,
        },
    )
    payload["model_state"] = {
        name: tensor.detach().cpu() for name, tensor in payload["model_state"].items()
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    data = buffer.getvalue()
    snapshot = Snapshot(commit["run_id"], index, hashlib.sha256(data).hexdigest())
    path = directory / SNAPSHOT_DIR / snapshot.filename
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"existing snapshot content differs at {path}")
    else:
        atomic_write_bytes(path, data)
    return snapshot


def load_snapshot(
    directory: Path, snapshot: Snapshot, commit: dict, config: TrainConfig
):
    loaded, identity = read_bc(directory / SNAPSHOT_DIR / snapshot.filename)
    count = snapshot.publication_index * config.publication_interval
    warmup = config.warmup_iterations if count else 0
    expected_metrics = {
        "run_id": snapshot.run_id,
        "publication_index": snapshot.publication_index,
        "iteration": warmup + count,
        "warmup_iterations": warmup,
        "ppo_iterations": count,
        "initial_checkpoint_sha256": commit["initial_checkpoint"]["sha256"],
    }
    if (
        identity["sha256"] != snapshot.sha256
        or loaded.role != ROLE_POLICY
        or loaded.checkpoint_format_version != CHECKPOINT_FORMAT_VERSION
        or loaded.metrics != expected_metrics
        or loaded.model_config.to_dict() != commit["initial_checkpoint"]["model_config"]
    ):
        raise ValueError(
            f"snapshot integrity or identity check failed for {snapshot.filename}"
        )
    return loaded


def write_commit(directory: Path, commit: dict) -> None:
    atomic_torch_save(commit, directory / COMMIT_NAME)


def read_commit(directory: Path, *, allow_legacy: bool = False) -> dict:
    path = directory / COMMIT_NAME
    try:
        commit = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"cannot read RL recovery state {path}: {exc}") from exc
    if (
        not isinstance(commit, dict)
        or commit.get("kind") != KIND
        or type(commit.get("schema_version")) is not int
    ):
        raise ValueError(f"{path} is not a supported RL recovery checkpoint")
    schema_version = commit["schema_version"]
    if schema_version == SCHEMA_VERSION:
        require_keys(commit, COMMIT_FIELDS, "commit")
    elif schema_version == LEGACY_SCHEMA_VERSION:
        if not allow_legacy:
            raise ValueError(
                f"RL recovery schema version {LEGACY_SCHEMA_VERSION} is read-only "
                f"(status/export only); resume requires schema version {SCHEMA_VERSION}"
            )
        require_keys(commit, COMMIT_FIELDS_V1, "legacy commit")
        if not isinstance(commit["iterations"], list):
            raise ValueError("invalid legacy RL iteration history")
    else:
        raise ValueError(f"{path} is not a supported RL recovery checkpoint")
    if not isinstance(commit["budget_extensions"], list):
        raise TypeError("invalid PPO budget extension history")
    return commit


def validate_commit(commit: dict, config: TrainConfig) -> tuple[Snapshot, ...]:
    if commit["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"RL recovery requires schema version {SCHEMA_VERSION}, "
            f"got {commit['schema_version']}"
        )
    if commit["config"] != config.to_dict() or commit["seed_split"] != SPLIT_ALGORITHM:
        raise ValueError(
            "RL recovery requires the resolved configuration and native seed split"
        )
    current = compatibility(config)
    require_keys(commit["compatibility"], set(current), "compatibility")
    for name, value in current.items():
        if commit["compatibility"].get(name) != value:
            raise ValueError(f"incompatible RL recovery {name}")
    run_id = commit["run_id"]
    if not isinstance(run_id, str) or re.fullmatch("[0-9a-f]{32}", run_id) is None:
        raise ValueError("invalid RL run identity")
    progress = commit["progress"]
    require_keys(
        progress,
        {"warmup", "ppo", "version", "phase", "seed_cursor", "placements"},
        "progress",
    )
    warmup = integer(
        progress["warmup"], "completed warmup", 0, config.warmup_iterations
    )
    ppo = integer(progress["ppo"], "completed PPO", 0, config.ppo_iterations)
    if (
        integer(progress["version"], "collection version", 0, 2 * U64_MAX)
        != warmup + ppo
        or (ppo > 0 and warmup != config.warmup_iterations)
        or progress["phase"] != ("ppo" if ppo else "warmup" if warmup else "initial")
    ):
        raise ValueError("inconsistent RL iteration counters")
    last_diagnostics = commit["last_diagnostics"]
    if progress["version"] == 0:
        if last_diagnostics is not None:
            raise ValueError("initial RL commit cannot have last_diagnostics")
    else:
        if (
            not isinstance(last_diagnostics, dict)
            or last_diagnostics.get("iteration") != progress["version"]
            or last_diagnostics.get("collection_version") != progress["version"]
            or last_diagnostics.get("phase") != progress["phase"]
        ):
            raise ValueError("inconsistent RL last_diagnostics metadata")
    validate_cursors(commit, config)
    last_pub = ppo // config.publication_interval
    indices = range(max(0, last_pub + 1 - config.history_capacity), last_pub + 1)
    if not isinstance(commit["pool"], list) or len(commit["pool"]) != len(indices):
        raise ValueError("invalid RL active pool size")
    pool = tuple(Snapshot(**entry) for entry in commit["pool"])
    for entry, index in zip(pool, indices, strict=True):
        if type(entry.publication_index) is not int or entry.publication_index != index:
            raise ValueError("invalid RL active pool order")
        if entry.run_id != run_id or not is_sha256(entry.sha256):
            raise ValueError("invalid history snapshot identity")
    return pool


def validate_cursors(commit: dict, config: TrainConfig) -> None:
    progress = commit["progress"]
    version = progress["version"]
    anchor = validate_history_anchor(
        commit["history"], version, config.train_seed_start
    )

    # Only the boundary affects future collection. The earlier games are reports.
    cursor = config.train_seed_start
    if version > 0:
        seed = anchor["last_seed"]
        last_seed = int(seed, 16)
        if last_seed < cursor or mahjong_eval.seed_split(last_seed) != "train":
            raise ValueError("invalid last committed train seed")
        cursor = last_seed + 1 if last_seed < U64_MAX else None

    allocation = allocate_games(config.games_per_iteration, config.mode_weights)
    placements = {mode: version * allocation[mode] % len(PAIRS) for mode in MIXED_MODES}
    if progress["seed_cursor"] != cursor or progress["placements"] != placements:
        raise ValueError(
            "committed seed or placement cursor disagrees with game records"
        )


def report(commit: dict) -> dict:
    """Build the O(1) lightweight public report from a v2 or legacy v1 commit."""
    schema_version = commit["schema_version"]
    if schema_version == LEGACY_SCHEMA_VERSION:
        iterations = commit["iterations"]
        last_diagnostics = iterations[-1]["diagnostics"] if iterations else None
        history = {"legacy_embedded": True, "iteration_count": len(iterations)}
    else:
        last_diagnostics = commit["last_diagnostics"]
        history = commit["history"]
    return {
        "schema_version": schema_version,
        "run_id": commit["run_id"],
        "config": commit["config"],
        "initial_checkpoint": commit["initial_checkpoint"],
        "compatibility": commit["compatibility"],
        "seed_split": commit["seed_split"],
        "progress": commit["progress"],
        "pool": commit["pool"],
        "last_diagnostics": last_diagnostics,
        "history": history,
        "budget_extensions": commit["budget_extensions"],
    }


def _select_iteration_bounds(
    version: int,
    *,
    iteration: int | None,
    from_iteration: int | None,
    to_iteration: int | None,
) -> tuple[int, int] | None:
    if iteration is not None and (
        from_iteration is not None or to_iteration is not None
    ):
        raise ValueError(
            "iteration cannot be combined with from_iteration or to_iteration"
        )
    if iteration is not None:
        ordinal = integer(iteration, "iteration")
        if version == 0 or ordinal > version:
            raise ValueError(
                f"iteration {ordinal} is out of range for {version} committed iterations"
            )
        return ordinal, ordinal
    if from_iteration is not None or to_iteration is not None:
        start = 1 if from_iteration is None else integer(from_iteration, "from_iteration")
        end = version if to_iteration is None else integer(to_iteration, "to_iteration")
        if version == 0 or start > version or end > version or start > end:
            raise ValueError(
                f"iteration range [{start}, {end}] is out of range for "
                f"{version} committed iterations"
            )
        return start, end
    if version == 0:
        return None
    return 1, version


def build_status(
    directory: Path,
    commit: dict,
    *,
    include_diagnostics: bool = False,
    include_games: bool = False,
    iteration: int | None = None,
    from_iteration: int | None = None,
    to_iteration: int | None = None,
) -> dict:
    """Return lightweight status by default and load committed history on demand."""
    result = report(commit)
    range_requested = (
        iteration is not None or from_iteration is not None or to_iteration is not None
    )
    need_diagnostics = include_diagnostics or include_games or range_requested
    if not need_diagnostics:
        return result

    version = commit["progress"]["version"]
    bounds = _select_iteration_bounds(
        version,
        iteration=iteration,
        from_iteration=from_iteration,
        to_iteration=to_iteration,
    )
    if bounds is None:
        result["iterations"] = []
        return result
    start, end = bounds

    if commit["schema_version"] == LEGACY_SCHEMA_VERSION:
        selected = commit["iterations"][start - 1 : end]
        if include_games:
            result["iterations"] = [
                {"diagnostics": item["diagnostics"], "games": item["games"]}
                for item in selected
            ]
        else:
            result["iterations"] = [
                {"diagnostics": item["diagnostics"]} for item in selected
            ]
        return result

    entries = read_committed_entries(directory, commit)
    selected_entries = entries[start - 1 : end]
    if include_games:
        result["iterations"] = [
            {
                "diagnostics": entry["diagnostics"],
                "games": read_iteration_games(directory, entry["games"]),
            }
            for entry in selected_entries
        ]
    else:
        result["iterations"] = [
            {"diagnostics": entry["diagnostics"]} for entry in selected_entries
        ]
    return result
