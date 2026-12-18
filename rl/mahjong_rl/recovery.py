"""Iteration commits, immutable policy snapshots, and frozen opponents."""

from __future__ import annotations

import hashlib
import io
import random
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import mahjong_bc
import mahjong_eval
import torch
from mahjong_bc.checkpoint import (
    LoadedCheckpoint,
    atomic_torch_save,
    atomic_write_bytes,
    build_payload,
    load_checkpoint_bytes,
)
from mahjong_bc.config import (
    AnyModelConfig,
    ModelConfig,
    TransformerConfig,
    collect_dependency_versions,
    model_config_from_dict,
)
from mahjong_bc.constants import (
    CANDIDATE_WIDTH,
    CHECKPOINT_FORMAT_VERSION,
    ENCODING_VERSION,
    PACKAGE_VERSION,
    ROLE_BEST,
    ROLE_POLICY,
    SPLIT_ALGORITHM,
    STATE_WIDTH,
    SUPPORTED_ENCODING_VERSIONS,
)
from mahjong_bc.encoding_v2 import encoding_v2_contract
from mahjong_bc.policy import PolicyModel, build_policy
from mahjong_bc.transformer import MahjongTransformerPolicy
from mahjong_eval.records import hash_source_directory, load_checkpoint_with_identity
from torch import nn

from .asymmetric import PrivilegedCritic
from .belief_aux import ActorBeliefAuxHeads
from .config import U64_MAX, TrainConfig, allocate_games, integer
from .distributional import HLGaussValueHead
from .history import read_committed_entries, read_iteration_games
from .model import (
    CriticModel,
    build_critic,
    frozen,
    make_optimizer,
    rl_model_config,
)
from .planning import (
    MIXED_MODES,
    PAIRS,
    FrozenOpponent,
    Snapshot,
    expected_pool_indices,
)
from .training import finite_state, make_grad_scaler

COMMIT_NAME = "rl_last.pt"
SNAPSHOT_DIR = "snapshots"
KIND = "mahjong-rl-recovery"
SCHEMA_VERSION = 2
RANDOM_INIT_PATH = "<random-init>"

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
    "frozen_opponents",
    "last_diagnostics",
    "history",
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


def source_identity() -> dict:
    """Identify the code that implements collection and optimization."""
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
        or native.get("supported_encoding_versions") != list(SUPPORTED_ENCODING_VERSIONS)
        or extension["source_complete"] is not True
        or not is_sha256(extension["source_sha256"])
        or not extension["source_identity"]
        or not extension["source_scope"]
        or mahjong_eval.STATE_WIDTH != STATE_WIDTH
        or mahjong_eval.CANDIDATE_WIDTH != CANDIDATE_WIDTH
        or mahjong_eval.encoding_v2_contract() != encoding_v2_contract()
    ):
        raise ValueError(
            "native build requires complete Encoding v1/v2 source identity and contract"
        )
    sources["native"] = {
        "format": native["format"],
        "scheme": extension["source_identity"],
        "scope": extension["source_scope"],
        "sha256": extension["source_sha256"],
    }
    return sources


def compatibility(device_name: str) -> dict:
    sources = source_identity()
    device = torch.device(device_name)
    runtime = {
        "device": str(device),
        "default_dtype": str(torch.get_default_dtype()),
    }
    if device.type == "cuda":
        runtime["cuda"] = {
            "device_name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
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


def _normalize_actor_for_rl(actor: PolicyModel) -> PolicyModel:
    if isinstance(actor, MahjongTransformerPolicy) and actor.config.dropout != 0.0:
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            clean = MahjongTransformerPolicy(rl_model_config(actor.config)).eval()
        clean.load_state_dict(actor.state_dict())
        return clean
    return actor


@dataclass
class Models:
    actor: PolicyModel
    critic: CriticModel
    reference: PolicyModel
    actor_optimizer: torch.optim.AdamW
    critic_optimizer: torch.optim.AdamW
    actor_scaler: torch.amp.GradScaler
    critic_scaler: torch.amp.GradScaler
    belief_aux: ActorBeliefAuxHeads | None = None
    belief_aux_optimizer: torch.optim.AdamW | None = None

    @classmethod
    def create(cls, actor: PolicyModel, config: TrainConfig) -> Models:
        actor = _normalize_actor_for_rl(actor)
        belief_aux: ActorBeliefAuxHeads | None = None
        belief_aux_optimizer: torch.optim.AdamW | None = None
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(config.run_seed)
            critic = build_critic(actor, config).to(config.device)
            if config.belief_aux_enabled:
                if not isinstance(actor, MahjongTransformerPolicy):
                    raise ValueError(
                        "belief auxiliary heads require an Encoding v2 Transformer actor"
                    )
                torch.random.default_generator.manual_seed(
                    (config.run_seed ^ 0x517CC1B727220A95) & U64_MAX
                )
                belief_aux = ActorBeliefAuxHeads(
                    actor.config,
                    hand=config.belief_aux_hand_coef > 0.0,
                    tenpai=config.belief_aux_tenpai_coef > 0.0,
                    danger=config.belief_aux_danger_coef > 0.0,
                ).to(config.device)
        actor.to(config.device).eval().requires_grad_(True)
        critic.eval().requires_grad_(True)
        if belief_aux is not None:
            belief_aux.eval().requires_grad_(True)
            belief_aux_optimizer = make_optimizer(
                belief_aux, config.resolved_optimizer("belief_aux_optimizer")
            )
        reference = frozen(actor)
        return cls(
            actor,
            critic,
            reference,
            make_optimizer(actor, config.resolved_optimizer("actor_optimizer")),
            make_optimizer(critic, config.resolved_optimizer("critic_optimizer")),
            make_grad_scaler(config.amp),
            make_grad_scaler(config.amp),
            belief_aux,
            belief_aux_optimizer,
        )

    def capture(self, commit: dict) -> None:
        models = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "reference": self.reference.state_dict(),
        }
        optimizers = {
            "actor": self.actor_optimizer.state_dict(),
            "critic": self.critic_optimizer.state_dict(),
        }
        if self.belief_aux is not None:
            assert self.belief_aux_optimizer is not None
            models["belief_aux"] = self.belief_aux.state_dict()
            optimizers["belief_aux"] = self.belief_aux_optimizer.state_dict()
        commit["models"] = models
        commit["optimizers"] = optimizers
        if self.actor_scaler.is_enabled():
            commit["grad_scalers"] = {
                "actor": scaler_state(self.actor_scaler),
                "critic": scaler_state(self.critic_scaler),
            }

    @classmethod
    def restore(cls, commit: dict, config: TrainConfig) -> Models:
        actor = build_actor(commit)
        models = cls.create(actor, config)
        states = commit["models"]
        expected_models = {"actor", "critic", "reference"}
        expected_optimizers = {"actor", "critic"}
        if config.belief_aux_enabled:
            expected_models.add("belief_aux")
            expected_optimizers.add("belief_aux")
        require_keys(states, expected_models, "models")
        load_model_state(models.critic, states["critic"], "Critic")
        load_model_state(models.reference, states["reference"], "reference")
        if config.belief_aux_enabled:
            assert models.belief_aux is not None
            load_model_state(
                models.belief_aux, states["belief_aux"], "belief auxiliary heads"
            )
        optimizers = commit["optimizers"]
        require_keys(optimizers, expected_optimizers, "optimizers")
        if config.amp:
            scalers = commit["grad_scalers"]
            require_keys(scalers, {"actor", "critic"}, "grad_scalers")
            restore_scaler(models.actor_scaler, scalers["actor"])
            restore_scaler(models.critic_scaler, scalers["critic"])
        opt_specs: list[tuple[str, torch.optim.AdamW, str]] = [
            ("actor", models.actor_optimizer, "ppo"),
            ("critic", models.critic_optimizer, "version"),
        ]
        if config.belief_aux_enabled:
            assert models.belief_aux_optimizer is not None
            opt_specs.append(("belief_aux", models.belief_aux_optimizer, "ppo"))
        for name, optimizer, counter in opt_specs:
            attempted = commit["progress"][counter] > 0
            validate_optimizer(
                optimizer,
                optimizers[name],
                attempted,
                amp_steps=commit["last_diagnostics"][f"{name}_optimizer_steps"]
                if config.amp and attempted
                else None,
            )
        return models


def scaler_state(scaler: torch.amp.GradScaler) -> dict:
    state = scaler.state_dict()
    finite_state(state, "AMP scaler")
    if state["scale"] <= 0:
        raise ValueError("AMP scale must be positive")
    return state


def restore_scaler(scaler: torch.amp.GradScaler, state: dict) -> None:
    defaults = scaler.state_dict()
    require_keys(state, set(defaults), "AMP scaler")
    for key in ("growth_factor", "backoff_factor", "growth_interval"):
        if state[key] != defaults[key]:
            raise ValueError("incompatible AMP scaler settings")
    integer(
        state["_growth_tracker"], "AMP growth tracker", 0, state["growth_interval"] - 1
    )
    if (
        not isinstance(state["scale"], float)
        or not 0 < state["scale"] <= torch.finfo(torch.float32).max
    ):
        raise ValueError("invalid AMP scale")
    scaler.load_state_dict(state)


def validate_optimizer(
    optimizer: torch.optim.AdamW,
    payload: dict,
    attempted: bool,
    *,
    amp_steps: int | None = None,
) -> None:
    require_keys(payload, {"state", "param_groups"}, "optimizer")
    expected_groups = optimizer.state_dict()["param_groups"]
    if payload["param_groups"] != expected_groups:
        raise ValueError("recovery optimizer options or parameter groups differ")
    slots = payload["state"]
    # If GradScaler skipped every attempt, fused AdamW may have allocated
    # zero-step slots, whereas unfused AdamW has not even initialized them.
    if amp_steps is not None:
        integer(amp_steps, "AMP optimizer steps", 0)
    initialized = attempted and (amp_steps != 0 or bool(slots))
    expected_ids = set(expected_groups[0]["params"]) if initialized else set()
    if not isinstance(slots, dict) or slots.keys() != expected_ids:
        raise ValueError("recovery optimizer has incomplete or unexpected state slots")
    finite_state(payload, "optimizer")
    if initialized:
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
                or (step.item() < 1 if amp_steps is None else step.item() != amp_steps)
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
    if isinstance(model, PrivilegedCritic) and not torch.equal(
        state["privileged_spec"].cpu(), model.privileged_spec.cpu()
    ):
        raise ValueError("incompatible privileged Critic architecture or input schema")
    value_head = getattr(model, "value_head", None)
    if isinstance(value_head, HLGaussValueHead) and not torch.equal(
        state["value_head.hl_gauss_spec"].cpu(), value_head.hl_gauss_spec.cpu()
    ):
        raise ValueError("incompatible HL-Gauss Critic support or sigma specification")
    finite_state(state, label)
    model.load_state_dict(state, strict=True)


def validate_encoding_config(
    encoding_version: int,
    config: TrainConfig,
    *,
    checkpoint_window: int | None = None,
) -> None:
    """Validate encoding-specific training options and history window consistency."""
    if encoding_version not in SUPPORTED_ENCODING_VERSIONS:
        raise ValueError(f"unsupported RL encoding version {encoding_version!r}")
    if encoding_version == ENCODING_VERSION:
        if (
            config.max_history_len is not None
            or config.history_batch_capacity is not None
            or config.length_bucketing
            or config.cuda_graphs
            or config.torch_compile
        ):
            raise ValueError(
                "max_history_len, history_batch_capacity, length_bucketing, "
                "cuda_graphs, and torch_compile require Encoding v2"
            )
        if config.critic_architecture == "privileged":
            raise ValueError("privileged Critic requires Encoding v2")
        if config.distributional_critic:
            raise ValueError("HL-Gauss distributional Critic requires Encoding v2")
        if config.actor_suit_augmentation or config.critic_suit_augmentation:
            raise ValueError(
                "suit_augmentation, actor_suit_augmentation, and "
                "critic_suit_augmentation require Encoding v2"
            )
        if config.belief_aux_enabled:
            raise ValueError("belief auxiliary losses require Encoding v2")
        if config.collect_belief_targets:
            raise ValueError("collect_belief_targets requires Encoding v2")
        if config.reward_mode == "immediate":
            raise ValueError("reward_mode='immediate' requires Encoding v2")
        return
    if checkpoint_window is not None and config.max_history_len != checkpoint_window:
        raise ValueError(
            f"checkpoint requires max_history_len={checkpoint_window}, "
            f"got {config.max_history_len!r}"
        )


def read_checkpoint(path: Path) -> tuple[LoadedCheckpoint, dict]:
    """Load and validate a v1 or v2 best/policy checkpoint."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        loaded, identity = load_checkpoint_with_identity(path)
    if loaded.role not in (ROLE_BEST, ROLE_POLICY):
        raise ValueError("RL requires a best or policy checkpoint")
    finite_state(loaded.model.state_dict(), "checkpoint weights")
    return loaded, identity


def create_random_actor(
    model_config: AnyModelConfig, config: TrainConfig
) -> tuple[PolicyModel, dict]:
    """Create a deterministically seeded randomly initialized actor and identity."""
    if not isinstance(model_config, (ModelConfig, TransformerConfig)):
        raise TypeError("model_config must be a ModelConfig or TransformerConfig")
    if isinstance(model_config, TransformerConfig) and model_config.dropout != 0.0:
        raise ValueError("random initialization for PPO requires dropout=0.0")
    validate_encoding_config(model_config.encoding_version, config)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(config.run_seed)
        actor = build_policy(model_config).eval()
    finite_state(actor.state_dict(), "initial Actor")
    payload = build_payload(actor, role=ROLE_POLICY)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    data = buffer.getvalue()
    identity = {
        "path": RANDOM_INIT_PATH,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "role": ROLE_POLICY,
        "package_version": PACKAGE_VERSION,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model_format_version": model_config.model_format_version,
        "encoding_version": model_config.encoding_version,
        "model_config": model_config.to_dict(),
    }
    return actor, identity


def initial_identity(identity: dict) -> dict:
    return {name: identity[name] for name in sorted(INITIAL_FIELDS)}


def _initial_model_config(commit: dict) -> AnyModelConfig:
    initial = commit["initial_checkpoint"]
    require_keys(initial, INITIAL_FIELDS, "initial checkpoint identity")
    integer(initial["size_bytes"], "initial checkpoint size")
    config = model_config_from_dict(initial["model_config"])
    if (
        not is_sha256(initial["sha256"])
        or initial["role"] not in (ROLE_BEST, ROLE_POLICY)
        or initial["encoding_version"] != config.encoding_version
        or initial["model_format_version"] != config.model_format_version
        or not isinstance(initial["package_version"], str)
        or not initial["package_version"]
        or not isinstance(initial["path"], str)
        or not initial["path"]
    ):
        raise ValueError("incompatible initial checkpoint identity")
    return config


def build_actor(commit: dict) -> PolicyModel:
    config = rl_model_config(_initial_model_config(commit))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        actor = build_policy(config).eval()
    load_model_state(actor, commit["models"]["actor"], "Actor")
    return actor


def policy_metrics(commit: dict) -> dict:
    progress = commit["progress"]
    metrics = {
        "run_id": commit["run_id"],
        "iteration": progress["version"],
        "warmup_iterations": progress["warmup"],
        "ppo_iterations": progress["ppo"],
        "initial_checkpoint_sha256": commit["initial_checkpoint"]["sha256"],
    }
    window = commit["config"].get("max_history_len")
    if window is not None:
        metrics["max_history_len"] = window
    return metrics


def publish_snapshot(
    directory: Path, actor: PolicyModel, commit: dict, index: int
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
) -> LoadedCheckpoint:
    loaded, identity = read_checkpoint(directory / SNAPSHOT_DIR / snapshot.filename)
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
    if config.max_history_len is not None:
        expected_metrics["max_history_len"] = config.max_history_len
    expected_model_config = rl_model_config(_initial_model_config(commit)).to_dict()
    if (
        identity["sha256"] != snapshot.sha256
        or loaded.role != ROLE_POLICY
        or loaded.metrics != expected_metrics
        or loaded.model_config.to_dict() != expected_model_config
    ):
        raise ValueError(
            f"snapshot integrity or identity check failed for {snapshot.filename}"
        )
    return loaded


def publish_frozen_opponent(
    directory: Path, source: Path, commit: dict, index: int
) -> tuple[FrozenOpponent, PolicyModel, int | None]:
    """Validate and copy an external v1/v2 frozen opponent into run snapshots."""
    resolved = Path(source).resolve()
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read frozen opponent {resolved}: {exc}") from exc
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        loaded = load_checkpoint_bytes(data, path=resolved)
    if loaded.role not in (ROLE_BEST, ROLE_POLICY):
        raise ValueError(
            f"frozen opponent {resolved} requires a best or policy checkpoint"
        )
    window = loaded.max_history_len
    finite_state(loaded.model.state_dict(), "frozen opponent weights")
    digest = hashlib.sha256(data).hexdigest()
    opponent = FrozenOpponent(
        commit["run_id"], index, digest, loaded.encoding_version
    )
    destination = directory / SNAPSHOT_DIR / opponent.filename
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError(f"existing frozen opponent differs at {destination}")
    else:
        atomic_write_bytes(destination, data)
    return opponent, loaded.model, window


def load_frozen_opponent(
    directory: Path, opponent: FrozenOpponent
) -> tuple[PolicyModel, int | None]:
    """Reload and verify a persisted frozen opponent from run snapshots."""
    loaded, identity = read_checkpoint(directory / SNAPSHOT_DIR / opponent.filename)
    if (
        identity["sha256"] != opponent.sha256
        or loaded.encoding_version != opponent.encoding_version
    ):
        raise ValueError(
            f"frozen opponent integrity or identity check failed for {opponent.filename}"
        )
    return loaded.model, loaded.max_history_len


def write_commit(directory: Path, commit: dict) -> None:
    atomic_torch_save(commit, directory / COMMIT_NAME)


def read_commit(directory: Path) -> dict:
    path = directory / COMMIT_NAME
    try:
        commit = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"cannot read RL recovery state {path}: {exc}") from exc
    if (
        not isinstance(commit, dict)
        or commit.get("kind") != KIND
        or commit.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError(f"{path} is not a supported RL recovery checkpoint")
    # Earlier schema-v2 runs predate frozen opponents. Keep status, history
    # verification and export available without weakening new manifest checks.
    if isinstance(commit.get("config"), dict) and "frozen_opponents" not in commit["config"]:
        commit.setdefault("frozen_opponents", [])
    expected_fields = set(COMMIT_FIELDS)
    cfg = commit.get("config")
    if isinstance(cfg, dict):
        if cfg.get("amp"):
            expected_fields.add("grad_scalers")
        if cfg.get("opponent_sampling") == "pfsp":
            expected_fields.add("opponent_stats")
    require_keys(commit, expected_fields, "commit")
    if not isinstance(commit["budget_extensions"], list):
        raise TypeError("invalid PPO budget extension history")
    return commit


def validate_commit(
    commit: dict, config: TrainConfig
) -> tuple[tuple[Snapshot, ...], tuple[FrozenOpponent, ...]]:
    if commit["config"] != config.to_dict() or commit["seed_split"] != SPLIT_ALGORITHM:
        raise ValueError(
            "RL recovery requires the resolved configuration and native seed split"
        )
    initial_model = _initial_model_config(commit)
    validate_encoding_config(initial_model.encoding_version, config)
    saved_compat = commit["compatibility"]
    require_keys(saved_compat, {"source", "dependencies", "runtime"}, "compatibility")
    if saved_compat["runtime"].get("device") != config.device:
        raise ValueError("incompatible RL recovery device")
    if saved_compat["source"] != source_identity():
        raise ValueError("incompatible RL recovery source; resume with the original runtime")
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
    last_pub = ppo // config.publication_interval
    indices = expected_pool_indices(
        last_pub, config.history_capacity, config.history_retention
    )
    if not isinstance(commit["pool"], list) or len(commit["pool"]) != len(indices):
        raise ValueError("invalid RL active pool size")
    pool = tuple(Snapshot(**entry) for entry in commit["pool"])
    for entry, index in zip(pool, indices, strict=True):
        if type(entry.publication_index) is not int or entry.publication_index != index:
            raise ValueError("invalid RL active pool order")
        if entry.run_id != run_id or not is_sha256(entry.sha256):
            raise ValueError("invalid history snapshot identity")
    raw_frozen = commit["frozen_opponents"]
    if not isinstance(raw_frozen, list) or len(raw_frozen) != len(config.frozen_opponents):
        raise ValueError("invalid RL frozen opponent list")
    frozen_opponents = tuple(FrozenOpponent(**entry) for entry in raw_frozen)
    for index, entry in enumerate(frozen_opponents):
        if (
            type(entry.index) is not int
            or entry.index != index
            or entry.run_id != run_id
            or not is_sha256(entry.sha256)
            or entry.encoding_version not in SUPPORTED_ENCODING_VERSIONS
        ):
            raise ValueError("invalid frozen opponent identity")
    if config.opponent_sampling == "pfsp":
        active_ids = {op.policy_id for op in (*pool, *frozen_opponents)}
        raw_stats = commit["opponent_stats"]
        require_keys(raw_stats, active_ids, "opponent_stats")
        for pid, entry in raw_stats.items():
            require_keys(entry, {"games", "ema_score"}, f"opponent_stats[{pid}]")
            integer(entry["games"], f"opponent_stats[{pid}].games", 0)
            ema = entry["ema_score"]
            if type(ema) not in (int, float) or not float("-inf") < float(ema) < float("inf"):
                raise ValueError(f"invalid opponent_stats[{pid}].ema_score")
    return pool, frozen_opponents


def validate_cursors(commit: dict, config: TrainConfig, boundary_seed: str | None) -> None:
    progress = commit["progress"]
    cursor = config.train_seed_start
    if boundary_seed is not None:
        last_seed = int(boundary_seed, 16)
        if last_seed < cursor or mahjong_eval.seed_split(last_seed) != "train":
            raise ValueError("invalid last committed train seed")
        cursor = last_seed + 1 if last_seed < U64_MAX else None

    allocation = allocate_games(config.games_per_iteration, config.mode_weights)
    placements = {
        mode: progress["version"] * allocation[mode] % len(PAIRS) for mode in MIXED_MODES
    }
    if progress["seed_cursor"] != cursor or progress["placements"] != placements:
        raise ValueError(
            "committed seed or placement cursor disagrees with game records"
        )


def report(commit: dict) -> dict:
    """Build the public summary without opening external history."""
    return {
        "schema_version": commit["schema_version"],
        "run_id": commit["run_id"],
        "config": commit["config"],
        "initial_checkpoint": commit["initial_checkpoint"],
        "compatibility": commit["compatibility"],
        "seed_split": commit["seed_split"],
        "progress": commit["progress"],
        "pool": commit["pool"],
        "frozen_opponents": commit["frozen_opponents"],
        "last_diagnostics": commit["last_diagnostics"],
        "history": commit["history"],
        "budget_extensions": commit["budget_extensions"],
    }


def _iteration_slice(
    version: int,
    *,
    iteration: int | None,
    from_iteration: int | None,
    to_iteration: int | None,
) -> slice:
    if iteration is not None:
        if from_iteration is not None or to_iteration is not None:
            raise ValueError("iteration cannot be combined with from_iteration or to_iteration")
        from_iteration = to_iteration = iteration
    if from_iteration is None and to_iteration is None:
        return slice(0, version)
    start = 1 if from_iteration is None else integer(from_iteration, "from_iteration")
    end = version if to_iteration is None else integer(to_iteration, "to_iteration")
    if not 1 <= start <= end <= version:
        raise ValueError(
            f"iteration range [{start}, {end}] is out of range for {version} committed iterations"
        )
    return slice(start - 1, end)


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
    if not (include_diagnostics or include_games or range_requested):
        return result

    selection = _iteration_slice(
        commit["progress"]["version"],
        iteration=iteration,
        from_iteration=from_iteration,
        to_iteration=to_iteration,
    )
    entries = read_committed_entries(directory, commit)
    iterations = []
    for entry in entries[selection]:
        item = {"diagnostics": entry["diagnostics"]}
        if include_games:
            item["games"] = read_iteration_games(
                directory, entry, commit["config"]["games_per_iteration"]
            )
        iterations.append(item)
    result["iterations"] = iterations
    return result
