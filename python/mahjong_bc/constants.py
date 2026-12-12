"""Frozen encoding, policy, and checkpoint constants."""

#: Decision encoding version implemented by ``sichuan-mahjong-neural`` (v1 frozen).
ENCODING_VERSION = 1

#: Structured integer decision encoding version implemented by ``sichuan-mahjong-neural``.
ENCODING_V2_VERSION = 2

#: All supported decision encoding versions.
SUPPORTED_ENCODING_VERSIONS = (ENCODING_VERSION, ENCODING_V2_VERSION)

#: Width of the flattened v1 decision state.
STATE_WIDTH = 1013

#: Width of one flattened v1 candidate action.
CANDIDATE_WIDTH = 39

#: Number of one-hot action-kind features at the start of a candidate.
ACTION_KIND_WIDTH = 9

#: Number of decision stages in v1 encoding order.
STAGE_COUNT = 5

#: Number of action kinds in v1 encoding order.
ACTION_KIND_COUNT = 9

#: Stable v1 stage names, indexed by wire stage id.
STAGE_NAMES = (
    "exchange",
    "missing_suit",
    "turn",
    "discard_response",
    "added_kong_response",
)

#: Stable v1 action-kind names, indexed by wire kind id.
ACTION_KIND_NAMES = (
    "exchange",
    "choose_missing",
    "discard",
    "peng",
    "open_kong",
    "concealed_kong",
    "added_kong",
    "hu",
    "pass",
)

#: Candidate count of a forced decision.
FORCED_CANDIDATE_COUNT = 1

#: Seed split algorithm implemented by ``sichuan-mahjong-neural``.
SPLIT_ALGORITHM = "seed-sha256-80-10-10-v1"

#: Checkpoint container format version.
CHECKPOINT_FORMAT_VERSION = 3

#: Flat MLP candidate-scoring serialization format.
MODEL_FORMAT_VERSION = 1

#: Suit/rank residual candidate-scoring serialization format.
SUIT_RANK_RESNET_MODEL_FORMAT_VERSION = 2

#: Unified Encoding v2 Mahjong Transformer serialization format.
TRANSFORMER_MODEL_FORMAT_VERSION = 3

#: Split names accepted by evaluation and training.
SPLIT_NAMES = ("train", "validation", "test")

#: Checkpoint role names.
ROLE_POLICY = "policy"
ROLE_BEST = "best"
ROLE_LAST = "last"
ROLES = (ROLE_POLICY, ROLE_BEST, ROLE_LAST)

#: Top-level checkpoint format marker.
CHECKPOINT_KIND = "mahjong-bc-checkpoint"

#: Package version recorded in checkpoints and run metadata.
PACKAGE_VERSION = "0.1.0"
