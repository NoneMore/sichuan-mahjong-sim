"""Package-specific error types."""


class MahjongBCError(Exception):
    """Base class for package errors."""


class ConfigurationError(MahjongBCError, ValueError):
    """A model or device configuration is invalid."""


class DataError(MahjongBCError, ValueError):
    """A decision input or tensor layout violates the shared contract."""


class CheckpointError(MahjongBCError):
    """A policy checkpoint is corrupt, incompatible, or not supported here."""
