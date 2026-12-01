"""Deprecated: moved to ``mmirage.config.load``."""

import warnings

from mmirage.config.load import *  # noqa: F401,F403

warnings.warn(
    "mmirage.config.utils moved to mmirage.config.load",
    DeprecationWarning,
    stacklevel=2,
)
