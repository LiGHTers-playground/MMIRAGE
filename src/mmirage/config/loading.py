"""Deprecated: moved to ``mmirage.config.schema``."""

import warnings

from mmirage.config.schema import *  # noqa: F401,F403

warnings.warn(
    "mmirage.config.loading moved to mmirage.config.schema",
    DeprecationWarning,
    stacklevel=2,
)
