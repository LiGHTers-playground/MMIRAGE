"""Deprecated: moved to ``mmirage.runtime.shard_worker``; kept for ``python -m mmirage.shard_process``."""

import warnings

from mmirage.runtime.shard_worker import *  # noqa: F401,F403
from mmirage.runtime.shard_worker import main

warnings.warn(
    "mmirage.shard_process moved to mmirage.runtime.shard_worker",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    main()
