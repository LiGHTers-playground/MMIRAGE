"""Deprecated: moved to ``mmirage.runtime.merge``; kept for ``python -m mmirage.merge_shards``."""

import warnings

from mmirage.runtime.merge import *  # noqa: F401,F403
from mmirage.runtime.merge import main

warnings.warn(
    "mmirage.merge_shards moved to mmirage.runtime.merge",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    main()
