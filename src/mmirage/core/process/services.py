"""What a processor declares when it needs a service shared by all shards.

The launcher (``mmirage.runtime.services``) starts the services around the
shard workers; a processor reads its service's URL from the env var below.
"""

import re
from typing import Dict, Protocol


class SharedService(Protocol):
    """A process the launcher runs for the duration of a run."""

    # The processor the service belongs to.
    name: str
    # Workers must run on the service's node: SLURM then starts one job that
    # runs the service and every shard worker, instead of a job array.
    single_node: bool

    def start(self) -> Dict[str, str]:
        """Start the service; return the env vars that tell workers how to reach it."""
        ...

    def stop(self) -> None:
        """Stop the service; a no-op if it is not running."""
        ...


def service_url_env_var(name: str) -> str:
    """Env var through which the service of processor ``name`` publishes its URL."""
    return f"MMIRAGE_SERVICE_{re.sub(r'[^A-Z0-9]', '_', name.upper())}_BASE_URL"
