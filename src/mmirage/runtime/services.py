"""Services a run starts once and its shard workers share, such as a model server.

A processor config declares the services it needs with ``shared_services()``.
The launcher starts them around the shard workers and hands each worker the
environment variables they publish (for example a server's base URL).
"""

from __future__ import annotations

import re
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Protocol, Set

if TYPE_CHECKING:
    from mmirage.config.config import MMirageConfig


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


def collect_services(
    cfg: "MMirageConfig", processor_names: Optional[Set[str]] = None
) -> List[SharedService]:
    """The services the processors of ``cfg`` need, none started yet.

    Args:
        cfg: The config.
        processor_names: Only these processors' services; all when None.

    Raises:
        ValueError: If two processor names map to the same env var.
    """
    services: List[SharedService] = []
    for processor in cfg.processors:
        if processor_names is not None and processor.name not in processor_names:
            continue
        declare = getattr(processor, "shared_services", None)
        if declare is not None:
            services.extend(declare())
    env_vars: Dict[str, str] = {}
    for service in services:
        env_var = service_url_env_var(service.name)
        if env_var in env_vars:
            raise ValueError(
                f"Processors '{env_vars[env_var]}' and '{service.name}' both need "
                f"a shared service published as {env_var}; rename one of them"
            )
        env_vars[env_var] = service.name
    return services


@contextmanager
def running_services(services: List[SharedService]) -> Iterator[Dict[str, str]]:
    """Start ``services`` in order, yield their merged env vars, stop them on exit."""
    env: Dict[str, str] = {}
    with ExitStack() as stack:
        for service in services:
            env.update(service.start())
            stack.callback(service.stop)
        yield env
