"""Provider-agnostic request chunking utilities for batch submission."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Generic, List, Optional, TypeVar

from mmirage.config.batch_provider import BatchProviderConfig, OversizedRequestPolicy
from mmirage.core.process.batch.adapter import BatchSubmissionAdapter

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class RequestChunk:
    """Chunk of provider-ready requests with aggregate metadata."""

    requests: List[Dict[str, Any]]
    total_bytes: int
    has_oversized_request: bool = False

    @property
    def total_requests(self) -> int:
        return len(self.requests)


@dataclass
class ClosedChunk(Generic[T]):
    """Items that make up one chunk, with their serialized size."""

    items: List[T]
    total_bytes: int
    has_oversized_request: bool = False


@dataclass
class ChunkAccumulator(Generic[T]):
    """Greedy chunking, one item at a time, with each item's size given once.

    An item joins the open chunk unless it would push it past
    ``max_chunk_bytes`` or ``max_requests_per_chunk``, in which case the open
    chunk is closed first. An item larger than ``max_chunk_bytes`` is rejected
    or isolated in its own chunk, per ``oversized_request_policy``. Boundaries
    only depend on the items before them, so feeding items in several calls
    gives the same chunks as feeding them all at once.
    """

    config: BatchProviderConfig
    items: List[T] = field(default_factory=list)
    total_bytes: int = 0

    def add(self, item: T, size: int) -> List[ClosedChunk[T]]:
        """Add ``item`` of ``size`` bytes; return the chunks this closes.

        Raises:
            ValueError: If the item is oversized and the policy is REJECT.
        """
        max_chunk_bytes = self.config.max_chunk_bytes
        closed: List[ClosedChunk[T]] = []
        if size > max_chunk_bytes:
            if self.config.oversized_request_policy is OversizedRequestPolicy.REJECT:
                raise ValueError(
                    "Encountered oversized request: "
                    f"{size} bytes exceeds max_chunk_bytes={max_chunk_bytes}"
                )
            logger.warning(
                "Encountered oversized request (%s bytes > %s); isolating into its own chunk.",
                size,
                max_chunk_bytes,
            )
            closed.extend(self._close())
            closed.append(ClosedChunk([item], size, has_oversized_request=True))
            return closed

        limit = self.config.max_requests_per_chunk
        if self.items and (
            self.total_bytes + size > max_chunk_bytes
            or (limit is not None and len(self.items) >= limit)
        ):
            closed.extend(self._close())
        self.items.append(item)
        self.total_bytes += size
        return closed

    def is_full(self) -> bool:
        """Whether the open chunk can take no more items."""
        limit = self.config.max_requests_per_chunk
        return self.total_bytes >= self.config.max_chunk_bytes or (
            limit is not None and len(self.items) >= limit
        )

    def flush(self) -> Optional[ClosedChunk[T]]:
        """Close the open chunk, if it holds any item."""
        closed = self._close()
        return closed[0] if closed else None

    def _close(self) -> List[ClosedChunk[T]]:
        if not self.items:
            return []
        chunk = ClosedChunk(self.items, self.total_bytes)
        self.items = []
        self.total_bytes = 0
        return [chunk]


class BatchRequestChunker:
    """Split request sequences into chunks using serialized-byte limits."""

    def __init__(
        self, adapter: BatchSubmissionAdapter, config: BatchProviderConfig
    ) -> None:
        self.adapter = adapter
        self.config = config

    def chunk_requests(self, requests: List[Dict[str, Any]]) -> List[RequestChunk]:
        """Chunk requests according to max bytes, max requests, and oversize policy."""
        accumulator: ChunkAccumulator[Dict[str, Any]] = ChunkAccumulator(self.config)
        closed: List[ClosedChunk[Dict[str, Any]]] = []
        for request in requests:
            closed.extend(
                accumulator.add(request, self.adapter.estimate_request_bytes(request))
            )
        last = accumulator.flush()
        if last is not None:
            closed.append(last)
        return [
            RequestChunk(c.items, c.total_bytes, c.has_oversized_request)
            for c in closed
        ]
