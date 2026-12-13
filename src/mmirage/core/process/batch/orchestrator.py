"""Stateful provider-agnostic orchestration for batch submission."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mmirage.config.batch_provider import BatchProviderConfig
from mmirage.core.process.batch.adapter import (
    BatchSubmissionAdapter,
    BatchSubmissionResult,
)
from mmirage.core.process.batch.chunking import (
    ChunkAccumulator,
    ClosedChunk,
    RequestChunk,
)
from mmirage.core.process.batch.metadata_utils import RECEIPT_VERSION, RequestIdentity


@dataclass
class _PendingRequest:
    request: Dict[str, Any]
    identity: RequestIdentity
    # Serialized size, estimated once when the request is added.
    size: int


class BatchSubmissionOrchestrator:
    """Accumulate requests across map iterations and submit full-ready chunks."""

    def __init__(
        self,
        adapter: BatchSubmissionAdapter,
        config: BatchProviderConfig,
        export_prompts_path: Optional[str] = None,
        export_batch_prefix: str = "",
        shard_id: int = 0,
        processor_name: str = "",
        run_id: str = "",
    ) -> None:
        self.adapter = adapter
        self.config = config
        self.shard_id = shard_id
        # Recorded in receipts, so merge and check find this processor's config.
        self.processor_name = processor_name
        self.run_id = run_id
        self._export_prompts_path = export_prompts_path
        self._export_batch_prefix = export_batch_prefix
        # The open chunk: requests waiting for more to fill it.
        self._chunks: ChunkAccumulator[_PendingRequest] = ChunkAccumulator(config)
        self._chunk_counter = 0

    @property
    def pending_count(self) -> int:
        return len(self._chunks.items)

    def add_requests(
        self,
        requests: List[Dict[str, Any]],
        source_indices: List[int],
        model_params_snapshot: Optional[Dict[str, Any]] = None,
        *,
        dataset_idx: int = 0,
        split: str = "",
        output_name: str = "",
    ) -> List[BatchSubmissionResult]:
        """Append requests and submit only chunks that are ready mid-stream.

        ``source_indices`` are row positions within ``split`` of dataset
        ``dataset_idx``; with ``output_name`` they identify each request in the
        receipt, so two outputs of one row never share a merged row.
        """
        if len(requests) != len(source_indices):
            raise ValueError("requests and source_indices must have identical lengths")

        ready: List[ClosedChunk[_PendingRequest]] = []
        for request, source_index in zip(requests, source_indices):
            identity = RequestIdentity(
                dataset_idx=dataset_idx,
                split=split,
                source_index=source_index,
                output_name=output_name,
            )
            entry = _PendingRequest(
                request=request,
                identity=identity,
                size=self.adapter.estimate_request_bytes(request),
            )
            ready.extend(self._chunks.add(entry, entry.size))
        # A chunk that is already full need not wait for the next call.
        if self._chunks.is_full():
            last = self._chunks.flush()
            if last is not None:
                ready.append(last)

        return self._submit_chunks(ready, model_params_snapshot, "full_chunk")

    def finalize(
        self,
        model_params_snapshot: Optional[Dict[str, Any]] = None,
    ) -> List[BatchSubmissionResult]:
        """Flush all remaining requests at end-of-dataset lifecycle."""
        last = self._chunks.flush()
        return self._submit_chunks(
            [last] if last is not None else [], model_params_snapshot, "finalize"
        )

    def _submit_chunks(
        self,
        chunks: List[ClosedChunk[_PendingRequest]],
        model_params_snapshot: Optional[Dict[str, Any]],
        flush_reason: str,
    ) -> List[BatchSubmissionResult]:
        submission_results: List[BatchSubmissionResult] = []
        for chunk in chunks:
            chunk_entries = chunk.items
            request_chunk = RequestChunk(
                requests=[entry.request for entry in chunk_entries],
                total_bytes=chunk.total_bytes,
                has_oversized_request=chunk.has_oversized_request,
            )
            chunk_id = self._next_chunk_id()
            requests = request_chunk.requests
            if self._export_prompts_path:
                parsed_result = self._export_chunk_requests(
                    chunk_id=chunk_id,
                    requests=requests,
                    export_path=self._export_prompts_path,
                )
            else:
                raw_result = self.adapter.submit_chunk(
                    chunk_id=chunk_id,
                    requests=requests,
                    config=self.config,
                )
                parsed_result = self.adapter.parse_submission_result(
                    raw_result=raw_result,
                )
            submission_results.append(parsed_result)

            self._persist_metadata(
                chunk_id=chunk_id,
                chunk_entries=chunk_entries,
                chunk=request_chunk,
                parsed_result=parsed_result,
                model_params_snapshot=model_params_snapshot,
                flush_reason=flush_reason,
            )

        return submission_results

    def _export_chunk_requests(
        self,
        chunk_id: str,
        requests: List[Dict[str, Any]],
        export_path: str,
    ) -> BatchSubmissionResult:
        batch_id = f"{self._export_batch_prefix}{chunk_id}"

        os.makedirs(os.path.dirname(export_path) or ".", exist_ok=True)

        with open(export_path, "a", encoding="utf-8") as f:
            for request in requests:
                # The request stays untouched so the line can be submitted as-is.
                row = {"batch_id": batch_id, "request": dict(request)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return BatchSubmissionResult(
            provider_batch_id=f"dry-run-{batch_id}",
            status="dry_run",
            raw_response={
                "dry_run": True,
                "chunk_id": chunk_id,
                "batch_id": batch_id,
                "export_path": export_path,
                "request_count": len(requests),
            },
        )

    def _next_chunk_id(self) -> str:
        self._chunk_counter += 1
        return f"chunk-{self._chunk_counter:06d}"

    def _persist_metadata(
        self,
        chunk_id: str,
        chunk_entries: List[_PendingRequest],
        chunk: RequestChunk,
        parsed_result: BatchSubmissionResult,
        model_params_snapshot: Optional[Dict[str, Any]],
        flush_reason: str,
    ) -> None:
        if not self.config.metadata_output_path:
            return

        requests = {
            str(
                entry.request.get("custom_id", f"idx-{entry.identity.source_index}")
            ): entry.identity.to_dict()
            for entry in chunk_entries
        }

        request_hash = hashlib.sha256(
            json.dumps(
                [entry.request for entry in chunk_entries],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        metadata_record: Dict[str, Any] = {
            "receipt_version": RECEIPT_VERSION,
            "provider": self.config.provider,
            "processor_name": self.processor_name,
            "run_id": self.run_id,
            "shard_id": self.shard_id,
            "chunk_id": chunk_id,
            "provider_batch_id": parsed_result.provider_batch_id,
            "status": parsed_result.status,
            "requests": requests,
            "request_hash": request_hash,
            "model_params_snapshot": dict(model_params_snapshot or {}),
            "submitted_request_count": chunk.total_requests,
            "total_bytes": chunk.total_bytes,
            "has_oversized_request": chunk.has_oversized_request,
            "flush_reason": flush_reason,
            "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        metadata_path = self.config.metadata_output_path
        os.makedirs(os.path.dirname(metadata_path) or ".", exist_ok=True)
        with open(metadata_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metadata_record, ensure_ascii=False) + "\n")
