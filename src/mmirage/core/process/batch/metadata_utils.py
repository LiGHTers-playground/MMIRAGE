"""Shared helpers for batch metadata receipt files."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

RECEIPT_VERSION = 2

# custom_id written since #65: "<output_name>-<modality>-s<shard_id>-<n>".
_CUSTOM_ID_PATTERN = re.compile(r"^(?P<output>.+)-(?:text|multimodal)-s\d+-\d+$")


@dataclass(frozen=True, slots=True)
class RequestIdentity:
    """Which output of which source row a batch request computes."""

    dataset_idx: int
    split: str
    source_index: int
    output_name: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _output_name_from_custom_id(custom_id: str) -> str:
    """Recover the output name of a v1 receipt; empty when the id has no known shape."""
    match = _CUSTOM_ID_PATTERN.match(custom_id)
    return match.group("output") if match else ""


@dataclass(slots=True)
class BatchMetadataRecord:
    """Typed batch receipt row shared by collector and status checker.

    Receipt v2 records each request's full identity under ``requests``. v1
    receipts only mapped ``custom_id`` to a source index: they are read as
    dataset 0, no split, and the output name parsed from the ``custom_id``.
    """

    provider: str
    provider_batch_id: str
    requests: Dict[str, RequestIdentity] = field(default_factory=dict)
    # Name of the batch_api processor that wrote the receipt; empty for
    # receipts written before processors had names.
    processor_name: str = ""
    run_id: str = ""
    shard_id: int = 0
    # ISO-8601 UTC as written by the orchestrator, so newer receipts sort later as text.
    submitted_at_utc: str = ""

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any]) -> "BatchMetadataRecord":
        provider = str(payload.get("provider", "")).strip().lower()
        provider_batch_id = str(payload.get("provider_batch_id", "")).strip()
        submitted_at_utc = str(payload.get("submitted_at_utc") or "").strip()

        requests: Dict[str, RequestIdentity] = {}
        raw_requests = payload.get("requests")
        if isinstance(raw_requests, dict):
            for custom_id, raw in raw_requests.items():
                try:
                    requests[str(custom_id)] = RequestIdentity(
                        dataset_idx=int(raw.get("dataset_idx", 0)),
                        split=str(raw.get("split") or ""),
                        source_index=int(raw["source_index"]),
                        output_name=str(raw.get("output_name") or ""),
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
        else:
            raw_mapping = payload.get("custom_id_to_source_index", {})
            if isinstance(raw_mapping, dict):
                for custom_id, source_index in raw_mapping.items():
                    try:
                        requests[str(custom_id)] = RequestIdentity(
                            dataset_idx=0,
                            split="",
                            source_index=int(source_index),
                            output_name=_output_name_from_custom_id(str(custom_id)),
                        )
                    except (TypeError, ValueError):
                        continue

        # Receipts written before shard ids were recorded all belong to shard 0.
        try:
            shard_id = int(payload.get("shard_id", 0))
        except (TypeError, ValueError):
            shard_id = 0

        return cls(
            provider=provider,
            provider_batch_id=provider_batch_id,
            processor_name=str(payload.get("processor_name") or "").strip(),
            run_id=str(payload.get("run_id") or "").strip(),
            requests=requests,
            shard_id=shard_id,
            submitted_at_utc=submitted_at_utc,
        )


def config_key(record: BatchMetadataRecord) -> str:
    """Key of the provider config that reads ``record``: its processor, else its provider."""
    return record.processor_name or record.provider


def _read_metadata_records(
    metadata_output_paths: List[str],
) -> List[BatchMetadataRecord]:
    """Load valid JSON objects from one or more receipt files.

    Malformed lines are skipped with a warning so partially written or noisy
    receipt files do not stop collection. Only JSON objects are retained and
    converted into typed records with required provider identifiers.
    """
    records: List[BatchMetadataRecord] = []
    for metadata_output_path in metadata_output_paths:
        with open(metadata_output_path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping malformed metadata JSON line in %s: %s",
                        metadata_output_path,
                        exc,
                    )
                    continue
                # defensive check to ensure only dicts are included (useful against partial/corrupt metadata)
                if isinstance(parsed, dict):
                    record = BatchMetadataRecord.from_mapping(parsed)
                    if not record.provider or not record.provider_batch_id:
                        continue
                    records.append(record)
    return records
