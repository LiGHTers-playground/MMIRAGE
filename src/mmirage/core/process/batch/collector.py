"""Collect provider batch receipts and merge completed rows by shard and source index.

The receiver consumes one or more metadata receipt files, resolves the provider
configuration for each recorded batch, fetches the provider results, and writes a
single JSONL file ordered by shard, then by the original source row index within
the shard. When a retried shard left several receipts for the same row, the row
from the receipt submitted last is kept.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

from mmirage.config.batch_provider import BatchProviderConfig
from mmirage.core.process.batch.metadata_paths import resolve_metadata_paths
from mmirage.core.process.batch.metadata_utils import (
    BatchMetadataRecord,
    RequestIdentity,
    _read_metadata_records,
    config_key,
)
from mmirage.core.process.batch.provider_resolution import resolve_provider_configs
from mmirage.core.process.batch.registry import BatchAdapterRegistry

if TYPE_CHECKING:
    from mmirage.config.config import MMirageConfig

logger = logging.getLogger(__name__)


# (dataset_idx, split, shard_id, source_index, output_name)
_Position = Tuple[int, str, int, int, str]


def result_error(result: Dict[str, Any]) -> str:
    """Return the provider error message, including message-less failures."""
    message = str(result.get("error_message") or "").strip()
    status = str(result.get("status") or "").strip().lower()
    if message:
        return message
    if status in {"error", "errored", "failed", "expired", "canceled", "cancelled"}:
        return f"provider returned status {status}"
    return ""


def _aggregate_batch_mappings(
    records: List[BatchMetadataRecord],
) -> Dict[Tuple[str, str], Dict[str, RequestIdentity]]:
    """Group request identities by ``(config_key, provider batch ID)``.

    Later receipt lines for the same provider batch overwrite earlier entries for
    the same custom ID. Choosing between different batches that cover the same
    row is left to ``collect_and_merge``, which keeps the newest receipt.
    """
    aggregated: Dict[Tuple[str, str], Dict[str, RequestIdentity]] = {}

    for record in records:
        provider_batch_id = record.provider_batch_id
        mapping = record.requests

        if not record.provider or not provider_batch_id or not mapping:
            continue

        key = (config_key(record), provider_batch_id)
        aggregated.setdefault(key, {})

        aggregated[key].update(mapping)

    return aggregated


def _latest_receipt_by_batch(
    records: List[BatchMetadataRecord],
) -> Dict[Tuple[str, str], BatchMetadataRecord]:
    """Keep one receipt per provider batch: the last submitted, then the last read."""
    latest: Dict[Tuple[str, str], BatchMetadataRecord] = {}

    for record in records:
        key = (config_key(record), record.provider_batch_id)
        current = latest.get(key)
        if current is None or record.submitted_at_utc >= current.submitted_at_utc:
            latest[key] = record

    return latest


def fetch_results(
    records: List[BatchMetadataRecord],
    provider_configs: Dict[str, BatchProviderConfig],
) -> Dict[_Position, Dict[str, Any]]:
    """Fetch provider results and keep one per request identity.

    Args:
        records: Parsed receipt metadata containing provider batch references.
        provider_configs: Provider configuration keyed by ``config_key`` (the
            batch_api processor name, or the provider for old receipts).

    Returns:
        Per ``(dataset_idx, split, shard_id, source_index, output_name)``, the
        provider's result row (``generated_text``, or ``error_message`` and
        ``status``, and token usage when reported) with that identity and its
        ``custom_id`` added. A retried shard resubmits its rows under new
        batch ids: the receipt submitted last wins, except that an error never
        replaces an earlier success.

    Raises:
        ValueError: If a receipt references a provider that cannot be resolved.
    """
    pair_to_mapping = _aggregate_batch_mappings(records)
    pair_to_receipt = _latest_receipt_by_batch(records)

    adapters: Dict[str, Any] = {}
    best: Dict[_Position, Tuple[Tuple[bool, str], Dict[str, Any]]] = {}
    for pair, mapping in pair_to_mapping.items():
        key, provider_batch_id = pair
        if key not in provider_configs:
            raise ValueError(f"No provider config found for '{key}'.")
        if key not in adapters:
            adapters[key] = BatchAdapterRegistry.create(provider_configs[key])
        receipt = pair_to_receipt[pair]
        results = adapters[key].retrieve_results(
            provider_batch_id=provider_batch_id, config=provider_configs[key]
        )
        for result_row in results:
            custom_id = str(result_row.get("custom_id", "")).strip()
            identity = mapping.get(custom_id)
            if not custom_id or identity is None:
                continue
            row = {
                "dataset_idx": identity.dataset_idx,
                "split": identity.split,
                "shard_id": receipt.shard_id,
                "source_index": identity.source_index,
                "output_name": identity.output_name,
                **result_row,
                "custom_id": custom_id,
            }
            position: _Position = (
                identity.dataset_idx,
                identity.split,
                receipt.shard_id,
                identity.source_index,
                identity.output_name,
            )
            has_error = bool(result_error(result_row))
            rank = (not has_error, receipt.submitted_at_utc)
            current = best.get(position)
            if current is None or rank >= current[0]:
                best[position] = (rank, row)
    return {position: row for position, (_, row) in best.items()}


def collect_and_merge(
    records: List[BatchMetadataRecord],
    provider_configs: Dict[str, BatchProviderConfig],
    output_path: str,
) -> List[Dict[str, Any]]:
    """Write every request's provider result to a JSONL file, one row per request.

    Rows carry the request identity, ``custom_id``, and the provider's raw
    ``generated_text`` (or ``error_message`` and ``status``) and token usage.
    They are ordered by dataset, split, shard, ``source_index`` and output name.

    Returns:
        The rows written.
    """
    rows = sorted(
        fetch_results(records, provider_configs).values(),
        key=lambda row: (
            row["dataset_idx"],
            row["split"],
            row["shard_id"],
            row["source_index"],
            row["output_name"],
            row["custom_id"],
        ),
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def collect_batches(
    cfg: "MMirageConfig",
    output_path: str,
    metadata_paths: Optional[List[str]] = None,
) -> int:
    """Retrieve every batch referenced by the receipts of ``cfg`` and merge them.

    Args:
        cfg: Loaded MMIRAGE configuration declaring the batch_api processor(s).
        output_path: Destination JSONL path for the merged output.
        metadata_paths: Explicit receipt paths; resolved from the config when omitted.

    Returns:
        Exit code: 0 on success.
    """
    metadata_paths = resolve_metadata_paths(cfg, metadata_paths)
    records = _read_metadata_records(metadata_paths)
    provider_configs = resolve_provider_configs(records, cfg)

    rows = collect_and_merge(records, provider_configs, output_path)
    logger.info(f"Merged {len(rows)} rows and saved to {output_path}")

    input_tokens = sum(row.get("input_tokens", 0) for row in rows)
    output_tokens = sum(row.get("output_tokens", 0) for row in rows)
    if input_tokens or output_tokens:
        logger.info(
            f"Provider usage: {input_tokens} input tokens, {output_tokens} output tokens"
        )
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write every request's raw provider result to a JSONL file. Same as "
            "`mmirage merge --export-jsonl`, without resuming the shards."
        )
    )
    parser.add_argument(
        "--metadata-path",
        nargs="+",
        help=(
            "Path(s) to metadata JSONL receipt file(s). Supports multiple files. "
            "When omitted, uses metadata_output_path from the config batch_api processor blocks "
            "and resolves suffixed receipts like '<base>.text.<run>.jsonl'."
        ),
    )
    parser.add_argument(
        "--output-path",
        required=True,
        help="Path to write merged JSONL output.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    """Run the collector CLI.

    Reads receipt metadata, resolves provider configs from the supplied MMIRAGE
    configuration, and writes the merged JSONL output path passed on the command
    line.
    """
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from mmirage.config.utils import load_mmirage_config

    try:
        return collect_batches(
            load_mmirage_config(args.config),
            args.output_path,
            args.metadata_path,
        )
    except ValueError as exc:
        logger.error(str(exc))
        return 1
    except Exception:
        logger.exception("Collector failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
