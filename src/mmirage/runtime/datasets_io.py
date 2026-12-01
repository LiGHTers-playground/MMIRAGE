"""Dataset sharding, row counts and atomic saves."""

from __future__ import annotations

import logging
import os
import shutil
import socket
import uuid
from typing import List, Optional

from datasets import Dataset, DatasetDict

from mmirage.core.loader.base import BaseDataLoaderConfig, DatasetLike

logger = logging.getLogger(__name__)


def count_rows(ds: DatasetLike) -> int:
    """Count total rows in a dataset or dataset dict."""
    if isinstance(ds, DatasetDict):
        return sum(len(split) for split in ds.values())
    return len(ds)


def drop_empty_splits(ds: DatasetLike) -> Optional[DatasetLike]:
    """Return the dataset without its 0-row splits, or None if nothing is left.

    A 0-row dataset must never reach `save_atomic`: `save_to_disk`
    either fails outright (with an `Image` column) or writes a folder that
    `load_from_disk` cannot reload.
    """
    if isinstance(ds, DatasetDict):
        kept = {name: split for name, split in ds.items() if len(split) > 0}
        dropped = [name for name in ds if name not in kept]
        if dropped:
            logger.info(f"Dropping 0-row split(s) before save: {dropped}")
        return DatasetDict(kept) if kept else None
    return ds if len(ds) > 0 else None


def _shard_split(split_ds: Dataset, num_shards: int, shard_id: int) -> Dataset:
    """Shard a single dataset, returning an empty dataset for out-of-range shards.

    `Dataset.shard` raises `IndexError` when the dataset has fewer rows than
    `num_shards` and `shard_id` falls past its last row.
    """
    if shard_id >= len(split_ds):
        return split_ds.select([])
    return split_ds.shard(num_shards=num_shards, index=shard_id)


def shard_dataset(ds: DatasetLike, num_shards: int, shard_id: int) -> DatasetLike:
    """Shard a dataset or dataset dict."""
    if isinstance(ds, DatasetDict):
        return DatasetDict(
            {
                split: _shard_split(split_ds, num_shards, shard_id)
                for split, split_ds in ds.items()
            }
        )
    return _shard_split(ds, num_shards, shard_id)


def columns_to_remove(ds: Dataset) -> List[str]:
    """Get columns to remove from a dataset (or one split of a dataset dict) if enabled.

    Each split of a `DatasetDict` must be mapped with its own column names:
    `DatasetDict.map(remove_columns=...)` raises when a split lacks a column.
    """
    return ds.column_names


def save_atomic(ds_processed: DatasetLike, out_dir: str):
    """Save dataset atomically via temporary directory + rename."""
    parent_dir = os.path.dirname(out_dir)
    os.makedirs(parent_dir, exist_ok=True)

    tmp_dir = f"{out_dir}.tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)

    ds_processed.save_to_disk(tmp_dir)

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    os.replace(tmp_dir, out_dir)


def dataset_out_dir(shard_idx: int, ds_config: BaseDataLoaderConfig) -> str:
    """Get dataset-specific output directory for a shard."""
    return os.path.join(ds_config.output_dir, f"shard_{shard_idx}")


def cleanup_old_shard_data(out_dir: str):
    """Remove old dataset shard output before retry."""
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
        logger.info(f"Removed old shard output: {out_dir}")
