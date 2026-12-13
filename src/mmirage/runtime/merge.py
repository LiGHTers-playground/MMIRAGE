"""Merge processed dataset shards."""

import argparse
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

from mmirage.config.schema import MMirageConfig
from mmirage.core.loader.base import DatasetLike
from mmirage.runtime.datasets_io import (
    cleanup_old_shard_data,
    count_rows,
    save_atomic,
)
from mmirage.runtime.state import (
    read_status,
    shard_state_dir,
)

logger = logging.getLogger(__name__)


@dataclass
class MergeReport:
    """Summary of a merge operation for one dataset directory."""

    dataset_name: str
    input_dir: str
    output_dir: str
    used_shards: int
    merged_rows: int
    skipped_invalid_dirs: int
    skipped_zero_rows: int


def _validate_safe_output_dir(dataset_dir: str, output_dir: str) -> None:
    """Reject output paths that could delete input data.

    We forbid output directories that are the same as, or ancestors of,
    the input dataset directory. This prevents accidental deletion when
    clearing pre-existing output_dir before writing merged data.
    """
    dataset_real = os.path.realpath(os.path.abspath(dataset_dir))
    output_real = os.path.realpath(os.path.abspath(output_dir))

    if output_real == dataset_real:
        raise RuntimeError(
            "Unsafe merge output path: output_dir equals dataset_dir "
            f"(dataset_dir={dataset_real}, output_dir={output_real})."
        )

    try:
        common = os.path.commonpath([dataset_real, output_real])
    except ValueError:
        # Different drives (Windows) -> no ancestor relationship possible
        return

    if common == output_real:
        raise RuntimeError(
            "Unsafe merge output path: output_dir contains dataset_dir "
            f"(dataset_dir={dataset_real}, output_dir={output_real})."
        )


def _list_shard_dirs(dataset_dir: str) -> List[str]:
    """List shard directories in a dataset directory."""
    shard_dirs: List[str] = []
    for name in os.listdir(dataset_dir):
        if not name.startswith("shard_"):
            continue
        # Only accept canonical shard directories of the form "shard_<int>"
        # and explicitly skip atomic-save temp dirs like
        # "shard_0.tmp.<host>.<pid>.<uuid>".
        if ".tmp" in name:
            continue
        suffix = name[len("shard_") :]
        if not suffix.isdigit():
            continue
        path = os.path.join(dataset_dir, name)
        if os.path.isdir(path):
            shard_dirs.append(path)

    def _shard_key(path: str) -> int:
        base = os.path.basename(path)
        suffix = base.removeprefix("shard_")
        return int(suffix) if suffix.isdigit() else 0

    shard_dirs.sort(key=_shard_key)
    return shard_dirs


def _dataset_dirs(input_dir: str) -> List[str]:
    """Find dataset directories containing shard folders."""
    candidates: List[str] = []
    for name in os.listdir(input_dir):
        path = os.path.join(input_dir, name)
        if not os.path.isdir(path):
            continue
        if _list_shard_dirs(path):
            candidates.append(path)
    return sorted(candidates)


def _validate_input_dir(path: str, arg_name: str) -> None:
    """Ensure a user-provided input path exists and is a directory."""
    normalized = os.path.abspath(os.path.expandvars(os.path.expanduser(path)))
    if not os.path.isdir(normalized):
        raise RuntimeError(
            f"{arg_name} does not exist or is not a directory: {normalized}"
        )


def _configure_logging(level: str) -> None:
    """Configure logging for direct module execution.

    Keeps existing logging configuration intact when this module is invoked
    from another CLI entrypoint that already configured handlers.
    """
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _merge_datasetdict(shard_dsets: List[DatasetDict]) -> DatasetDict:
    """Merge multiple DatasetDicts by concatenating each split."""
    split_names = sorted({split for ds in shard_dsets for split in ds.keys()})
    merged: Dict[str, Dataset] = {}
    for split in split_names:
        split_dsets = [ds[split] for ds in shard_dsets if split in ds]
        if not split_dsets:
            continue
        merged[str(split)] = concatenate_datasets(split_dsets)
    if not merged:
        raise RuntimeError("All splits were empty after merging.")
    return DatasetDict(**merged)


def _merge_shards(shard_dsets: List[DatasetLike]) -> DatasetLike:
    """Merge shard datasets into a single dataset."""
    if not shard_dsets:
        raise RuntimeError("No shard datasets to merge.")
    if all(isinstance(ds, DatasetDict) for ds in shard_dsets):
        return _merge_datasetdict(
            [ds for ds in shard_dsets if isinstance(ds, DatasetDict)]
        )
    if any(isinstance(ds, DatasetDict) for ds in shard_dsets):
        raise RuntimeError("Cannot merge mix of Dataset and DatasetDict shards.")
    return concatenate_datasets([ds for ds in shard_dsets if isinstance(ds, Dataset)])


def merge_dataset_dir(
    dataset_dir: str, output_dir: str, successful_shards: Optional[List[int]] = None
) -> MergeReport:
    """Merge one dataset directory containing shard_* folders.

    Args:
        dataset_dir: Input directory containing shard_* folders.
        output_dir: Destination directory for merged dataset.

    Returns:
        MergeReport with summary details.
    """
    dataset_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(dataset_dir)))
    normalized_output_dir = os.path.abspath(
        os.path.expandvars(os.path.expanduser(output_dir))
    )
    _validate_input_dir(dataset_dir, "dataset_dir")
    _validate_safe_output_dir(dataset_dir, normalized_output_dir)

    shard_dirs = _list_shard_dirs(dataset_dir)
    if successful_shards is not None:
        shard_dirs = [
            path
            for path in shard_dirs
            if int(os.path.basename(path).removeprefix("shard_")) in successful_shards
        ]
    if not shard_dirs:
        raise RuntimeError(
            f"No shard_* folders found in {dataset_dir}. "
            "A shard that wrote 0 rows creates no shard_* folder; "
            "see rows_written in `mmirage stats`."
        )

    shard_dsets: List[DatasetLike] = []
    skipped_invalid_dirs = 0
    skipped_zero_rows = 0

    for shard_dir in shard_dirs:
        try:
            ds = load_from_disk(shard_dir)
        except FileNotFoundError as e:
            logger.warning(
                f"{shard_dir} is not a valid HF dataset directory, skipping. "
                f"Reason: {e}"
            )
            skipped_invalid_dirs += 1
            continue

        row_count = count_rows(ds)
        if row_count == 0:
            logger.warning(f"Shard dataset has 0 rows, skipping: {shard_dir}")
            skipped_zero_rows += 1
            continue

        logger.info(f"Using {os.path.basename(shard_dir)} with {row_count} rows.")
        shard_dsets.append(ds)

    if not shard_dsets:
        raise RuntimeError(
            f"No non-empty shards found in {dataset_dir}. "
            f"empty/invalid dirs: {skipped_invalid_dirs}, "
            f"zero-row datasets: {skipped_zero_rows}. "
            "A shard that wrote 0 rows creates no shard_* folder; "
            "see rows_written in `mmirage stats`."
        )

    ds_merged = _merge_shards(shard_dsets)
    merged_rows = count_rows(ds_merged)

    save_atomic(ds_merged, normalized_output_dir)

    dataset_name = os.path.basename(os.path.normpath(dataset_dir))
    return MergeReport(
        dataset_name=dataset_name,
        input_dir=dataset_dir,
        output_dir=normalized_output_dir,
        used_shards=len(shard_dsets),
        merged_rows=merged_rows,
        skipped_invalid_dirs=skipped_invalid_dirs,
        skipped_zero_rows=skipped_zero_rows,
    )


def merge_input_dir(input_dir: str, output_dir: str) -> List[MergeReport]:
    """Merge all shard datasets found under an input directory.

    The input can be either:
    - one dataset dir containing shard_* folders directly
    - a parent dir containing multiple dataset subdirectories, each with shard_*
    """
    input_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(input_dir)))
    output_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(output_dir)))
    _validate_input_dir(input_dir, "input_dir")

    root_shards = _list_shard_dirs(input_dir)
    dataset_dirs = _dataset_dirs(input_dir)

    # If shards are present at the input root, treat it as a single dataset.
    # This avoids accidentally picking internal subdirectories (for example
    # pipeline state folders that may also contain shard_* entries).
    if root_shards:
        dataset_dirs = [input_dir]

    if not dataset_dirs:
        raise RuntimeError(
            f"No dataset directories with shard_* folders found in {input_dir}."
        )

    reports: List[MergeReport] = []
    for dataset_dir in dataset_dirs:
        if dataset_dir == input_dir:
            ds_output_dir = output_dir
        else:
            dataset_name = os.path.basename(dataset_dir)
            ds_output_dir = os.path.join(output_dir, dataset_name)

        reports.append(merge_dataset_dir(dataset_dir, ds_output_dir))

    return reports


def assert_all_shards_succeeded(cfg: MMirageConfig) -> None:
    """Raise unless every shard's status.json says ``success``.

    Raises:
        RuntimeError: Listing each shard that is missing, running or failed.
    """
    state_root = cfg.loading_params.get_state_root()
    unfinished = {}
    for shard_id in range(cfg.loading_params.get_num_shards()):
        status = read_status(shard_state_dir(shard_id, state_root)).status
        if status != "success":
            unfinished[shard_id] = status
    if unfinished:
        detail = ", ".join(
            f"{shard_id} ({status})" for shard_id, status in unfinished.items()
        )
        raise RuntimeError(
            f"Not every shard succeeded: {detail}. Run the missing shards, or "
            "pass --allow-partial to merge the shards that succeeded."
        )


def merge_from_config(
    cfg: MMirageConfig,
    output_root: Optional[str] = None,
    allow_partial: bool = False,
) -> List[MergeReport]:
    """Merge shard outputs described in config.loading_params.datasets.

    Args:
        cfg: Loaded MMIRAGE config.
        output_root: Optional destination root. If omitted, each dataset writes
            into <dataset.output_dir>/merged.
        allow_partial: Merge even if some shards did not succeed, instead of
            raising.

    Returns:
        Merge reports for each dataset entry.

    Raises:
        RuntimeError: If a shard did not succeed and ``allow_partial`` is false.
    """
    all_succeeded = True
    try:
        assert_all_shards_succeeded(cfg)
    except RuntimeError as exc:
        if not allow_partial:
            raise
        all_succeeded = False
        logger.warning("Merging a partial dataset: %s", exc)
    reports: List[MergeReport] = []
    datasets = cfg.loading_params.datasets
    if not datasets:
        raise RuntimeError("No datasets configured in loading_params.datasets.")
    state_root = cfg.loading_params.get_state_root()
    successful_shards = [
        shard_id
        for shard_id in range(cfg.loading_params.get_num_shards())
        if read_status(shard_state_dir(shard_id, state_root)).status == "success"
    ]

    dataset_names = [
        os.path.basename(os.path.normpath(ds_config.output_dir)) or f"dataset_{index}"
        for index, ds_config in enumerate(datasets)
    ]
    name_counts: Dict[str, int] = {}
    for dataset_name in dataset_names:
        name_counts[dataset_name] = name_counts.get(dataset_name, 0) + 1

    for index, ds_config in enumerate(datasets):
        dataset_dir = ds_config.output_dir
        dataset_name = dataset_names[index]
        if output_root is None:
            output_dir = os.path.join(dataset_dir, "merged")
        else:
            folder_name = dataset_name
            if name_counts[dataset_name] > 1:
                folder_name = f"{dataset_name}_{index}"
            output_dir = os.path.join(output_root, folder_name)

        if all_succeeded and not _has_shard_dirs(dataset_dir, successful_shards):
            for shard_id in successful_shards:
                stats = read_status(shard_state_dir(shard_id, state_root)).stats
                counts = stats.rows_written_by_dataset if stats else None
                if counts is None or index >= len(counts):
                    raise RuntimeError(
                        f"Dataset {dataset_name}: shard outputs are missing "
                        f"(shard {shard_id} has no row count for this dataset)."
                    )
                if counts[index] != 0:
                    raise RuntimeError(
                        f"Dataset {dataset_name}: shard outputs are missing "
                        f"(shard {shard_id} wrote {counts[index]} rows)."
                    )
            _validate_safe_output_dir(dataset_dir, output_dir)
            cleanup_old_shard_data(output_dir)
            logger.info(
                "Dataset %s has no rows: every shard succeeded and wrote 0 rows "
                "for it; nothing to merge.",
                dataset_name,
            )
            reports.append(
                MergeReport(
                    dataset_name=dataset_name,
                    input_dir=dataset_dir,
                    output_dir="",
                    used_shards=0,
                    merged_rows=0,
                    skipped_invalid_dirs=0,
                    skipped_zero_rows=0,
                )
            )
            continue

        reports.append(merge_dataset_dir(dataset_dir, output_dir, successful_shards))

    return reports


def _has_shard_dirs(dataset_dir: str, successful_shards: List[int]) -> bool:
    """Whether ``dataset_dir`` holds a successful shard's folder."""
    path = os.path.abspath(os.path.expandvars(os.path.expanduser(dataset_dir)))
    return os.path.isdir(path) and any(
        int(os.path.basename(shard).removeprefix("shard_")) in successful_shards
        for shard in _list_shard_dirs(path)
    )


def main():
    """CLI entrypoint for directory-based shard merging.
    Scans --input-dir for dataset subdirectories containing shard_* folders.
    For each dataset directory, merges shard datasets and writes directly to
    the provided `--output-dir`.
    """
    ap = argparse.ArgumentParser("Merge processed shard datasets into HF datasets.")
    ap.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing dataset subdirectories with shard_* folders.",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write merged datasets into.",
    )
    ap.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level for merge summaries.",
    )
    args = ap.parse_args()
    _configure_logging(args.log_level)

    reports = merge_input_dir(args.input_dir, args.output_dir)
    for report in reports:
        skipped_total = report.skipped_invalid_dirs + report.skipped_zero_rows
        logger.info(
            f"Concatenated {report.used_shards} shards for {report.dataset_name} "
            f"with {report.merged_rows} rows.\n"
            f"     Output: {report.output_dir}\n"
            f"     Skipped shards: {skipped_total} total "
            f"(empty/invalid dir: {report.skipped_invalid_dirs}, "
            f"zero rows: {report.skipped_zero_rows})."
        )


if __name__ == "__main__":
    main()
