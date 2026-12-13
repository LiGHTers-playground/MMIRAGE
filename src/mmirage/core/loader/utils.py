"""Utility functions for loading datasets and handling images."""

from __future__ import annotations

from typing import List

from mmirage.core.loader.base import (
    BaseDataLoaderConfig,
    DataLoaderRegistry,
    DatasetLike,
)


def load_datasets_from_configs(
    configs: List[BaseDataLoaderConfig],
) -> List[DatasetLike]:
    """Load multiple datasets from configurations.

    Datasets are returned in config order, so callers can pair them with
    their configs by position. Any failed load aborts the whole call.

    Args:
        configs: List of dataset configuration objects.

    Returns:
        List of Hugging Face Datasets/DatasetDicts.

    Raises:
        RuntimeError: If any dataset fails to load (or its loader returns
            None), or if no configs are given.
    """

    valid_ds: List[DatasetLike] = []
    loader_by_type = {}
    for idx, ds_config in enumerate(configs):
        where = f"dataset at index {idx} (type={ds_config.type!r}, path={getattr(ds_config, 'path', None)!r})"
        try:
            loader = loader_by_type.get(ds_config.type)
            if loader is None:
                loader = DataLoaderRegistry.get_loader(ds_config.type)()
                loader_by_type[ds_config.type] = loader
            ds = loader.from_config(ds_config)
        except Exception as e:
            raise RuntimeError(f"Failed to load {where}: {e}") from e
        if ds is None:
            raise RuntimeError(f"Loader returned no data for {where}")
        valid_ds.append(ds)

    if not valid_ds:
        raise RuntimeError("No valid datasets loaded from the provided configs.")

    return valid_ds
