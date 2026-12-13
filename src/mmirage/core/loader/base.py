"""Base classes and registry for data loaders in MMIRAGE."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Callable, Generic, Optional, Type, TypeVar

from datasets import Dataset, DatasetDict

from mmirage.registry import Registry


@dataclass
class BaseDataLoaderConfig:
    """Base configuration class for data loaders.

    All data loader configurations must inherit from this class and
    specify a type identifier.

    Attributes:
        type: String identifier for the loader type (e.g., "JSONL", "loadable").
        output_dir: Directory path for saving processed output shards.
        image_base_path: Optional base directory for resolving relative image paths in this dataset.
    """

    type: str
    output_dir: str
    image_base_path: Optional[str] = None


C = TypeVar("C", bound=BaseDataLoaderConfig)

DatasetLike = Dataset | DatasetDict


class BaseDataLoader(abc.ABC, Generic[C]):
    """Abstract base class for data loaders.

    Data loaders are responsible for loading datasets from various sources
    (JSONL files, Hugging Face datasets, etc.) and returning them as
    Hugging Face Dataset objects.

    Type Parameters:
        C: The configuration class type for this loader.

    Methods:
        from_config: Load a dataset from the given configuration.
    """

    @abc.abstractmethod
    def from_config(self, ds_config: C) -> Optional[DatasetLike]:
        """Load a dataset from the given configuration.

        Args:
            ds_config: Configuration object for loading the dataset.

        Returns:
            A Hugging Face Dataset or DatasetDict, or None if loading fails.

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        raise NotImplementedError()


class DataLoaderRegistry:
    """Data loader classes, with their configuration classes, by type name.

    Loaders self-register at import time with the ``register`` decorator.
    """

    _loaders: Registry[Type[BaseDataLoader]] = Registry("data loader")
    _configs: Registry[Type[BaseDataLoaderConfig]] = Registry("data loader config")

    @classmethod
    def register(
        cls, name: str, config_cls: Type[BaseDataLoaderConfig]
    ) -> Callable[[Type[BaseDataLoader]], Type[BaseDataLoader]]:
        """Class decorator registering a data loader and its configuration class.

        Args:
            name: String identifier for the loader.
            config_cls: Configuration class associated with this loader.

        Returns:
            Decorator function to register the loader class.
        """

        def inner_register(clazz: Type[BaseDataLoader]) -> Type[BaseDataLoader]:
            cls._configs.register(name, config_cls)
            cls._loaders.register(name, clazz)
            return clazz

        return inner_register

    @classmethod
    def get_loader(cls, name: str) -> Type[BaseDataLoader]:
        """Get a registered loader class by name.

        Raises:
            ValueError: If no loader is registered under the given name.
        """
        return cls._loaders.get(name)

    # Former name, kept for code written against it.
    get_processor = get_loader

    @classmethod
    def get_config_cls(cls, name: str) -> Type[BaseDataLoaderConfig]:
        """Get a registered configuration class by loader name.

        Raises:
            ValueError: If no loader is registered under the given name.
        """
        return cls._configs.get(name)
