"""MMIRAGE - Modular Multimodal Intelligent Reformatting and Augmentation Generation Engine.

A platform for processing datasets using generative models including
vision-language models (VLMs).
"""

from __future__ import annotations

__version__ = "0.1.4"

from mmirage.config.load import load_mmirage_config
from mmirage.config.schema import LoadingParams, MMirageConfig, ProcessingParams

# Keep in step with requires-python in pyproject.toml.
REQUIRES_PYTHON = (3, 12)

__all__ = [
    "MMirageConfig",
    "ProcessingParams",
    "LoadingParams",
    "load_mmirage_config",
    "__version__",
]
