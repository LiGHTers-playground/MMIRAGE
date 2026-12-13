"""Paths from the config and the command line, resolved against the project root."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from mmirage.config.schema import MMirageConfig


def non_empty_path(value: str) -> str:
    """Reject a path argument given as an empty or blank string.

    An empty value reads as "flag not passed" further down, which would turn a
    dry run into a real submission.
    """
    if not value.strip():
        raise argparse.ArgumentTypeError("expected a non-empty path")
    return value


def expand_path(path: str, project_root: Optional[str] = None) -> str:
    """Expand environment variables, user home and relative paths."""
    expanded = Path(os.path.expandvars(os.path.expanduser(path)))
    if not expanded.is_absolute() and project_root:
        expanded = Path(project_root) / expanded
    return str(expanded.resolve())


def get_project_root(cfg: MMirageConfig) -> str:
    """Return the configured project root, or the current working directory."""
    project_root = cfg.execution_params.project_root
    if project_root:
        return expand_path(project_root)
    return os.getcwd()
