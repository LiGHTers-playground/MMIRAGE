"""The one Jinja environment for prompts, filenames and output_schema.

Undefined values are errors (``StrictUndefined``): ``{{ answer.question }}``
on an answer without a ``question`` raises instead of rendering "". Callers
turn that into a row error. Templates are compiled once per string.
"""

from functools import lru_cache
from typing import FrozenSet

from jinja2 import Environment, StrictUndefined, Template, meta

ENV = Environment(undefined=StrictUndefined, autoescape=False)
# Renders undefined values as "", for output_schema rendered on placeholders
# (batch_api outputs before `mmirage merge`).
LENIENT_ENV = Environment(autoescape=False)


@lru_cache(maxsize=None)
def compile(source: str, strict: bool = True) -> Template:  # noqa: A001
    """The compiled template for ``source``, built once per string."""
    return (ENV if strict else LENIENT_ENV).from_string(source)


@lru_cache(maxsize=None)
def undeclared_names(source: str) -> FrozenSet[str]:
    """Top-level variable names ``source`` reads."""
    return frozenset(meta.find_undeclared_variables(ENV.parse(source)))
