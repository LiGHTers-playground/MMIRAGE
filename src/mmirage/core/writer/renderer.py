"""Template renderer for generating output from variable environments."""

import logging
from collections import defaultdict
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set

from jinja2 import TemplateError
from jinja2.nodes import Name, Output
from PIL import Image

from mmirage.core import templating
from mmirage.core.process.variables import VariableEnvironment

logger = logging.getLogger(__name__)


def _template_strings(obj: Any) -> List[str]:
    """Every template string in a nested output_schema value."""
    if isinstance(obj, dict):
        return [s for value in obj.values() for s in _template_strings(value)]
    if isinstance(obj, list):
        return [s for value in obj for s in _template_strings(value)]
    return [obj] if isinstance(obj, str) else []


@lru_cache(maxsize=None)
def _single_variable(s: str) -> Optional[str]:
    """The variable name if ``s`` is exactly ``{{ var }}``, else None."""
    body = templating.ENV.parse(s).body
    if len(body) != 1 or not isinstance(body[0], Output) or len(body[0].nodes) != 1:
        return None
    expr = body[0].nodes[0]
    return expr.name if isinstance(expr, Name) else None


class TemplateRenderer:
    """Renderer for generating output from variable environments using Jinja2 templates.

    Supports nested templates (dicts and lists), optimized handling of
    simple variable references, and proper handling of non-string values
    like PIL Images.

    Attributes:
        output_schema: Dictionary defining the structure of output samples.
    """

    def __init__(self, output_schema: Dict[str, Any], strict: bool = True) -> None:
        """Initialize the template renderer.

        Args:
            output_schema: Dictionary defining the structure of output samples.
                Values can be strings (Jinja2 templates), lists, or dicts.
            strict: Undefined values raise (the default) rather than render as
                "". Lenient rendering is for rows holding batch_api
                placeholders, which have none of their real fields yet.
        """
        self.output_schema = output_schema
        self.strict = strict
        for source in _template_strings(output_schema):
            templating.compile(source, strict)

    def render(self, env: VariableEnvironment) -> Dict[str, Any]:
        """One output row.

        Raises:
            jinja2.TemplateError: If a template reads a value the row lacks.
        """
        return {
            key: self._fill_template_recursive(template_obj, env)
            for key, template_obj in self.output_schema.items()
        }

    def render_lenient(self, env: VariableEnvironment) -> Dict[str, Any]:
        """One output row, with None for each key that cannot be rendered."""
        row: Dict[str, Any] = {}
        for key, template_obj in self.output_schema.items():
            try:
                row[key] = self._fill_template_recursive(template_obj, env)
            except TemplateError:
                row[key] = None
        return row

    def batch_render(self, batch: List[VariableEnvironment]) -> Dict[str, List[Any]]:
        """Render a batch of variable environments.

        Args:
            batch: List of variable environments to render.

        Returns:
            Dictionary mapping output keys to lists of rendered values.
        """
        rendered_batch = defaultdict(list)
        for env in batch:
            for key, value in self.render(env).items():
                rendered_batch[key].append(value)

        return rendered_batch

    def undeclared_variables(self, available: Set[str]) -> Set[str]:
        """Return top-level variable names used by output_schema but not available.

        Args:
            available: Names of the variables that will be defined at render time.

        Returns:
            Names referenced by templates anywhere in output_schema (nested dicts
            and lists included) that are not in ``available``.
        """

        def collect(obj: Any) -> Set[str]:
            if isinstance(obj, dict):
                return set().union(*map(collect, obj.values()))
            if isinstance(obj, list):
                return set().union(*map(collect, obj))
            if isinstance(obj, str):
                return set(templating.undeclared_names(obj))
            return set()

        return collect(self.output_schema) - available

    def is_single_variable_template(self, s: str) -> Optional[str]:
        """The variable name if ``s`` is exactly ``{{ var }}``, else None."""
        return _single_variable(s)

    def _fill_template_recursive(
        self, template_obj: Any, context: VariableEnvironment
    ) -> Any:
        """Recursively fill a template object with values from a variable environment.

        Properly handles non-string values like PIL Images by returning them
        directly when the template is a simple variable reference.

        Args:
            template_obj: Template object (str, dict, list, or other type).
            context: Variable environment containing variable values.

        Returns:
            The rendered object with templates filled with variable values.
        """
        if isinstance(template_obj, dict):
            return {
                k: self._fill_template_recursive(v, context)
                for k, v in template_obj.items()
            }

        elif isinstance(template_obj, list):
            return [self._fill_template_recursive(v, context) for v in template_obj]

        elif isinstance(template_obj, str):
            # Check if this is a simple variable reference like "{{ image }}"
            # If so and it's a special type (PIL Image, etc.), return it directly
            var_name = self.is_single_variable_template(template_obj)
            if var_name is not None:
                value = context.get(var_name)
                # A failed output kept with keep_null stays null, not "None".
                if value is None and context.has_error():
                    return None
                if value is not None:
                    # Preserve PIL Images and other non-string objects
                    if isinstance(value, Image.Image):
                        return value
                    # For complex types that shouldn't be stringified
                    if not isinstance(value, (str, int, float, bool)):
                        return value

            template = templating.compile(template_obj, self.strict)
            return template.render(**context.to_dict())

        else:
            # Non-string, non-dict, non-list: return as-is
            return template_obj
