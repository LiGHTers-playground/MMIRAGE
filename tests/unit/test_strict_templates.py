"""One strict, cached Jinja environment; a row that cannot render is a row error."""

import pytest
from fake_processor import FakeConfig
from jinja2 import UndefinedError

from mmirage.core import templating
from mmirage.core.process.mapper import MMIRAGEMapper
from mmirage.core.process.variables import InputVar, VariableEnvironment
from mmirage.core.writer.renderer import TemplateRenderer

SCHEMA = {"q": "{{ answer.question }}", "n": "{{ n }}"}


def test_each_template_is_compiled_once():
    source = "{{ unique_to_this_test }}"
    before = templating.compile.cache_info()

    for _ in range(3):
        templating.compile(source)

    after = templating.compile.cache_info()
    assert after.misses - before.misses == 1
    assert after.hits - before.hits == 2


def test_a_missing_field_raises_instead_of_rendering_empty():
    renderer = TemplateRenderer(SCHEMA)
    with pytest.raises(UndefinedError):
        renderer.render(VariableEnvironment({"answer": {}, "n": 1}))


def test_the_lenient_renderer_keeps_the_old_empty_rendering():
    renderer = TemplateRenderer(SCHEMA, strict=False)
    row = renderer.render(
        VariableEnvironment({"answer": "__BATCH_SUBMITTED__", "n": 1})
    )
    assert row == {"q": "", "n": "1"}


def _mapper(policy):
    return MMIRAGEMapper(
        processor_configs=[FakeConfig()],
        input_vars=[InputVar(name="answer", key="answer")],
        output_vars=[],
        on_row_error=policy,
    )


ENVS = [
    VariableEnvironment({"answer": {"question": "why"}, "n": 1}),
    VariableEnvironment({"answer": {}, "n": 2}),
]


def test_a_row_that_cannot_render_is_dropped_and_counted():
    mapper = _mapper("drop")
    rows, envs, positions = mapper.render(TemplateRenderer(SCHEMA), ENVS, [0, 1])

    assert rows == [{"q": "why", "n": "1"}]
    assert positions == [0]
    assert mapper.errors_by_output == {"output_schema": 1}


def test_with_keep_null_only_the_keys_that_cannot_render_are_null():
    mapper = _mapper("keep_null")
    rows, envs, positions = mapper.render(TemplateRenderer(SCHEMA), ENVS, [0, 1])

    assert rows[1] == {"q": None, "n": "2"}
    assert positions == [0, 1]
    assert envs[1].error is not None
    assert envs[1].error.output_name == "output_schema"
