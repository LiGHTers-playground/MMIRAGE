"""A row that fails is dropped, kept with None, or fails the shard, per on_row_error."""

import pytest
from datasets import Dataset
from fake_processor import FakeConfig, FakeOutputVar

from mmirage.config.schema import ProcessingParams
from mmirage.core.process.mapper import MMIRAGEMapper
from mmirage.core.process.variables import InputVar
from mmirage.core.writer.renderer import TemplateRenderer
from mmirage.runtime.shard_worker import ERRORS_COLUMN, map_split

TEXTS = ["row0", "row1", "row2", "bad", "row4", "row5", "row6", "row7", "row8", "r9"]


def _mapper(policy):
    return MMIRAGEMapper(
        processor_configs=[FakeConfig()],
        input_vars=[InputVar(name="text", key="text")],
        output_vars=[FakeOutputVar(name="n"), FakeOutputVar(name="m")],
        on_row_error=policy,
    )


def _run(policy, texts=TEXTS):
    mapper = _mapper(policy)
    out = map_split(
        Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))}),
        mapper=mapper,
        renderer=TemplateRenderer({"text": "{{ text }}", "n": "{{ n }}"}),
        image_base_path=None,
        batch_size=4,
        remove_columns=False,
        desc="test",
    )
    return mapper, out


def test_drop_removes_the_row_and_counts_it():
    mapper, out = _run("drop")

    assert out["text"] == [t for t in TEXTS if t != "bad"]
    assert out["extra"] == [0, 1, 2, 4, 5, 6, 7, 8, 9]
    assert ERRORS_COLUMN not in out.column_names
    assert mapper.rows_errored == 1
    assert mapper.errors_by_output == {"n": 1}
    assert [str(e) for e in mapper.first_errors] == ["n: ValueError: bad row"]


def test_keep_null_keeps_the_row_in_place_with_none_and_its_error():
    mapper, out = _run("keep_null")

    assert out["text"] == TEXTS
    assert out["extra"] == list(range(10))
    assert out["n"][3] is None
    assert out[ERRORS_COLUMN][3] == "n: ValueError: bad row"
    assert out[ERRORS_COLUMN][0] == ""
    assert mapper.rows_errored == 1


def test_a_row_in_error_skips_the_later_outputs():
    mapper = _mapper("keep_null")
    envs, positions = mapper.rewrite_batch({"text": ["a", "bad", "ccc"]})

    assert positions == [0, 1, 2]
    assert [e.get("m") for e in envs] == [1, None, 3]
    assert mapper.processors["fake_len"].batch_sizes == [3, 2]


def test_fail_fails_on_the_first_row_in_error():
    with pytest.raises(RuntimeError, match="on_row_error: fail .*bad row"):
        _run("fail")


@pytest.mark.parametrize("max_rate,fails", [(0.05, True), (0.1, False)])
def test_the_shard_fails_above_the_error_rate(max_rate, fails):
    mapper, _ = _run("drop")

    if fails:
        with pytest.raises(RuntimeError, match="1 of 10 rows failed"):
            mapper.check_row_errors(10, max_rate)
    else:
        mapper.check_row_errors(10, max_rate)


def test_a_missing_input_key_fails_only_its_row():
    mapper = _mapper("drop")
    envs, positions = mapper.rewrite_batch({"text": ["a", None, "ccc"]})

    assert positions == [0, 2]
    assert mapper.errors_by_output == {"text": 1}
    assert "key 'text' not found" in str(mapper.first_errors[0])


@pytest.mark.parametrize(
    "field,value", [("on_row_error", "skip"), ("max_row_error_rate", 1.5)]
)
def test_bad_policy_values_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        ProcessingParams(inputs=[], outputs=[], output_schema={}, **{field: value})


def test_keep_null_renders_unread_inputs_as_null():
    mapper = MMIRAGEMapper(
        processor_configs=[],
        input_vars=[
            InputVar(name="first", key="first"),
            InputVar(name="later", key="later"),
        ],
        output_vars=[],
        on_row_error="keep_null",
    )
    out = map_split(
        Dataset.from_dict({"first": [None], "later": ["value"]}),
        mapper=mapper,
        renderer=TemplateRenderer({"later": "{{ later }}"}),
        image_base_path=None,
        batch_size=1,
        remove_columns=True,
        desc="test",
    )
    assert out["later"] == [None]
