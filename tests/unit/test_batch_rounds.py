"""batch_api outputs split the pipeline into rounds around the provider batches."""

import json
import sys

import pytest
import yaml
from datasets import load_from_disk

from mmirage import shard_process
from mmirage.core.process.processors.batch_api.config import BatchApiOutputVar
from mmirage.core.process.processors.custom.config import CustomOutputVar
from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.processors.llm.config import LLMOutputVar
from mmirage.core.process.variables import InputVar
from mmirage.runtime import rounds
from mmirage.shard_utils import read_status, shard_state_dir

TEXT = InputVar(name="text", key="text")


def _batch(name, prompt="{{ text }}"):
    return BatchApiOutputVar(name=name, type="batch_api", prompt=prompt)


def _llm(name, prompt):
    return LLMOutputVar(name=name, type="llm", prompt=prompt)


@pytest.mark.parametrize(
    "outputs,end",
    [
        ([_batch("a"), _batch("b")], 2),  # independent: both in the first round
        ([_batch("a"), _llm("x", "{{ a }}")], 1),
        ([_batch("a"), _llm("x", "{{ text }}"), _llm("y", "{{ a }}")], 2),
        ([_batch("a"), FilterStep(predicate="a != ''")], 1),
        ([_batch("a"), FilterStep(predicate="text != ''")], 2),
        ([_batch("a"), CustomOutputVar(name="c")], 1),  # reads every variable
        ([CustomOutputVar(name="c"), _batch("a")], 2),
    ],
)
def test_a_round_ends_at_the_first_output_reading_a_pending_result(outputs, end):
    assert rounds.round_end([TEXT], outputs, 0) == end


def test_the_next_round_can_read_the_injected_results():
    outputs = [_batch("a"), _llm("x", "{{ a }}"), _batch("b", "{{ x }}")]

    assert rounds.round_end([TEXT], outputs, 1) == 3
    assert rounds.pending_outputs(outputs, 1, 3) == ["b"]


def write_config(tmp_path, outputs, output_schema, texts, remove_columns=False):
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(json.dumps({"text": t, "extra": i}) + "\n" for i, t in enumerate(texts))
    )
    cfg = {
        "processors": [
            {
                "type": "batch_api",
                "provider": "unit",
                "metadata_output_path": str(tmp_path / "meta.jsonl"),
            }
        ],
        "loading_params": {
            "num_shards": 1,
            "batch_size": 2,
            "state_dir": str(tmp_path / "state"),
            "datasets": [
                {
                    "type": "JSONL",
                    "path": str(data),
                    "output_dir": str(tmp_path / "out"),
                }
            ],
        },
        "execution_params": {"mode": "local"},
        "processing_params": {
            "inputs": [{"name": "text", "key": "text"}],
            "outputs": outputs,
            "output_schema": output_schema,
            "remove_columns": remove_columns,
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def run_shard(monkeypatch, config_path):
    monkeypatch.setattr(
        sys, "argv", ["shard_process", "--config", config_path, "--shard-id", "0"]
    )
    shard_process.main()


ANSWER = [{"name": "answer", "type": "batch_api", "prompt": "Q: {{ text }}"}]


def test_run_saves_each_row_and_waits_for_the_batch(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(
        tmp_path, ANSWER, {"q": "{{ text }}", "a": "{{ answer }}"}, ["a", "b", "c"]
    )

    run_shard(monkeypatch, config)

    status = read_status(shard_state_dir(0, str(tmp_path / "state")))
    assert status.status == "awaiting_batch"
    assert status.awaiting == {"next_output": 1, "pending": ["answer"]}
    assert not (tmp_path / "out" / "shard_0").exists()
    state = load_from_disk(rounds.state_dir(str(tmp_path / "out"), 0))
    assert state.column_names == ["text", "extra", *rounds.STATE_COLUMNS]
    assert state[rounds.ROW_COLUMN] == [0, 1, 2]
    env = rounds.decode(state[rounds.ENV_COLUMN][1])
    assert env.get("text") == "b"
    assert env.get("answer").startswith("__BATCH_SUBMITTED__:answer-")


def test_export_prompts_finishes_without_state_or_output(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, {"a": "{{ answer }}"}, ["a"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shard_process",
            "--config",
            config,
            "--shard-id",
            "0",
            "--export-prompts",
            str(tmp_path / "prompts.jsonl"),
        ],
    )
    shard_process.main()
    assert list(tmp_path.glob("prompts.*.jsonl"))
    assert read_status(shard_state_dir(0, str(tmp_path / "state"))).status == "dry_run"
    assert not (tmp_path / "out" / "state" / "shard_0").exists()
    assert not (tmp_path / "out" / "shard_0").exists()


def test_a_dry_run_refuses_a_shard_waiting_for_batches(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, {"a": "{{ answer }}"}, ["a"])
    run_shard(monkeypatch, config)
    status_path = tmp_path / "state" / "shard_0" / "status.json"
    before = status_path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shard_process",
            "--config",
            config,
            "--shard-id",
            "0",
            "--export-prompts",
            str(tmp_path / "prompts.jsonl"),
        ],
    )

    with pytest.raises(RuntimeError, match="waits for provider batches"):
        shard_process.main()

    assert status_path.read_bytes() == before
    assert (tmp_path / "out" / "state" / "shard_0").exists()
