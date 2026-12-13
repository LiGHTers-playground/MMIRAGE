"""batch_api outputs split the pipeline into rounds around the provider batches."""

import json
import sys
from types import SimpleNamespace

import pytest
import yaml
from datasets import load_from_disk

from mmirage.core.process.processors.batch_api.config import BatchApiOutputVar
from mmirage.core.process.processors.custom.config import CustomOutputVar
from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.processors.llm.config import LLMOutputVar
from mmirage.core.process.variables import InputVar, VariableEnvironment
from mmirage.runtime import rounds
from mmirage.runtime import shard_worker as shard_process
from mmirage.runtime.resume import parse_result
from mmirage.runtime.state import (
    read_status,
    shard_state_dir,
)

TEXT = InputVar(name="text", key="text")


def _batch(name, prompt="{{ text }}"):
    return BatchApiOutputVar(name=name, type="batch_api", prompt=prompt)


def _llm(name, prompt):
    return LLMOutputVar(name=name, type="llm", prompt=prompt)


@pytest.mark.parametrize(
    "status", ["error", "errored", "failed", "expired", "canceled", "cancelled"]
)
def test_provider_error_status_without_message_is_a_row_error(status):
    env = parse_result(VariableEnvironment({}), _batch("a"), {"status": status})
    assert env.has_error()
    assert status in str(env.error)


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
    assert status.awaiting["next_output"] == 1
    assert status.awaiting["pending"] == ["answer"]
    assert status.awaiting["run_id"]
    assert status.awaiting["datasets"] == [0]
    receipts = [
        json.loads(line)
        for path in tmp_path.glob("meta.*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert all(r["run_id"] == status.awaiting["run_id"] for r in receipts)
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
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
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


def test_dry_run_refuses_to_replace_pending_batch_state(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
    run_shard(monkeypatch, config)
    status_path = tmp_path / "state" / "shard_0" / "status.json"
    before_status = status_path.read_bytes()
    state_path = tmp_path / "out" / "state" / "shard_0"
    before_state = {
        path.relative_to(state_path): path.read_bytes()
        for path in state_path.rglob("*")
        if path.is_file()
    }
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
    with pytest.raises(RuntimeError, match="waits for provider batches.*mmirage merge"):
        shard_process.main()
    assert status_path.read_bytes() == before_status
    assert {
        path.relative_to(state_path): path.read_bytes()
        for path in state_path.rglob("*")
        if path.is_file()
    } == before_state
    assert not list(tmp_path.glob("prompts.*.jsonl"))
    assert merge(tmp_path, monkeypatch, config, lambda row, output: "answer")
    assert load_from_disk(str(tmp_path / "out" / "shard_0"))["a"] == ["answer"]


def test_dry_run_preserves_previous_output_and_cannot_merge(
    tmp_path, monkeypatch, unit_provider
):
    from mmirage.cli_utils.status import check_failed_shards, status_exit_code
    from mmirage.config.load import load_mmirage_config
    from mmirage.runtime.merge import merge_from_config

    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
    run_shard(monkeypatch, config)
    assert merge(tmp_path, monkeypatch, config, lambda row, output: "answer")
    output = tmp_path / "out" / "shard_0"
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
    assert load_from_disk(str(output))["a"] == ["answer"]
    cfg = load_mmirage_config(config)
    failed, summary = check_failed_shards(cfg)
    assert not failed and summary.dry_run == 1
    assert status_exit_code(failed, summary) == 0
    with pytest.raises(RuntimeError, match=r"0 \(dry_run\)"):
        merge_from_config(cfg)


class FakeProvider:
    """Answers each request of the receipts in ``tmp_path`` with ``answer(row, output)``."""

    def __init__(self, tmp_path, answer):
        self.tmp_path = tmp_path
        self.answer = answer

    def __call__(self, config):  # stands in for BatchAdapterRegistry.create
        return self

    def retrieve_results(self, provider_batch_id, config):
        results = []
        for path in self.tmp_path.glob("meta.*.jsonl"):
            for line in path.read_text().splitlines():
                receipt = json.loads(line)
                if receipt["provider_batch_id"] != provider_batch_id:
                    continue
                for custom_id, identity in receipt["requests"].items():
                    text = self.answer(
                        identity["source_index"], identity["output_name"]
                    )
                    if text is None:
                        results.append(
                            {"custom_id": custom_id, "error_message": "refused"}
                        )
                    elif text is not ...:
                        results.append({"custom_id": custom_id, "generated_text": text})
        return results


def merge(tmp_path, monkeypatch, config_path, answer, **kwargs):
    from mmirage.config.load import load_mmirage_config
    from mmirage.runtime.resume import resume_batches

    # Only the collector's lookups: a later round still submits through the
    # unit provider's adapter.
    monkeypatch.setattr(
        "mmirage.core.process.batch.collector.BatchAdapterRegistry",
        SimpleNamespace(create=FakeProvider(tmp_path, answer)),
    )
    return resume_batches(load_mmirage_config(config_path), **kwargs)


SCHEMA = {"q": "{{ text }}", "a": "{{ answer }}"}


def test_named_batch_processors_resume_with_their_own_config(
    tmp_path, monkeypatch, unit_provider
):
    from mmirage.config.load import load_mmirage_config
    from mmirage.runtime.resume import resume_batches

    outputs = [
        {
            "name": "a",
            "type": "batch_api",
            "processor": "first",
            "prompt": "{{ text }}",
        },
        {
            "name": "b",
            "type": "batch_api",
            "processor": "second",
            "prompt": "{{ text }}",
        },
    ]
    config = write_config(tmp_path, outputs, {"a": "{{ a }}", "b": "{{ b }}"}, ["x"])
    raw = yaml.safe_load(open(config))
    raw["processors"] = [
        {
            "type": "batch_api",
            "name": name,
            "provider": "unit",
            "unit_setting": setting,
            "metadata_output_path": str(tmp_path / "meta.jsonl"),
        }
        for name, setting in [("first", "one"), ("second", "two")]
    ]
    open(config, "w").write(yaml.safe_dump(raw))
    run_shard(monkeypatch, config)

    class ConfigProvider(FakeProvider):
        def retrieve_results(self, provider_batch_id, config):
            self.answer = lambda row, output: config.unit_setting
            return super().retrieve_results(provider_batch_id, config)

    monkeypatch.setattr(
        "mmirage.core.process.batch.collector.BatchAdapterRegistry",
        SimpleNamespace(create=ConfigProvider(tmp_path, None)),
    )
    assert resume_batches(load_mmirage_config(config))
    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert out["a"] == ["one"]
    assert out["b"] == ["two"]


def test_merge_injects_the_results_and_renders_the_shard(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a", "b", "c"])
    run_shard(monkeypatch, config)

    assert merge(tmp_path, monkeypatch, config, lambda row, out: f"ans{row}")

    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert out.to_dict() == {
        "text": ["a", "b", "c"],
        "extra": [0, 1, 2],
        "q": ["a", "b", "c"],
        "a": ["ans0", "ans1", "ans2"],
    }
    status = read_status(shard_state_dir(0, str(tmp_path / "state")))
    assert status.status == "success"
    assert status.stats.rows_written == 3
    assert status.stats.rows_written_by_dataset == [3]
    assert not (tmp_path / "out" / "state" / "shard_0").exists()


def test_resume_crash_before_status_keeps_state_and_allows_retry(
    tmp_path, monkeypatch, unit_provider
):
    from mmirage.runtime import resume

    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
    run_shard(monkeypatch, config)
    state = tmp_path / "out" / "state" / "shard_0"
    with monkeypatch.context() as patch:

        def crash(*args, **kwargs):
            raise RuntimeError("crash before status")

        patch.setattr(resume, "mark_success", crash)
        with pytest.raises(RuntimeError, match="crash before status"):
            merge(tmp_path, patch, config, lambda row, output: "answer")
    assert state.exists()
    assert load_from_disk(str(tmp_path / "out" / "shard_0"))["a"] == ["answer"]
    assert (
        read_status(shard_state_dir(0, str(tmp_path / "state"))).status
        == "awaiting_batch"
    )
    assert merge(tmp_path, monkeypatch, config, lambda row, output: "answer")
    assert not state.exists()
    assert load_from_disk(str(tmp_path / "out" / "shard_0"))["a"] == ["answer"]


def test_resume_refuses_missing_expected_state(tmp_path, monkeypatch, unit_provider):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
    run_shard(monkeypatch, config)
    state = tmp_path / "out" / "state" / "shard_0"
    state.rename(state.with_name("saved_elsewhere"))
    with pytest.raises(
        RuntimeError, match="dataset 0: expected state directory is missing"
    ):
        merge(
            tmp_path,
            monkeypatch,
            config,
            lambda row, output: "answer",
            allow_partial=True,
        )
    assert (
        read_status(shard_state_dir(0, str(tmp_path / "state"))).status
        == "awaiting_batch"
    )


def test_next_round_crash_keeps_previous_round_state(
    tmp_path, monkeypatch, unit_provider
):
    from mmirage.runtime import resume

    outputs = ANSWER + [
        {"name": "final", "type": "batch_api", "prompt": "{{ answer }}"}
    ]
    config = write_config(tmp_path, outputs, {"f": "{{ final }}"}, ["a"])
    run_shard(monkeypatch, config)
    state = tmp_path / "out" / "state" / "shard_0"
    with monkeypatch.context() as patch:

        def crash(*args, **kwargs):
            raise RuntimeError("crash before status")

        patch.setattr(resume, "mark_success", crash)
        with pytest.raises(RuntimeError, match="crash before status"):
            merge(tmp_path, patch, config, lambda row, output: "answer")
    assert state.exists()
    assert not merge(tmp_path, monkeypatch, config, lambda row, output: "answer")
    assert not state.exists()
    assert merge(tmp_path, monkeypatch, config, lambda row, output: "final")
    assert load_from_disk(str(tmp_path / "out" / "shard_0"))["f"] == ["final"]


def test_resume_rejects_a_filter_that_errors_on_every_row(
    tmp_path, monkeypatch, unit_provider
):
    outputs = ANSWER + [{"type": "filter", "predicate": "answer.missing"}]
    config = write_config(tmp_path, outputs, SCHEMA, ["a", "b"])
    run_shard(monkeypatch, config)
    with pytest.raises(RuntimeError, match="Filter"):
        merge(tmp_path, monkeypatch, config, lambda row, out: "ok")


def test_a_provider_error_is_a_row_error(tmp_path, monkeypatch, unit_provider):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a", "b", "c"] * 40)
    run_shard(monkeypatch, config)

    merge(tmp_path, monkeypatch, config, lambda row, out: None if row == 1 else "ok")

    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert len(out) == 119
    status = read_status(shard_state_dir(0, str(tmp_path / "state")))
    assert status.stats.rows_errored == 1
    assert status.stats.errors_by_output == {"answer": 1}


def test_resume_all_rows_failed_before_submission_without_receipts(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, SCHEMA, [None])
    raw = yaml.safe_load(open(config))
    raw["processing_params"]["on_row_error"] = "keep_null"
    raw["processing_params"]["max_row_error_rate"] = 1.0
    open(config, "w").write(yaml.safe_dump(raw))
    run_shard(monkeypatch, config)
    assert not list(tmp_path.glob("meta.*.jsonl"))
    assert merge(tmp_path, monkeypatch, config, lambda row, out: "unexpected")
    output = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert output["q"] == [None]
    assert output["a"] == [None]
    assert read_status(shard_state_dir(0, str(tmp_path / "state"))).status == "success"


def test_resume_no_receipts_still_checks_missing_results(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
    raw = yaml.safe_load(open(config))
    raw["processing_params"]["on_row_error"] = "keep_null"
    raw["processing_params"]["max_row_error_rate"] = 1.0
    open(config, "w").write(yaml.safe_dump(raw))
    run_shard(monkeypatch, config)
    for path in tmp_path.glob("meta.*.jsonl"):
        path.rename(path.with_suffix(".saved"))
    with pytest.raises(FileNotFoundError):
        merge(
            tmp_path,
            monkeypatch,
            config,
            lambda row, out: "unexpected",
            metadata_paths=[str(tmp_path / "missing.jsonl")],
        )
    with pytest.raises(RuntimeError, match="1 batch request"):
        merge(tmp_path, monkeypatch, config, lambda row, out: "unexpected")
    assert merge(
        tmp_path, monkeypatch, config, lambda row, out: "unexpected", allow_partial=True
    )
    assert load_from_disk(str(tmp_path / "out" / "shard_0"))["a"] == [None]


def test_rerun_uses_only_its_own_receipts(tmp_path, monkeypatch, unit_provider):
    from mmirage.config.load import load_mmirage_config
    from mmirage.runtime.resume import resume_batches

    config = write_config(tmp_path, ANSWER, SCHEMA, ["old"])
    raw = yaml.safe_load(open(config))
    raw["processing_params"]["on_row_error"] = "keep_null"
    raw["processing_params"]["max_row_error_rate"] = 1.0
    open(config, "w").write(yaml.safe_dump(raw))
    run_shard(monkeypatch, config)
    state_dir = shard_state_dir(0, str(tmp_path / "state"))
    old_run = read_status(state_dir).awaiting["run_id"]
    (tmp_path / "data.jsonl").write_text('{"text":"new","extra":0}\n')
    run_shard(monkeypatch, config)
    new_run = read_status(state_dir).awaiting["run_id"]
    assert old_run != new_run

    calls = []

    class Provider(FakeProvider):
        def retrieve_results(self, provider_batch_id, config):
            calls.append(provider_batch_id)
            return super().retrieve_results(provider_batch_id, config)

    provider = Provider(tmp_path, lambda row, output: None)
    monkeypatch.setattr(
        "mmirage.core.process.batch.collector.BatchAdapterRegistry",
        SimpleNamespace(create=provider),
    )
    assert resume_batches(load_mmirage_config(config))
    records = [
        json.loads(line)
        for path in tmp_path.glob("meta.*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert {r["run_id"] for r in records} == {old_run, new_run}
    assert set(calls) == {
        r["provider_batch_id"] for r in records if r["run_id"] == new_run
    }
    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert out["q"] == ["new"]
    assert out["a"] == [None]


def test_resume_accepts_legacy_status_and_receipts(
    tmp_path, monkeypatch, unit_provider
):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["old"])
    run_shard(monkeypatch, config)
    status_path = tmp_path / "state" / "shard_0" / "status.json"
    status = json.loads(status_path.read_text())
    status["awaiting"].pop("run_id")
    status_path.write_text(json.dumps(status))
    for path in tmp_path.glob("meta.*.jsonl"):
        receipts = [json.loads(line) for line in path.read_text().splitlines()]
        for receipt in receipts:
            receipt.pop("run_id")
        path.write_text("".join(json.dumps(receipt) + "\n" for receipt in receipts))
    assert merge(tmp_path, monkeypatch, config, lambda row, out: "legacy")
    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert out["a"] == ["legacy"]


def test_merge_waits_for_results_unless_partial(tmp_path, monkeypatch, unit_provider):
    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"] * 200)
    run_shard(monkeypatch, config)
    missing_one = lambda row, out: ... if row == 5 else "ok"  # noqa: E731

    with pytest.raises(RuntimeError, match="1 batch request"):
        merge(tmp_path, monkeypatch, config, missing_one)

    assert merge(tmp_path, monkeypatch, config, missing_one, allow_partial=True)
    assert len(load_from_disk(str(tmp_path / "out" / "shard_0"))) == 199


def test_json_results_are_parsed_and_reach_output_schema(
    tmp_path, monkeypatch, unit_provider
):
    outputs = [
        {
            "name": "qa",
            "type": "batch_api",
            "prompt": "{{ text }}",
            "output_type": "JSON",
            "output_schema": ["question", "answer"],
        }
    ]
    schema = {
        "conversations": [
            {"role": "user", "content": "{{ qa.question }}"},
            {"role": "assistant", "content": "{{ qa.answer }}"},
        ]
    }
    config = write_config(tmp_path, outputs, schema, ["x"], remove_columns=True)
    run_shard(monkeypatch, config)

    merge(
        tmp_path,
        monkeypatch,
        config,
        lambda row, out: json.dumps({"question": "Q", "answer": "A"}),
        allow_partial=False,
    )

    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert out["conversations"] == [
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    ]


def test_two_datasets_by_two_shards_through_mmirage_merge(
    tmp_path, monkeypatch, unit_provider
):
    from mmirage import cli
    from mmirage.config.load import load_mmirage_config

    config = write_config(tmp_path, ANSWER, SCHEMA, ["a", "b", "c", "d"])
    raw = yaml.safe_load(open(config))
    second = tmp_path / "second.jsonl"
    second.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["x", "y"]))
    raw["loading_params"]["num_shards"] = 2
    raw["loading_params"]["datasets"].append(
        {"type": "JSONL", "path": str(second), "output_dir": str(tmp_path / "out2")}
    )
    raw["processing_params"]["remove_columns"] = True
    open(config, "w").write(yaml.safe_dump(raw))
    for shard in ("0", "1"):
        monkeypatch.setattr(
            sys, "argv", ["shard_process", "--config", config, "--shard-id", shard]
        )
        shard_process.main()

    # Each answer names its source row: a row landing elsewhere shows up.
    monkeypatch.setattr(
        "mmirage.core.process.batch.collector.BatchAdapterRegistry",
        SimpleNamespace(create=FakeProvider(tmp_path, lambda row, out: f"row{row}")),
    )
    args = SimpleNamespace(
        export_jsonl=None, metadata_path=None, allow_partial=False, output_dir=None
    )
    assert cli.handle_merge(args, load_mmirage_config(config), config) == 0

    first = load_from_disk(str(tmp_path / "out" / "merged"))
    second_out = load_from_disk(str(tmp_path / "out2" / "merged"))
    rows = {(r["q"], r["a"]) for r in first} | {(r["q"], r["a"]) for r in second_out}
    # Shards split contiguously, and each shard counts its rows from 0.
    assert rows == {
        ("a", "row0"), ("b", "row1"), ("c", "row0"), ("d", "row1"),
        ("x", "row0"), ("y", "row0"),
    }  # fmt: skip


def test_run_with_merge_true_leaves_batch_shards_for_mmirage_merge(
    tmp_path, monkeypatch, unit_provider
):
    from mmirage import cli
    from mmirage.config.load import load_mmirage_config

    config = write_config(tmp_path, ANSWER, SCHEMA, ["a"])
    cfg = load_mmirage_config(config)
    cfg.execution_params.merge = True
    monkeypatch.setattr(
        cli, "run_local", lambda *a, **k: run_shard(monkeypatch, config) or 0
    )
    args = SimpleNamespace(
        shard_id=None, force_retry=False, stats=False, export_prompts=None
    )

    assert cli.handle_run(args, cfg, config) == 0
    assert not (tmp_path / "out" / "merged").exists()


MOCK_SCRIPT = str(
    __import__("pathlib").Path(__file__).parents[1] / "mock_script" / "mock_script.py"
)


def test_batch_then_custom_then_batch_takes_two_rounds(
    tmp_path, monkeypatch, unit_provider
):
    outputs = [
        {"name": "answer", "type": "batch_api", "prompt": "{{ text }}"},
        {"name": "c", "type": "custom"},
        {"type": "filter", "predicate": "answer != 'ans1'"},
        {"name": "final", "type": "batch_api", "prompt": "{{ answer }} {{ c }}"},
    ]
    schema = {"a": "{{ answer }}", "c": "{{ c }}", "f": "{{ final }}"}
    config = write_config(tmp_path, outputs, schema, ["x", "y", "z"], True)
    raw = yaml.safe_load(open(config))
    raw["processors"].append(
        {"type": "custom", "script_path": MOCK_SCRIPT, "function_name": "process_text"}
    )
    open(config, "w").write(yaml.safe_dump(raw))
    run_shard(monkeypatch, config)
    state_dir = shard_state_dir(0, str(tmp_path / "state"))

    def answer(row, output):
        return f"ans{row}" if output == "answer" else f"fin{row}"

    assert not merge(tmp_path, monkeypatch, config, answer)
    status = read_status(state_dir)
    assert status.status == "awaiting_batch"
    assert status.awaiting["next_output"] == 4
    assert status.awaiting["pending"] == ["final"]
    assert status.awaiting["run_id"]

    assert merge(tmp_path, monkeypatch, config, answer)
    out = load_from_disk(str(tmp_path / "out" / "shard_0"))
    assert out.to_dict() == {
        "a": ["ans0", "ans2"],
        "c": ["Processed: ||| x |||", "Processed: ||| z |||"],
        "f": ["fin0", "fin2"],
    }
    assert read_status(state_dir).status == "success"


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
