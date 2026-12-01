"""Processors have names, and each output picks its processor by name."""

import json
import os
from types import SimpleNamespace

import pytest
import yaml
from batch_fixtures import UnitBatchConfig

from mmirage.config.utils import load_mmirage_config
from mmirage.core.process.batch.collector import collect_and_merge
from mmirage.core.process.batch.metadata_utils import _read_metadata_records
from mmirage.core.process.batch.provider_resolution import resolve_provider_configs
from mmirage.core.process.mapper import MMIRAGEMapper

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "tests", "mock_script", "mock_script.py")


@pytest.fixture(autouse=True)
def dummy_provider_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")


def _custom(name, function_name):
    return {
        "type": "custom",
        "name": name,
        "script_path": SCRIPT,
        "function_name": function_name,
        "max_workers": 1,
    }


def _load(tmp_path, processors, outputs):
    raw = {
        "processors": processors,
        "loading_params": {
            "datasets": [
                {"type": "JSONL", "path": "in.jsonl", "output_dir": str(tmp_path)}
            ]
        },
        "processing_params": {
            "inputs": [{"name": "text", "key": "text"}],
            "outputs": outputs,
            "output_schema": {"text": "{{ text }}"},
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_mmirage_config(str(path))


def test_two_processors_of_one_type_each_serve_their_outputs(tmp_path):
    cfg = _load(
        tmp_path,
        [_custom("rewrite", "process_text"), _custom("score", "score_text")],
        [
            {"name": "rewritten", "type": "custom", "processor": "rewrite"},
            {"name": "length", "type": "custom", "processor": "score"},
        ],
    )
    mapper = MMIRAGEMapper(
        cfg.processors,
        cfg.processing_params.inputs,
        cfg.processing_params.outputs,
    )
    try:
        envs, _ = mapper.rewrite_batch({"text": ["abc"]})
    finally:
        mapper.shutdown()

    assert envs[0].to_dict()["rewritten"] == "Processed: ||| abc |||"
    assert envs[0].to_dict()["length"] == 3.0


def test_an_unnamed_processor_is_named_after_its_type(tmp_path):
    custom = _custom("", "process_text")
    del custom["name"]
    cfg = _load(tmp_path, [custom], [{"name": "out", "type": "custom"}])

    assert cfg.processors[0].name == "custom"
    assert cfg.processing_params.outputs[0].processor == "custom"


@pytest.mark.parametrize(
    "processors,outputs,message",
    [
        (
            [_custom("p", "process_text"), _custom("p", "score_text")],
            [{"name": "out", "type": "custom", "processor": "p"}],
            r"Two processors are named 'p'",
        ),
        (
            [_custom("p", "process_text")],
            [{"name": "out", "type": "custom", "processor": "q"}],
            r"outputs\[0\] 'out' uses processor 'q', which is not declared",
        ),
        (
            [_custom("p", "process_text")],
            [{"name": "out", "type": "custom"}],
            r"outputs\[0\] 'out' uses processor 'custom', which is not declared",
        ),
    ],
    ids=["duplicate name", "unknown processor", "default name mismatch"],
)
def test_bad_processor_references_fail_at_load(tmp_path, processors, outputs, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, processors, outputs)


def test_an_output_of_another_type_than_its_processor_fails_at_load(tmp_path):
    batch = {
        "type": "batch_api",
        "name": "p",
        "provider": "openai",
        "metadata_output_path": str(tmp_path / "meta.jsonl"),
    }
    with pytest.raises(ValueError, match=r"has type 'custom' but its processor 'p'"):
        _load(
            tmp_path,
            [batch],
            [{"name": "out", "type": "custom", "processor": "p"}],
        )


def test_two_batch_processors_of_one_provider_are_collected_apart(
    tmp_path, monkeypatch
):
    receipts = tmp_path / "meta.jsonl"
    receipts.write_text(
        "".join(
            json.dumps(
                {
                    "receipt_version": 2,
                    "provider": "unit",
                    "processor_name": name,
                    "provider_batch_id": f"batch-{name}",
                    "requests": {
                        f"{name}-0": {
                            "dataset_idx": 0,
                            "split": "",
                            "source_index": 0,
                            "output_name": name,
                        }
                    },
                }
            )
            + "\n"
            for name in ("cheap", "strong")
        )
    )
    cheap = UnitBatchConfig(unit_setting="cheap")
    strong = UnitBatchConfig(unit_setting="strong")
    cfg = SimpleNamespace(
        processors=[
            SimpleNamespace(name="cheap", provider_config=cheap),
            SimpleNamespace(name="strong", provider_config=strong),
        ]
    )
    records = _read_metadata_records([str(receipts)])

    configs = resolve_provider_configs(records, cfg)
    assert configs == {"cheap": cheap, "strong": strong}

    class EchoSetting:
        def __init__(self, config):
            self.setting = config.unit_setting

        def retrieve_results(self, provider_batch_id, config):
            name = provider_batch_id.removeprefix("batch-")
            return [{"custom_id": f"{name}-0", "generated_text": config.unit_setting}]

    monkeypatch.setattr(
        "mmirage.core.process.batch.collector.BatchAdapterRegistry.create",
        EchoSetting,
    )
    rows = collect_and_merge(records, configs, str(tmp_path / "merged.jsonl"))

    assert {row["output_name"]: row["generated_text"] for row in rows} == {
        "cheap": "cheap",
        "strong": "strong",
    }


def test_a_receipt_from_a_processor_missing_from_the_config_is_reported(tmp_path):
    receipts = tmp_path / "meta.jsonl"
    receipts.write_text(
        json.dumps(
            {
                "provider": "unit",
                "processor_name": "gone",
                "provider_batch_id": "b",
                "custom_id_to_source_index": {"c": 0},
            }
        )
        + "\n"
    )
    cfg = SimpleNamespace(
        processors=[SimpleNamespace(name="here", provider_config=UnitBatchConfig())]
    )

    with pytest.raises(
        ValueError, match=r"processor 'gone', which is not in the config"
    ):
        resolve_provider_configs(_read_metadata_records([str(receipts)]), cfg)
