"""Each batch request is merged back on its own (dataset, split, row, output)."""

from types import SimpleNamespace

from batch_fixtures import UnitBatchConfig

from mmirage.core.process.base import ProcessorRegistry
from mmirage.core.process.batch.collector import collect_and_merge
from mmirage.core.process.batch.metadata_utils import (
    BatchMetadataRecord,
    RequestIdentity,
    _read_metadata_records,
)
from mmirage.core.process.mapper import MMIRAGEMapper
from mmirage.core.process.processors.batch_api.config import (
    BatchApiOutputVar,
    BatchApiProcessorConfig,
)
from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.variables import InputVar, VariableEnvironment


def _processor_config(tmp_path):
    return BatchApiProcessorConfig(
        type="batch_api",
        provider_config=UnitBatchConfig(
            provider="unit", metadata_output_path=str(tmp_path / "meta.jsonl")
        ),
    )


def _processor(tmp_path):
    return ProcessorRegistry.get_processor("batch_api")(_processor_config(tmp_path))


def _output(name):
    return BatchApiOutputVar(name=name, type="batch_api", prompt="{{ text }}")


def _rows(texts):
    return [VariableEnvironment({"text": text}) for text in texts]


def _merge(tmp_path, monkeypatch, processor):
    """Merge the receipts the processor wrote; each result echoes its prompt."""
    prompts = {
        request["custom_id"]: request["messages"][0]["content"]
        for submission in processor._batch_adapter.submissions
        for request in submission["requests"]
    }

    class EchoAdapter:
        def retrieve_results(self, provider_batch_id, config):
            return [
                {"custom_id": cid, "generated_text": text}
                for cid, text in prompts.items()
            ]

    monkeypatch.setattr(
        "mmirage.core.process.batch.collector.BatchAdapterRegistry.create",
        lambda config: EchoAdapter(),
    )
    return collect_and_merge(
        # One receipt file per modality and run: meta.text.<run_id>.jsonl
        records=_read_metadata_records(
            sorted(str(path) for path in tmp_path.glob("meta.*.jsonl"))
        ),
        provider_configs={"batch_api": SimpleNamespace(provider="unit")},
        output_path=str(tmp_path / "merged.jsonl"),
    )


def _key(row):
    return (row["dataset_idx"], row["split"], row["source_index"], row["output_name"])


def test_two_outputs_of_the_same_rows_are_both_merged(
    tmp_path, monkeypatch, unit_provider
):
    processor = _processor(tmp_path)
    processor.begin_split(0, "")
    batch = _rows(["a", "b"])
    batch = processor.batch_process_sample(batch, _output("caption"))
    processor.batch_process_sample(batch, _output("summary"))
    processor.finalize()

    rows = _merge(tmp_path, monkeypatch, processor)

    assert {_key(row): row["generated_text"] for row in rows} == {
        (0, "", 0, "caption"): "a",
        (0, "", 0, "summary"): "a",
        (0, "", 1, "caption"): "b",
        (0, "", 1, "summary"): "b",
    }


def test_each_dataset_counts_its_rows_from_zero(tmp_path, monkeypatch, unit_provider):
    processor = _processor(tmp_path)
    for dataset_idx, texts in enumerate([["a", "b"], ["c"]]):
        processor.begin_split(dataset_idx, "")
        processor.batch_process_sample(_rows(texts), _output("caption"))
        processor.finalize()

    rows = _merge(tmp_path, monkeypatch, processor)

    assert [(_key(row), row["generated_text"]) for row in rows] == [
        ((0, "", 0, "caption"), "a"),
        ((0, "", 1, "caption"), "b"),
        ((1, "", 0, "caption"), "c"),
    ]


def test_splits_of_one_dataset_do_not_collide(tmp_path, monkeypatch, unit_provider):
    processor = _processor(tmp_path)
    for split, text in [("train", "a"), ("test", "b")]:
        processor.begin_split(0, split)
        processor.batch_process_sample(_rows([text]), _output("caption"))
    processor.finalize()

    rows = _merge(tmp_path, monkeypatch, processor)

    assert {_key(row): row["generated_text"] for row in rows} == {
        (0, "test", 0, "caption"): "b",
        (0, "train", 0, "caption"): "a",
    }


def test_rows_dropped_by_an_earlier_filter_keep_their_position(
    tmp_path, monkeypatch, unit_provider
):
    # Through the mapper: a filter drops rows, and batches arrive one by one.
    mapper = MMIRAGEMapper(
        processor_configs=[_processor_config(tmp_path)],
        input_vars=[InputVar(name="text", key="text")],
        output_vars=[FilterStep(predicate="text != 'drop'"), _output("caption")],
    )
    mapper.begin_split(0, "")
    mapper.rewrite_batch({"text": ["a", "drop", "c"]})
    mapper.rewrite_batch({"text": ["drop", "e"]})
    mapper.finalize_processors()

    rows = _merge(tmp_path, monkeypatch, mapper.processors["batch_api"])

    assert [(row["source_index"], row["generated_text"]) for row in rows] == [
        (0, "a"),
        (2, "c"),
        (4, "e"),
    ]


def test_v1_receipt_still_loads():
    record = BatchMetadataRecord.from_mapping(
        {
            "provider": "openai",
            "provider_batch_id": "batch_1",
            "shard_id": 1,
            "custom_id_to_source_index": {"answer-text-s1-3": 2, "legacy-id": 4},
        }
    )

    assert record.requests == {
        "answer-text-s1-3": RequestIdentity(0, "", 2, "answer"),
        "legacy-id": RequestIdentity(0, "", 4, ""),
    }
