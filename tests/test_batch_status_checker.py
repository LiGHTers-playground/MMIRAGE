from types import SimpleNamespace

import pytest

from mmirage.config.openai_batch import OpenAIBatchConfig
from mmirage.core.process.batch.adapter import BatchSubmissionResult


def test_extract_unique_provider_batches_handles_malformed_and_duplicates(tmp_path):
    from mmirage.core.process.batch.status_checker import (
        _read_metadata_records,
        extract_unique_provider_batches,
    )

    metadata_path = tmp_path / "receipts.jsonl"
    metadata_path.write_text(
        "\n".join(
            [
                '{"provider":"openai","provider_batch_id":"batch_1"}',
                '{"provider":"openai","provider_batch_id":"batch_1"}',
                "not-json",
                '{"provider":"openai"}',
                '{"provider":"openai","provider_batch_id":"batch_2"}',
                "",
            ]
        ),
        encoding="utf-8",
    )

    pairs = extract_unique_provider_batches(
        _read_metadata_records([str(metadata_path)])
    )

    assert pairs == [("openai", "batch_1"), ("openai", "batch_2")]


def test_run_status_checker_prints_summary_with_factory_dispatch(tmp_path, monkeypatch):
    from unittest.mock import patch

    from mmirage.core.process.batch.status_checker import (
        _read_metadata_records,
        run_status_checker,
    )

    metadata_path = tmp_path / "receipts.jsonl"
    metadata_path.write_text(
        "\n".join(
            [
                '{"provider":"openai","provider_batch_id":"batch_1"}',
                '{"provider":"openai","provider_batch_id":"batch_2"}',
                '{"provider":"openai","provider_batch_id":"batch_1"}',
            ]
        ),
        encoding="utf-8",
    )

    class FakeAdapter:
        def __init__(self):
            self.calls = []

        def check_batch_status(self, provider_batch_id, config):
            self.calls.append((provider_batch_id, config.provider))
            status = "completed" if provider_batch_id == "batch_1" else "in_progress"
            return BatchSubmissionResult(
                provider_batch_id=provider_batch_id,
                status=status,
                raw_response={"id": provider_batch_id, "status": status},
            )

    fake_adapter = FakeAdapter()

    monkeypatch.setattr(
        "mmirage.core.process.batch.status_checker.BatchAdapterRegistry.create",
        lambda config: fake_adapter,
    )

    config_map = {
        "openai": OpenAIBatchConfig(),
    }
    records = _read_metadata_records([str(metadata_path)])

    with patch("mmirage.core.process.batch.status_checker.logger") as mock_logger:
        results = run_status_checker(
            metadata_records=records,
            provider_configs=config_map,
        )

    assert [(r.provider_batch_id, r.status) for r in results] == [
        ("batch_1", "completed"),
        ("batch_2", "in_progress"),
    ]
    assert fake_adapter.calls == [
        ("batch_1", "openai"),
        ("batch_2", "openai"),
    ]

    # Verify logger.info was called with expected messages
    logger_calls = [call[0][0] for call in mock_logger.info.call_args_list]
    assert any(
        "Batch batch_1 (openai): completed" in str(call) for call in logger_calls
    )
    assert any(
        "Batch batch_2 (openai): in_progress" in str(call) for call in logger_calls
    )


def _cfg():
    return SimpleNamespace(
        processors=[
            SimpleNamespace(name="openai_proc", provider_config=OpenAIBatchConfig())
        ]
    )


def test_check_batches_reads_the_receipts_and_reports_success(tmp_path, monkeypatch):
    from mmirage.core.process.batch import status_checker

    receipt = tmp_path / "receipts.jsonl"
    receipt.write_text(
        '{"provider":"openai","provider_batch_id":"batch_1"}\n', encoding="utf-8"
    )
    called = {}

    def _fake_run_status_checker(metadata_records, provider_configs, output=None):
        called.update(records=metadata_records, configs=provider_configs)
        return [BatchSubmissionResult(provider_batch_id="batch_1", status="completed")]

    monkeypatch.setattr(status_checker, "run_status_checker", _fake_run_status_checker)

    assert status_checker.check_batches(_cfg(), [str(receipt)]) == 0
    assert [r.provider for r in called["records"]] == ["openai"]
    assert "openai" in called["configs"]


@pytest.mark.parametrize(
    "provider,match",
    [("mistral", "which no batch_api processor"), ("openai", "OPENAI_API_KEY")],
)
def test_check_batches_raises_without_a_usable_provider_config(
    tmp_path, monkeypatch, provider, match
):
    from mmirage.core.process.batch import status_checker

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    receipt = tmp_path / "receipts.jsonl"
    receipt.write_text(
        '{"provider":"%s","provider_batch_id":"batch_1"}\n' % provider, encoding="utf-8"
    )
    with pytest.raises(Exception, match=match):
        status_checker.check_batches(_cfg(), [str(receipt)])
