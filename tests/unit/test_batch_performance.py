"""Requests are sized once, chunked incrementally, and SDK clients are reused."""

import random

import pytest
from batch_fixtures import RecordingAdapter, UnitBatchConfig

from mmirage.config.batch_provider import OversizedRequestPolicy
from mmirage.config.openai_batch import OpenAIBatchConfig
from mmirage.core.process.batch.chunking import BatchRequestChunker
from mmirage.core.process.batch.orchestrator import BatchSubmissionOrchestrator


class CountingAdapter(RecordingAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.estimates = 0

    def estimate_request_bytes(self, request):
        self.estimates += 1
        return super().estimate_request_bytes(request)


def _config(**overrides):
    return UnitBatchConfig(
        provider="unit",
        metadata_output_path="",
        oversized_request_policy=OversizedRequestPolicy.ISOLATE,
        **overrides,
    )


def _requests(sizes):
    return [{"custom_id": f"r{i}", "size_bytes": s} for i, s in enumerate(sizes)]


def test_each_request_is_sized_once(tmp_path):
    adapter = CountingAdapter()
    orchestrator = BatchSubmissionOrchestrator(
        adapter=adapter, config=_config(max_chunk_bytes=10)
    )
    sizes = [4, 4, 4, 4, 4, 4, 4]
    requests = _requests(sizes)
    for start in range(0, len(requests), 2):
        batch = requests[start : start + 2]
        orchestrator.add_requests(batch, list(range(start, start + len(batch))))
    orchestrator.finalize()

    assert adapter.estimates == len(requests)


@pytest.mark.parametrize("seed", range(20))
def test_incremental_chunks_match_chunking_everything_at_once(seed):
    # Real requests serialize to JSON, so their size is never 0. (With 0-byte
    # requests, a chunk already full at the end of a call is submitted at once,
    # as before this change, while chunking everything at once could still add
    # a 0-byte request to it.)
    rng = random.Random(seed)
    sizes = [rng.choice([1, 3, 5, 8, 13]) for _ in range(40)]
    config = _config(
        max_chunk_bytes=12, max_requests_per_chunk=rng.choice([None, 3, 5])
    )
    requests = _requests(sizes)

    expected = [
        [r["custom_id"] for r in chunk.requests]
        for chunk in BatchRequestChunker(RecordingAdapter(), config).chunk_requests(
            requests
        )
    ]

    adapter = RecordingAdapter()
    orchestrator = BatchSubmissionOrchestrator(adapter=adapter, config=config)
    start = 0
    while start < len(requests):
        step = rng.randint(1, 7)
        batch = requests[start : start + step]
        orchestrator.add_requests(batch, list(range(start, start + len(batch))))
        start += step
    orchestrator.finalize()

    submitted = [[r["custom_id"] for r in s["requests"]] for s in adapter.submissions]
    assert submitted == expected


def test_openai_client_is_built_once_and_rebuilt_when_the_key_changes(monkeypatch):
    from mmirage.core.process.batch import openai_adapter

    built = []

    class FakeClient:
        def __init__(self, **kwargs):
            built.append(kwargs["api_key"])
            self.batches = self

        def retrieve(self, batch_id):
            class _Batch:
                id = batch_id
                status = "in_progress"

            return _Batch()

    monkeypatch.setattr(openai_adapter, "OpenAI", FakeClient)
    monkeypatch.setenv("OPENAI_API_KEY", "key-1")
    adapter = openai_adapter.OpenAIBatchAdapter()
    config = OpenAIBatchConfig()

    adapter.check_batch_status("b1", config)
    adapter.check_batch_status("b2", config)
    monkeypatch.setenv("OPENAI_API_KEY", "key-2")
    adapter.check_batch_status("b3", config)

    assert built == ["key-1", "key-2"]
