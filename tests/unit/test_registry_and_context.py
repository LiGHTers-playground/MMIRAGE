"""The generic registry, the processor context and processor metrics."""

import pytest
from batch_fixtures import RecordingAdapter, UnitBatchConfig
from fake_processor import FakeConfig, FakeLenProcessor, FakeOutputVar

from mmirage.core.process.base import (
    BaseProcessor,
    ProcessorContext,
    ProcessorMetrics,
)
from mmirage.core.process.batch.provider_resolution import BatchProviderConfigRegistry
from mmirage.core.process.batch.registry import (
    BatchAdapterRegistry,
    register_batch_provider,
)
from mmirage.core.process.mapper import MMIRAGEMapper
from mmirage.core.process.variables import InputVar
from mmirage.registry import Registry


def test_registering_another_object_under_a_taken_name_fails():
    registry: Registry[object] = Registry("thing")
    first, second = object(), object()
    registry.register("a", first)
    registry.register("a", first)  # same object again: no-op

    with pytest.raises(ValueError, match="'a' is already registered"):
        registry.register("a", second)

    registry.register("a", second, override=True)
    assert registry.get("a") is second


def test_unknown_name_lists_the_available_ones():
    registry: Registry[int] = Registry("thing", lazy={"lazy": "math:pi"})
    registry.register("b", 1)

    with pytest.raises(
        ValueError, match=r"Unknown thing 'c'. Available: \['b', 'lazy'\]"
    ):
        registry.get("c")


def test_built_ins_are_imported_on_first_lookup_and_survive_clear():
    import math

    registry: Registry[float] = Registry("constant", lazy={"pi": "math:pi"})
    assert "pi" not in registry
    assert registry.get("pi") == math.pi
    assert "pi" in registry

    registry.clear()
    assert registry.get("pi") == math.pi


def test_names_are_normalized():
    registry: Registry[int] = Registry("provider", normalize=str.lower)
    registry.register("OpenAI", 1)
    assert registry.get("openai") == 1


def test_register_batch_provider_registers_config_and_adapter():
    register_batch_provider("unit2", UnitBatchConfig, RecordingAdapter)

    assert BatchProviderConfigRegistry.get_config_cls("UNIT2") is UnitBatchConfig
    assert BatchAdapterRegistry.resolve("unit2") is RecordingAdapter


def test_processors_receive_the_shared_context():
    context = ProcessorContext(shard_id=3, export_prompts_path="/tmp/out.jsonl")
    mapper = MMIRAGEMapper(
        processor_configs=[FakeConfig()],
        input_vars=[InputVar(name="text", key="text")],
        output_vars=[FakeOutputVar(name="n")],
        context=context,
    )

    processor = mapper.processors["fake_len"]
    assert isinstance(processor, FakeLenProcessor)
    assert processor.context is context
    assert processor.shard_id == 3


def test_default_context_has_a_run_id_and_no_export():
    processor = FakeLenProcessor(FakeConfig())
    assert processor.shard_id == 0
    assert processor.context.export_prompts_path is None
    assert len(processor.context.run_id) == 16
    assert int(processor.context.run_id, 16) >= 0
    assert processor.context.run_id != ProcessorContext().run_id


class _CountingProcessor(BaseProcessor):
    def __init__(self, metrics: ProcessorMetrics) -> None:
        super().__init__(FakeConfig())
        self._metrics = metrics

    def batch_process_sample(self, batch, output_var):
        return batch

    def metrics(self) -> ProcessorMetrics:
        return self._metrics


def test_mapper_sums_the_metrics_of_its_processors():
    mapper = MMIRAGEMapper(processor_configs=[], input_vars=[], output_vars=[])
    mapper.processors = {
        "a": _CountingProcessor(ProcessorMetrics(1, 2, 0.5)),
        "b": _CountingProcessor(ProcessorMetrics(10, 20, 1.5)),
        "c": FakeLenProcessor(FakeConfig()),  # default: zeros
    }

    assert mapper.metrics() == ProcessorMetrics(
        input_tokens=11, output_tokens=22, load_seconds=2.0
    )
