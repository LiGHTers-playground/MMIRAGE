"""A registered in-process processor for mapper and shard tests.

Sets ``output_var.name`` to ``len(text)`` and records the batch sizes it saw.
A row whose text is "bad" fails with a row error.
"""

from dataclasses import dataclass
from typing import List, Literal

from mmirage.core.process.base import (
    BaseProcessor,
    BaseProcessorConfig,
    ProcessorRegistry,
)
from mmirage.core.process.variables import BaseVar, OutputVar


@dataclass
class FakeConfig(BaseProcessorConfig):
    type: Literal["fake_len"] = "fake_len"


@dataclass
class FakeOutputVar(OutputVar):
    type: str = "fake_len"

    def is_computable(self, vars: List[BaseVar]) -> bool:
        return True


@ProcessorRegistry.register("fake_len", FakeConfig, FakeOutputVar)
class FakeLenProcessor(BaseProcessor[FakeOutputVar]):
    def __init__(self, config, context=None) -> None:
        super().__init__(config, context)
        self.batch_sizes: List[int] = []

    def batch_process_sample(self, batch, output_var):
        self.batch_sizes.append(len(batch))
        return [
            env.with_error(output_var.name, "bad row", "ValueError")
            if env.get("text") == "bad"
            else env.with_variable(output_var.name, len(env.get("text")))
            for env in batch
        ]
