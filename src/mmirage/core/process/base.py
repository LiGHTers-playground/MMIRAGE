"""Base classes and registry for processors in MMIRAGE."""

import abc
import uuid
from dataclasses import dataclass, field
from typing import Callable, Generic, List, Optional, Type, TypeVar

from mmirage.core.process.variables import OutputVar, VariableEnvironment
from mmirage.registry import Registry


@dataclass
class BaseProcessorConfig:
    """Base configuration class for processors.

    All processor configurations must inherit from this class.

    Attributes:
        type: Registry key of the processor. Concrete configs narrow this to
            their own literal (e.g. ``Literal["llm"] = "llm"``).
        name: Name outputs use to pick this processor (their ``processor``
            field). Defaults to ``type``, so it only needs setting when a
            config declares two processors of the same type.
    """

    type: str
    name: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.type


@dataclass(frozen=True)
class ProcessorContext:
    """What a processor needs to know about the worker running it.

    Attributes:
        shard_id: Shard processed by this worker.
        run_id: Short id shared by every processor of the worker, used to name
            the files one run writes (receipts, exported prompts).
        export_prompts_path: Value of ``--export-prompts``: batch processors
            write their requests there instead of submitting them.
    """

    shard_id: int = 0
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    export_prompts_path: Optional[str] = None


@dataclass
class ProcessorMetrics:
    """Counters a processor reports for the shard's statistics."""

    input_tokens: int = 0
    output_tokens: int = 0
    load_seconds: float = 0.0
    # Rows a processor filled with its fallback value instead of failing them.
    rows_fallback: int = 0


C = TypeVar("C", bound=OutputVar)


class BaseProcessor(abc.ABC, Generic[C]):
    """Abstract base class for data processors.

    Processors are responsible for transforming data by generating
    new output variables from existing variables.

    Type Parameters:
        C: The output variable type this processor works with.

    Attributes:
        config: Configuration object for this processor.
        context: The worker's context (shard, run id, export path).
    """

    def __init__(
        self, config: BaseProcessorConfig, context: Optional[ProcessorContext] = None
    ) -> None:
        """Initialize the processor with configuration.

        Args:
            config: Configuration object for this processor.
            context: The worker's context. Defaults to shard 0, a fresh run id
                and no prompt export.
        """
        super().__init__()
        self.config = config
        self.context = context if context is not None else ProcessorContext()

    @property
    def shard_id(self) -> int:
        """Shard processed by this worker."""
        return self.context.shard_id

    @abc.abstractmethod
    def batch_process_sample(
        self, batch: List[VariableEnvironment], output_var: C
    ) -> List[VariableEnvironment]:
        """Process a batch of variable environments.

        Args:
            batch: List of variable environments to process.
            output_var: Output variable definition to generate.

        Returns:
            List of updated variable environments with the new output variable.

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        raise NotImplementedError()

    def begin_split(self, dataset_idx: int, split: str) -> None:
        """Called before the rows of each dataset split are mapped.

        Args:
            dataset_idx: Index of the dataset in ``loading_params.datasets``.
            split: Split name, or ``""`` for a dataset without splits.
        """

    def begin_batch(self, source_indices: List[int]) -> None:
        """Called before ``batch_process_sample`` with the rows' split positions.

        Args:
            source_indices: For each row of the coming batch, its position in
                the current dataset split. Rows dropped by an earlier filter
                step leave gaps.
        """

    def finalize(self) -> None:
        """Optional lifecycle hook; override when a processor buffers state."""

    def metrics(self) -> ProcessorMetrics:
        """Counters for the shard's statistics; zero unless overridden."""
        return ProcessorMetrics()

    def shutdown(self) -> None:
        """Release any resources held by this processor.

        Override in subclasses that hold GPU memory, open file handles, or
        network connections.  The default implementation is a no-op.
        """


class ProcessorRegistry:
    """Processor classes, with their config and output variable classes, by type.

    Config and output variable classes are registered when the config modules
    are imported, so loading a YAML never imports a processor implementation;
    built-in implementations are imported on first use.
    """

    _processors: Registry[Type[BaseProcessor]] = Registry(
        "processor",
        lazy={
            "llm": "mmirage.core.process.processors.llm.llm_processor:LLMProcessor",
            "image_gen": (
                "mmirage.core.process.processors.image_gen.image_gen_processor"
                ":ImageGenProcessor"
            ),
            "custom": (
                "mmirage.core.process.processors.custom.custom_processor"
                ":CustomProcessor"
            ),
            "batch_api": (
                "mmirage.core.process.processors.batch_api.batch_api_processor"
                ":BatchApiProcessor"
            ),
        },
    )
    _configs: Registry[Type[BaseProcessorConfig]] = Registry("processor config")
    _output_vars: Registry[Type[OutputVar]] = Registry("processor output variable")

    @classmethod
    def register_types(
        cls,
        name: str,
        config_cls: Type[BaseProcessorConfig],
        output_var_cls: Type[OutputVar],
    ) -> None:
        """Register config/output-var types without importing processor implementations."""
        cls._configs.register(name, config_cls)
        cls._output_vars.register(name, output_var_cls)

    @classmethod
    def register(
        cls,
        name: str,
        config_cls: Type[BaseProcessorConfig],
        output_var_cls: Type[OutputVar],
    ) -> Callable[[Type[BaseProcessor]], Type[BaseProcessor]]:
        """Class decorator registering a processor with its associated classes.

        Args:
            name: String identifier for the processor.
            config_cls: Configuration class associated with this processor.
            output_var_cls: Output variable class associated with this processor.

        Returns:
            Decorator function to register the processor class.
        """

        def inner_register(clazz: Type[BaseProcessor]) -> Type[BaseProcessor]:
            cls.register_types(name, config_cls, output_var_cls)
            cls._processors.register(name, clazz)
            return clazz

        return inner_register

    @classmethod
    def get_processor(cls, name: str) -> Type[BaseProcessor]:
        """Get a registered processor class by name.

        Raises:
            ValueError: If no processor is registered under the given name.
        """
        return cls._processors.get(name)

    @classmethod
    def _types_of(cls, name: str) -> None:
        # A processor module registers its types on import: import it if needed.
        if name not in cls._configs and name in cls._processors.names():
            cls._processors.get(name)

    @classmethod
    def get_config_cls(cls, name: str) -> Type[BaseProcessorConfig]:
        """Get a registered configuration class by processor name.

        Raises:
            ValueError: If no processor is registered under the given name.
        """
        cls._types_of(name)
        return cls._configs.get(name)

    @classmethod
    def get_output_var_cls(cls, name: str) -> Type[OutputVar]:
        """Get a registered output variable class by processor name.

        Raises:
            ValueError: If no processor is registered under the given name.
        """
        cls._types_of(name)
        return cls._output_vars.get(name)
