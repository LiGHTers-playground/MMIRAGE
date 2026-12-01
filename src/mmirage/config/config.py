"""Configuration dataclasses for MMIRAGE pipeline."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from mmirage.config.loading import LoadingParams
from mmirage.core.process.base import BaseProcessorConfig
from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.variables import BaseVar, InputVar, OutputVar
from mmirage.core.writer.renderer import TemplateRenderer


@dataclass
class ExecutionParams:
    """Parameters for executing the MMIRAGE pipeline.

    Defines how the pipeline is executed, including local or SLURM-based
    distributed execution, retry logic, and resource allocation.

    Attributes:
        mode: Execution mode: "local" or "slurm". Defaults to "local".
        retry: Whether automatic retry orchestration is enabled. Defaults to False.
        merge: Whether to merge shard outputs after a successful run. Defaults to False.
        max_retries: Maximum number of retries for failed shards. Defaults to 3.
        poll_interval_seconds: Seconds to wait between polling job status. Defaults to 30.
        settle_time_seconds: Seconds to wait after job completes before checking results. Defaults to 60.

        # SLURM-specific parameters
        account: HPC account/partition to charge. Required for SLURM mode.
        job_name: SLURM job name. Defaults to "mmirage-sharded".
        reservation: Optional SLURM reservation name.
        nodes: Number of nodes. Defaults to 1.
        ntasks_per_node: Number of tasks per node. Defaults to 1.
        gpus: Number of GPUs per node. Defaults to 4.
        cpus_per_task: Number of CPUs per task. Defaults to 288.
        time_limit: Job time limit (HH:MM:SS). Defaults to "11:59:59".

        # Paths
        project_root: Base project directory. Can use environment variables with ${VAR}.
        report_dir: Directory for SLURM output/error files. Defaults to ~/reports.
        hf_home: HuggingFace cache directory. Defaults to ~/hf.
        edf_env: Optional EDF environment file path.
    """

    mode: str = "local"
    retry: bool = False
    merge: bool = False
    max_retries: int = 3
    poll_interval_seconds: int = 30
    settle_time_seconds: int = 60

    # Paths (can contain environment variables like ${VAR} or $VAR)
    project_root: Optional[str] = None
    report_dir: str = "~/reports"
    hf_home: str = "~/hf"
    edf_env: Optional[str] = None

    # SLURM parameters
    account: Optional[str] = None
    job_name: str = "mmirage-sharded"
    reservation: Optional[str] = None
    nodes: int = 1
    ntasks_per_node: int = 1
    gpus: int = 4
    cpus_per_task: int = 288
    time_limit: str = "11:59:59"

    def __post_init__(self):
        """Validate execution parameters."""
        if self.mode not in ("local", "slurm"):
            raise ValueError(
                f"Invalid execution mode: {self.mode!r}. Must be 'local' or 'slurm'."
            )
        if self.mode == "slurm" and not self.account:
            raise ValueError("account is required when mode='slurm'")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")

    def is_slurm(self) -> bool:
        """Check if execution mode is SLURM."""
        return self.mode == "slurm"


ROW_ERROR_POLICIES = ("drop", "keep_null", "fail")


@dataclass
class ProcessingParams:
    """Parameters for processing dataset samples.

    Defines how input variables are extracted, outputs are generated,
    and the final output schema is constructed.

    Attributes:
        inputs: List of input variables to extract from source datasets.
        outputs: List of output variables to generate using processors.
        output_schema: Dictionary defining the structure of output samples.
        remove_columns: If True, removes all columns from original dataset.
        cast_images: If True, cast generated image path columns to the
            HuggingFace Image feature before saving.
        on_row_error: What to do with a row whose input is missing or whose
            output failed: ``drop`` it, keep it with the failed and later
            outputs set to None (``keep_null``), or ``fail`` the shard.
        max_row_error_rate: Share of a shard's rows that may fail before the
            shard fails, with ``drop`` and ``keep_null``.
    """

    inputs: List[InputVar]
    outputs: List[OutputVar]
    output_schema: Dict[str, Any]
    remove_columns: bool = False
    cast_images: bool = True
    on_row_error: Literal["drop", "keep_null", "fail"] = "drop"
    max_row_error_rate: float = 0.01

    def __post_init__(self) -> None:
        if self.on_row_error not in ROW_ERROR_POLICIES:
            raise ValueError(
                f"on_row_error must be one of {list(ROW_ERROR_POLICIES)}, "
                f"got {self.on_row_error!r}"
            )
        if not 0 <= self.max_row_error_rate <= 1:
            raise ValueError(
                "max_row_error_rate must be between 0 and 1, "
                f"got {self.max_row_error_rate!r}"
            )
        # Outputs are ordered steps: each one may only read the inputs and the
        # outputs declared before it. Fail at config load rather than in the shard.
        context: List[BaseVar] = list(self.inputs)
        for i, output_var in enumerate(self.outputs):
            if not output_var.is_computable(context):
                raise ValueError(self._uncomputable_message(i, output_var, context))
            if isinstance(output_var, FilterStep):
                # Batch requests are submitted before a later filter runs, and
                # `mmirage merge` reads the receipts, not the filtered shard:
                # the rows the filter drops would come back in the merge.
                deferred = [v.name for v in context if not v.available_at_map_time]
                if deferred:
                    names = ", ".join(f"'{name}'" for name in deferred)
                    raise ValueError(
                        f"outputs[{i}] {self._filter_label(output_var)} comes after "
                        f"the batch_api output {names}: the batch requests are "
                        "submitted before it runs, so `mmirage merge` would bring "
                        "back the rows it drops. Put the filter before the "
                        "batch_api output."
                    )
            # A filter step declares no variable of its own.
            if not isinstance(output_var, FilterStep):
                context.append(output_var)

        # Jinja renders an unknown name as "", so a typo would silently empty a
        # field. Only inputs and non-filter outputs are available to the schema.
        available = {var.name for var in context}
        unknown = {
            key: sorted(TemplateRenderer({key: tmpl}).undeclared_variables(available))
            for key, tmpl in self.output_schema.items()
        }
        unknown = {key: names for key, names in unknown.items() if names}
        if unknown:
            raise ValueError(
                f"output_schema references unknown variables (by schema key): {unknown}. "
                f"Available variables: {sorted(available)}"
            )

    @staticmethod
    def _filter_label(step: FilterStep) -> str:
        # A filter step's `name` is unused and normally empty, so there is
        # nothing worth quoting; say what the step is instead.
        return f"'{step.name}'" if step.name else "(filter step)"

    @staticmethod
    def _uncomputable_message(
        i: int, output_var: OutputVar, context: List[BaseVar]
    ) -> str:
        # A filter step is the only one that can name what it could not resolve.
        if isinstance(output_var, FilterStep):
            missing = output_var.missing_names(context)
            if missing:
                return (
                    f"outputs[{i}] {ProcessingParams._filter_label(output_var)} "
                    "references variables not "
                    f"declared before it: {sorted(missing)}"
                )
            deferred = output_var.deferred_names(context)
            if deferred:
                names = ", ".join(f"'{v}'" for v in sorted(deferred))
                return (
                    f"outputs[{i}]: {names} is a batch_api output, "
                    "only available after `mmirage merge`"
                )
        context_names = [v.name for v in context]
        return (
            f"outputs[{i}] '{output_var.name}' is not computable given {context_names}"
        )


@dataclass
class MMirageConfig:
    """Main configuration class for MMIRAGE pipeline.

    Contains all configuration needed to run a MMIRAGE processing pipeline,
    including processor configurations, dataset loading parameters, processing
    parameters, and execution parameters.

    Attributes:
        processors: List of processor configurations for data transformation.
        loading_params: Parameters for loading input datasets.
        processing_params: Parameters for processing dataset samples.
        execution_params: Parameters for executing the pipeline (local/SLURM).
    """

    processors: List[BaseProcessorConfig]
    loading_params: LoadingParams
    processing_params: ProcessingParams
    execution_params: ExecutionParams = field(default_factory=ExecutionParams)

    def __post_init__(self) -> None:
        # Outputs pick their processor by name; check the pairing at load time.
        by_name: Dict[str, BaseProcessorConfig] = {}
        for processor in self.processors:
            if processor.name in by_name:
                raise ValueError(
                    f"Two processors are named '{processor.name}'; give each "
                    "processor of the same type its own `name`"
                )
            by_name[processor.name] = processor
        self._check_sglang_gpu_ids()
        for i, output in enumerate(self.processing_params.outputs):
            if isinstance(output, FilterStep):
                continue
            processor = by_name.get(output.processor)
            if processor is None:
                raise ValueError(
                    f"outputs[{i}] '{output.name}' uses processor "
                    f"'{output.processor}', which is not declared in `processors` "
                    f"(declared: {sorted(by_name)})"
                )
            if processor.type != output.type:
                raise ValueError(
                    f"outputs[{i}] '{output.name}' has type '{output.type}' but its "
                    f"processor '{processor.name}' has type '{processor.type}'"
                )

    def _check_sglang_gpu_ids(self) -> None:
        """Several managed SGLang servers need disjoint ``gpu_ids`` each.

        Two servers that both see every GPU would load their models on the
        same one; ``sglang serve`` for diffusion models has no GPU option.
        """
        servers = [
            p
            for p in self.processors
            if getattr(p, "backend", None) == "sglang"
            and getattr(p, "sglang", None) is not None
        ]
        if len(servers) < 2:
            return
        owner: Dict[int, str] = {}
        for server in servers:
            ids = getattr(server, "sglang").gpu_ids
            if not ids:
                raise ValueError(
                    f"Processor '{server.name}' needs sglang.gpu_ids: with several "
                    "backend: sglang processors, each server must get its own GPUs"
                )
            for gpu in ids:
                if gpu in owner:
                    raise ValueError(
                        f"Processors '{owner[gpu]}' and '{server.name}' both use GPU "
                        f"{gpu}; give each backend: sglang processor disjoint gpu_ids"
                    )
                owner[gpu] = server.name
