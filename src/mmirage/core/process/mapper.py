"""Mapper for orchestrating variable transformations."""

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, cast

from jinja2 import TemplateError

from mmirage.core.process.base import (
    BaseProcessor,
    BaseProcessorConfig,
    ProcessorContext,
    ProcessorMetrics,
    ProcessorRegistry,
)
from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.variables import (
    InputVar,
    OutputVar,
    RowError,
    VariableEnvironment,
)

# Error messages kept per shard, for status.json and the logs.
MAX_KEPT_ERRORS = 5

if TYPE_CHECKING:
    from mmirage.core.writer.renderer import TemplateRenderer

logger = logging.getLogger(__name__)


class MMIRAGEMapper:
    """Mapper for orchestrating variable transformations in the MMIRAGE pipeline.

    Manages processors and applies transformations to batches of data.
    Supports multimodal inputs. Output variables are checked for
    computability when the config loads, in ``ProcessingParams``.

    Attributes:
        processors: Dictionary mapping processor types to processor instances.
        output_vars: List of output variables to generate.
        input_vars: List of input variables to extract.
    """

    def __init__(
        self,
        processor_configs: List[BaseProcessorConfig],
        input_vars: List[InputVar],
        output_vars: List[OutputVar],
        context: Optional[ProcessorContext] = None,
        on_row_error: str = "drop",
    ) -> None:
        """Initialize the MMIRAGE mapper.

        Args:
            processor_configs: List of processor configurations.
            input_vars: List of input variable definitions.
            output_vars: List of output variable definitions.
            context: The worker's context, shared by every processor: shard,
                run id, and the ``--export-prompts`` path. Defaults to shard 0.
            on_row_error: ``drop``, ``keep_null`` or ``fail``; see
                ``ProcessingParams.on_row_error``.
        """
        self.on_row_error = on_row_error
        # Rows in error per input or output name, and the first few errors.
        self.errors_by_output: Dict[str, int] = {}
        self.first_errors: List[RowError] = []
        # Rows of the current dataset split seen so far, reset by begin_split.
        self._rows_in_split = 0
        self.processors: Dict[str, BaseProcessor] = dict()
        self.input_vars = input_vars
        self.output_vars = output_vars

        # Per filter step, keyed by its index in output_vars: rows that reached
        # the step, rows its predicate rejected, rows its predicate raised on.
        filter_indices = [
            i for i, v in enumerate(output_vars) if isinstance(v, FilterStep)
        ]
        self.has_filter = bool(filter_indices)
        self.rows_seen: Dict[int, int] = {i: 0 for i in filter_indices}
        self.rows_filtered: Dict[int, int] = {i: 0 for i in filter_indices}
        self.rows_dropped_by_error: Dict[int, int] = {i: 0 for i in filter_indices}
        self._warned: Set[int] = set()

        context = context if context is not None else ProcessorContext()
        for config in processor_configs:
            processor_cls = ProcessorRegistry.get_processor(config.type)
            logger.info(f"✅ Successfully loaded processor of type {config.type}")
            self.processors[config.name] = processor_cls(config, context)

    def rewrite_batch(
        self,
        batch: Dict[str, List[Any]],
        image_base_path: Optional[str] = None,
    ) -> Tuple[List[VariableEnvironment], List[int]]:
        """Transform a batch of samples by computing output variables.

        Args:
            batch: Dictionary mapping column names to lists of values.
            image_base_path: Optional base directory for resolving relative image paths.

        Returns:
            The VariableEnvironments with all output variables computed, and the
            position within this batch of the row each one came from. Rows
            rejected by a filter step are absent from both lists, so a caller
            that knows the batch's dataset indices can recover which rows
            survived without the environments carrying their own position.

            Rows in error are handled per ``on_row_error``: absent with
            ``drop``, present with ``keep_null``.

        Raises:
            RuntimeError: If an output variable type has no registered processor,
                or a row fails with ``on_row_error: fail``.
        """
        batch_environment = VariableEnvironment.from_batch_input_variables(
            batch, self.input_vars, image_base_path
        )
        # Batches of a split arrive in order, so this batch starts after the
        # rows already seen: batch_start + position is the row's split position.
        batch_start = self._rows_in_split
        self._rows_in_split += len(batch_environment)
        rows = [batch_start + p for p in range(len(batch_environment))]
        return self.rewrite_envs(batch_environment, rows)

    def rewrite_envs(
        self,
        batch_environment: List[VariableEnvironment],
        rows: List[int],
        count_errors: bool = True,
    ) -> Tuple[List[VariableEnvironment], List[int]]:
        """Compute the output variables of rows whose environments are built.

        Args:
            batch_environment: One environment per row.
            rows: The split position of each row, which batch requests record.
            count_errors: Whether rows already in error count as new errors;
                False for rows saved between rounds, counted when they failed.

        Returns:
            Like ``rewrite_batch``.
        """
        positions = list(range(len(batch_environment)))
        # Rows in error, kept aside with their position so later steps never
        # compute anything from a bad value; returned with keep_null.
        set_aside: List[Tuple[int, VariableEnvironment]] = []
        batch_environment, positions = self._set_aside_errors(
            batch_environment, positions, set_aside, count=count_errors
        )

        for idx, output_var in enumerate(self.output_vars):
            # Every row was filtered out: nothing left for the later steps.
            if not batch_environment:
                break

            if isinstance(output_var, FilterStep):
                result = output_var.apply(batch_environment)
                self.rows_seen[idx] += len(batch_environment)
                self.rows_filtered[idx] += result.n_filtered
                self.rows_dropped_by_error[idx] += result.n_errored
                if result.first_error is not None and idx not in self._warned:
                    self._warned.add(idx)
                    position, exc = result.first_error
                    logger.warning(
                        f"Filter step outputs[{idx}] ({output_var.predicate!r}) raised "
                        f"on row {position} of a batch: {type(exc).__name__}: {exc}. "
                        "Such rows are dropped and counted in rows_dropped_by_error; "
                        "further errors from this step are not logged."
                    )
                batch_environment = result.kept
                positions = [positions[p] for p in result.kept_positions]
                continue

            if output_var.processor not in self.processors:
                raise RuntimeError(
                    f"Output '{output_var.name}' uses processor "
                    f"'{output_var.processor}', not among {sorted(self.processors)}"
                )

            processor = self.processors[output_var.processor]
            processor.begin_batch([rows[p] for p in positions])
            batch_environment = processor.batch_process_sample(
                batch_environment, output_var
            )
            batch_environment, positions = self._set_aside_errors(
                batch_environment, positions, set_aside
            )

        if self.on_row_error == "keep_null" and set_aside:
            return self._merge_back(batch_environment, positions, set_aside)
        return batch_environment, positions

    def _set_aside_errors(
        self,
        envs: List[VariableEnvironment],
        positions: List[int],
        set_aside: List[Tuple[int, VariableEnvironment]],
        count: bool = True,
    ) -> Tuple[List[VariableEnvironment], List[int]]:
        """Count the rows in error, move them to ``set_aside``, return the others."""
        if not any(env.has_error() for env in envs):
            return envs, positions
        kept_envs: List[VariableEnvironment] = []
        kept_positions: List[int] = []
        for env, position in zip(envs, positions):
            if env.error is None:
                kept_envs.append(env)
                kept_positions.append(position)
                continue
            if count:
                self.record_error(env.error)
            set_aside.append((position, env))
        return kept_envs, kept_positions

    def record_error(self, error: RowError) -> None:
        """Count a failed row, or raise with ``on_row_error: fail``."""
        if self.on_row_error == "fail":
            raise RuntimeError(
                f"Row failed with on_row_error: fail ({error}). Use drop or "
                "keep_null to let a shard finish with some rows in error."
            )
        name = error.output_name
        if name not in self.errors_by_output:
            logger.warning(
                f"A row failed on '{name}': {error}. Rows in error are "
                f"handled per on_row_error ({self.on_row_error}); further "
                "errors on this variable are counted, not logged."
            )
        self.errors_by_output[name] = self.errors_by_output.get(name, 0) + 1
        if len(self.first_errors) < MAX_KEPT_ERRORS:
            self.first_errors.append(error)

    def render(
        self,
        renderer: "TemplateRenderer",
        envs: List[VariableEnvironment],
        positions: List[int],
    ) -> Tuple[List[Dict[str, Any]], List[VariableEnvironment], List[int]]:
        """Render ``output_schema`` for each row; a row that cannot render fails.

        The failure is named ``output_schema`` and handled per
        ``on_row_error`` like any other. Rows already in error (kept with
        keep_null) and rows failing here with keep_null are rendered key by
        key, with None for the keys that cannot be rendered.

        Returns:
            The rendered rows, and the environments and positions of the
            rows kept, aligned with them.
        """
        rows: List[Dict[str, Any]] = []
        kept_envs: List[VariableEnvironment] = []
        kept_positions: List[int] = []
        for env, position in zip(envs, positions):
            if env.has_error():
                row = renderer.render_lenient(env)
            else:
                try:
                    row = renderer.render(env)
                except TemplateError as exc:
                    env = VariableEnvironment(
                        dict(env.to_dict()),
                        env.get_image_vars(),
                        RowError("output_schema", str(exc), type(exc).__name__),
                    )
                    self.record_error(cast(RowError, env.error))
                    if self.on_row_error == "drop":
                        continue
                    row = renderer.render_lenient(env)
            rows.append(row)
            kept_envs.append(env)
            kept_positions.append(position)
        return rows, kept_envs, kept_positions

    def _merge_back(
        self,
        envs: List[VariableEnvironment],
        positions: List[int],
        set_aside: List[Tuple[int, VariableEnvironment]],
    ) -> Tuple[List[VariableEnvironment], List[int]]:
        """Rows in error back among the others in position order, outputs they miss set to None."""
        names = [v.name for v in self.output_vars if not isinstance(v, FilterStep)]
        filled = []
        for position, env in set_aside:
            for name in names:
                if name not in env.to_dict():
                    env = env.with_variable(name, None)
            filled.append((position, env))
        merged = sorted([*zip(positions, envs), *filled], key=lambda row: row[0])
        return [env for _, env in merged], [position for position, _ in merged]

    @property
    def may_drop_rows(self) -> bool:
        """Whether a batch can come back shorter: a filter step, or dropped errors."""
        return self.has_filter or self.on_row_error == "drop"

    @property
    def rows_errored(self) -> int:
        """Rows in error so far, over every input and output."""
        return sum(self.errors_by_output.values())

    def check_row_errors(self, rows: int, max_rate: float) -> None:
        """Fail when more than ``max_rate`` of the shard's ``rows`` are in error.

        Raises:
            RuntimeError: With the count per variable and the first errors.
        """
        if rows and self.rows_errored / rows > max_rate:
            raise RuntimeError(
                f"{self.rows_errored} of {rows} rows failed, above "
                f"max_row_error_rate={max_rate}; by variable: {self.errors_by_output}; "
                f"first errors: {[str(e) for e in self.first_errors]}"
            )

    def total_rows_filtered(self) -> int:
        """Rows rejected by a filter predicate, summed over all filter steps."""
        return sum(self.rows_filtered.values())

    def total_rows_dropped_by_error(self) -> int:
        """Rows whose filter predicate raised, summed over all filter steps."""
        return sum(self.rows_dropped_by_error.values())

    def filter_summary(self) -> List[str]:
        """One line per filter step with the rows it saw, rejected, and errored on."""
        lines: List[str] = []
        for idx, seen in self.rows_seen.items():
            step = cast(FilterStep, self.output_vars[idx])
            lines.append(
                f"Filter step outputs[{idx}] ({step.predicate!r}): {seen} rows in, "
                f"{self.rows_filtered[idx]} filtered, "
                f"{self.rows_dropped_by_error[idx]} dropped by error"
            )
        return lines

    def check_filter_errors(
        self,
        rows_seen_before: Optional[Dict[int, int]] = None,
        errors_before: Optional[Dict[int, int]] = None,
    ) -> None:
        """Fail when a filter step's predicate raised on every row it saw.

        A predicate that errors on some rows reflects the data; one that errors
        on all of them is wrong (misspelled attribute, wrong type) and would
        otherwise silently drop the whole shard.

        Raises:
            RuntimeError: Naming the step and its predicate.
        """
        for idx, seen in self.rows_seen.items():
            seen -= (rows_seen_before or {}).get(idx, 0)
            errors = self.rows_dropped_by_error[idx] - (errors_before or {}).get(idx, 0)
            if seen > 0 and errors == seen:
                step = cast(FilterStep, self.output_vars[idx])
                raise RuntimeError(
                    f"Filter step outputs[{idx}] ({step.predicate!r}) raised on "
                    f"every one of its {seen} rows; the predicate is wrong, not the data"
                )

    def metrics(self) -> ProcessorMetrics:
        """Sum of every processor's metrics."""
        total = ProcessorMetrics()
        for processor in self.processors.values():
            metrics = processor.metrics()
            total.input_tokens += metrics.input_tokens
            total.output_tokens += metrics.output_tokens
            total.load_seconds += metrics.load_seconds
            total.rows_fallback += metrics.rows_fallback
        return total

    def begin_split(self, dataset_idx: int, split: str) -> None:
        """Tell every processor which dataset split the next batches come from."""
        self._rows_in_split = 0
        for processor in self.processors.values():
            processor.begin_split(dataset_idx, split)

    def finalize_processors(self) -> None:
        """Finalize processors that expose a finalize lifecycle hook."""
        for processor in self.processors.values():
            processor.finalize()

    def shutdown(self) -> None:
        """Shut down all processors and release their resources."""
        for processor in self.processors.values():
            processor.shutdown()
