"""Mapper for orchestrating variable transformations."""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple, cast

from mmirage.core.process.base import (
    AutoProcessor,
    BaseProcessor,
    BaseProcessorConfig,
    TokenCounts,
)
from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.variables import (
    InputVar,
    OutputVar,
    VariableEnvironment,
)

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
        export_prompts_dir: Optional[str] = None,
        shard_id: int = 0,
    ) -> None:
        """Initialize the MMIRAGE mapper.

        Args:
            processor_configs: List of processor configurations.
            input_vars: List of input variable definitions.
            output_vars: List of output variable definitions.
            export_prompts_dir: Value of --export-prompts.
            shard_id: Shard index for this worker, forwarded to processors.
        """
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

        for config in processor_configs:
            processor_cls = AutoProcessor.from_name(config.type)
            logger.info(f"✅ Successfully loaded processor of type {config.type}")

            if hasattr(config, "export_prompts_dir"):
                # Item 8 of #61 hands this to the processor instead of writing
                # it onto a config object that has no such field.
                config.export_prompts_dir = export_prompts_dir  # pyright: ignore[reportAttributeAccessIssue]
            self.processors[config.type] = processor_cls(config, shard_id=shard_id)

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

        Raises:
            RuntimeError: If an output variable type has no registered processor.
        """
        batch_environment = VariableEnvironment.from_batch_input_variables(
            batch, self.input_vars, image_base_path
        )
        positions = list(range(len(batch_environment)))
        # Batches of a split arrive in order, so this batch starts after the
        # rows already seen: batch_start + position is the row's split position.
        batch_start = self._rows_in_split
        self._rows_in_split += len(batch_environment)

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

            if output_var.type not in self.processors:
                raise RuntimeError(
                    f"Output {output_var.type} not in registered processors: {self.processors.keys()}"
                )

            processor = self.processors[output_var.type]
            processor.begin_batch([batch_start + p for p in positions])
            batch_environment = processor.batch_process_sample(
                batch_environment, output_var
            )

        return batch_environment, positions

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

    def get_token_counts(self) -> TokenCounts:
        """Return cumulative token counts aggregated across all LLM processors.

        Sums ``input_tokens`` and ``output_tokens`` from every processor that
        exposes a ``get_token_counts()`` method (i.e., ``LLMProcessor``).

        Returns:
            TokenCounts with ``input_tokens`` and ``output_tokens`` fields.
        """
        total_input = 0
        total_output = 0
        for proc in self.processors.values():
            if hasattr(proc, "get_token_counts"):
                counts = proc.get_token_counts()
                total_input += counts.input_tokens
                total_output += counts.output_tokens
        return TokenCounts(input_tokens=total_input, output_tokens=total_output)

    def get_load_time(self) -> float:
        """Return total model-loading time (seconds) summed across all LLM processors."""
        total = 0.0
        for proc in self.processors.values():
            if hasattr(proc, "get_load_time"):
                total += proc.get_load_time()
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
