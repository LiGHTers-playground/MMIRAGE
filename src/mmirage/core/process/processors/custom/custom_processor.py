"""Custom processor implementation for executing user-defined Python functions."""

import concurrent.futures
import copy
import logging
import multiprocessing
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from pebble import ProcessExpired, ProcessPool

from mmirage.core.process.base import (
    BaseProcessor,
    ProcessorContext,
    ProcessorMetrics,
    ProcessorRegistry,
)
from mmirage.core.process.processors.custom.config import (
    CustomOutputVar,
    CustomProcessorConfig,
)
from mmirage.core.process.processors.custom.worker import (
    execute_custom_function,
    initialize_worker,
)
from mmirage.core.process.variables import VariableEnvironment

logger = logging.getLogger(__name__)


@ProcessorRegistry.register("custom", CustomProcessorConfig, CustomOutputVar)
class CustomProcessor(BaseProcessor[CustomOutputVar]):
    """Processor that runs user-provided Python scripts in a persistent, isolated process pool.

    Workers are started with the configured ``start_method`` ('spawn' by default, which
    isolates them from the parent's state) and misbehaving scripts trip a circuit breaker.
    """

    def __init__(
        self, config: CustomProcessorConfig, context: Optional[ProcessorContext] = None
    ) -> None:
        """Initialize the processor and eagerly start the worker pool.

        Args:
            config: Custom module configuration.
            context: The worker's context.

        Raises:
            FileNotFoundError: If ``config.script_path`` does not exist.
        """
        start_time = time.time()
        super().__init__(config, context)
        self.config: CustomProcessorConfig = config
        self._error_count = 0
        self._timeout_count = 0
        self._rows_fallback = 0
        self._is_broken = False
        self._trip_reason = ""

        # check user script file existence
        if not os.path.exists(self.config.script_path):
            raise FileNotFoundError(
                f"CustomProcessor failed to boot: script_path '{self.config.script_path}' does not exist."
            )

        self._pool = ProcessPool(
            max_workers=self.config.max_workers,
            context=multiprocessing.get_context(self.config.start_method),
            initializer=initialize_worker,
            # pebble annotates `initargs` as a list, while its own default
            # for it is `()`.
            initargs=(self.config.script_path, self.config.function_name),  # pyright: ignore[reportArgumentType]
        )

        self._load_time = time.time() - start_time
        logger.info(
            f"Initialized CustomProcessor pool with {self.config.max_workers} '{self.config.start_method}' workers "
            f"(target: {self.config.function_name} in {self.config.script_path})"
        )

    def batch_process_sample(
        self, batch: List[VariableEnvironment], output_var: CustomOutputVar
    ) -> List[VariableEnvironment]:
        """Process a batch of data rows through the user's custom function.

        Rows are scheduled in parallel and reassembled in input order. A row that
        times out or whose script raises gets ``fallback_value`` when it is set
        (counted in ``rows_fallback``), and a row error otherwise. Timeouts and
        errors are also counted over the shard, never reset: once ``max_timeouts``
        or ``max_errors`` (when set) is reached, the pool is stopped and every
        later call raises.

        Args:
            batch: Rows to process.
            output_var: Variable the function's return value is bound to.

        Returns:
            The input rows, each extended with ``output_var``.

        Raises:
            RuntimeError: If the circuit breaker is or becomes tripped.
        """

        if self._is_broken:
            raise RuntimeError(
                f"Custom processor circuit breaker tripped: {self._trip_reason}"
            )

        # to guarantee strict input ordering
        results: List[Any] = [None] * len(batch)
        # Row index -> (message, exception type) for the rows that failed.
        failures: Dict[int, Tuple[str, str]] = {}

        row_dicts = [dict(env.to_dict()) for env in batch]

        # None disables the per-row timeout
        timeout_seconds = (
            self.config.timeout_ms / 1000.0
            if self.config.timeout_ms is not None
            else None
        )
        future_to_index = {}
        for index, row_dict in enumerate(row_dicts):
            future = self._pool.schedule(
                execute_custom_function,
                # pebble annotates `args` as a list and `timeout` as a float,
                # while its own defaults for them are `()` and `None`.
                args=(row_dict,),  # pyright: ignore[reportArgumentType]
                timeout=timeout_seconds,  # pyright: ignore[reportArgumentType]
            )
            future_to_index[future] = index

        for future in concurrent.futures.as_completed(future_to_index.keys()):
            index = future_to_index[future]

            try:
                results[index] = future.result()

            except concurrent.futures.TimeoutError:
                self._timeout_count += 1
                failures[index] = (
                    f"timed out after {self.config.timeout_ms} ms",
                    "TimeoutError",
                )
                limit = self.config.max_timeouts
                if limit is not None and self._timeout_count >= limit:
                    self._trip_circuit_breaker(
                        "Max timeouts reached. Tripping circuit breaker and shutting down pool."
                    )
            except ProcessExpired as e:
                # critical error : process died unexpectedly during its execution
                self._trip_circuit_breaker(f"Worker process crashed fatally : {e}")
            except Exception as e:  # whatever the user script raised
                failures[index] = (str(e), type(e).__name__)
                self._error_count += 1
                limit = self.config.max_errors
                if limit is not None and self._error_count >= limit:
                    self._trip_circuit_breaker(
                        "Max errors reached. Tripping circuit breaker and shutting down pool."
                    )

        updated_batch = []
        for index, (env, result) in enumerate(zip(batch, results)):
            if index not in failures:
                updated_batch.append(env.with_variable(output_var.name, result))
            elif self.config.fallback_value is not None:
                self._rows_fallback += 1
                logger.debug(
                    f"Row {index} failed ({failures[index][0]}); fallback used"
                )
                fallback = copy.deepcopy(self.config.fallback_value)
                updated_batch.append(env.with_variable(output_var.name, fallback))
            else:
                updated_batch.append(env.with_error(output_var.name, *failures[index]))

        return updated_batch

    def shutdown(self) -> None:
        """Stop the persistent worker pool.

        Teardown belongs here rather than in ``finalize()``: the latter runs after every
        dataset while the same pool is reused for the next one.
        """
        if not self._is_broken:
            self._pool.stop()
            self._pool.join()

    def _trip_circuit_breaker(self, reason: str) -> None:
        """Helper to centralize circuit breaker hard-fail logic."""
        self._is_broken = True
        self._trip_reason = reason
        logger.error(f"Tripping circuit breaker: {reason}")
        self._pool.stop()
        self._pool.join()
        raise RuntimeError(f"Custom processor circuit breaker tripped: {reason}")

    def metrics(self) -> ProcessorMetrics:
        """Seconds spent starting the worker pool."""
        return ProcessorMetrics(
            load_seconds=self._load_time, rows_fallback=self._rows_fallback
        )
