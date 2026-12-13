"""Rounds: the outputs computed between two waits for provider batches.

A batch_api output is submitted during the shard map but its value only
exists once the provider batch completes. A round runs the outputs in order
until the first one that reads a batch_api output still pending; the rows'
variables are then saved as state, and `mmirage merge` resumes from there
with the results injected.
"""

from __future__ import annotations

import os
import pickle
from typing import List, Optional

from mmirage.core.process.processors.filter.config import FilterStep
from mmirage.core.process.variables import (
    BaseVar,
    InputVar,
    OutputVar,
    VariableEnvironment,
)

# The row's VariableEnvironment (variables, image flags, error), pickled.
ENV_COLUMN = "__mmirage_env__"
# The row's position in its dataset split: the receipts' source_index.
ROW_COLUMN = "__mmirage_row__"
STATE_COLUMNS = (ENV_COLUMN, ROW_COLUMN)


def round_end(inputs: List[InputVar], outputs: List[OutputVar], start: int) -> int:
    """Index after the last output of the round that starts at ``outputs[start]``.

    Everything before ``start`` is available, batch_api results included.
    """
    available: List[BaseVar] = [*inputs, *outputs[:start]]
    pending = False
    for i in range(start, len(outputs)):
        output = outputs[i]
        if isinstance(output, FilterStep):
            computable = not output.missing_names(available)
        else:
            computable = output.is_computable(available)
        if not computable or (pending and output.reads_all_variables):
            return i
        if not output.available_at_map_time:
            pending = True
        elif not isinstance(output, FilterStep):
            available.append(output)
    return len(outputs)


def pending_outputs(outputs: List[OutputVar], start: int, end: int) -> List[str]:
    """Names of the batch_api outputs submitted by the round ``outputs[start:end]``."""
    return [o.name for o in outputs[start:end] if not o.available_at_map_time]


def state_dir(output_dir: str, shard_id: int, run_id: Optional[str] = None) -> str:
    """Where a dataset's shard saves its rows between rounds."""
    name = f"shard_{shard_id}"
    if run_id:
        name += f".{run_id}"
    return os.path.join(output_dir, "state", name)


def encode(env: VariableEnvironment) -> bytes:
    """A row's environment as stored in ``ENV_COLUMN``."""
    return pickle.dumps(env)


def decode(data: bytes) -> VariableEnvironment:
    """The environment ``encode`` stored; only for state this pipeline wrote."""
    return pickle.loads(data)
