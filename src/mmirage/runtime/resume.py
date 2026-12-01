"""`mmirage merge` for batch_api configs: inject the results and finish the rows.

For each shard awaiting provider batches, the rows saved at the end of its
round get their batch_api results, run the next round, and are either
rendered into the shard's output or, when the next round submits batch_api
outputs of its own, saved again to wait for those.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from datasets import DatasetDict, load_from_disk

from mmirage.core.process.base import ProcessorContext
from mmirage.core.process.batch.collector import fetch_results, result_error
from mmirage.core.process.batch.metadata_paths import (
    NoMetadataReceiptsError,
    resolve_metadata_paths,
)
from mmirage.core.process.batch.metadata_utils import _read_metadata_records
from mmirage.core.process.batch.provider_resolution import resolve_provider_configs
from mmirage.core.process.mapper import MMIRAGEMapper
from mmirage.core.process.processors.batch_api.config import BatchApiOutputVar
from mmirage.core.process.variables import VariableEnvironment
from mmirage.core.writer.renderer import TemplateRenderer
from mmirage.runtime import rounds
from mmirage.runtime.services import collect_services, running_services
from mmirage.shard_utils import (
    AWAITING_BATCH,
    ShardStats,
    _cleanup_old_shard_data,
    _count_rows,
    _dataset_out_dir,
    _drop_empty_splits,
    _mark_success,
    _save_dataset_atomic,
    read_status,
    shard_state_dir,
)

if TYPE_CHECKING:
    from mmirage.config.config import MMirageConfig

logger = logging.getLogger(__name__)

# (dataset_idx, split, shard_id, source_index, output_name), as fetch_results keys.
_Key = Tuple[int, str, int, int, str]


def parse_result(
    env: VariableEnvironment,
    output_var: BatchApiOutputVar,
    result: Optional[Dict[str, Any]],
) -> VariableEnvironment:
    """``env`` with the provider's result for ``output_var``, or a row error."""
    name = output_var.name
    if result is None:
        return env.with_error(name, "the provider returned no result for this request")
    error = result_error(result)
    if error:
        return env.with_error(name, error, str(result.get("status") or "ProviderError"))
    text = str(result.get("generated_text") or "").strip()
    if output_var.output_type != "JSON":
        return env.with_variable(name, text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return env.with_error(
            name, f"invalid JSON ({exc}): {text[:200]!r}", type(exc).__name__
        )
    missing = [
        f
        for f in output_var.output_schema
        if not isinstance(value, dict) or f not in value
    ]
    if missing:
        return env.with_error(name, f"JSON output lacks {missing}", "ValidationError")
    return env.with_variable(name, value)


def _missing_results(
    cfg: "MMirageConfig",
    shard_id: int,
    pending: List[str],
    results: Dict[_Key, Dict[str, Any]],
    awaiting: Dict[str, Any],
) -> int:
    """Requests of the shard's saved rows that have no result yet."""
    missing = 0
    for ds_idx, ds_config in enumerate(cfg.loading_params.datasets):
        for split, state in _state_splits(
            ds_config.output_dir, shard_id, ds_idx, awaiting
        ):
            for data, row in zip(state[rounds.ENV_COLUMN], state[rounds.ROW_COLUMN]):
                if rounds.decode(data).has_error():
                    continue  # failed before its requests were made
                missing += sum(
                    (ds_idx, split, shard_id, row, name) not in results
                    for name in pending
                )
    return missing


def _state_splits(
    output_dir: str, shard_id: int, dataset_idx: int, awaiting: Dict[str, Any]
):
    """``(split, dataset)`` of each saved split; nothing when no row was saved."""
    expected = awaiting.get("datasets")
    if expected is not None and dataset_idx not in expected:
        return []
    path = rounds.state_dir(output_dir, shard_id, awaiting.get("state_run_id"))
    try:
        state = load_from_disk(path)
    except FileNotFoundError:
        if expected is not None:
            raise RuntimeError(
                f"Shard {shard_id} dataset {dataset_idx}: expected state directory "
                f"is missing: {path}"
            ) from None
        return []
    if isinstance(state, DatasetDict):
        return [(str(split), ds) for split, ds in state.items()]
    return [("", state)]


def resume_batches(
    cfg: "MMirageConfig",
    metadata_paths: Optional[List[str]] = None,
    allow_partial: bool = False,
) -> bool:
    """Finish every shard awaiting provider batches, as far as their results go.

    Args:
        cfg: The config the shards ran with.
        metadata_paths: Receipt paths; resolved from the config when omitted.
        allow_partial: Turn requests without a result into row errors instead
            of refusing to resume.

    Returns:
        True when no shard is left awaiting batches.

    Raises:
        RuntimeError: If requests have no result yet and not ``allow_partial``.
    """
    state_root = cfg.loading_params.get_state_root()
    shard_ids = [
        k
        for k in range(cfg.loading_params.get_num_shards())
        if read_status(shard_state_dir(k, state_root)).status == AWAITING_BATCH
    ]
    if not shard_ids:
        return True
    try:
        paths = resolve_metadata_paths(cfg, metadata_paths)
    except NoMetadataReceiptsError:
        if metadata_paths is not None:
            raise
        paths = []
    records = _read_metadata_records(paths)
    done = True
    # Only the services of the processors the next rounds use: a model server
    # used before the batch step is not started again.
    params = cfg.processing_params
    used = set()
    for shard_id in shard_ids:
        awaiting = read_status(shard_state_dir(shard_id, state_root)).awaiting or {}
        start = int(awaiting.get("next_output", 0))
        end = rounds.round_end(params.inputs, params.outputs, start)
        used |= {output.processor for output in params.outputs[start:end]}
    with running_services(collect_services(cfg, used)) as service_env:
        previous_env = {key: os.environ.get(key) for key in service_env}
        os.environ.update(service_env)
        try:
            for shard_id in shard_ids:
                status = read_status(shard_state_dir(shard_id, state_root))
                run_id = (status.awaiting or {}).get("run_id") or ""
                shard_records = [
                    record
                    for record in records
                    if record.shard_id == shard_id and record.run_id == run_id
                ]
                results = fetch_results(
                    shard_records, resolve_provider_configs(shard_records, cfg)
                )
                done &= _resume_shard(cfg, shard_id, results, allow_partial)
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    return done


def _resume_shard(
    cfg: "MMirageConfig",
    shard_id: int,
    results: Dict[_Key, Dict[str, Any]],
    allow_partial: bool,
) -> bool:
    """Run the next round of one shard; True if that was its last round."""
    params = cfg.processing_params
    state_dir = shard_state_dir(shard_id, cfg.loading_params.get_state_root())
    status = read_status(state_dir)
    assert status.awaiting is not None
    start, pending = (
        int(status.awaiting["next_output"]),
        list(status.awaiting["pending"]),
    )

    missing = _missing_results(cfg, shard_id, pending, results, status.awaiting)
    if missing and not allow_partial:
        raise RuntimeError(
            f"Shard {shard_id}: {missing} batch request(s) have no result yet. Wait "
            "for the batches to complete (`mmirage check`), or pass --allow-partial "
            "to count them as row errors."
        )

    outputs = params.outputs
    end = rounds.round_end(params.inputs, outputs, start)
    next_pending = rounds.pending_outputs(outputs, start, end)
    if not next_pending and end < len(outputs):
        raise RuntimeError(f"outputs[{end}] reads a variable nothing computes")
    used = {output.processor for output in outputs[start:end]}
    context = ProcessorContext(shard_id=shard_id)
    mapper = MMIRAGEMapper(
        [p for p in cfg.processors if p.name in used],
        params.inputs,
        outputs[start:end],
        context=context,
        on_row_error=params.on_row_error,
    )
    previous = status.stats or ShardStats()
    mapper.errors_by_output = dict(previous.errors_by_output or {})
    renderer = TemplateRenderer(params.output_schema)
    by_name = {o.name: o for o in outputs if isinstance(o, BatchApiOutputVar)}
    usage = {"input_tokens": 0, "output_tokens": 0}

    # Imported here: shard_process imports this package's rounds module.
    from mmirage.shard_process import (
        _cast_image_columns,
        _image_path_schema_cols,
        _map_split,
    )

    image_cols = _image_path_schema_cols(outputs, params.output_schema, renderer)

    try:
        saved: List[Tuple[Any, Optional[Any]]] = []
        for ds_idx, ds_config in enumerate(cfg.loading_params.datasets):
            processed = {}
            for split, state in _state_splits(
                ds_config.output_dir, shard_id, ds_idx, status.awaiting
            ):

                def inject(env, row, ds_idx=ds_idx, split=split):
                    if env.has_error():
                        return env
                    for name in pending:
                        result = results.get((ds_idx, split, shard_id, row, name))
                        for key in usage:
                            usage[key] += int((result or {}).get(key) or 0)
                        env = parse_result(env, by_name[name], result)
                        if env.error is not None:
                            mapper.record_error(env.error)
                            break
                    return env

                processed[split] = _map_split(
                    state,
                    mapper=mapper,
                    renderer=renderer,
                    image_base_path=ds_config.image_base_path,
                    batch_size=cfg.loading_params.get_batch_size(),
                    remove_columns=params.remove_columns,
                    desc=f"Resume shard {shard_id} dataset {ds_idx}",
                    dataset_idx=ds_idx,
                    split=split,
                    save_state=bool(next_pending),
                    inject=inject,
                )
            if not processed:
                saved.append((ds_config, None))
                continue
            ds = processed[""] if list(processed) == [""] else DatasetDict(processed)
            saved.append((ds_config, _drop_empty_splits(ds)))
        mapper.finalize_processors()
        mapper.check_filter_errors()
        mapper.check_row_errors(previous.rows_processed or 0, params.max_row_error_rate)
    finally:
        mapper.shutdown()

    for ds_config, ds in saved:
        out_dir = _dataset_out_dir(shard_id, ds_config)
        if next_pending:
            if ds is not None:
                _save_dataset_atomic(
                    ds, rounds.state_dir(ds_config.output_dir, shard_id, context.run_id)
                )
            continue
        if ds is None:
            _cleanup_old_shard_data(out_dir)
        else:
            if image_cols and params.cast_images:
                ds = _cast_image_columns(ds, image_cols)
            _save_dataset_atomic(ds, out_dir)

    stats = previous
    stats.rows_filtered = (stats.rows_filtered or 0) + mapper.total_rows_filtered()
    stats.rows_dropped_by_error = (
        stats.rows_dropped_by_error or 0
    ) + mapper.total_rows_dropped_by_error()
    stats.rows_errored = mapper.rows_errored
    stats.errors_by_output = dict(mapper.errors_by_output)
    stats.first_errors = (previous.first_errors or []) + [
        str(e) for e in mapper.first_errors
    ]
    stats.first_errors = stats.first_errors[:5]
    stats.input_tokens = (stats.input_tokens or 0) + usage["input_tokens"] or None
    stats.output_tokens = (stats.output_tokens or 0) + usage["output_tokens"] or None
    # runtime_seconds stays the first round's: the wait for the provider and
    # the resume are not shard processing time.
    if next_pending:
        _mark_success(
            state_dir,
            stats,
            awaiting={
                "next_output": end,
                "pending": next_pending,
                "run_id": context.run_id,
                "state_run_id": context.run_id,
                "datasets": [i for i, (_, ds) in enumerate(saved) if ds is not None],
            },
        )
        for ds_config, _ in saved:
            _cleanup_old_shard_data(
                rounds.state_dir(
                    ds_config.output_dir, shard_id, status.awaiting.get("state_run_id")
                )
            )
        logger.info(f"Shard {shard_id} submitted {next_pending}; merge again once done")
        return False
    stats.rows_written = sum(_count_rows(ds) for _, ds in saved if ds is not None)
    stats.rows_written_by_dataset = [
        _count_rows(ds) if ds is not None else 0 for _, ds in saved
    ]
    _mark_success(state_dir, stats)
    for ds_config, _ in saved:
        _cleanup_old_shard_data(
            rounds.state_dir(
                ds_config.output_dir, shard_id, status.awaiting.get("state_run_id")
            )
        )
    logger.info(f"Shard {shard_id} finished: {stats.rows_written} rows")
    return True
