"""Main script for processing dataset shards with MMIRAGE.

Supports both text-only and multimodal (vision-language) processing.
"""

import argparse
import logging
import os
import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict, concatenate_datasets

from mmirage.config.load import load_mmirage_config
from mmirage.config.schema import LoadingParams
from mmirage.core.loader.base import DatasetLike
from mmirage.core.loader.utils import load_datasets_from_configs
from mmirage.core.process.base import ProcessorContext
from mmirage.core.process.mapper import MMIRAGEMapper
from mmirage.core.process.variables import OutputVar, VariableEnvironment
from mmirage.core.writer.renderer import TemplateRenderer
from mmirage.runtime import rounds
from mmirage.runtime.datasets_io import (
    cleanup_old_shard_data,
    columns_to_remove,
    count_rows,
    dataset_out_dir,
    drop_empty_splits,
    save_atomic,
    shard_dataset,
)
from mmirage.runtime.paths import non_empty_path
from mmirage.runtime.state import (
    AWAITING_BATCH,
    mark_failure,
    mark_running,
    mark_success,
    read_status,
    shard_state_dir,
)
from mmirage.runtime.stats import (
    GpuUtilizationPoller,
    ShardStats,
)

logger = logging.getLogger(__name__)

# With on_row_error: keep_null, why each row failed ("" when it did not).
ERRORS_COLUMN = "__mmirage_errors__"


def image_path_schema_cols(
    output_vars: List[OutputVar],
    output_schema: Dict[str, Any],
    renderer: TemplateRenderer,
) -> List[str]:
    """Return output-schema column names that map directly to image-path output variables.

    Uses duck typing on ``output_mode`` so no concrete processor import is needed.
    """
    image_path_var_names = {
        v.name
        for v in output_vars
        if getattr(v, "output_mode", None) == "path"
        or getattr(getattr(v, "output_mode", None), "value", None) == "path"
    }
    return [
        key
        for key, tmpl in output_schema.items()
        if isinstance(tmpl, str)
        and renderer.is_single_variable_template(tmpl) in image_path_var_names
    ]


def cast_image_columns(ds: DatasetLike, cols: List[str]) -> DatasetLike:
    """Cast image-path string columns to the HuggingFace Image feature.

    Empty strings (failure fallbacks) are normalised to ``None`` so that
    HuggingFace stores them as missing rather than raising a decode error.
    When ``save_to_disk`` is called, HuggingFace reads each path from disk
    and embeds the raw bytes in the Arrow file, making the shard portable.
    """
    try:
        from datasets import Image as HFImage
    except ImportError as exc:
        raise RuntimeError(
            "Generated image path columns require the optional HuggingFace "
            "`datasets.Image` feature when processing_params.cast_images is true. "
            "Install `datasets` with image support or set "
            "`processing_params.cast_images: false` to keep paths as strings."
        ) from exc

    def _normalise_col(batch: Dict[str, Any], col: str) -> Dict[str, Any]:
        normalized: List[Any] = []
        for v in batch[col]:
            if v is None:
                normalized.append(None)
            elif isinstance(v, str) and v.strip().lower() in ("", "none"):
                normalized.append(None)
            else:
                normalized.append(v)
        return {col: normalized}

    def _cast_column(dataset: Dataset, col: str) -> Dataset:
        dataset = dataset.map(
            _normalise_col,
            batched=True,
            fn_kwargs={"col": col},
            desc=f"Normalising {col}",
            load_from_cache_file=False,
        )
        return dataset.cast_column(col, HFImage())

    if isinstance(ds, DatasetDict):
        for col in cols:
            for split in list(ds.keys()):
                if col in ds[split].column_names:
                    ds[split] = _cast_column(ds[split], col)
    else:
        for col in cols:
            if col in ds.column_names:
                ds = _cast_column(ds, col)
    return ds


def rewrite_batch(
    batch: Dict[str, List[Any]],
    indices: List[int],
    *,
    mapper: MMIRAGEMapper,
    renderer: TemplateRenderer,
    image_base_path: Optional[str] = None,
    kept: Optional[List[int]] = None,
    save_state: bool = False,
    inject: Optional[Callable[[VariableEnvironment, int], VariableEnvironment]] = None,
) -> Dict[str, List[Any]]:
    """Rewrite a batch of samples by applying transformations.
    Args:
        batch: Dictionary mapping column names to lists of values.
        indices: Positions of the rows in their dataset split;
            ``Dataset.map(with_indices=True)`` passes them as the second
            positional argument.
        mapper: MMIRAGEMapper for processing transformations.
        renderer: TemplateRenderer for generating output.
        image_base_path: Optional base directory for resolving relative image paths.
        kept: When given, the index in the mapped dataset of every row that
            survived the filter steps and row errors is appended to it, in
            output order.
        save_state: Return each row's variables (``rounds.STATE_COLUMNS``)
            instead of rendering ``output_schema``: the round ends waiting for
            provider batches.
        inject: For a batch of saved rows (``rounds.STATE_COLUMNS``): called
            with each row's environment and split position, returns it with
            the batch results filled in.
    Returns:
        Dictionary mapping output keys to lists of rendered values.
    """
    if rounds.ENV_COLUMN in batch:
        assert inject is not None, "saved rows need their batch results"
        state_rows = batch[rounds.ROW_COLUMN]
        batch_environment, positions = mapper.rewrite_envs(
            [
                inject(rounds.decode(data), row)
                for data, row in zip(batch[rounds.ENV_COLUMN], state_rows)
            ],
            state_rows,
            count_errors=False,
        )
    else:
        state_rows = indices
        batch_environment, positions = mapper.rewrite_batch(batch, image_base_path)
    if not save_state:
        rows, batch_environment, positions = mapper.render(
            renderer, batch_environment, positions
        )
    if kept is not None:
        kept.extend(indices[position] for position in positions)
    if save_state:
        return {
            rounds.ENV_COLUMN: [rounds.encode(env) for env in batch_environment],
            rounds.ROW_COLUMN: [state_rows[position] for position in positions],
        }
    # An empty list per output key, not {}: `Dataset.map` rejects {} as a
    # schema mismatch but accepts a valid 0-row batch.
    rendered: Dict[str, List[Any]] = {
        key: [row[key] for row in rows] for key in renderer.output_schema
    }
    if mapper.on_row_error == "keep_null":
        rendered[ERRORS_COLUMN] = [
            str(env.error) if env.error else "" for env in batch_environment
        ]
    return rendered


def map_split(
    split_ds: Dataset,
    mapper: MMIRAGEMapper,
    renderer: TemplateRenderer,
    image_base_path: Optional[str],
    batch_size: int,
    remove_columns: bool,
    desc: str,
    dataset_idx: int = 0,
    split: str = "",
    save_state: bool = False,
    inject: Optional[Callable[[VariableEnvironment, int], VariableEnvironment]] = None,
) -> Dataset:
    """Map one dataset (or one split of a dataset dict) through ``rewrite_batch``.

    Columns are removed per split so a ``DatasetDict`` whose splits have
    different columns does not fail on a column missing from one of them.

    Processors are told which ``dataset_idx`` and ``split`` the rows belong to
    first, so batch requests can record where each result goes back.

    With a filter step, or rows in error dropped per ``on_row_error``, the
    map may return fewer rows than it received, which
    ``Dataset.map`` only accepts when every input column is removed. The kept
    row positions are collected instead, and when the caller wants the input
    columns they are selected back and joined column-wise onto the output.
    """
    mapper.begin_split(dataset_idx, split)
    fn_kwargs = {
        "mapper": mapper,
        "renderer": renderer,
        "image_base_path": image_base_path,
        "save_state": save_state,
        "inject": inject,
    }
    # Saved rows must lose their state columns, which only the kept-rows path
    # below removes.
    if not mapper.may_drop_rows and rounds.ENV_COLUMN not in split_ds.column_names:
        return split_ds.map(
            rewrite_batch,
            batched=True,
            batch_size=batch_size,
            with_indices=True,
            load_from_cache_file=False,
            desc=desc,
            fn_kwargs=fn_kwargs,
            remove_columns=columns_to_remove(split_ds) if remove_columns else [],
        )

    # Filled in-process by rewrite_batch, one call per batch in dataset order.
    # Safe because num_proc is unset: the map runs in this process.
    rows_seen_before = mapper.rows_seen.copy()
    errors_before = mapper.rows_dropped_by_error.copy()
    kept: List[int] = []
    ds_processed = split_ds.map(
        rewrite_batch,
        batched=True,
        batch_size=batch_size,
        with_indices=True,
        load_from_cache_file=False,
        desc=desc,
        fn_kwargs={**fn_kwargs, "kept": kept},
        remove_columns=split_ds.column_names,
    )
    mapper.check_filter_errors(rows_seen_before, errors_before)
    if remove_columns or len(ds_processed) == 0:
        return ds_processed

    # The positions are tracked beside the environments, so they can only
    # desync if a processor returns a batch of a different length than it was
    # given; `concatenate_datasets(axis=1)` would join the halves regardless.
    if len(kept) != len(ds_processed):
        raise RuntimeError(
            f"{len(kept)} kept row indices for {len(ds_processed)} output rows"
        )

    # Join the surviving input rows back on. `concatenate_datasets(axis=1)`
    # keeps features such as ClassLabel and Image as-is but raises on a
    # duplicated column name, so output-schema columns are dropped from the
    # input side first (the map would have overwritten them anyway).
    written = {*rounds.STATE_COLUMNS, *([] if save_state else renderer.output_schema)}
    kept_ds = split_ds.select(kept).remove_columns(
        [c for c in split_ds.column_names if c in written]
    )
    return concatenate_datasets([kept_ds, ds_processed], axis=1)


def resolve_shard_id(
    cli_value: Optional[int],
    env: Dict[str, str],
    loading_params: LoadingParams,
) -> Tuple[int, str]:
    """Pick this worker's shard id and say where it came from.

    Order: ``--shard-id``, then the ``SLURM_ARRAY_TASK_ID`` environment
    variable, then ``loading_params.shard_id`` (unless it named an
    environment variable that was not set).

    Raises:
        ValueError: If no source gives a shard id, or the id is outside
            ``[0, num_shards)``.
    """
    num_shards = loading_params.get_num_shards()
    env_value = env.get("SLURM_ARRAY_TASK_ID", "").strip()
    if cli_value is not None:
        shard_id, source = cli_value, "--shard-id"
    elif env_value:
        try:
            shard_id = int(env_value)
        except ValueError:
            raise ValueError(
                f"SLURM_ARRAY_TASK_ID={env_value!r} is not an integer"
            ) from None
        source = "SLURM_ARRAY_TASK_ID"
    elif not loading_params.is_shard_id_unresolved():
        shard_id, source = loading_params.get_shard_id(), "config"
    else:
        raise ValueError(
            "No shard id: pass --shard-id, set SLURM_ARRAY_TASK_ID, or give "
            "loading_params.shard_id a value (it references an environment "
            "variable that is not set in the worker)"
        )
    if not 0 <= shard_id < num_shards:
        raise ValueError(
            f"shard id {shard_id} from {source} is outside [0, {num_shards})"
        )
    return shard_id, source


def main():
    """
    Process a single shard of the dataset.
    Loads configuration, datasets, processes the shard using MMIRAGE
    transformations (including multimodal), and saves the result to disk.
    """
    ap = argparse.ArgumentParser("Process dataset shards using MMIRAGE with SGLang.")
    ap.add_argument(
        "--config",
        help="YAML config for MMIRAGE pipeline.",
        required=True,
    )
    ap.add_argument(
        "--export-prompts",
        type=non_empty_path,
        help="Directory or .jsonl path for exporting batch prompts instead of submitting them",
        default=None,
    )
    ap.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="Shard to process. Defaults to SLURM_ARRAY_TASK_ID, then loading_params.shard_id.",
    )
    args = ap.parse_args()

    cfg = load_mmirage_config(args.config)
    loading_params = cfg.loading_params
    processing_params = cfg.processing_params
    datasets_config = loading_params.datasets

    if not datasets_config:
        raise ValueError("No datasets provided in config.loading_params.datasets")

    shard_id, shard_id_source = resolve_shard_id(
        args.shard_id, dict(os.environ), loading_params
    )
    logger.info(f"Processing shard {shard_id} (from {shard_id_source})")
    num_shards = loading_params.get_num_shards()
    last_shard_id = num_shards - 1

    state_dir = shard_state_dir(shard_id, loading_params.get_state_root())
    if args.export_prompts and read_status(state_dir).status == AWAITING_BATCH:
        raise RuntimeError(
            f"Shard {shard_id} waits for provider batches; run `mmirage merge` "
            "first, or use another state_dir for the dry run."
        )

    gpu_poller: Optional[GpuUtilizationPoller] = None

    collect_stats = os.environ.get("MMIRAGE_COLLECT_STATS", "") == "1"
    if collect_stats:
        # Determine which physical GPU indices SGLang will use so the poller
        # measures only the active GPU(s) — not all GPUs on the node.
        # SLURM may allocate more GPUs than tp_size (e.g. gpus=4, tp_size=1).
        # We take only the first tp_size entries from CUDA_VISIBLE_DEVICES so
        # nvidia-smi --id receives exactly the GPUs SGLang is using.
        tp_size = 1
        for proc_cfg in cfg.processors:
            tp = getattr(getattr(proc_cfg, "server_args", None), "tp_size", None)
            if tp and int(tp) > 0:
                tp_size = int(tp)
                break
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if cuda_visible and cuda_visible.lower() not in ("all", "nodevfiles"):
            all_visible = [x.strip() for x in cuda_visible.split(",") if x.strip()]
            # Fall back to range-based indices if CUDA_VISIBLE_DEVICES was set
            # but contained only whitespace/empty entries after stripping.
            gpu_indices_for_polling: List[str] = (
                all_visible[:tp_size]
                if all_visible
                else [str(i) for i in range(tp_size)]
            )
        else:
            gpu_indices_for_polling = [str(i) for i in range(tp_size)]

        gpu_poller = GpuUtilizationPoller(
            interval_seconds=5.0, gpu_indices=gpu_indices_for_polling
        )

    try:
        retry_count = mark_running(
            state_dir, shard_id, datasets_config, shard_id_source=shard_id_source
        )
        logger.info(
            f"Starting shard {shard_id}/{last_shard_id} (attempt #{retry_count})"
        )

        if retry_count > 1 and not args.export_prompts:
            for ds_config in datasets_config:
                out_dir = dataset_out_dir(shard_id, ds_config)
                cleanup_old_shard_data(out_dir)

        ds_all = load_datasets_from_configs(datasets_config)
        total_rows = sum(count_rows(ds) for ds in ds_all)

        ds_all_shard = [shard_dataset(ds, num_shards, shard_id) for ds in ds_all]
        shard_rows = sum(count_rows(ds) for ds in ds_all_shard)

        logger.info(
            f"Loaded {len(datasets_config)} dataset(s): {datasets_config} "
            f"→ {total_rows} total rows; this logical shard has {shard_rows} rows."
        )

        if shard_rows == 0:
            # Nothing to process: skip model loading and record an empty success.
            # An earlier run may have left output behind, and this shard writes
            # no folder to replace it, so clear it here. The retry cleanup above
            # does not cover this: it only runs from the second attempt on, and
            # a rerun with a fresh or cleared state directory is attempt #1.
            if not args.export_prompts:
                for ds_config in datasets_config:
                    cleanup_old_shard_data(dataset_out_dir(shard_id, ds_config))
            logger.info(
                f"Logical shard {shard_id} has no input rows; marking "
                f"{'dry run' if args.export_prompts else 'success'} "
                "without loading processors."
            )
            mark_success(
                state_dir,
                stats=ShardStats(
                    rows_processed=0,
                    rows_written=0,
                    rows_written_by_dataset=[0] * len(datasets_config),
                    rows_filtered=0,
                    rows_dropped_by_error=0,
                ),
                dry_run=bool(args.export_prompts),
            )
            return

        # The first round: the outputs up to the first one that reads a
        # batch_api result. If batch_api outputs are pending at its end, the
        # rows are saved as state for `mmirage merge` instead of rendered.
        outputs = processing_params.outputs
        end = rounds.round_end(processing_params.inputs, outputs, 0)
        pending = rounds.pending_outputs(outputs, 0, end)
        if not pending and end < len(outputs):
            raise RuntimeError(f"outputs[{end}] reads a variable nothing computes")
        used = {output.processor for output in outputs[:end]}
        context = ProcessorContext(
            shard_id=shard_id, export_prompts_path=args.export_prompts
        )
        mapper = MMIRAGEMapper(
            [processor for processor in cfg.processors if processor.name in used],
            processing_params.inputs,
            outputs[:end],
            context=context,
            on_row_error=processing_params.on_row_error,
        )
        renderer = TemplateRenderer(processing_params.output_schema)

        try:
            # Start GPU polling after model loading so utilisation samples reflect
            # inference only, not weight transfers during sgl.Engine() init.
            if collect_stats and gpu_poller is not None:
                gpu_poller.start()

            ds_processed_all: List[Optional[DatasetLike]] = []
            for ds_idx, ds_shard in enumerate(ds_all_shard):
                ds_config = datasets_config[ds_idx]

                logger.info(
                    f"Processing dataset {ds_idx} for shard {shard_id}: "
                    f"image_base_path={ds_config.image_base_path}, output_dir={ds_config.output_dir}"
                )

                desc = f"Shard {shard_id}/{last_shard_id} dataset {ds_idx}"
                ds_processed: DatasetLike
                if isinstance(ds_shard, DatasetDict):
                    ds_processed = DatasetDict(
                        {
                            split: map_split(
                                split_ds,
                                mapper=mapper,
                                renderer=renderer,
                                image_base_path=ds_config.image_base_path,
                                batch_size=loading_params.get_batch_size(),
                                remove_columns=processing_params.remove_columns,
                                desc=f"{desc} split {split}",
                                dataset_idx=ds_idx,
                                split=str(split),
                                save_state=bool(pending),
                            )
                            for split, split_ds in ds_shard.items()
                        }
                    )
                else:
                    ds_processed = map_split(
                        ds_shard,
                        mapper=mapper,
                        renderer=renderer,
                        image_base_path=ds_config.image_base_path,
                        batch_size=loading_params.get_batch_size(),
                        remove_columns=processing_params.remove_columns,
                        desc=desc,
                        dataset_idx=ds_idx,
                        split="",
                        save_state=bool(pending),
                    )
                # Drain stateful batch accumulators once every split of this dataset is mapped.
                mapper.finalize_processors()

                # A 0-row dataset cannot be cast or saved; None means "nothing to write".
                ds_to_save = drop_empty_splits(ds_processed)
                if ds_to_save is None:
                    logger.info(
                        f"Shard {shard_id} wrote 0 rows for dataset {ds_idx}; "
                        "no output folder will be created."
                    )
                    ds_processed_all.append(None)
                    continue
                ds_processed = ds_to_save

                image_cols = image_path_schema_cols(
                    processing_params.outputs,
                    processing_params.output_schema,
                    renderer,
                )
                if pending:
                    pass  # state rows: the final round casts its images
                elif image_cols and processing_params.cast_images:
                    ds_processed = cast_image_columns(ds_processed, image_cols)
                    logger.info(
                        f"Cast image column(s) to HF Image feature: {image_cols}"
                    )
                elif image_cols:
                    logger.info(
                        "Leaving generated image column(s) as paths because "
                        "processing_params.cast_images is false: %s",
                        image_cols,
                    )

                ds_processed_all.append(ds_processed)

            # Before any save, so a two-dataset shard never writes dataset 0
            # and then fails on dataset 1.
            mapper.check_filter_errors()
            for line in mapper.filter_summary():
                logger.info(line)
            mapper.check_row_errors(shard_rows, processing_params.max_row_error_rate)
            if mapper.rows_errored:
                logger.warning(
                    f"{mapper.rows_errored} of {shard_rows} rows failed "
                    f"({processing_params.on_row_error}): {mapper.errors_by_output}"
                )

            for ds_idx, (ds_config, ds_to_write) in enumerate(
                zip(datasets_config, ds_processed_all)
            ):
                if args.export_prompts:
                    continue
                out_dir = dataset_out_dir(shard_id, ds_config)
                if ds_to_write is None:
                    # Clear after checks so a fresh attempt that fails a check
                    # does not delete an earlier run's output.
                    cleanup_old_shard_data(out_dir)
                    cleanup_old_shard_data(
                        rounds.state_dir(ds_config.output_dir, shard_id)
                    )
                    continue
                if pending:
                    # The final shard comes with `mmirage merge`; an earlier
                    # run's must not be mistaken for it.
                    cleanup_old_shard_data(out_dir)
                    out_dir = rounds.state_dir(ds_config.output_dir, shard_id)
                save_atomic(ds_to_write, out_dir)
                logger.info(f"✅ Saved dataset {ds_idx} shard in: {out_dir}")

            gpu_info = (
                gpu_poller.stop()
                if collect_stats and gpu_poller is not None
                else {"mean": None, "min": None, "max": None, "samples": 0}
            )

            # Collect token counts accumulated by LLM processor(s).
            metrics = mapper.metrics()
            input_tokens = metrics.input_tokens or None
            output_tokens = metrics.output_tokens or None
            model_load_seconds = metrics.load_seconds or None

            # GPUs used: the tensor-parallel size of every processor that has one.
            tp_sizes = [
                int(tp)
                for proc_cfg in cfg.processors
                if (
                    tp := getattr(
                        getattr(proc_cfg, "server_args", None), "tp_size", None
                    )
                )
                and tp > 0
            ]
            num_gpus: Optional[int] = sum(tp_sizes) if tp_sizes else None

            # Datasets that produced 0 rows were replaced by None and never saved.
            rows_written = sum(
                count_rows(ds) for ds in ds_processed_all if ds is not None
            )

            stats = ShardStats(
                rows_processed=shard_rows,
                rows_written=rows_written,
                rows_written_by_dataset=(
                    None
                    if pending or args.export_prompts
                    else [
                        count_rows(ds) if ds is not None else 0
                        for ds in ds_processed_all
                    ]
                ),
                rows_filtered=mapper.total_rows_filtered(),
                rows_dropped_by_error=mapper.total_rows_dropped_by_error(),
                rows_errored=mapper.rows_errored,
                rows_fallback=metrics.rows_fallback,
                errors_by_output=dict(mapper.errors_by_output),
                first_errors=[str(error) for error in mapper.first_errors],
                gpu_util_mean=gpu_info["mean"],
                gpu_util_min=gpu_info["min"],
                gpu_util_max=gpu_info["max"],
                gpu_util_samples=gpu_info["samples"],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                num_gpus=num_gpus,
                model_load_seconds=model_load_seconds,
            )
            if args.export_prompts:
                stats.rows_written = 0
                mark_success(state_dir, stats=stats, dry_run=True)
                logger.info("Shard %s completed a dry run; no output saved", shard_id)
            elif pending:
                stats.rows_written = None
                mark_success(
                    state_dir,
                    stats=stats,
                    awaiting={
                        "next_output": end,
                        "pending": pending,
                        "run_id": context.run_id,
                        "datasets": [
                            i for i, ds in enumerate(ds_processed_all) if ds is not None
                        ],
                    },
                )
                logger.info(
                    f"✅ Logical shard {shard_id} submitted {pending}; "
                    "run `mmirage merge` once the batches complete"
                )
            else:
                mark_success(state_dir, stats=stats)
                logger.info(f"✅ Logical shard {shard_id} completed successfully")

        finally:
            mapper.shutdown()
            logger.info("Processors shut down.")

    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"❌ Shard {shard_id} failed: {error_msg}")
        logger.error(traceback.format_exc())
        if collect_stats and gpu_poller is not None:
            gpu_poller.stop()
        mark_failure(state_dir, error_msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
