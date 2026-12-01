"""Shard status and retry helpers for the MMIRAGE CLI."""

from __future__ import annotations

import functools
import json
import logging
import os
import socket
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from mmirage.cli_utils.slurm import slurm_job_gone, submit_slurm_job
from mmirage.config.config import MMirageConfig
from mmirage.shard_utils import (
    AWAITING_BATCH,
    DRY_RUN,
    ShardStatus,
    _mark_failure,
    format_duration,
    proc_stat,
    read_status,
    shard_state_dir,
)

logger = logging.getLogger(__name__)


@dataclass
class ShardSummary:
    """Compact status summary for shard execution."""

    total: int
    successful: int
    running: int
    failed: int
    max_retries_exceeded: int
    # Rows in error in the successful shards, kept or dropped per on_row_error.
    rows_errored: int = 0
    # Shards that finished their round and wait for provider batches.
    awaiting_batch: int = 0
    dry_run: int = 0


def max_allowed_attempts(max_retries: int) -> int:
    """Return max allowed total attempts for a shard.

    Total attempts = initial attempt + max_retries.
    """
    return max_retries + 1


def is_retry_budget_exceeded(attempt_count: int, max_retries: int) -> bool:
    """Return whether a shard has exceeded the retry budget."""
    return attempt_count > max_allowed_attempts(max_retries)


def get_shard_status(state_dir: str) -> Tuple[str, int]:
    """Read the current status and attempt counter for a shard."""
    status_file = os.path.join(state_dir, "status.json")
    if not os.path.exists(status_file):
        return ("missing", 0)

    try:
        with open(status_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
            if not isinstance(data, dict):
                logger.warning(
                    "Invalid shard status format in %s; expected object", status_file
                )
                return ("unknown", 0)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read shard status from %s: %s", status_file, exc)
        return ("unknown", 0)

    parsed = ShardStatus.from_dict(data)
    return (parsed.status, parsed.retry_count)


STALE_RUNNING_ERROR = "stale running state (process died without reporting)"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)  # signal 0 only checks that the pid exists
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def shard_process_alive(st: ShardStatus, job_gone: Callable[[str], bool]) -> bool:
    """Return False only when the shard's process is known to be dead.

    The pid is checked first: around a local run, SLURM_JOB_ID may name a
    salloc allocation that outlives the shard.
    """
    if st.pid is not None and st.hostname == socket.gethostname():
        if not _pid_alive(st.pid):
            return False
        stat = proc_stat(st.pid)
        if stat is None:  # no /proc: the pid check is all we have
            return True
        state, start_time = stat
        # Z: exited but not yet reaped by its parent. A start time mismatch
        # means the pid was reused by another process.
        return state != "Z" and st.pid_start_time in (None, start_time)
    if st.slurm_job_id:
        try:
            return not job_gone(st.slurm_job_id)
        except OSError:  # no squeue on this machine
            return True
    return True


def check_failed_shards(cfg: MMirageConfig) -> Tuple[List[int], ShardSummary]:
    """Return retryable failed shards and a compact summary.

    "running" shards whose process is dead are rewritten as failed first.
    """
    state_root = cfg.loading_params.get_state_root()

    num_shards = cfg.loading_params.get_num_shards()
    max_retries = cfg.execution_params.max_retries
    failed_shards: List[int] = []
    success_count = 0
    awaiting_count = 0
    dry_run_count = 0
    rows_errored = 0
    running_count = 0
    exhausted_count = 0
    allowed_attempts = max_allowed_attempts(max_retries)

    # Shared-SGLang workers share one SLURM job: query squeue once per job.
    job_gone = functools.cache(slurm_job_gone)
    for shard_id in range(num_shards):
        state_dir = shard_state_dir(shard_id, state_root)
        st = read_status(state_dir)
        if st.status == "running" and not shard_process_alive(st, job_gone):
            # The attempt's process is dead, so it can no longer write: re-read
            # in case it reported success while we checked it.
            # ponytail: no lock, a retry started right now could be overwritten.
            now = read_status(state_dir)
            if (now.status, now.retry_count, now.pid) == (
                "running",
                st.retry_count,
                st.pid,
            ):
                logger.warning("Shard %s: %s", shard_id, STALE_RUNNING_ERROR)
                _mark_failure(state_dir, STALE_RUNNING_ERROR)
                now.status = "failed"
            st = now
        status, attempt_count = st.status, st.retry_count
        if status == "success":
            success_count += 1
            rows_errored += (st.stats.rows_errored or 0) if st.stats else 0
        elif status == AWAITING_BATCH:
            awaiting_count += 1
        elif status == DRY_RUN:
            dry_run_count += 1
        elif status == "running":
            running_count += 1
        elif is_retry_budget_exceeded(attempt_count, max_retries):
            exhausted_count += 1
            logger.warning(
                "Shard %s exceeded retry budget (attempts=%s, max_allowed_attempts=%s)",
                shard_id,
                attempt_count,
                allowed_attempts,
            )
        else:
            failed_shards.append(shard_id)

    summary = ShardSummary(
        total=num_shards,
        successful=success_count,
        running=running_count,
        failed=len(failed_shards),
        max_retries_exceeded=exhausted_count,
        rows_errored=rows_errored,
        awaiting_batch=awaiting_count,
        dry_run=dry_run_count,
    )
    return failed_shards, summary


def confirm_retry(count: int, confirm_mode: Literal["prompt", "yes"]) -> bool:
    """Return whether retry submission is confirmed.

    Modes:
    - prompt: ask the user interactively
    - yes: submit without prompting
    """
    if confirm_mode == "yes":
        return True

    if not sys.stdin.isatty():
        logger.error(
            "Interactive confirmation requested but stdin is not a TTY; use --yes"
        )
        return False

    response = input(f"Retry {count} shard(s)? (y/N) ")
    return response.strip().lower() == "y"


def status_exit_code(failed_shards: List[int], summary: ShardSummary) -> int:
    """Map shard status to an exit code.

    A shard awaiting batches or finished as a dry run counts as done here.
    """
    return (
        0
        if not failed_shards
        and summary.max_retries_exceeded == 0
        and summary.running == 0
        and summary.successful + summary.awaiting_batch + summary.dry_run
        == summary.total
        else 1
    )


def submit_failed_shards(
    cfg: MMirageConfig,
    config_path: str,
    failed_shards: List[int],
    confirm_mode: Literal["prompt", "yes"],
    collect_stats: bool = False,
) -> int:
    """Submit retry jobs for failed shards when requested."""
    if not failed_shards:
        return 0

    if not confirm_retry(len(failed_shards), confirm_mode):
        return 1

    job_id = submit_slurm_job(
        cfg, config_path, failed_shards, collect_stats=collect_stats
    )
    if job_id is None:
        return 1

    return 0


def collect_bench_stats(cfg: MMirageConfig) -> Dict[str, Any]:
    """Collect per-shard benchmark statistics and compute aggregate totals.

    Returns a dict with two keys:

    - ``per_shard``: list of dicts, one per shard, each containing the full
      :class:`~mmirage.shard_utils.ShardStatus` payload plus a flattened
      ``stats`` sub-dict.
    - ``aggregate``: rolled-up totals across all completed shards.

    Shards without ``stats`` (e.g. still running or from older runs) are
    included in ``per_shard`` but excluded from aggregate calculations.
    """
    state_root = cfg.loading_params.get_state_root()
    num_shards = cfg.loading_params.get_num_shards()

    per_shard: List[Dict[str, Any]] = []

    total_rows: int = 0
    # Output-side row counts, keyed by ShardStats field name; each stays None
    # until at least one shard reports it.
    total_row_counts: Dict[str, Optional[int]] = {
        "rows_written": None,
        "rows_filtered": None,
        "rows_dropped_by_error": None,
        "rows_errored": None,
        "rows_fallback": None,
    }
    errors_by_output: Dict[str, int] = {}
    sum_runtime: float = 0.0
    runtimes: List[float] = []
    gpu_util_weighted: List[float] = []  # util * rows for weighted mean
    gpu_total_rows_for_weight: int = 0
    earliest_start: Optional[str] = None
    latest_finish: Optional[str] = None
    # Token-level aggregates (DataTrove-compatible benchmark format).
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    has_token_data: bool = False
    sum_model_load_seconds: float = 0.0
    num_gpus: Optional[int] = None  # taken from first shard that has it

    for shard_id in range(num_shards):
        state_dir = shard_state_dir(shard_id, state_root)
        status = read_status(state_dir)
        entry: Dict[str, Any] = status.to_dict()
        per_shard.append(entry)

        if status.status != "success" or status.stats is None:
            continue

        s = status.stats
        if s.runtime_seconds is not None:
            sum_runtime += s.runtime_seconds
            runtimes.append(s.runtime_seconds)
        if s.rows_processed is not None:
            total_rows += s.rows_processed
        for name, value in (
            ("rows_written", s.rows_written),
            ("rows_filtered", s.rows_filtered),
            ("rows_dropped_by_error", s.rows_dropped_by_error),
            ("rows_errored", s.rows_errored),
            ("rows_fallback", s.rows_fallback),
        ):
            if value is not None:
                total_row_counts[name] = (total_row_counts[name] or 0) + value
        for name, count in (s.errors_by_output or {}).items():
            errors_by_output[name] = errors_by_output.get(name, 0) + count
        if s.gpu_util_mean is not None and s.rows_processed:
            gpu_util_weighted.append(s.gpu_util_mean * s.rows_processed)
            gpu_total_rows_for_weight += s.rows_processed

        # Accumulate token counts.
        if s.input_tokens is not None:
            total_input_tokens += s.input_tokens
            has_token_data = True
        if s.output_tokens is not None:
            total_output_tokens += s.output_tokens
            has_token_data = True
        if s.model_load_seconds is not None:
            sum_model_load_seconds += s.model_load_seconds
        if num_gpus is None and s.num_gpus is not None:
            num_gpus = s.num_gpus

        # Track earliest start / latest finish for wall-clock runtime.
        if status.started_at:
            if earliest_start is None or status.started_at < earliest_start:
                earliest_start = status.started_at
        if status.finished_at:
            if latest_finish is None or status.finished_at > latest_finish:
                latest_finish = status.finished_at

    # Wall-clock runtime: time from first shard start to last shard finish.
    wall_clock: Optional[float] = None
    if earliest_start and latest_finish:
        try:
            from datetime import datetime as _dt

            wall_clock = round(
                (
                    _dt.fromisoformat(latest_finish) - _dt.fromisoformat(earliest_start)
                ).total_seconds(),
                3,
            )
        except (ValueError, TypeError):
            pass

    overall_throughput: Optional[float] = None
    if total_rows > 0 and wall_clock and wall_clock > 0:
        overall_throughput = round(total_rows / wall_clock, 2)

    mean_gpu_util: Optional[float] = None
    if gpu_util_weighted and gpu_total_rows_for_weight > 0:
        mean_gpu_util = round(sum(gpu_util_weighted) / gpu_total_rows_for_weight, 1)

    # Aggregate token-throughput metrics (DataTrove-compatible benchmark format).
    # Uses sum of inference runtimes (total minus model loading) for a per-GPU token rate
    # that excludes one-time model initialisation overhead.
    agg_tokens_per_sec_per_gpu: Optional[float] = None
    agg_gpu_days_per_billion_tokens: Optional[float] = None
    agg_inference_runtime: Optional[float] = None
    if (
        has_token_data
        and total_output_tokens > 0
        and runtimes
        and num_gpus
        and num_gpus > 0
    ):
        agg_inference_runtime = max(0.0, sum_runtime - sum_model_load_seconds)
        if agg_inference_runtime > 0:
            total_gpu_seconds = agg_inference_runtime * num_gpus
            agg_tokens_per_sec_per_gpu = round(
                total_output_tokens / total_gpu_seconds, 2
            )
            total_gpu_days = total_gpu_seconds / 86_400
            agg_gpu_days_per_billion_tokens = round(
                total_gpu_days / (total_output_tokens / 1e9), 4
            )

    aggregate: Dict[str, Any] = {
        "total_shards": num_shards,
        "completed_shards": sum(1 for e in per_shard if e.get("status") == "success"),
        "total_rows_processed": total_rows if total_rows > 0 else None,
        "total_rows_written": total_row_counts["rows_written"],
        "total_rows_filtered": total_row_counts["rows_filtered"],
        "total_rows_dropped_by_error": total_row_counts["rows_dropped_by_error"],
        "total_rows_errored": total_row_counts["rows_errored"],
        "total_rows_fallback": total_row_counts["rows_fallback"],
        "errors_by_output": errors_by_output or None,
        "wall_clock_runtime_seconds": wall_clock,
        "wall_clock_runtime_human": format_duration(wall_clock),
        "sum_shard_runtime_seconds": round(sum_runtime, 3) if runtimes else None,
        "sum_shard_runtime_human": format_duration(
            round(sum_runtime, 3) if runtimes else None
        ),
        "min_shard_runtime_seconds": round(min(runtimes), 3) if runtimes else None,
        "min_shard_runtime_human": format_duration(
            round(min(runtimes), 3) if runtimes else None
        ),
        "max_shard_runtime_seconds": round(max(runtimes), 3) if runtimes else None,
        "max_shard_runtime_human": format_duration(
            round(max(runtimes), 3) if runtimes else None
        ),
        "overall_throughput_rows_per_sec": overall_throughput,
        "mean_gpu_util_pct": mean_gpu_util,
        # Token-level benchmark metrics (DataTrove-compatible).
        "num_gpus": num_gpus,
        "total_input_tokens": total_input_tokens if has_token_data else None,
        "total_output_tokens": total_output_tokens if has_token_data else None,
        "sum_model_load_seconds": round(sum_model_load_seconds, 3)
        if sum_model_load_seconds > 0
        else None,
        "sum_inference_runtime_seconds": round(agg_inference_runtime, 3)
        if agg_inference_runtime is not None
        else None,
        "tokens_per_sec_per_gpu": agg_tokens_per_sec_per_gpu,
        "gpu_days_per_billion_tokens": agg_gpu_days_per_billion_tokens,
    }

    return {"per_shard": per_shard, "aggregate": aggregate}
