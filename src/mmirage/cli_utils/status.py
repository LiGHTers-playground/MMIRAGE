"""Shard status and retry helpers for the MMIRAGE CLI."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import List, Literal, Tuple

from mmirage.cli_utils.slurm import (
    submit_slurm_job,
)
from mmirage.config.schema import MMirageConfig
from mmirage.runtime.state import (
    AWAITING_BATCH,
    DRY_RUN,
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


def check_failed_shards(cfg: MMirageConfig) -> Tuple[List[int], ShardSummary]:
    """Return retryable failed shards and a compact summary.

    Read-only: call ``reconcile_stale_running`` first so that "running"
    shards whose process died count as failed.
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

    for shard_id in range(num_shards):
        st = read_status(shard_state_dir(shard_id, state_root))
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
