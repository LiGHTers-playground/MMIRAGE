"""Each shard's status.json: the shard state machine and its liveness."""

from __future__ import annotations

import functools
import json
import logging
import os
import socket
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from mmirage.core.loader.base import BaseDataLoaderConfig
from mmirage.runtime.stats import ShardStats

if TYPE_CHECKING:
    from mmirage.config.schema import MMirageConfig

logger = logging.getLogger(__name__)


# A shard that finished its round and waits for provider batches.
AWAITING_BATCH = "awaiting_batch"
DRY_RUN = "dry_run"


@dataclass
class ShardStatus:
    """Typed representation of the shard status.json payload."""

    status: str = "unknown"
    retry_count: int = 0
    shard_id: Optional[int] = None
    # Where the worker got its shard id: "--shard-id", "SLURM_ARRAY_TASK_ID" or "config".
    shard_id_source: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    hostname: Optional[str] = None
    pid: Optional[int] = None
    pid_start_time: Optional[str] = None
    slurm_job_id: Optional[str] = None
    slurm_array_task_id: Optional[str] = None
    datasets: Optional[List[Dict[str, Any]]] = None
    stats: Optional[ShardStats] = None
    # With status "awaiting_batch": {"next_output": index of the first output
    # of the next round, "pending": names of the batch_api outputs it waits for}.
    awaiting: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ShardStatus":
        """Build a status object from a JSON payload."""
        data = payload or {}
        try:
            retry_count = int(data.get("retry_count", 0))
        except (TypeError, ValueError):
            retry_count = 0

        shard_id = data.get("shard_id")
        if shard_id is not None:
            try:
                shard_id = int(shard_id)
            except (TypeError, ValueError):
                shard_id = None

        pid = data.get("pid")
        if pid is not None:
            try:
                pid = int(pid)
            except (TypeError, ValueError):
                pid = None

        datasets = data.get("datasets")
        if not isinstance(datasets, list):
            datasets = None

        stats = ShardStats.from_dict(data.get("stats"))

        return cls(
            status=str(data.get("status", "unknown")),
            retry_count=retry_count,
            shard_id=shard_id,
            shard_id_source=data.get("shard_id_source"),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            error=data.get("error"),
            hostname=data.get("hostname"),
            pid=pid,
            pid_start_time=data.get("pid_start_time"),
            slurm_job_id=data.get("slurm_job_id"),
            slurm_array_task_id=data.get("slurm_array_task_id"),
            datasets=datasets,
            stats=stats,
            awaiting=data.get("awaiting")
            if isinstance(data.get("awaiting"), dict)
            else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize status to the JSON payload written on disk."""
        return {
            "status": self.status,
            "retry_count": self.retry_count,
            "shard_id": self.shard_id,
            "shard_id_source": self.shard_id_source,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "hostname": self.hostname,
            "pid": self.pid,
            "pid_start_time": self.pid_start_time,
            "slurm_job_id": self.slurm_job_id,
            "slurm_array_task_id": self.slurm_array_task_id,
            "datasets": self.datasets,
            "stats": self.stats.to_dict() if self.stats is not None else None,
            "awaiting": self.awaiting,
        }


def shard_state_dir(shard_idx: int, state_root: str) -> str:
    """Get central state directory for a logical shard."""
    return os.path.join(state_root, f"shard_{shard_idx}")


def proc_stat(pid: int) -> Optional[Tuple[str, str]]:
    """Return (state, start time) of a process from /proc, or None (dead pid, no /proc)."""
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            stat = f.read()
    except OSError:
        return None
    # Line format (man proc_pid_stat): "pid (comm) state ppid ... starttime ...".
    # comm can contain spaces and ")", so only split what follows its last ")".
    # Those fields start at field 3 (state); starttime is field 22.
    after_comm = stat[stat.rindex(")") + 1 :].split()
    return after_comm[3 - 3], after_comm[22 - 3]


def proc_start_time(pid: int) -> Optional[str]:
    """Return a process start time from /proc, or None (dead pid, no /proc)."""
    stat = proc_stat(pid)
    return stat[1] if stat else None


def _status_file(state_dir: str) -> str:
    """Canonical status file path."""
    return os.path.join(state_dir, "status.json")


def read_status(state_dir: str) -> ShardStatus:
    """Read status.json if present."""
    path = _status_file(state_dir)
    if not os.path.exists(path):
        return ShardStatus(status="missing")
    try:
        with open(path, "r") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                logger.warning(f"Invalid status format in {path}; expected object")
                return ShardStatus(status="unknown")
            return ShardStatus.from_dict(data)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to read status file {path}: {e}")
        return ShardStatus(status="unknown")


def write_status(state_dir: str, payload: ShardStatus):
    """Atomically write status.json."""
    os.makedirs(state_dir, exist_ok=True)
    tmp_path = _status_file(state_dir) + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload.to_dict(), f, indent=2, sort_keys=True)
    os.replace(tmp_path, _status_file(state_dir))


def _clear_markers(state_dir: str):
    """Remove status marker files."""
    for name in (".RUNNING", ".SUCCESS", ".FAILED"):
        path = os.path.join(state_dir, name)
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError as e:
                logger.warning(f"Failed to remove marker {path}: {e}")


def _touch_marker(state_dir: str, name: str):
    """Create a marker file."""
    os.makedirs(state_dir, exist_ok=True)
    path = os.path.join(state_dir, name)
    with open(path, "w") as f:
        f.write(f"{datetime.now().isoformat()}\n")


def mark_running(
    state_dir: str,
    shard_id: int,
    datasets_config: List[BaseDataLoaderConfig],
    shard_id_source: Optional[str] = None,
) -> int:
    """Mark shard as running and increment retry count."""
    prev = read_status(state_dir)
    retry_count = prev.retry_count + 1

    payload = ShardStatus(
        status="running",
        retry_count=retry_count,
        shard_id=shard_id,
        shard_id_source=shard_id_source,
        started_at=datetime.now().isoformat(),
        finished_at=None,
        error=None,
        hostname=socket.gethostname(),
        pid=os.getpid(),
        pid_start_time=proc_start_time(os.getpid()),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        datasets=[
            {
                "image_base_path": ds_config.image_base_path,
                "output_dir": ds_config.output_dir,
            }
            for ds_config in datasets_config
        ],
    )

    write_status(state_dir, payload)
    _clear_markers(state_dir)
    _touch_marker(state_dir, ".RUNNING")
    return retry_count


def mark_success(
    state_dir: str,
    stats: Optional[ShardStats] = None,
    awaiting: Optional[Dict[str, Any]] = None,
    dry_run: bool = False,
):
    """Mark shard as successful and record benchmark statistics.

    Args:
        state_dir: Shard state directory.
        stats: Optional benchmark stats; ``runtime_seconds`` and
            ``throughput_rows_per_sec`` are computed from the stored timestamps
            when not already set.
        awaiting: When given, the shard finished its round but waits for
            provider batches: its status is "awaiting_batch", not "success".
        dry_run: Record a dry run instead of a successful output.
    """
    prev = read_status(state_dir)
    prev.status = (
        DRY_RUN if dry_run else "success" if awaiting is None else AWAITING_BATCH
    )
    prev.awaiting = awaiting
    now = datetime.now()
    prev.finished_at = now.isoformat()
    prev.error = None

    if stats is not None:
        # Derive runtime from stored start timestamp when not already supplied.
        if stats.runtime_seconds is None and prev.started_at:
            try:
                started = datetime.fromisoformat(prev.started_at)
                stats.runtime_seconds = round((now - started).total_seconds(), 3)
            except (ValueError, TypeError):
                pass

        # Derive throughput once we have both rows and runtime.
        # Use inference_runtime (total minus model loading) so the metric
        # reflects pure generation speed, consistent with tokens_per_sec_per_gpu.
        if (
            stats.throughput_rows_per_sec is None
            and stats.rows_processed is not None
            and stats.runtime_seconds is not None
            and stats.runtime_seconds > 0
        ):
            inference_runtime = (
                max(0.0, stats.runtime_seconds - stats.model_load_seconds)
                if stats.model_load_seconds is not None
                else stats.runtime_seconds
            )
            if inference_runtime > 0:
                stats.throughput_rows_per_sec = round(
                    stats.rows_processed / inference_runtime, 2
                )

    prev.stats = stats
    write_status(state_dir, prev)
    _clear_markers(state_dir)
    if awaiting is None and not dry_run:
        _touch_marker(state_dir, ".SUCCESS")


def mark_failure(state_dir: str, error_msg: str):
    """Mark shard as failed."""
    prev = read_status(state_dir)
    prev.status = "failed"
    prev.finished_at = datetime.now().isoformat()
    prev.error = error_msg
    write_status(state_dir, prev)
    _clear_markers(state_dir)
    _touch_marker(state_dir, ".FAILED")


def slurm_job_gone(job_id: int | str) -> bool:
    """Return True only when squeue confirms the job is no longer queued.

    Any other squeue failure counts as "still queued".
    """
    result = subprocess.run(
        ["squeue", "-h", "-j", str(job_id)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return not result.stdout.strip()
    # Once Slurm purges a finished job (after MinJobAge), squeue rejects its id.
    return "Invalid job id specified" in result.stderr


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


def reconcile_stale_running(cfg: "MMirageConfig") -> List[int]:
    """Mark failed each "running" shard whose process is dead; return their ids.

    A worker killed without warning (OOM, SIGKILL, node failure) never
    reports; this is the explicit write that lets it be retried.
    """
    state_root = cfg.loading_params.get_state_root()
    # Shared-service workers share one SLURM job: query squeue once per job.
    job_gone = functools.cache(slurm_job_gone)
    marked: List[int] = []
    for shard_id in range(cfg.loading_params.get_num_shards()):
        state_dir = shard_state_dir(shard_id, state_root)
        st = read_status(state_dir)
        if st.status != "running" or shard_process_alive(st, job_gone):
            continue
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
            mark_failure(state_dir, STALE_RUNNING_ERROR)
            marked.append(shard_id)
    return marked
