"""Tests for stale "running" shard handling."""

import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from mmirage import cli
from mmirage.cli_utils import status as status_module
from mmirage.config.schema import ExecutionParams, LoadingParams
from mmirage.runtime import state as state_module
from mmirage.runtime.state import (
    ShardStatus,
    proc_start_time,
    proc_stat,
    read_status,
    reconcile_stale_running,
    shard_state_dir,
    write_status,
)


def check_failed_shards(cfg):
    """What `mmirage check` does: mark dead "running" shards failed, then read."""
    reconcile_stale_running(cfg)
    return status_module.check_failed_shards(cfg)


def _cfg(state_root, max_retries=3):
    return SimpleNamespace(
        loading_params=LoadingParams(num_shards=1, state_dir=str(state_root)),
        execution_params=ExecutionParams(
            mode="slurm", account="test", retry=True, max_retries=max_retries
        ),
    )


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _write(state_root, status, retry_count, **identity):
    write_status(
        shard_state_dir(0, str(state_root)),
        ShardStatus(status=status, retry_count=retry_count, shard_id=0, **identity),
    )


def _local(pid, start_time=None):
    return {"pid": pid, "hostname": socket.gethostname(), "pid_start_time": start_time}


ME = os.getpid()
DEAD = _dead_pid()
CASES = {
    "live pid": (_local(ME, proc_start_time(ME)), False),
    "dead pid": (_local(DEAD), True),
    "no identity": ({}, False),
    "slurm job gone": ({"hostname": "node", "slurm_job_id": "gone"}, True),
    "slurm job queued": ({"hostname": "node", "slurm_job_id": "queued"}, False),
}
if proc_start_time(ME) is not None:
    CASES["reused pid"] = (_local(ME, "1"), True)


@pytest.mark.parametrize("identity,dead", CASES.values(), ids=CASES.keys())
def test_running_shard_liveness(tmp_path, monkeypatch, identity, dead):
    monkeypatch.setattr(state_module, "slurm_job_gone", lambda job: job == "gone")
    _write(tmp_path, "running", 1, **identity)

    failed, summary = check_failed_shards(_cfg(tmp_path))

    assert failed == ([0] if dead else [])
    assert summary.running == (0 if dead else 1)
    status = read_status(shard_state_dir(0, str(tmp_path)))
    assert (status.status == "failed") == dead


@pytest.mark.skipif(proc_start_time(ME) is None, reason="needs /proc")
def test_zombie_process_is_dead(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "pass"])  # never reaped below
    try:
        while (stat := proc_stat(child.pid)) is not None and stat[0] != "Z":
            time.sleep(0.01)
        _write(tmp_path, "running", 1, **_local(child.pid, proc_start_time(child.pid)))

        failed, _ = check_failed_shards(_cfg(tmp_path))
    finally:
        child.wait()

    assert failed == [0]


def test_success_written_during_liveness_check_is_kept(tmp_path, monkeypatch):
    _write(tmp_path, "running", 1, **_local(_dead_pid()))

    def finish_then_die(st, job_gone):
        _write(tmp_path, "success", 1)
        return False

    monkeypatch.setattr(state_module, "shard_process_alive", finish_then_die)

    failed, summary = check_failed_shards(_cfg(tmp_path))

    assert failed == []
    assert summary.successful == 1
    assert read_status(shard_state_dir(0, str(tmp_path))).status == "success"


def test_stale_running_shard_over_budget(tmp_path):
    _write(tmp_path, "running", 5, **_local(_dead_pid()))

    failed, summary = check_failed_shards(_cfg(tmp_path, max_retries=3))

    assert failed == []
    assert summary.max_retries_exceeded == 1


def test_slurm_retry_loop_relaunches_stale_running_shard(tmp_path, monkeypatch):
    submitted = []
    dead = _dead_pid()

    def fake_submit(cfg, config_path, shard_ids, collect_stats=False):
        submitted.append(list(shard_ids))
        return len(submitted)

    def fake_wait(job_id, cfg):
        if job_id == 1:
            _write(tmp_path, "running", 1, **_local(dead))
        else:
            _write(tmp_path, "success", job_id)

    monkeypatch.setattr(cli, "submit_slurm_job", fake_submit)
    monkeypatch.setattr(cli, "wait_for_slurm_job", fake_wait)

    assert cli.launch_pipeline(_cfg(tmp_path), "cfg.yaml") == 0
    assert submitted == [[], [0]]


def test_squeue_runs_once_per_job(tmp_path, monkeypatch):
    queried = []
    monkeypatch.setattr(state_module, "slurm_job_gone", lambda job: queried.append(job))
    cfg = _cfg(tmp_path)
    cfg.loading_params = LoadingParams(num_shards=3, state_dir=str(tmp_path))
    for shard_id in range(3):
        write_status(
            shard_state_dir(shard_id, str(tmp_path)),
            ShardStatus(
                status="running", retry_count=1, hostname="node", slurm_job_id="7"
            ),
        )

    check_failed_shards(cfg)

    assert queried == ["7"]


@pytest.mark.parametrize(
    "returncode,stdout,stderr,gone",
    [
        (0, "", "", True),
        (0, "  42  RUNNING\n", "", False),
        (1, "", "slurm_load_jobs error: Invalid job id specified\n", True),
        (1, "", "slurm_load_jobs error: Unable to contact slurm controller\n", False),
    ],
    ids=["empty listing", "listed", "purged job", "controller down"],
)
def test_slurm_job_gone(monkeypatch, returncode, stdout, stderr, gone):
    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, returncode, stdout, stderr)

    monkeypatch.setattr(state_module.subprocess, "run", fake_run)

    assert state_module.slurm_job_gone("42") == gone
