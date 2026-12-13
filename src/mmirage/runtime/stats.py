"""Per-shard benchmark statistics and the GPU utilization poller."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import humanize

if TYPE_CHECKING:
    from mmirage.config.schema import MMirageConfig

logger = logging.getLogger(__name__)


def format_duration(seconds: Optional[float]) -> Optional[str]:
    """Format a duration given in seconds as a human-readable string."""
    if seconds is None:
        return None
    return humanize.precisedelta(seconds)


@dataclass
class ShardStats:
    """Per-shard benchmark statistics recorded at completion."""

    runtime_seconds: Optional[float] = None
    # rows_processed: input rows in this shard (drives throughput).
    # rows_written: output rows saved to disk; 0 means no shard_* folder was written.
    # rows_filtered: input rows dropped by a filter step's predicate.
    # rows_dropped_by_error: input rows dropped because the predicate raised.
    rows_processed: Optional[int] = None
    rows_written: Optional[int] = None
    rows_written_by_dataset: Optional[List[int]] = None
    rows_filtered: Optional[int] = None
    rows_dropped_by_error: Optional[int] = None
    # rows_errored: rows whose input was missing or whose output failed,
    # counted per variable in errors_by_output; first_errors keeps a few.
    rows_errored: Optional[int] = None
    # rows_fallback: rows a processor filled with its fallback_value instead.
    rows_fallback: Optional[int] = None
    errors_by_output: Optional[Dict[str, int]] = None
    first_errors: Optional[List[str]] = None
    throughput_rows_per_sec: Optional[float] = None
    gpu_util_mean: Optional[float] = None
    gpu_util_min: Optional[float] = None
    gpu_util_max: Optional[float] = None
    gpu_util_samples: Optional[int] = None
    # Token-level throughput metrics (DataTrove-compatible benchmark format).
    # input_tokens: total prompt tokens consumed across all LLM calls in this shard.
    # output_tokens: total completion tokens generated across all LLM calls in this shard.
    # num_gpus: number of GPUs used (tensor-parallel size from the LLM processor config).
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    num_gpus: Optional[int] = None
    model_load_seconds: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["ShardStats"]:
        """Build a ShardStats from a JSON payload, or return None if data is missing."""
        if not isinstance(data, dict):
            return None

        def _opt_float(v: Any) -> Optional[float]:
            try:
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        def _opt_int(v: Any) -> Optional[int]:
            try:
                return int(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        return cls(
            runtime_seconds=_opt_float(data.get("runtime_seconds")),
            rows_processed=_opt_int(data.get("rows_processed")),
            rows_written=_opt_int(data.get("rows_written")),
            rows_written_by_dataset=(
                data["rows_written_by_dataset"]
                if isinstance(data.get("rows_written_by_dataset"), list)
                and all(
                    isinstance(n, int) and n >= 0
                    for n in data["rows_written_by_dataset"]
                )
                else None
            ),
            rows_filtered=_opt_int(data.get("rows_filtered")),
            rows_dropped_by_error=_opt_int(data.get("rows_dropped_by_error")),
            rows_errored=_opt_int(data.get("rows_errored")),
            rows_fallback=_opt_int(data.get("rows_fallback")),
            errors_by_output=(
                {str(k): int(v) for k, v in data["errors_by_output"].items()}
                if isinstance(data.get("errors_by_output"), dict)
                else None
            ),
            first_errors=(
                [str(e) for e in data["first_errors"]]
                if isinstance(data.get("first_errors"), list)
                else None
            ),
            throughput_rows_per_sec=_opt_float(data.get("throughput_rows_per_sec")),
            gpu_util_mean=_opt_float(data.get("gpu_util_mean")),
            gpu_util_min=_opt_float(data.get("gpu_util_min")),
            gpu_util_max=_opt_float(data.get("gpu_util_max")),
            gpu_util_samples=_opt_int(data.get("gpu_util_samples")),
            input_tokens=_opt_int(data.get("input_tokens")),
            output_tokens=_opt_int(data.get("output_tokens")),
            num_gpus=_opt_int(data.get("num_gpus")),
            model_load_seconds=_opt_float(data.get("model_load_seconds")),
        )

    def to_dict(self) -> Dict[str, Any]:
        # Derived token-throughput metrics (DataTrove-compatible benchmark format).
        # Use inference_runtime (total minus model loading) so metrics reflect
        # pure generation speed, excluding one-time model initialisation overhead.
        tokens_per_sec_per_gpu: Optional[float] = None
        gpu_days_per_billion_tokens: Optional[float] = None
        inference_runtime: Optional[float] = None
        if self.runtime_seconds is not None:
            if self.model_load_seconds is not None:
                inference_runtime = max(
                    0.0, self.runtime_seconds - self.model_load_seconds
                )
            else:
                inference_runtime = self.runtime_seconds
        if (
            self.output_tokens is not None
            and self.output_tokens > 0
            and inference_runtime is not None
            and inference_runtime > 0
            and self.num_gpus is not None
            and self.num_gpus > 0
        ):
            tokens_per_sec_per_gpu = round(
                self.output_tokens / (inference_runtime * self.num_gpus), 2
            )
            gpu_days_per_billion_tokens = round(
                (self.num_gpus * inference_runtime / 86_400)
                / (self.output_tokens / 1e9),
                4,
            )

        return {
            "runtime_seconds": self.runtime_seconds,
            "runtime_human": format_duration(self.runtime_seconds),
            "model_load_seconds": round(self.model_load_seconds, 3)
            if self.model_load_seconds is not None
            else None,
            "inference_runtime_seconds": round(inference_runtime, 3)
            if inference_runtime is not None
            else None,
            "rows_processed": self.rows_processed,
            "rows_written": self.rows_written,
            "rows_written_by_dataset": self.rows_written_by_dataset,
            "rows_filtered": self.rows_filtered,
            "rows_dropped_by_error": self.rows_dropped_by_error,
            "rows_errored": self.rows_errored,
            "rows_fallback": self.rows_fallback,
            "errors_by_output": self.errors_by_output,
            "first_errors": self.first_errors,
            "throughput_rows_per_sec": self.throughput_rows_per_sec,
            "gpu_util_mean": self.gpu_util_mean,
            "gpu_util_min": self.gpu_util_min,
            "gpu_util_max": self.gpu_util_max,
            "gpu_util_samples": self.gpu_util_samples,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "num_gpus": self.num_gpus,
            "tokens_per_sec_per_gpu": tokens_per_sec_per_gpu,
            "gpu_days_per_billion_tokens": gpu_days_per_billion_tokens,
        }


class GpuUtilizationPoller:
    """Polls ``nvidia-smi`` in a background daemon thread.

    Usage::

        poller = GpuUtilizationPoller()
        poller.start()
        # ... do work ...
        gpu_info = poller.stop()  # {"mean": 85.2, "min": 70.0, "max": 98.0, "samples": 24}

    If ``nvidia-smi`` is unavailable all values are ``None`` and samples is 0.
    """

    def __init__(
        self, interval_seconds: float = 5.0, gpu_indices: Optional[List[str]] = None
    ) -> None:
        self._interval = interval_seconds
        self._samples: List[float] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        # Explicit GPU indices take priority over CUDA_VISIBLE_DEVICES.
        # Pass the indices SGLang will use (0..tp_size-1 in local mode).
        self._gpu_indices = gpu_indices

    def start(self) -> None:
        """Start background polling."""
        self._stop_event.clear()
        self._samples = []
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        """Stop polling and return a summary dict."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval + 2.0)
        samples = self._samples
        if not samples:
            return {"mean": None, "min": None, "max": None, "samples": 0}
        return {
            "mean": round(sum(samples) / len(samples), 1),
            "min": float(min(samples)),
            "max": float(max(samples)),
            "samples": len(samples),
        }

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._interval):
            util = self._query_gpu_util()
            if util is not None:
                self._samples.append(util)

    def _query_gpu_util(self) -> Optional[float]:
        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
            # Restrict to the GPUs this process actually uses so we don't
            # dilute utilization by averaging over idle GPUs on the same node.
            # Priority: explicit gpu_indices > CUDA_VISIBLE_DEVICES > all GPUs.
            if self._gpu_indices is not None:
                if not self._gpu_indices:
                    # Empty list would produce --id= which is invalid; skip filtering.
                    pass
                else:
                    cmd += [f"--id={','.join(str(i) for i in self._gpu_indices)}"]
            else:
                cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
                if cuda_visible and cuda_visible.lower() not in ("all", "nodevfiles"):
                    cmd += [f"--id={cuda_visible}"]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                values = []
                for line in result.stdout.strip().splitlines():
                    line = line.strip()
                    if line:
                        try:
                            values.append(float(line))
                        except ValueError:
                            pass
                if values:
                    return sum(values) / len(values)
        except Exception:
            pass
        return None


def aggregate_bench_stats(cfg: MMirageConfig) -> Dict[str, Any]:
    """Collect per-shard benchmark statistics and compute aggregate totals.

    Returns a dict with two keys:

    - ``per_shard``: list of dicts, one per shard, each containing the full
      :class:`~mmirage.runtime.state.ShardStatus` payload plus a flattened
      ``stats`` sub-dict.
    - ``aggregate``: rolled-up totals across all completed shards.

    Shards without ``stats`` (e.g. still running or from older runs) are
    included in ``per_shard`` but excluded from aggregate calculations.
    """
    from mmirage.runtime.state import read_status, shard_state_dir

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
