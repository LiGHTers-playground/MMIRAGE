"""GPU energy measurement for one timed window, through NVML.

``GpuEnergyMeter`` reads each GPU's cumulative energy counter
(``nvmlDeviceGetTotalEnergyConsumption``, millijoules since driver load) at the
start and end of the window, and samples power, utilization and memory every
``interval`` seconds in a background thread. The counter difference is the
reported energy; the trapezoidal integral of the sampled power is kept as a
cross-check. Scope: the GPUs given, nothing else on the node (no CPU, RAM,
storage, network or cooling).

GPU indices are NVML (nvidia-smi) indices. On a node of identical GPUs these
match CUDA's default ordering (ties broken by PCI bus id).
"""

from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ENERGY_FILE = "gpu_energy.json"
TRACE_FILE = "gpu_power_trace.csv"


class GpuEnergyMeter:
    def __init__(
        self,
        gpu_indices: List[int],
        out_dir: Optional[Path] = None,
        interval: float = 0.5,
    ) -> None:
        self.gpu_indices = [int(i) for i in gpu_indices]
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.interval = interval
        self.samples: List[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}
        self._stop = threading.Event()

    def _sample(self, nvml: Any) -> None:
        now = time.time()
        for idx, handle in zip(self.gpu_indices, self._handles):
            try:
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                self.samples.append(
                    {
                        "timestamp": now,
                        "gpu": idx,
                        "power_w": nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                        "energy_mj": nvml.nvmlDeviceGetTotalEnergyConsumption(handle),
                        "gpu_util_pct": util.gpu,
                        "mem_used_mib": mem.used / 2**20,
                    }
                )
            except nvml.NVMLError:
                pass  # a missed sample is visible as a gap in the trace

    def _loop(self, nvml: Any) -> None:
        while not self._stop.wait(self.interval):
            self._sample(nvml)

    def __enter__(self) -> "GpuEnergyMeter":
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices]
        self._start_energy = [
            pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self._handles
        ]
        self._t0 = time.time()
        self._sample(pynvml)
        self._thread = threading.Thread(target=self._loop, args=(pynvml,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        nvml = self._nvml
        self._stop.set()
        self._thread.join()
        self._sample(nvml)
        t1 = time.time()
        end_energy = [
            nvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self._handles
        ]
        per_gpu = []
        for idx, handle, e0, e1 in zip(
            self.gpu_indices, self._handles, self._start_energy, end_energy
        ):
            trace = [s for s in self.samples if s["gpu"] == idx]
            trapz = sum(
                (b["timestamp"] - a["timestamp"]) * (a["power_w"] + b["power_w"]) / 2
                for a, b in zip(trace, trace[1:])
            )
            name = nvml.nvmlDeviceGetName(handle)
            per_gpu.append(
                {
                    "gpu": idx,
                    "name": name.decode() if isinstance(name, bytes) else name,
                    "power_limit_w": nvml.nvmlDeviceGetEnforcedPowerLimit(handle)
                    / 1000.0,
                    "energy_j": (e1 - e0) / 1000.0,
                    "trapezoid_energy_j": trapz,
                    "samples": len(trace),
                }
            )
        nvml.nvmlShutdown()
        duration = t1 - self._t0
        energy_j = sum(g["energy_j"] for g in per_gpu)
        self.summary = {
            "scope": "sum over the listed GPUs; NVML cumulative energy counter difference",
            "start": self._t0,
            "end": t1,
            "duration_seconds": duration,
            "energy_j": energy_j,
            "energy_wh": energy_j / 3600.0,
            "mean_power_w": energy_j / duration if duration > 0 else None,
            "interval_seconds": self.interval,
            "gpus": per_gpu,
        }
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / ENERGY_FILE).write_text(
                json.dumps(self.summary, indent=2) + "\n", encoding="utf-8"
            )
            with (self.out_dir / TRACE_FILE).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                fields = [
                    "timestamp",
                    "gpu",
                    "power_w",
                    "energy_mj",
                    "gpu_util_pct",
                    "mem_used_mib",
                ]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(self.samples)


def energy_columns(
    run_dir: Path, gpu_count: int, wall_seconds: float, rows: int, output_tokens: int
) -> Dict[str, Any]:
    """Resource and energy columns for one repetition's summary row."""
    gpu_seconds = gpu_count * wall_seconds
    cols: Dict[str, Any] = {
        "gpu_seconds": round(gpu_seconds, 3),
        "gpu_seconds_per_1k_rows": round(1000 * gpu_seconds / rows, 3)
        if rows
        else None,
    }
    path = Path(run_dir) / ENERGY_FILE
    if not path.exists():
        return cols
    energy = json.loads(path.read_text(encoding="utf-8"))
    wh = float(energy["energy_wh"])
    cols.update(
        {
            "gpu_energy_wh": round(wh, 4),
            "mean_gpu_power_w": round(energy["mean_power_w"], 2)
            if energy.get("mean_power_w")
            else None,
            "gpu_energy_wh_per_1k_rows": round(1000 * wh / rows, 4) if rows else None,
            "gpu_energy_wh_per_mtok": round(1e6 * wh / output_tokens, 4)
            if output_tokens
            else None,
            "rows_per_wh": round(rows / wh, 3) if wh > 0 else None,
            "edp_wh_s": round(wh * wall_seconds, 3),
        }
    )
    return cols


if __name__ == "__main__":
    # Self-check: one second on GPU 0 must give a plausible energy and power.
    with GpuEnergyMeter([0], interval=0.2) as meter:
        time.sleep(1.0)
    s = meter.summary
    assert 0.9 < s["duration_seconds"] < 2.0, s
    assert s["energy_j"] > 0 and 10 < s["mean_power_w"] < 1500, s
    assert s["gpus"][0]["samples"] >= 4, s
    print(json.dumps(s, indent=2))
