#!/usr/bin/env python3
"""Build and run, one after the other, the commands of one publication stage.

The drivers (``run_h100.sh``, ``run_a100.sh``) call this once per stage. It only
assembles commands for the experiment runners; it does no generation itself.
``--dry-run --json`` prints every command of the stage without running any.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
# The template checks import experiments._shared; the script directory is on
# sys.path, the repository root is not.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXPERIMENTS = REPO_ROOT / "experiments"
SCALING = EXPERIMENTS / "scaling"
RECOVERY = EXPERIMENTS / "recovery"
TEXT = EXPERIMENTS / "text_shortening"
VLM = EXPERIMENTS / "vlm_enrichment"

MODEL = "Qwen/Qwen3-4B"
VLM_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
SCALING_FRAMEWORKS = ["mmirage", "raw_sglang", "datatrove", "nemo_curator"]
RECOVERY_FRAMEWORKS = ["raw_sglang", "datatrove", "nemo_curator", "ray_data_llm"]
RECOVERY_MMIRAGE_CONDITIONS = ["baseline", "fail_1", "fail_4"]
RECOVERY_NATIVE_CONDITIONS = ["fail_1", "fail_4"]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _normalize_template(text: str) -> str:
    import re

    return re.sub(
        r"\{\{\s*[a-zA-Z0-9_]+\s*\}\}|\{\s*[a-zA-Z0-9_]+\s*\}", "{}", text.strip()
    )


def _recipe_prompt(path: Path) -> str:
    for item in _read_yaml(path).get("processing_params", {}).get("outputs", []):
        if isinstance(item.get("prompt"), str):
            return item["prompt"]
    raise RuntimeError(f"No output prompt in {path}")


def verify_templates(stages: Iterable[str]) -> None:
    from experiments._shared import native_frameworks, vlm_runners

    selected = set(stages)
    checks: list[tuple[str, bool]] = []
    if selected & {"scaling", "recovery"}:
        rewrite = _normalize_template(native_frameworks.REWRITE_PROMPT_TEMPLATE)
        checks.append(
            (
                "scaling recipe == native rewrite template",
                _normalize_template(
                    _recipe_prompt(SCALING / "configs" / "semantic_recipe.yaml")
                )
                == rewrite,
            )
        )
        checks.append(
            (
                "recovery recipe == native rewrite template",
                _normalize_template(
                    _recipe_prompt(RECOVERY / "configs" / "mmirage_recovery.yaml")
                )
                == rewrite,
            )
        )
    if "text" in selected:
        checks.append(
            (
                "text recipe == native summarize template",
                _normalize_template(
                    _recipe_prompt(TEXT / "configs" / "semantic_recipe.yaml")
                )
                == _normalize_template(native_frameworks.SUMMARIZE_PROMPT_TEMPLATE),
            )
        )
    if "vlm" in selected:
        checks.append(
            (
                "VLM recipe == native VLM template",
                _normalize_template(
                    _recipe_prompt(VLM / "configs" / "mmirage_vlm.yaml")
                )
                == _normalize_template(vlm_runners.VLM_REFORMAT_TEMPLATE),
            )
        )
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"template-check: {'PASS' if ok else 'FAIL'}  {name}")
    if failed:
        raise SystemExit("Template equivalence failed: " + ", ".join(failed))


def _python(env_name: str | None = None) -> str:
    if env_name:
        candidate = os.environ.get(env_name)
        if candidate:
            return candidate
    return sys.executable


def _native_python(framework: str) -> str:
    return _python(
        {
            "datatrove": "MMIRAGE_DATATROVE_PYTHON",
            "nemo_curator": "MMIRAGE_NEMO_CURATOR_PYTHON",
            "ray_data_llm": "MMIRAGE_RAY_DATA_LLM_PYTHON",
        }.get(framework)
    )


def _recovery_root() -> str:
    return os.environ.get("MMIRAGE_RECOVERY_ROOT", "/workspace/mmirage-recovery")


def _with_warmup(command: list[str], warmup_root: Path) -> list[list[str]]:
    """Prefix a timed command with one discarded warm-up repetition.

    The first run of an engine on a node pays one-off costs (cold weight page
    cache, kernel/compile caches), which made repetition 1 far slower than
    repetitions 2-3 for several frameworks. The warm-up runs the same command
    once, writing to ``warmup_root`` so its results never reach the tables.
    """
    warm = list(command)
    for flag, value in (("--repetitions", "1"), ("--output-root", str(warmup_root))):
        if flag in warm:
            warm[warm.index(flag) + 1] = value
        else:
            warm += [flag, value]
    if "--overwrite" not in warm:
        warm.append("--overwrite")
    return [warm, command]


def scaling_plan(
    hardware: str, repetitions: int, overwrite: bool
) -> list[dict[str, Any]]:
    points = [1, 2, 4]
    hardware_dir = "h100" if hardware == "h100" else "a100"
    units: list[dict[str, Any]] = []
    for gpu_count in points:
        gpus = [str(i) for i in range(gpu_count)]
        for framework in SCALING_FRAMEWORKS:
            output_root = SCALING / "results" / hardware_dir / framework
            if framework == "mmirage":
                command = [
                    sys.executable,
                    str(SCALING / "scripts" / "run.py"),
                    "--execution-config",
                    str(SCALING / "configs" / "execution.yaml"),
                    "--semantic-recipe",
                    str(SCALING / "configs" / "semantic_recipe.yaml"),
                    "--workload-jsonl",
                    str(SCALING / "workload" / "workload.jsonl"),
                    "--output-root",
                    str(output_root),
                    "--gpu-count",
                    str(gpu_count),
                    "--visible-gpus",
                    ",".join(gpus),
                    "--repetitions",
                    str(repetitions),
                ]
            else:
                command = [
                    _native_python(framework),
                    str(SCALING / "scripts" / f"run_{framework}_scaling.py"),
                    "--workload-jsonl",
                    str(SCALING / "workload" / "workload.jsonl"),
                    "--output-root",
                    str(output_root),
                    "--gpu-count",
                    str(gpu_count),
                    "--visible-gpus",
                    ",".join(gpus),
                    "--repetitions",
                    str(repetitions),
                    "--model",
                    MODEL,
                    "--concurrency",
                    "64",
                    "--temperature",
                    "0.0",
                    "--max-new-tokens",
                    "256",
                    "--prompt-style",
                    "rewrite",
                ]
            if overwrite:
                command.append("--overwrite")
            warmup_root = (
                SCALING / "warmup" / hardware_dir / framework / f"gpu_{gpu_count}"
            )
            units.append(
                {
                    "stage": "scaling",
                    "hardware": hardware,
                    "framework": framework,
                    "gpu_count": gpu_count,
                    "physical_gpus": gpus,
                    "commands": _with_warmup(command, warmup_root),
                }
            )
    return units


def recovery_plan(overwrite: bool, repetitions: int) -> list[dict[str, Any]]:
    if repetitions != 3:
        raise SystemExit("Publication recovery requires exactly 3 repetitions")
    shared = _recovery_root()
    gpus = ["0", "1", "2", "3"]
    units: list[dict[str, Any]] = []
    for condition in RECOVERY_MMIRAGE_CONDITIONS:
        commands: list[list[str]] = []
        for rep in range(1, 4):
            run_cmd = [
                sys.executable,
                str(RECOVERY / "scripts" / "run_local.py"),
                "run-condition",
                "--condition",
                condition,
                "--rep",
                str(rep),
                "--shared-root",
                shared,
                "--max-active-shards",
                "4",
                "--gpu-ids",
                ",".join(gpus),
                "--config",
                str(RECOVERY / "configs" / "mmirage_recovery.yaml"),
            ]
            if condition != "baseline":
                run_cmd += ["--kill-after-seconds", "30"]
            if overwrite:
                run_cmd.append("--overwrite")
            commands.append(run_cmd)
            if condition != "baseline":
                commands.append(
                    [
                        sys.executable,
                        str(RECOVERY / "scripts" / "run_local.py"),
                        "retry",
                        "--condition",
                        condition,
                        "--rep",
                        str(rep),
                        "--shared-root",
                        shared,
                        "--config",
                        str(RECOVERY / "configs" / "mmirage_recovery.yaml"),
                    ]
                )
            rep_label = f"rep_{rep:02d}"
            commands.append(
                [
                    "mmirage",
                    "merge-dir",
                    "--input-dir",
                    f"{shared}/runs/{condition}/{rep_label}/output",
                    "--output-dir",
                    f"{shared}/runs/{condition}/{rep_label}/merged",
                ]
            )
        units.append(
            {
                "stage": "recovery",
                "framework": "mmirage",
                "condition": condition,
                "gpu_count": 4,
                "physical_gpus": gpus,
                "commands": commands,
            }
        )

    for framework in RECOVERY_FRAMEWORKS:
        for condition in RECOVERY_NATIVE_CONDITIONS:
            commands = []
            for rep in range(1, 4):
                command = [
                    _native_python(framework),
                    str(RECOVERY / "scripts" / "run_native_recovery_publication.py"),
                    "--framework",
                    framework,
                    "--condition",
                    condition,
                    "--rep",
                    str(rep),
                    "--shared-root",
                    shared,
                    "--gpu-ids",
                    ",".join(gpus),
                    "--max-active-shards",
                    "4",
                    "--model",
                    MODEL,
                    "--concurrency",
                    "64",
                    "--max-new-tokens",
                    "256",
                    "--kill-after-seconds",
                    "30",
                ]
                if overwrite:
                    command.append("--overwrite")
                commands.append(command)
            units.append(
                {
                    "stage": "recovery",
                    "framework": framework,
                    "condition": condition,
                    "gpu_count": 4,
                    "physical_gpus": gpus,
                    "commands": commands,
                }
            )
    return units


def text_plan(
    overwrite: bool, repetitions: int, hardware: str = "h100"
) -> list[dict[str, Any]]:
    gpus = ["0", "1", "2", "3"]
    # H100 keeps the historical paths; the A100 run writes next to them.
    results = TEXT / ("results" if hardware == "h100" else f"results_{hardware}")
    warmup = TEXT / ("warmup" if hardware == "h100" else f"warmup_{hardware}")
    mm = [
        sys.executable,
        str(SCALING / "scripts" / "run.py"),
        "--execution-config",
        str(TEXT / "configs" / "execution_4gpu.yaml"),
        "--visible-gpus",
        ",".join(gpus),
    ]
    if hardware != "h100":
        mm += ["--output-root", str(results)]
    if overwrite:
        mm.append("--overwrite")
    units = [
        {
            "stage": "text",
            "framework": "mmirage",
            "gpu_count": 4,
            "physical_gpus": gpus,
            "commands": _with_warmup(mm, warmup / "mmirage"),
        }
    ]
    for framework in ["datatrove", "nemo_curator"]:
        command = [
            _native_python(framework),
            str(SCALING / "scripts" / f"run_{framework}_scaling.py"),
            "--workload-jsonl",
            str(TEXT / "workload" / "workload.jsonl"),
            "--output-root",
            str(results / "native_competitors" / framework),
            "--gpu-count",
            "4",
            "--visible-gpus",
            ",".join(gpus),
            "--repetitions",
            str(repetitions),
            "--model",
            MODEL,
            "--prompt-style",
            "summarize",
            "--concurrency",
            "64",
            "--temperature",
            "0.0",
            "--max-new-tokens",
            "128",
        ]
        if overwrite:
            command.append("--overwrite")
        units.append(
            {
                "stage": "text",
                "framework": framework,
                "gpu_count": 4,
                "physical_gpus": gpus,
                "commands": _with_warmup(command, warmup / framework),
            }
        )
    return units


def vlm_plan(
    overwrite: bool, repetitions: int, hardware: str = "h100"
) -> list[dict[str, Any]]:
    gpus = ["0", "1", "2", "3"]
    results = VLM / ("results" if hardware == "h100" else f"results_{hardware}")
    warmup = VLM / ("warmup" if hardware == "h100" else f"warmup_{hardware}")
    mm = [
        sys.executable,
        str(VLM / "scripts" / "run_mmirage_vlm.py"),
        "--execution-config",
        str(VLM / "configs" / "execution_4gpu.yaml"),
        "--visible-gpus",
        ",".join(gpus),
    ]
    if hardware != "h100":
        mm += ["--output-root", str(results)]
    if overwrite:
        mm.append("--overwrite")
    units = [
        {
            "stage": "vlm",
            "framework": "mmirage",
            "gpu_count": 4,
            "physical_gpus": gpus,
            "commands": _with_warmup(mm, warmup / "mmirage"),
        }
    ]
    for framework in ["sglang", "datatrove", "nemo_curator"]:
        command = [
            sys.executable,
            str(VLM / "scripts" / "run_native_vlm_competitor.py"),
            "--framework",
            framework,
            "--workload-jsonl",
            str(VLM / "workload" / "rows.jsonl"),
            "--image-base-path",
            str(VLM / "workload"),
            "--output-root",
            str(results / "native_competitors" / framework),
            "--gpu-count",
            "4",
            "--visible-gpus",
            ",".join(gpus),
            "--repetitions",
            str(repetitions),
            "--model",
            VLM_MODEL,
            "--concurrency",
            "64",
            "--temperature",
            "0.0",
            "--top-p",
            "1.0",
            "--max-new-tokens",
            "1024",
        ]
        if framework in {"datatrove", "nemo_curator"}:
            command += ["--worker-python", _native_python(framework)]
        if overwrite:
            command.append("--overwrite")
        units.append(
            {
                "stage": "vlm",
                "framework": framework,
                "gpu_count": 4,
                "physical_gpus": gpus,
                "commands": _with_warmup(command, warmup / framework),
            }
        )
    return units


def extraction_plan(repetitions: int) -> list[dict[str, Any]]:
    reps = ",".join(str(i) for i in range(1, repetitions + 1))
    command = [
        sys.executable,
        str(RECOVERY / "scripts" / "extract_results.py"),
        "--shared-root",
        _recovery_root(),
        "--conditions",
        "baseline,fail_1,fail_4",
        "--reps",
        reps,
        "--config",
        str(RECOVERY / "configs" / "mmirage_recovery.yaml"),
    ]
    return [{"stage": "recovery_extract", "framework": "all", "commands": [command]}]


def build_plan(
    stage: str, hardware: str, repetitions: int, overwrite: bool
) -> list[dict[str, Any]]:
    if stage == "scaling":
        return scaling_plan(hardware, repetitions, overwrite)
    if stage == "recovery":
        return recovery_plan(overwrite, repetitions)
    if stage == "recovery_extract":
        return extraction_plan(repetitions)
    if stage == "text":
        return text_plan(overwrite, repetitions, hardware)
    if stage == "vlm":
        return vlm_plan(overwrite, repetitions, hardware)
    raise ValueError(stage)


STATUS_FILE = REPO_ROOT / "experiments" / "publication" / "status.json"


def _status_update(key: str, state: str) -> None:
    """Record a unit's state in status.json (completed, running, failed), for resuming."""
    status = json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}
    status[key] = {"state": state, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    STATUS_FILE.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")


def execute(plan: list[dict[str, Any]], dry_run: bool, hardware: str = "h100") -> None:
    resume = os.environ.get("PUBLICATION_RESUME") == "1"
    done = json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}
    for unit in plan:
        label = "/".join(str(unit[k]) for k in ("stage", "framework") if k in unit)
        if "condition" in unit:
            label += "/" + str(unit["condition"])
        if "gpu_count" in unit:
            label += f"/{unit['gpu_count']}gpu"
        key = f"{hardware}:{label}"
        if resume and done.get(key, {}).get("state") == "completed":
            print(f"publication: {label} (completed earlier, skipped)")
            continue
        print(f"publication: {label}")
        if not dry_run:
            _status_update(key, "running")
        for command in unit["commands"]:
            print("  " + " ".join(command))
            if not dry_run:
                try:
                    subprocess.run(command, cwd=str(REPO_ROOT), check=True)
                except subprocess.CalledProcessError:
                    _status_update(key, "failed")
                    raise
        if not dry_run:
            _status_update(key, "completed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["scaling", "recovery", "recovery_extract", "text", "vlm"],
        required=True,
    )
    parser.add_argument("--hardware", choices=["h100", "a100"], default="h100")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--json", action="store_true", help="Print the machine-readable plan and exit."
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be >= 1")
    template_stage = {"recovery_extract": "recovery"}.get(args.stage, args.stage)
    verify_templates([template_stage])
    plan = build_plan(args.stage, args.hardware, args.repetitions, args.overwrite)
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    execute(plan, args.dry_run, args.hardware)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
