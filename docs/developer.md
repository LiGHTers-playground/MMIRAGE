# 🔧 Developer Guide

This page covers everything needed to contribute to or develop MMIRAGE locally.

For a user-facing overview of the pipeline and architecture, see
[Pipeline](pipeline.md) and [Architecture](architecture.md).

---

## Setting Up a Development Environment

Clone the repository, create a virtual environment and install all dependencies including dev tools:

```bash
git clone git@github.com:LiGHTers-playground/MMIRAGE.git
cd MMIRAGE
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The commands below (`pytest`, `pyright`, `pre-commit`) assume this environment is active.

The `dev` extra installs:

| Tool | Purpose |
|---|---|
| `ruff` | Fast Python linter and formatter |
| `pre-commit` | Git hooks running ruff lint/format before each commit |
| `pyright` | Static type checker |
| `pytest` | Test runner |
| `ipykernel` | Jupyter kernel for exploratory notebooks |

Enable the git hooks once after installing:

```bash
pre-commit install
```

---

## Running Tests

```bash
source .venv/bin/activate
pytest tests/
```

Individual test files:

```bash
pytest tests/test_batch_chunking.py -v
pytest tests/test_integration_batch_pipeline.py -v
```

The test suite does **not** require a GPU or a live provider API key — heavy dependencies are monkeypatched in integration tests.

### SLURM smoke runs

Two example sbatch scripts run the mock configs end to end on a cluster:

```bash
# Text-only pipeline
MMIRAGE_ACCOUNT=<account> sbatch -A <account> examples/slurm/mock_data.sh

# Vision pipeline
MMIRAGE_ACCOUNT=<account> sbatch -A <account> examples/slurm/mock_vision.sh
```

Set `MMIRAGE_RESERVATION` to run in a reservation.
These runs require a functional GPU environment and a working SGLang install (i.e. the `gpu` extra).

---

## Code Style

Lint and format with Ruff via pre-commit (this is exactly what CI runs):

```bash
pre-commit run --all-files
```

Or invoke Ruff directly:

```bash
ruff check --fix .
ruff format .
```

Ruff configuration (rule selection, ignores) lives in `pyproject.toml` under `[tool.ruff.lint]`. The `Lint` GitHub Actions workflow enforces both lint and formatting on every pull request.

Type-check with pyright:

```bash
pyright
```

pyright also runs in CI on every pull request. Known type errors are silenced line by line with `# pyright: ignore[<rule>]` comments; fix one and remove its comment. New code must be clean.

---

## Project Structure Conventions

- **`config/`** — Pure dataclasses, minimal imports. No heavy ML libraries allowed.
- **`core/`** — Implementation. Heavy imports (torch, sglang) are allowed but must stay inside the module, not at the top of `config.py`.
- **`cli_utils/`** — Thin helpers used by the CLI only.
- **Registries** — New loaders/processors must self-register using `@DataLoaderRegistry.register` or `@ProcessorRegistry.register` at module import time. All registries are built on `mmirage.registry.Registry`: registering a different object under a taken name is an error, and an unknown name lists the available ones.

---

## Adding a New Loader

1. Create a file under `src/mmirage/core/loader/`.
2. Define a `@dataclass` config inheriting from `BaseDataLoaderConfig` with `type = "your_type"`.
3. Implement `BaseDataLoader` and decorate the class with `@DataLoaderRegistry.register("your_type", YourConfig)`.
4. Import the new module in `src/mmirage/config/load.py` under the "Register built-in processors/loaders" comment.

Example skeleton:

```python
from dataclasses import dataclass
from mmirage.core.loader.base import (
    BaseDataLoader,
    BaseDataLoaderConfig,
    DataLoaderRegistry,
    DatasetLike,
)


@dataclass
class MyLoaderConfig(BaseDataLoaderConfig):
    type: str = "mytype"
    path: str = ""


@DataLoaderRegistry.register("mytype", MyLoaderConfig)
class MyLoader(BaseDataLoader[MyLoaderConfig]):
    def from_config(self, ds_config: MyLoaderConfig) -> DatasetLike: ...
```

---

## Adding a New Processor

1. Create a directory under `src/mmirage/core/process/processors/yourname/`.
2. Define a config dataclass inheriting from `BaseProcessorConfig` and an `OutputVar` subclass.
3. Implement `BaseProcessor` and register with `@ProcessorRegistry.register("yourname", YourConfig, YourOutputVar)`. In the config module, also call `ProcessorRegistry.register_types("yourname", YourConfig, YourOutputVar)`, so that loading a YAML never imports the implementation.
4. Import the config module in `src/mmirage/config/load.py`.

A processor is built as `YourProcessor(config, context)`. `context` is a `ProcessorContext` shared by every processor of the worker: `shard_id`, a short `run_id` for naming the files of one run, and `export_prompts_path` (the `--export-prompts` value). Only `batch_process_sample` is required; override the optional hooks you need:

| Method | Called |
|---|---|
| `begin_split(dataset_idx, split)` | Before the rows of each dataset split are mapped |
| `begin_batch(source_indices)` | Before each `batch_process_sample`, with the rows' positions in the split |
| `finalize()` | After each dataset, to flush buffered work |
| `metrics()` | At the end of the shard: return a `ProcessorMetrics` (tokens in and out, load seconds) |
| `shutdown()` | Once, when the shard ends or fails |

---

## Building the Documentation

Documentation is built with Sphinx from the `docs/` directory.

Install documentation build dependencies:

```bash
pip install -r docs/requirements.txt
```

Build HTML output:

```bash
cd docs
sphinx-build -b html -j auto . _build/html --keep-going
```

The output is written to `docs/_build/html/`. Open `docs/_build/html/index.html` in a browser to preview.

To clean and rebuild from scratch:

```bash
cd docs
rm -rf _build
sphinx-build -b html -j auto . _build/html --keep-going
```

---

## Environment Variables Reference

| Variable | Used by | Description |
|---|---|---|
| `HF_TOKEN` | HuggingFace hub | Access token for gated/private models |
| `HF_HOME` | HuggingFace hub | Local cache directory |
| `SLURM_ARRAY_TASK_ID` | `mmirage.runtime.shard_worker` | Shard id when `--shard-id` is not given |
| `SLURM_GPUS_ON_NODE` | `SGLangServerArgs` | Auto-populates `tp_size` when not set |
| `MMIRAGE_COLLECT_STATS` | `mmirage.runtime.shard_worker` | Set to `1` to enable GPU/throughput benchmarking |
| `PYTHONPATH` | SLURM scripts | Injected by the generated sbatch script to point at `src/` |

---

## Debugging Tips

### Enable debug logging

```bash
mmirage run --config configs/config_mock.yaml --log-level DEBUG
```

### Run a single shard locally without SLURM

```bash
mmirage run --config configs/config.yaml --shard-id 0
```

### Inspect shard state without running

```bash
mmirage check --config configs/config.yaml
```

The command prints a JSON summary of `total / successful / running / failed / max_retries_exceeded` shard counts and exits with `0` if all shards succeeded.

### Check the generated sbatch script

The `submit` command prints the sbatch script to logs at DEBUG level. Use `--log-level DEBUG` when debugging SLURM submission issues.

---

## Common Issues

| Symptom | Likely cause | Fix |
|---|---|---|
| `ImportError: No module named 'sglang'` | GPU extra not installed | `pip install -e ".[gpu]"` |
| `FileNotFoundError` for EDF env | `edf_env` path does not exist | Remove `edf_env` from config or fix the path |

---

## See also

- [Architecture](architecture.md) — internal module layout and design decisions
- [Pipeline](pipeline.md) — end-to-end data flow
- [Configuration Reference](configuration.md) — full parameter reference
- [CLI Reference](cli.md) — all subcommands and flags
