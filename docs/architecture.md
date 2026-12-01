# 🏗️ Architecture

This page covers MMIRAGE's internal module layout and the key design decisions behind each subsystem.
It is aimed at contributors and developers who want to understand or modify the codebase.

If you are looking for a user-facing explanation of what happens when you run `mmirage run`,
read [Pipeline](pipeline.md) instead.

---

## High-Level Overview

Each shard follows the same three-stage pipeline:

```{image} _static/pipeline_diagram.png
:alt: MMIRAGE pipeline — Loading Data → Processor → Write Data
:align: center
:width: 90%
```

At the orchestration level, the CLI manages shard dispatch, retry logic, and optional SLURM submission:

```
               ┌─────────────────────────────────────────────────────┐
               │                    mmirage CLI                       │
               │  run / submit / check / retry / merge / stats        │
               └───────────────────┬─────────────────────────────────┘
                                   │
              ┌────────────────────▼───────────────────────┐
              │              launch_pipeline                │
              │  (local loop or SLURM array submission)     │
              └──────────────┬─────────────────────────────┘
                             │  spawns
              ┌──────────────▼─────────────────────────────┐
              │      runtime/shard_worker.py                │
              │  (one process per shard)                    │
              └──┬──────────┬──────────────┬───────────────┘
                 │          │              │
        ┌────────▼──┐  ┌────▼────┐  ┌────▼──────┐
        │  Loader   │  │ Mapper  │  │ Renderer  │
        │(Dataset)  │  │(Compute)│  │(Jinja2)   │
        └────────┬──┘  └────┬────┘  └────┬──────┘
                 │          │            │
                 └──────────┴────────────┘
                            │
              ┌─────────────▼─────────────┐
              │  runtime/state, datasets_io│
              │  atomic save + state mgmt │
              └───────────────────────────┘
```

---

## Package Layout

```
src/mmirage/
├── __init__.py              Public API surface (MMirageConfig, load_mmirage_config …)
├── cli.py                   CLI entry point and subcommand handlers
├── shard_process.py         Deprecated alias of runtime/shard_worker.py
├── merge_shards.py          Deprecated alias of runtime/merge.py
├── registry.py              Registry: name-to-object registry used by every registry
│
├── config/                  Configuration layer (pure dataclasses, no heavy deps)
│   ├── schema.py            MMirageConfig, ExecutionParams, ProcessingParams, LoadingParams
│   ├── load.py              load_mmirage_config (YAML, env vars, registries)
│   ├── batch_provider.py    Provider-neutral BatchProviderConfig
│   ├── openai_batch.py      OpenAIBatchConfig (extends BatchProviderConfig)
│   ├── anthropic_batch.py   AnthropicBatchConfig (extends BatchProviderConfig)
│   └── config.py, loading.py, utils.py   Deprecated aliases of schema.py and load.py
│
├── cli_utils/               CLI only: arguments, printing, exit codes
│   ├── runtime.py           File logging, setup_runtime
│   ├── slurm.py             sbatch script generation, job submission, polling
│   └── status.py            Shard status summary, retry budget, check_failed_shards
│
├── runtime/                 Running shards; imports core and config, never the CLI
│   ├── shard_worker.py      One shard: one round of outputs, then a save
│   ├── state.py             status.json, liveness, reconcile_stale_running
│   ├── stats.py             ShardStats, GPU poller, aggregate_bench_stats
│   ├── datasets_io.py       Sharding, row counts, atomic saves
│   ├── merge.py             Merge shard_* folders into one dataset
│   ├── rounds.py            Rounds around batch_api waits, saved row state
│   ├── resume.py            `mmirage merge` for batch_api configs
│   ├── services.py          Services shared by all shards (SGLang server)
│   ├── service_job.py       The single-node SLURM job running them
│   └── paths.py             Project root and path expansion
│
└── core/
    ├── loader/              Dataset loading
    │   ├── base.py          BaseDataLoader, DataLoaderRegistry
    │   ├── jsonl.py         JSONL loader (type: "JSONL")
    │   ├── local_hf.py      HuggingFace load_from_disk (type: "loadable")
    │   └── utils.py         load_datasets_from_configs helper
    │
    ├── process/             Data transformation
    │   ├── variables.py     InputVar, OutputVar, VariableEnvironment, JMESPath cache
    │   ├── base.py          BaseProcessor, ProcessorContext, ProcessorMetrics, ProcessorRegistry
    │   ├── mapper.py        MMIRAGEMapper — orchestrates variables through processors
    │   ├── processors/
    │   │   ├── llm/
    │   │   │   ├── config.py              SGLangLLMConfig, SGLangServerArgs, LLMOutputVar
    │   │   │   └── llm_processor.py       LLMProcessor — SGLang engine wrapper
    │   │   ├── custom/
    │   │   │   ├── config.py              CustomProcessorConfig, CustomOutputVar
    │   │   │   ├── custom_processor.py    CustomProcessor — pebble pool, circuit breaker
    │   │   │   └── worker.py              Spawned-worker script loading and execution
    │   │   └── batch_api/
    │   │       ├── config.py              BatchApiProcessorConfig
    │   │       └── batch_api_processor.py BatchApiProcessor — provider batch submission
    │   └── batch/           Async/batch inference subsystem
    │       ├── orchestrator.py       End-to-end batch pipeline
    │       ├── adapter.py            Provider-neutral batch adapter interface
    │       ├── openai_adapter.py     OpenAI Batch API adapter
    │       ├── anthropic_adapter.py  Anthropic Messages Batches adapter
    │       ├── chunking.py           Request chunking (byte/count limits)
    │       ├── collector.py          Response collection and result joining
    │       ├── status_checker.py     Batch job polling
    │       └── registry.py           Batch provider registries, register_batch_provider
    │
    └── writer/
        └── renderer.py      TemplateRenderer — Jinja2 output_schema rendering
```

---

## Data Flow

### Single Shard (local mode)

1. **Config loading** — `load_mmirage_config` reads the YAML, expands `${ENV_VAR}` references, and constructs a typed `MMirageConfig` via `dacite`.
2. **Dataset loading** — `load_datasets_from_configs` calls the appropriate `DataLoader` (JSONL or `loadable`), returning a HuggingFace `Dataset`.
3. **Sharding** — The dataset is split into `num_shards` slices; this shard processes slice `shard_id`.
4. **Mapping** — `MMIRAGEMapper.rewrite_batch` iterates over batches:
   - Extracts `InputVar` values from each sample using cached JMESPath expressions.
   - Resolves image inputs to PIL Images or absolute paths.
   - Calls the registered `Processor` (e.g. `LLMProcessor`) for each `OutputVar`.
5. **Rendering** — `TemplateRenderer.batch_render` applies the `output_schema` Jinja2 templates, substituting variable values. Simple `{{ var }}` references bypass Jinja2 to preserve non-string types (e.g. PIL Images).
6. **Atomic save** — The processed shard is written to `shard_<id>/` under `output_dir` using a temp-then-rename pattern with hostname + PID + UUID to avoid cross-host collisions on shared filesystems.
7. **State marker** — A `status.json` file is written to the state directory recording `success` or `failure` and the attempt count.

### SLURM mode

`launch_pipeline` generates and submits an sbatch array script. Each array task runs `python -m mmirage.runtime.shard_worker` with `SLURM_ARRAY_TASK_ID` as the shard ID. The orchestrator polls job status via `squeue`, waits for the `settle_time_seconds`, checks `status.json` for each shard, and retries failed shards up to `max_retries`.

### Batch API mode (OpenAI, Anthropic)

The `BatchApiProcessor` delegates request submission to the batch orchestrator:
1. Requests are serialized to JSONL chunks respecting `max_chunk_bytes` / `max_requests_per_chunk`.
2. Each chunk is uploaded/submitted and a metadata receipt is written.
3. The round ends at the first output reading a pending result (`mmirage.runtime.rounds`); the shard saves each row's variables and waits in `awaiting_batch`.
4. `mmirage merge` runs `mmirage.runtime.resume`: it fetches the results through the collector, injects them, runs the next round and writes the shards.

---

## Key Design Decisions

### Layers
`mmirage.core` (loaders, processors, batch, writer) imports neither `mmirage.runtime` nor the CLI; `mmirage.config` imports no processor, adapter or server implementation; `mmirage.runtime` does not import the CLI. `tests/unit/test_layers.py` checks every import statement against these rules.

### Registry pattern for loaders and processors
Both `DataLoaderRegistry` and `ProcessorRegistry` use a decorator-based registry. New loaders/processors self-register at import time, keeping the core pipeline agnostic of concrete implementations. Every registry, batch providers included, is a `mmirage.registry.Registry`; built-in processors and batch providers are listed there as `"module:attribute"` and imported on first use, so loading a config imports no heavy library.

### Dacite + dataclasses for config
All configuration is expressed as plain Python dataclasses. `dacite` converts the raw YAML dict into typed objects, providing structural validation without a heavy schema library at runtime.

### JMESPath caching
Compiled JMESPath expressions are cached in a module-level dict to avoid recompilation on every sample — important for high-throughput processing.

### Atomic shard saves
Output shards are first written to a temporary directory with a host+PID+UUID suffix, then renamed. This guarantees crash-safe writes and avoids collisions on SLURM shared filesystems where multiple nodes may share a PID space.

### Separation of config and heavy deps
The `config/` package has minimal imports (no torch, sglang, transformers). The `core/process/processors/llm/config.py` module is also lightweight — it registers the processor configuration without importing the SGLang engine. The engine is only imported when a shard actually processes data, enabling fast CLI startup and documentation builds.

---

## See also

- [Pipeline](pipeline.md) — user-facing walkthrough of the data flow
- [Concepts](concepts.md) — vocabulary used throughout the codebase
- [Developer Guide](developer.md) — adding loaders and processors, running tests
