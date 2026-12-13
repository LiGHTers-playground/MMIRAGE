# Runtime

## `mmirage.runtime.shard_worker`

Processes one shard: one round of outputs, then a save.

```{eval-rst}
.. automodule:: mmirage.runtime.shard_worker
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.state`

Each shard's status.json, its liveness, and the reconciliation of dead running shards.

```{eval-rst}
.. automodule:: mmirage.runtime.state
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.stats`

Per-shard statistics, the GPU poller and the aggregate report of `mmirage stats`.

```{eval-rst}
.. automodule:: mmirage.runtime.stats
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.datasets_io`

Dataset sharding, row counts and atomic saves.

```{eval-rst}
.. automodule:: mmirage.runtime.datasets_io
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.merge`

Merging shard_* folders into one dataset.

```{eval-rst}
.. automodule:: mmirage.runtime.merge
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.rounds`

Rounds between provider batch waits, and the saved row state.

```{eval-rst}
.. automodule:: mmirage.runtime.rounds
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.resume`

`mmirage merge` for batch_api configs.

```{eval-rst}
.. automodule:: mmirage.runtime.resume
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.runtime.services`

Starting the services shared by all shards.

```{eval-rst}
.. automodule:: mmirage.runtime.services
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.cli_utils.status`

Shard status summary and retry helpers.

```{eval-rst}
.. automodule:: mmirage.cli_utils.status
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.cli_utils.slurm`

SLURM submission and job monitoring helpers.

```{eval-rst}
.. automodule:: mmirage.cli_utils.slurm
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.cli_utils.runtime`

Runtime environment setup helpers.

```{eval-rst}
.. automodule:: mmirage.cli_utils.runtime
   :members:
   :undoc-members:
   :show-inheritance:
```
