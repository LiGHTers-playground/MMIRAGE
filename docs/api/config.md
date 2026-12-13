# `mmirage.config` — Configuration

## `mmirage.config.schema`

Main configuration dataclasses for the MMIRAGE pipeline.

```{eval-rst}
.. automodule:: mmirage.config.schema
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.config.schema`

Dataset loading and sharding configuration.

```{eval-rst}
.. automodule:: mmirage.config.schema
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.config.batch_provider`

Provider-agnostic batch submission configuration used by the OpenAI Batch API integration and any future batch providers.

```{eval-rst}
.. automodule:: mmirage.config.batch_provider
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.config.openai_batch`

OpenAI-specific batch configuration extending {class}`~mmirage.config.batch_provider.BatchProviderConfig`.

```{eval-rst}
.. automodule:: mmirage.config.openai_batch
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.config.anthropic_batch`

Anthropic-specific batch configuration extending {class}`~mmirage.config.batch_provider.BatchProviderConfig`.

```{eval-rst}
.. automodule:: mmirage.config.anthropic_batch
   :members:
   :undoc-members:
   :show-inheritance:
```

## `mmirage.config.load`

YAML parsing helpers and configuration loaders.

```{eval-rst}
.. automodule:: mmirage.config.load
   :members:
   :undoc-members:
   :show-inheritance:
```
