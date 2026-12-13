"""Resolve batch provider configs from YAML and metadata inputs.

These helpers decouple config parsing from metadata inspection so the same
provider configuration logic can be reused by receiver and submission flows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Type

from mmirage.config.batch_provider import BatchProviderConfig
from mmirage.core.process.batch.metadata_utils import BatchMetadataRecord, config_key
from mmirage.core.process.batch.registry import PROVIDER_CONFIGS

if TYPE_CHECKING:
    from mmirage.config.schema import MMirageConfig


class BatchProviderConfigRegistry:
    """Provider config classes by provider name; see ``register_batch_provider``."""

    @classmethod
    def register(cls, provider: str, config_cls: Type[BatchProviderConfig]) -> None:
        """Register a config class alone; prefer ``register_batch_provider``."""
        PROVIDER_CONFIGS.register(provider, config_cls)

    @classmethod
    def clear(cls) -> None:
        """Forget registered configs (built-ins come back on lookup). For tests."""
        PROVIDER_CONFIGS.clear()

    @classmethod
    def get_config_cls(cls, provider: str) -> Type[BatchProviderConfig]:
        """Return the config class registered for ``provider``.

        Raises:
            ValueError: If the provider is empty or unknown.
        """
        return PROVIDER_CONFIGS.get(provider)


def _instantiate_provider_config(
    provider: str, raw_block: Dict[str, Any]
) -> BatchProviderConfig:
    """Instantiate the registered config class for ``provider``."""
    payload = dict(raw_block)
    payload.setdefault("provider", provider)

    config_cls = BatchProviderConfigRegistry.get_config_cls(provider)
    return config_cls(**payload)


def resolve_single_provider_config(raw_block: Dict[str, Any]) -> BatchProviderConfig:
    """Resolve a single provider config from a raw batch block.

    Raises ValueError for missing providers, unknown providers, or invalid
    config payloads.
    """
    payload = dict(raw_block or {})
    provider = str(payload.get("provider", "")).strip().lower()
    if not provider:
        raise ValueError("batch config must include a non-empty provider")
    payload["provider"] = provider

    # Rejects an unknown provider before the payload is instantiated.
    BatchProviderConfigRegistry.get_config_cls(provider)

    try:
        return _instantiate_provider_config(provider, payload)
    except Exception as exc:
        raise ValueError(
            f"Failed to instantiate batch provider config for '{provider}': {exc}"
        ) from exc


def build_all_provider_configs(cfg: "MMirageConfig") -> Dict[str, BatchProviderConfig]:
    """Provider config of every batch_api processor, keyed by processor name.

    The loader already resolved each processor's block into a validated
    config instance, so they are used as they are.
    """
    configs: Dict[str, BatchProviderConfig] = {}
    for processor in cfg.processors:
        provider_config = getattr(processor, "provider_config", None)
        if isinstance(provider_config, BatchProviderConfig):
            configs[processor.name] = provider_config
    return configs


def resolve_provider_configs(
    metadata_records: List[BatchMetadataRecord],
    cfg: "MMirageConfig",
) -> Dict[str, BatchProviderConfig]:
    """Provider config needed by each receipt, keyed by ``config_key(record)``.

    A receipt names the batch_api processor that wrote it; receipts written
    before processors had names are matched by provider instead, which works
    as long as only one batch_api processor uses that provider.

    Raises:
        ValueError: If a receipt's processor is not in the config, or its
            provider is used by no batch_api processor or by several.
    """
    by_name = build_all_provider_configs(cfg)
    resolved: Dict[str, BatchProviderConfig] = {}
    for record in metadata_records:
        key = config_key(record)
        if key in resolved:
            continue
        if record.processor_name:
            if key not in by_name:
                raise ValueError(
                    f"Receipt for batch {record.provider_batch_id} was written by "
                    f"batch_api processor '{key}', which is not in the config "
                    f"(batch_api processors: {sorted(by_name)})"
                )
            resolved[key] = by_name[key]
            continue
        matches = [c for c in by_name.values() if c.provider == record.provider]
        if not matches:
            raise ValueError(
                f"Receipt for batch {record.provider_batch_id} uses provider "
                f"'{record.provider}', which no batch_api processor in the config uses"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Receipt for batch {record.provider_batch_id} names no processor, and "
                f"{len(matches)} batch_api processors use its provider "
                f"'{record.provider}'; it can only be matched to exactly one"
            )
        resolved[key] = matches[0]
    return resolved
