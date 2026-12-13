"""Registries of batch providers: their config and adapter classes."""

import os
from typing import Type

from mmirage.config.batch_provider import BatchProviderConfig
from mmirage.core.process.batch.adapter import BatchSubmissionAdapter
from mmirage.registry import Registry


def _provider_key(provider: str) -> str:
    return provider.strip().lower()


# Config classes are light; adapters import the provider SDK, so both are
# imported only when a provider is looked up.
PROVIDER_CONFIGS: Registry[Type[BatchProviderConfig]] = Registry(
    "batch provider",
    lazy={
        "openai": "mmirage.config.openai_batch:OpenAIBatchConfig",
        "anthropic": "mmirage.config.anthropic_batch:AnthropicBatchConfig",
    },
    normalize=_provider_key,
)
PROVIDER_ADAPTERS: Registry[Type[BatchSubmissionAdapter]] = Registry(
    "batch provider",
    lazy={
        "openai": "mmirage.core.process.batch.openai_adapter:OpenAIBatchAdapter",
        "anthropic": (
            "mmirage.core.process.batch.anthropic_adapter:AnthropicBatchAdapter"
        ),
    },
    normalize=_provider_key,
)


def register_batch_provider(
    name: str,
    config_cls: Type[BatchProviderConfig],
    adapter_cls: Type[BatchSubmissionAdapter],
) -> None:
    """Register a batch provider: the config class its YAML block builds, and its adapter."""
    PROVIDER_CONFIGS.register(name, config_cls)
    PROVIDER_ADAPTERS.register(name, adapter_cls)


class BatchAdapterRegistry:
    """Adapter classes by provider, with credential-checked instantiation."""

    @classmethod
    def register(cls, provider: str, adapter_cls: Type[BatchSubmissionAdapter]) -> None:
        """Register an adapter class alone; prefer ``register_batch_provider``."""
        PROVIDER_ADAPTERS.register(provider, adapter_cls)

    @classmethod
    def clear(cls) -> None:
        """Forget registered adapters (built-ins come back on lookup). For tests."""
        PROVIDER_ADAPTERS.clear()

    @classmethod
    def resolve(cls, provider: str) -> Type[BatchSubmissionAdapter]:
        """Resolve a provider key to a registered adapter class."""
        return PROVIDER_ADAPTERS.get(provider)

    @classmethod
    def create(
        cls,
        config: BatchProviderConfig,
        allow_missing_credentials: bool = False,
    ) -> BatchSubmissionAdapter:
        """Instantiate an adapter, checking its credentials are set in the environment.

        When ``allow_missing_credentials`` is True the check is skipped because
        submission calls are expected to be bypassed.
        """
        adapter_cls = cls.resolve(config.provider)

        if not allow_missing_credentials:
            # Provider names may contain characters that are illegal in env var
            # names, e.g. 'azure-openai' -> AZURE_OPENAI_API_KEY.
            prefix = "".join(
                char if char.isalnum() else "_" for char in config.provider.upper()
            )
            missing = [
                env_var
                for env_var in (
                    f"{prefix}_{req_key.upper()}"
                    for req_key in adapter_cls.required_credentials
                )
                if not os.environ.get(env_var, "").strip()
            ]
            if missing:
                raise ValueError(
                    f"Missing environment variable(s) for provider '{config.provider}': {missing}"
                )
        return adapter_cls()
