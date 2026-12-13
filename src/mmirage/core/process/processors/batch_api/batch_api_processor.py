"""Batch API processor implementation for provider batch submission."""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import Any, Dict, List, Optional, override

import jinja2

from mmirage.core import templating
from mmirage.core.process.base import (
    BaseProcessor,
    ProcessorContext,
    ProcessorRegistry,
)
from mmirage.core.process.batch.orchestrator import BatchSubmissionOrchestrator
from mmirage.core.process.batch.registry import BatchAdapterRegistry
from mmirage.core.process.processors.batch_api.config import (
    BATCH_API_PROCESSOR_TYPE,
    BatchApiOutputVar,
    BatchApiProcessorConfig,
)
from mmirage.core.process.variables import VariableEnvironment

logger = logging.getLogger(__name__)


@ProcessorRegistry.register(
    BATCH_API_PROCESSOR_TYPE, BatchApiProcessorConfig, BatchApiOutputVar
)
class BatchApiProcessor(BaseProcessor[BatchApiOutputVar]):
    """Processor that submits generation requests to a provider batch API.

    No model runs locally: each sample is serialized into a provider request and
    accumulated by an orchestrator, which uploads chunks and writes metadata
    receipts. Processed samples receive a ``__BATCH_SUBMITTED__`` placeholder
    that the receiver utilities later replace with the provider results.

    Text-only and multimodal requests are accumulated separately so each batch
    job stays homogeneous.
    """

    def __init__(
        self,
        config: BatchApiProcessorConfig,
        context: Optional[ProcessorContext] = None,
    ) -> None:
        """Initialize the batch API processor.

        Args:
            config: Batch API configuration holding the resolved provider config.
            context: The worker's context; its ``export_prompts_path`` switches
                to dry-run mode, where requests are written instead of submitted.
        """
        super().__init__(config, context)

        provider_cfg = config.provider_config
        if provider_cfg is None:
            raise ValueError("batch_api processor requires a provider configuration")

        export_prompts_dir = self.context.export_prompts_path
        if export_prompts_dir is not None and not export_prompts_dir.strip():
            raise ValueError(
                "export_prompts_path is set but empty; give it a path or leave it unset"
            )
        if export_prompts_dir is None and not provider_cfg.metadata_output_path.strip():
            raise ValueError(
                "metadata_output_path is required to submit batches; set it on the "
                "batch_api processor in the YAML config, or only export the prompts "
                "with --export-prompts"
            )

        self._batch_provider_config = provider_cfg
        self._export_prompts_dir = export_prompts_dir
        # When export_prompts_dir is set we are in dry-run mode and should not
        # require valid provider credentials because no network calls will be
        # performed.
        self._batch_adapter = BatchAdapterRegistry.create(
            provider_cfg, allow_missing_credentials=bool(export_prompts_dir)
        )
        self._batch_request_counter = 0
        # Which dataset split is being mapped (set by begin_split), the split
        # positions of the next batch's rows (set by begin_batch), and how many
        # rows each output has seen in the split: the fallback positions when
        # the processor is driven without the mapper.
        self._dataset_idx = 0
        self._split = ""
        self._batch_source_indices: Optional[List[int]] = None
        self._rows_seen: Dict[str, int] = {}
        run_id = self.context.run_id
        export_prompts_path = self._resolve_export_prompts_path(
            export_prompts_dir,
            run_id,
        )
        if export_prompts_path:
            self._prepare_export_file(export_prompts_path)

        self._text_orchestrator = BatchSubmissionOrchestrator(
            adapter=self._batch_adapter,
            config=replace(
                provider_cfg,
                metadata_output_path=self._with_metadata_suffix(
                    provider_cfg.metadata_output_path,
                    "text",
                    run_id,
                    dry_run=bool(export_prompts_path),
                ),
            ),
            export_prompts_path=export_prompts_path,
            shard_id=self.shard_id,
            processor_name=config.name,
            run_id=run_id,
            export_batch_prefix="text-",
        )
        self._multimodal_orchestrator = BatchSubmissionOrchestrator(
            adapter=self._batch_adapter,
            config=replace(
                provider_cfg,
                metadata_output_path=self._with_metadata_suffix(
                    provider_cfg.metadata_output_path,
                    "multimodal",
                    run_id,
                    dry_run=bool(export_prompts_path),
                ),
            ),
            export_prompts_path=export_prompts_path,
            shard_id=self.shard_id,
            processor_name=config.name,
            run_id=run_id,
            export_batch_prefix="multimodal-",
        )

    @staticmethod
    def _with_metadata_suffix(
        path: str, suffix: str, run_id: str, dry_run: bool
    ) -> str:
        if not path:
            return ""
        base_path = path.removesuffix(".jsonl")
        # '.dry-run' goes before the suffix, '<base>.<suffix>.*.jsonl' would match it after.
        marker = ".dry-run" if dry_run else ""
        return f"{base_path}{marker}.{suffix}.{run_id}.jsonl"

    @staticmethod
    def _prepare_export_file(path: str) -> None:
        """Open the export file now so an unusable path fails before the dataset runs."""
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8"):
                pass
        except OSError as exc:
            raise ValueError(f"Cannot write exported prompts to {path}: {exc}") from exc

    @staticmethod
    def _resolve_export_prompts_path(path: Optional[str], run_id: str) -> Optional[str]:
        if not path:
            return None
        # Both forms carry the run id, one run per file.
        if path.endswith(".jsonl"):
            return f"{path.removesuffix('.jsonl')}.{run_id}.jsonl"
        return os.path.join(path, f"exported_prompts.{run_id}.jsonl")

    def _next_custom_id(self, output_name: str, modality: str) -> str:
        self._batch_request_counter += 1
        # Only [a-zA-Z0-9_-] to stay valid for every provider, anthropic rejects the rest.
        # The counter restarts in every shard process, so the shard id keeps ids unique.
        return (
            f"{output_name}-{modality}-s{self.shard_id}-{self._batch_request_counter}"
        )

    @override
    def begin_split(self, dataset_idx: int, split: str) -> None:
        """Record the dataset split whose rows the next batches belong to."""
        self._dataset_idx = dataset_idx
        self._split = split
        self._rows_seen = {}

    def begin_batch(self, source_indices: List[int]) -> None:
        """Record the split positions of the next batch's rows."""
        self._batch_source_indices = list(source_indices)

    def batch_process_sample(
        self,
        batch: List[VariableEnvironment],
        output_var: BatchApiOutputVar,
    ) -> List[VariableEnvironment]:
        """Serialize a batch of samples into provider requests.

        Args:
            batch: List of variable environments to process.
            output_var: Output variable defining prompt and output format.

        Returns:
            The variable environments with a placeholder set for ``output_var``.
        """
        nb_samples = len(batch)
        offset = self._rows_seen.get(output_var.name, 0)
        row_positions = self._batch_source_indices
        self._batch_source_indices = None
        if row_positions is None or len(row_positions) != nb_samples:
            # Not driven by the mapper: every row of the split reaches this output.
            row_positions = [offset + i for i in range(nb_samples)]
        text_only_indices: List[int] = []
        multimodal_indices: List[int] = []
        index_to_custom_id: Dict[int, str] = {}
        # A row whose prompt cannot be rendered is not submitted.
        prompts: Dict[int, str] = {}
        failed: Dict[int, VariableEnvironment] = {}
        template = templating.compile(output_var.prompt)
        for i in range(nb_samples):
            try:
                prompts[i] = template.render(**batch[i].to_dict())
            except jinja2.TemplateError as exc:
                failed[i] = batch[i].with_error(
                    output_var.name, f"prompt: {exc}", type(exc).__name__
                )
                continue
            if batch[i].has_images():
                multimodal_indices.append(i)
            else:
                text_only_indices.append(i)

        if text_only_indices:
            requests: List[Dict[str, Any]] = []
            source_indices: List[int] = []
            for global_i in text_only_indices:
                base_prompt = prompts[global_i]
                payload: Dict[str, Any] = {
                    "messages": [
                        {
                            "role": "user",
                            "content": base_prompt,
                        }
                    ]
                }
                if output_var.output_type == "JSON" and output_var.output_schema:
                    payload["expected_schema"] = list(output_var.output_schema)
                custom_id = self._next_custom_id(output_var.name, "text")
                index_to_custom_id[global_i] = custom_id
                request = self._batch_adapter.build_request(
                    custom_id=custom_id,
                    payload=payload,
                    config=self._batch_provider_config,
                )
                requests.append(request)
                source_indices.append(row_positions[global_i])

            self._text_orchestrator.add_requests(
                requests=requests,
                source_indices=source_indices,
                dataset_idx=self._dataset_idx,
                split=self._split,
                output_name=output_var.name,
                model_params_snapshot={
                    "output_name": output_var.name,
                    "output_type": output_var.output_type,
                    "modality": "text",
                },
            )

        if multimodal_indices:
            requests = []
            source_indices = []
            for global_i in multimodal_indices:
                base_prompt, images = prompts[global_i], batch[global_i].get_images()
                content: List[Dict[str, Any]] = [{"type": "text", "text": base_prompt}]

                for image_ref in images:
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": str(image_ref)},
                        }
                    )

                payload: Dict[str, Any] = {
                    "messages": [
                        {
                            "role": "user",
                            "content": content,
                        }
                    ]
                }
                if output_var.output_type == "JSON" and output_var.output_schema:
                    payload["expected_schema"] = list(output_var.output_schema)

                custom_id = self._next_custom_id(output_var.name, "multimodal")
                index_to_custom_id[global_i] = custom_id
                request = self._batch_adapter.build_request(
                    custom_id=custom_id,
                    payload=payload,
                    config=self._batch_provider_config,
                )
                requests.append(dict(request))
                source_indices.append(row_positions[global_i])

            self._multimodal_orchestrator.add_requests(
                requests=requests,
                source_indices=source_indices,
                dataset_idx=self._dataset_idx,
                split=self._split,
                output_name=output_var.name,
                model_params_snapshot={
                    "output_name": output_var.name,
                    "output_type": output_var.output_type,
                    "modality": "multimodal",
                },
            )

        placeholders: List[VariableEnvironment] = []
        for i in range(nb_samples):
            if i in failed:
                placeholders.append(failed[i])
                continue
            unique_id = index_to_custom_id[i]
            placeholder = f"__BATCH_SUBMITTED__:{unique_id}"
            placeholders.append(batch[i].with_variable(output_var.name, placeholder))

        self._rows_seen[output_var.name] = offset + nb_samples

        return placeholders

    def finalize(self) -> None:
        """Flush both accumulators, submitting any remaining requests."""
        self._text_orchestrator.finalize(
            model_params_snapshot={
                "modality": "text",
                "phase": "finalize",
            }
        )
        self._multimodal_orchestrator.finalize(
            model_params_snapshot={
                "modality": "multimodal",
                "phase": "finalize",
            }
        )
