"""LLM processor implementation using SGLang with multimodal support."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union, cast, override

import jinja2
from pydantic import BaseModel, ValidationError

try:
    import sglang as sgl

    SGLANG_AVAILABLE = True
except ImportError:
    SGLANG_AVAILABLE = False

    class DummySGL:
        class Engine:
            pass

    sgl = DummySGL

if TYPE_CHECKING:
    # `sglang.Engine` is a lazy import with no usable type. The class itself
    # lives here, imported for the type checker only so sglang stays optional.
    from sglang.srt.entrypoints.engine import Engine

from transformers import AutoTokenizer

from mmirage.core import templating
from mmirage.core.process.base import (
    BaseProcessor,
    ProcessorContext,
    ProcessorMetrics,
    ProcessorRegistry,
)
from mmirage.core.process.processors.llm.config import LLMOutputVar, SGLangLLMConfig
from mmirage.core.process.variables import VariableEnvironment

logger = logging.getLogger(__name__)

# Cap on raw generations echoed into WARNING logs; the full text goes to DEBUG.
RAW_OUTPUT_LOG_LIMIT = 500

# Common image tokens for known templates
IMAGE_TOKENS = {
    "qwen2-vl": "<|vision_start|><|image_pad|><|vision_end|>",
    "llava": "<image>",
    "internvl": "<image>",
    "phi3_v": "<|image_1|>",
}


@ProcessorRegistry.register("llm", SGLangLLMConfig, LLMOutputVar)
class LLMProcessor(BaseProcessor[LLMOutputVar]):
    """LLM processor for generating text using SGLang.

    Supports both plain text and JSON output formats, with automatic
    chat template formatting and structured output validation.

    Also supports multimodal (vision-language) inputs. For SGLang, `image_data`
    is expected to be *aligned with prompts*: a list where each element is
    either None (text-only), a single image (path/URL/PIL), or (optionally)
    a list of images for that prompt.

    Attributes:
        llm: SGLang engine for text generation.
        tokenizer: Hugging Face tokenizer for chat template formatting.
        sampling_params: Default sampling parameters for generation.
    """

    def __init__(
        self, engine_args: SGLangLLMConfig, context: Optional[ProcessorContext] = None
    ) -> None:
        """Initialize the LLM processor.

        Args:
            engine_args: SGLang runtime configuration.
            context: The worker's context.
        """
        super().__init__(engine_args, context)

        if not SGLANG_AVAILABLE:
            raise RuntimeError(
                "SGLang is not installed. Install with: pip install 'mmirage[gpu]' "
                "or, from a source checkout, pip install -e '.[gpu]'"
            )

        server_kwargs = asdict(engine_args.server_args)
        extra = server_kwargs.pop("extra_engine_args", {}) or {}
        server_kwargs.update(extra)
        _load_start = time.monotonic()
        # The `DummySGL` stand-in above is only there to keep this module
        # importable; reaching here means sglang is installed.
        self.llm: Engine = cast("Engine", sgl.Engine(**server_kwargs))
        self._model_load_seconds = time.monotonic() - _load_start
        self.tokenizer = AutoTokenizer.from_pretrained(
            engine_args.server_args.model_path,
            trust_remote_code=getattr(
                engine_args.server_args, "trust_remote_code", False
            ),
        )

        # chat_template_kwargs (e.g. enable_thinking) shape the prompt, so they go to
        # apply_chat_template, not to the engine with the other sampling parameters.
        self.sampling_params = dict(engine_args.default_sampling_params)
        custom = dict(self.sampling_params.pop("custom_params", None) or {})
        self.chat_template_kwargs: Dict[str, Any] = dict(
            custom.pop("chat_template_kwargs", None) or {}
        )
        if custom:
            self.sampling_params["custom_params"] = custom
        self.chat_template = engine_args.chat_template

        # Cumulative token counts across all generate() calls in this processor's lifetime.
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0

    def metrics(self) -> ProcessorMetrics:
        """Tokens generated so far and the seconds spent loading the engine."""
        return ProcessorMetrics(
            input_tokens=self._total_input_tokens,
            output_tokens=self._total_output_tokens,
            load_seconds=self._model_load_seconds,
        )

    def _accumulate_tokens(self, outputs: list) -> None:
        """Add token counts from a list of SGLang generate() outputs."""
        for out in outputs:
            meta = out.get("meta_info") or {}
            self._total_input_tokens += int(meta.get("prompt_tokens") or 0)
            self._total_output_tokens += int(meta.get("completion_tokens") or 0)

    def _get_image_token(self) -> str:
        """Get the image token for the current chat template."""
        if not self.chat_template:
            return "<image>"

        # Import chat templates from sglang if available
        try:
            from sglang.srt.parser.conversation import chat_templates

            if self.chat_template in chat_templates:
                conv = chat_templates[self.chat_template].copy()
                return conv.image_token
        except Exception:
            pass

        return IMAGE_TOKENS.get(self.chat_template, "<image>")

    @staticmethod
    def _schema_violation(model: type[BaseModel], value: Any) -> Optional[str]:
        """Why ``value`` breaks the declared bounds, or None if it fits."""
        try:
            model.model_validate(value)
        except ValidationError as exc:
            details = []
            for err in exc.errors():
                location = ".".join(str(part) for part in err["loc"]) or "<root>"
                if err["type"] == "missing":
                    details.append(f"{location}: {err['msg']}")
                else:
                    details.append(f"{location}={err.get('input')!r}: {err['msg']}")
            return "; ".join(details)
        return None

    def _with_generation(
        self,
        env: VariableEnvironment,
        output_var: LLMOutputVar,
        raw: str,
        constraint_model: type[BaseModel] | None,
    ) -> VariableEnvironment:
        """``env`` with the parsed generation, or a row error if it is unusable."""
        if output_var.output_type != "JSON":
            return env.with_variable(output_var.name, raw)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            preview = raw[:RAW_OUTPUT_LOG_LIMIT]
            suffix = (
                ""
                if len(raw) <= RAW_OUTPUT_LOG_LIMIT
                else f" (truncated, {len(raw)} chars)"
            )
            logger.debug("Full unparsable output for '%s': %r", output_var.name, raw)
            return env.with_error(
                output_var.name,
                f"invalid JSON ({exc}); raw output: {preview!r}{suffix}",
                type(exc).__name__,
            )
        if constraint_model is not None:
            violation = self._schema_violation(constraint_model, value)
            if violation is not None:
                return env.with_error(
                    output_var.name,
                    f"output breaks its schema bounds: {violation}",
                    "ValidationError",
                )
        return env.with_variable(output_var.name, value)

    def _user_content(
        self, template: jinja2.Template, env: VariableEnvironment
    ) -> Union[str, List[Dict[str, str]]]:
        """The user message: the rendered prompt, after one image per image input.

        Without a ``chat_template`` override, images go in as structured content
        so the model's own chat template places its image tokens; with one, the
        override's image token is written in front of the prompt.
        """
        text = template.render(**env.to_dict())
        images = env.get_images()
        if not images:
            return text
        if not self.chat_template:
            return [{"type": "image"}] * len(images) + [{"type": "text", "text": text}]
        return self._get_image_token() * len(images) + "\n" + text

    def _generate(
        self,
        envs: List[VariableEnvironment],
        prompts: List[str],
        output_var: LLMOutputVar,
        sampling_params: dict,
        constraint_model: type[BaseModel] | None,
        image_data: Optional[List[Any]] = None,
    ) -> List[VariableEnvironment]:
        """Generate for ``prompts``; a failed call fails each of its rows."""
        try:
            outputs = self.llm.generate(
                prompt=prompts, sampling_params=sampling_params, image_data=image_data
            )
            if not isinstance(outputs, list) or len(outputs) != len(prompts):
                got = len(outputs) if isinstance(outputs, list) else "non-list"
                raise RuntimeError(f"{len(prompts)} prompts but {got} outputs")
        except Exception as exc:  # the engine raises anything; never BaseException
            logger.error(f"Generation failed for '{output_var.name}': {exc}")
            return [
                env.with_error(output_var.name, str(exc), type(exc).__name__)
                for env in envs
            ]
        self._accumulate_tokens(outputs)
        return [
            self._with_generation(
                env, output_var, (out.get("text") or "").strip(), constraint_model
            )
            for env, out in zip(envs, outputs)
        ]

    @override
    def batch_process_sample(
        self, batch: List[VariableEnvironment], output_var: LLMOutputVar
    ) -> List[VariableEnvironment]:
        """Generate ``output_var`` for every row of ``batch``.

        Every row goes to the engine in one call; ``image_data`` is only
        passed when a row has images, with None for text-only rows. A row
        whose prompt cannot be
        rendered, whose call fails, whose JSON does not parse, or whose JSON
        breaks the declared ``min``/``max`` bounds comes back with a row error.

        Raises:
            ValueError: If output_type is JSON but no output_schema is defined.
        """
        sampling_params = self.sampling_params.copy()
        constraint_model = None
        if output_var.output_type == "JSON":
            json_schema = output_var.get_output_schema()
            if json_schema is None:
                raise ValueError(
                    f"Output variable {output_var.name} has output_type=JSON but no output_schema defined."
                )
            sampling_params["json_schema"] = json.dumps(json_schema.model_json_schema())
            if output_var.has_schema_constraints():
                constraint_model = json_schema

        template = templating.compile(output_var.prompt)
        results: List[Optional[VariableEnvironment]] = [None] * len(batch)
        prompts: dict[int, str] = {}
        for i, env in enumerate(batch):
            try:
                content = self._user_content(template, env)
            except jinja2.TemplateError as exc:
                results[i] = env.with_error(
                    output_var.name, f"prompt: {exc}", type(exc).__name__
                )
                continue
            prompts[i] = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                **self.chat_template_kwargs,
            )

        indices = list(prompts)
        if not indices:
            return cast(List[VariableEnvironment], results)
        image_data = None
        if any(batch[i].has_images() for i in indices):
            # Aligned with the prompts: None for a text-only row, an image, or
            # the list of a row's images.
            image_data = [
                (imgs[0] if len(imgs) == 1 else imgs) if imgs else None
                for imgs in (batch[i].get_images() for i in indices)
            ]
        generated = self._generate(
            [batch[i] for i in indices],
            [prompts[i] for i in indices],
            output_var,
            sampling_params,
            constraint_model,
            image_data,
        )
        for i, env in zip(indices, generated):
            results[i] = env

        return cast(List[VariableEnvironment], results)

    def shutdown(self) -> None:
        """Shutdown the LLM engine."""
        if self.llm is None:
            return

        try:
            self.llm.shutdown()
        except Exception as e:
            logger.warning(f"Error shutting down LLM: {e}")
