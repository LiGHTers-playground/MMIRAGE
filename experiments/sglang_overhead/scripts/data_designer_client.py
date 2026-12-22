"""NeMo Data Designer client for the endpoint-matched overhead benchmark.

Sends each row's ``prompt_text`` as the single user message through Data
Designer's chat-completions path. The server applies the model's chat template,
with ``enable_thinking=False`` like the workload, which yields the same token sequence the raw client sends as ``prompt``
(checked with ``--check-prompts``). Output tokens are counted with the same
tokenizer as the raw client.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import data_designer.config as dd
import pandas as pd
from data_designer.interface import DataDesigner
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tokenizer-revision", default=None)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--check-prompts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    rows = [
        json.loads(line)
        for line in Path(args.prompts_jsonl).read_text().splitlines()
        if line
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, revision=args.tokenizer_revision
    )
    if args.check_prompts:
        rendered = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt_text"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in rows
        ]
        mismatches = sum(a != r["prompt"] for a, r in zip(rendered, rows))
        print(
            json.dumps(
                {"prompt_check_rows": len(rows), "prompt_mismatches": mismatches}
            )
        )

    seed = pd.DataFrame(
        {
            "source_index": [r["source_index"] for r in rows],
            "prompt_text": [r["prompt_text"] for r in rows],
        }
    )
    provider = dd.ModelProvider(
        name="local-sglang", endpoint=args.base_url.rstrip("/") + "/v1", api_key="none"
    )
    model = dd.ModelConfig(
        alias="qwen",
        model=args.model,
        provider="local-sglang",
        skip_health_check=True,
        inference_parameters=dd.ChatCompletionInferenceParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_parallel_requests=args.concurrency,
            # Same template switch the workload's prompts were rendered with.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),
    )
    builder = dd.DataDesignerConfigBuilder(model_configs=[model])
    builder.with_seed_dataset(dd.DataFrameSeedSource(df=seed))
    builder.add_column(
        dd.LLMTextColumnConfig(
            name="output_text", prompt="{{ prompt_text }}", model_alias="qwen"
        )
    )

    designer = DataDesigner(artifact_path=args.artifact_dir, model_providers=[provider])
    gen_started = time.monotonic()
    result = designer.create(builder, num_records=len(rows), dataset_name="s1k")
    gen_wall = time.monotonic() - gen_started
    out = result.load_dataset()

    texts = {
        int(i): (t if isinstance(t, str) else "")
        for i, t in zip(out["source_index"], out["output_text"])
    }
    total_tokens = 0
    with open(args.output_jsonl, "w", encoding="utf-8") as handle:
        for r in rows:
            text = texts.get(int(r["source_index"]), "")
            n = len(tokenizer.encode(text))
            total_tokens += n
            handle.write(
                json.dumps(
                    {
                        "source_index": r["source_index"],
                        "status": "success" if text else "failed",
                        "output_text": text,
                        "output_tokens": n,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    success = sum(1 for t in texts.values() if t)
    wall = time.monotonic() - started
    Path(args.summary_json).write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "path": "data_designer",
                "rows": len(rows),
                "success_count": success,
                "total_output_tokens": total_tokens,
                "generation_wall_seconds": round(gen_wall, 6),
                "client_wall_seconds": round(wall, 6),
                "rows_per_second": round(len(rows) / wall, 6),
                "output_tokens_per_second_per_gpu": round(
                    total_tokens / (wall * args.gpu_count), 6
                ),
                "gpu_count": args.gpu_count,
                "concurrency": args.concurrency,
                "generation_settings": {
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
