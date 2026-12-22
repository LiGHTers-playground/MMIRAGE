#!/bin/bash
# Start one SGLang and one vLLM server with Qwen3-VL and run vlm_diag.py against them.
# Run from the repository root after the publication environments are installed;
# set HF_HOME to the cache that holds the pinned model revisions.
set -euo pipefail
L=experiments/publication/checks/logs; mkdir -p "$L"
CUDA_VISIBLE_DEVICES=0 .venv/bin/sglang serve --model-path Qwen/Qwen3-VL-4B-Instruct --port 30010 --trust-remote-code --disable-custom-all-reduce > "$L/sglang.log" 2>&1 &
SG=$!
CUDA_VISIBLE_DEVICES=1 SETUPTOOLS_USE_DISTUTILS=local .venv-datatrove/bin/vllm serve Qwen/Qwen3-VL-4B-Instruct --port 30011 --max-model-len 8192 --trust-remote-code --disable-log-stats > "$L/vllm.log" 2>&1 &
VL=$!
trap 'kill $SG $VL 2>/dev/null || true' EXIT
for p in 30010 30011; do for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$p/v1/models" >/dev/null && break; sleep 5; done; done
RES=${RES:-results_a100} OUT=experiments/publication/checks/vlm_diag.json .venv/bin/python experiments/publication/checks/vlm_diag.py
