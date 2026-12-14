# Experiment environments

The publication suite uses separate Python environments because the native competitor dependency sets are not mutually compatible.

| Environment | Purpose |
|---|---|
| main MMIRAGE environment (`uv pip install -e ".[gpu]" matplotlib`) | MMIRAGE, SGLang, workload preparation, orchestration, plots |
| `.venv-datatrove` | DataTrove runner |
| `.venv-nemo_curator` | NeMo Curator runner |
| `.venv-distilabel` | Distilabel recovery runner |
| `.venv-ray_data_llm` | Ray Data LLM recovery runner |

The publication drivers use the following overrides when non-default interpreter locations are required:

```text
MMIRAGE_DATATROVE_PYTHON
MMIRAGE_NEMO_CURATOR_PYTHON
MMIRAGE_DISTILABEL_PYTHON
MMIRAGE_RAY_DATA_LLM_PYTHON
```

Competitor requirements are in `publication/environment/`: `<env>_uv_requirements.txt` lists the direct dependencies, and `<env>_uv_lock.txt` pins every package as resolved on 2026-08-18, the date the suite was defined (`uv pip compile --exclude-newer 2026-08-18`). All four competitor environments use the same `vllm==0.23.0` (torch 2.11.0). The driver does not install them; create each one with:

```bash
uv venv -p 3.12 .venv-<env> && uv pip install -p .venv-<env>/bin/python -r experiments/publication/environment/<env>_uv_lock.txt
```

Python 3.12 competitor environments that import vLLM require `SETUPTOOLS_USE_DISTUTILS=local`; the publication drivers set this before preflight and execution.

The H100 driver records GPU model, UUID, memory and driver version in the publication manifest. It resolves and caches exact Hugging Face model commit SHAs before entering timed regions, then sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The A100 driver verifies the H100 model revision and downloads the exact same snapshot before switching offline.
