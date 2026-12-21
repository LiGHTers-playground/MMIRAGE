# Experiment environments

The competitors' dependencies conflict with each other and with SGLang, so each runs in its own
uv environment. `REPRODUCE.md` gives the commands to create them.

| Environment | Used by | Pinned by |
|---|---|---|
| `.venv` (`uv pip install -e ".[gpu,experiments]"`) | MMIRAGE, Direct SGLang, workload preparation, orchestration, analysis | `pyproject.toml` (SGLang 0.5.10) |
| `.venv-datatrove` | DataTrove | `environment/datatrove_uv_lock.txt` |
| `.venv-nemo_curator` | NeMo Curator | `environment/nemo_curator_uv_lock.txt` |
| `.venv-ray_data_llm` | Ray Data LLM (Setup 3) | `environment/ray_data_llm_uv_lock.txt` |
| `.venv-data_designer` | NeMo Data Designer client (Setup 1, A100) | `data-designer==1.2.0` and `transformers` |

The lockfiles pin every package as resolved on 2026-08-18 (`uv pip compile --exclude-newer
2026-08-18`); `<env>_uv_requirements.txt` lists the direct dependencies. All three vLLM
environments use `vllm==0.23.0` with torch 2.11.0. `raw_sglang_uv_requirements.txt` documents
the Direct SGLang dependencies, which the main environment already provides.

The drivers look for `.venv-<name>/bin/python` at the repository root, or for the interpreter
given in `MMIRAGE_DATATROVE_PYTHON`, `MMIRAGE_NEMO_CURATOR_PYTHON`, `MMIRAGE_RAY_DATA_LLM_PYTHON`.
Python 3.12 environments that import vLLM need `SETUPTOOLS_USE_DISTUTILS=local`; the drivers set
it.

The paper's runs used Python 3.12.12, SGLang 0.5.10 and PyTorch 2.9.1+cu128 in the main
environment. The H100 driver records the GPU model, UUID, memory and driver version in the
publication manifest, resolves the exact model revisions before any timed run, then sets
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The A100 driver checks that the upstream model
revision still equals the H100 one and downloads that snapshot before going offline.
