# Experiment environments

The competitors' dependencies conflict with each other and with SGLang, so each runs in its own
uv environment. `REPRODUCE.md` gives the commands to create them.

| Environment | Used by | Pinned by | Main versions |
|---|---|---|---|
| `.venv` | MMIRAGE, Direct SGLang, workload preparation, orchestration, analysis, the SGLang server of `checks/vlm_diag.sh` | `environment/main_uv_lock.txt` (see below) | SGLang 0.5.10, torch 2.9.1, transformers 5.3.0 |
| `.venv-datatrove` | DataTrove, the vLLM server of `checks/vlm_diag.sh` | `environment/datatrove_uv_lock.txt` | DataTrove 0.9.0, vLLM 0.23.0, torch 2.11.0, transformers 4.57.6 |
| `.venv-nemo_curator` | NeMo Curator | `environment/nemo_curator_uv_lock.txt` | NeMo Curator 1.3.0, vLLM 0.23.0, torch 2.11.0, transformers 5.15.0, Ray 2.57.0 |
| `.venv-ray_data_llm` | Ray Data LLM (Setup 3) | `environment/ray_data_llm_uv_lock.txt` | Ray 2.57.0, vLLM 0.23.0, torch 2.11.0, transformers 4.57.6 |
| `.venv-data_designer` | NeMo Data Designer client (Setup 1, A100) | `data-designer==1.2.0`; `transformers` unpinned | Data Designer 1.2.0 |

The three competitor lockfiles pin every package as resolved on 2026-08-18, when the suite was
defined. `<env>_uv_requirements.txt` lists the direct dependencies of each. All three use vLLM 0.23.0,
the newest version that every competitor accepts. The NeMo Curator requirements also list
`data-designer==0.5.5`. That version is not the one of the Setup 1 client comparison, which runs
Data Designer 1.2.0 from its own environment. The Data Designer client uses `transformers` to
count output tokens and, with `--check-prompts`, to check the rendered prompts.
`raw_sglang_uv_requirements.txt` documents the
Direct SGLang dependencies, which the main environment already provides.

`pyproject.toml` pins most of MMIRAGE's direct dependencies, and its `gpu` extra pins SGLang
0.5.10 and five packages around it, but their own dependencies (PyTorch among them) would resolve
at install time. `environment/main_uv_lock.txt` pins all of them. It is not a record of the
environment the paper's runs used: it was resolved afterwards, for Python 3.12 on Linux x86_64,
from the packages available on 2026-12-14, around when those environments were installed, and
with PyTorch constrained to the version the runs recorded (`environment/main_constraints.txt`).
The lockfile's header gives the command. The runs recorded Python 3.12.12, SGLang 0.5.10,
PyTorch 2.9.1 and transformers 5.3.0, and the lockfile has the same versions of these. Packages
that the runs did not record may differ.

The drivers look for `.venv-<name>/bin/python` at the repository root, or for the interpreter
given in `MMIRAGE_DATATROVE_PYTHON`, `MMIRAGE_NEMO_CURATOR_PYTHON`, `MMIRAGE_RAY_DATA_LLM_PYTHON`.
Python 3.12 environments that import vLLM need `SETUPTOOLS_USE_DISTUTILS=local`, which the
drivers set.

The H100 driver records the GPU model, UUID, memory and driver version in the publication
manifest, resolves the exact model revisions before any timed run, then sets `HF_HUB_OFFLINE=1`
and `TRANSFORMERS_OFFLINE=1`. The A100 driver checks that the upstream model revision still
equals the H100 one and downloads that snapshot before going offline.
