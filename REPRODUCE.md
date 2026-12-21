# Reproducing the paper's experiments

This repository holds the MMIRAGE library (`src/mmirage/`), the benchmark harness used for the
paper (`experiments/`), and, in the review archive, the measurements the paper's numbers come
from. There are two levels of reproduction:

1. **Recompute the paper's numbers and figures from the stored measurements.** No GPU needed;
   takes seconds. See [Regenerate the results](#regenerate-the-results-without-gpus).
2. **Rerun the experiments.** Needs a node with four H100 80GB GPUs and, for the accelerator
   comparison, a node with four A100 80GB GPUs.

`experiments/publication/PROTOCOL.md` describes what each experiment measures and how;
`experiments/publication/ENVIRONMENTS.md` describes the Python environments.

## What was measured

| Paper | Directory | What runs |
|---|---|---|
| Setup 1: endpoint overhead | `experiments/sglang_overhead/` | raw SGLang client vs MMIRAGE (and NeMo Data Designer on A100) against a fresh SGLang server, 1 GPU, 250/500/1,000 s1K-1.1 prompts |
| Setup 2: scaling | `experiments/scaling/` | UltraChat rewriting with MMIRAGE, Direct SGLang, DataTrove, NeMo Curator on 1, 2, 4 GPUs |
| Setup 3: recovery | `experiments/recovery/` | 4,000 UltraChat rows in 16 shards; kill 1 or 4 shards, retry the incomplete ones |
| Setup 4: other tasks | `experiments/text_shortening/`, `experiments/vlm_enrichment/` | CNN/DailyMail summaries (9,471 rows) and MedTrinity VLM reformatting (200 rows) on 4 GPUs |

Shared code is in `experiments/_shared/` (GPU energy meter, statistics, the competitor runners)
and `experiments/publication/` (drivers, orchestration, analysis, output checks, lockfiles).

**Code revision.** The library code (`src/`) is byte-identical to the commit the paper's runs
used. Later commits only added the analysis script, the output checks, the Data Designer client,
the `--rotate-order` and `--stages` options, and documentation and packaging fixes. The commit of
each run is recorded in `experiments/scaling/workload/publication_manifest.json` (anonymized in
the archive).

## Prerequisites

- Linux with NVIDIA drivers (the runs used driver 580.196.11) and `nvidia-smi`.
- Exactly four GPUs per node: the drivers check the count and that all are H100 (or A100).
- [uv](https://docs.astral.sh/uv/) and Python 3.12.
- A Hugging Face token in `HF_TOKEN`, with the terms of the gated
  [`UCSC-VLAA/MedTrinity-25M`](https://huggingface.co/datasets/UCSC-VLAA/MedTrinity-25M) dataset
  accepted on the Hub. All datasets and models are downloaded at pinned revisions.
- Disk space for two 4B-parameter model snapshots and the datasets. The drivers put the Hugging Face cache and the
  recovery state under `MMIRAGE_RECOVERY_ROOT` (default `/workspace/mmirage-recovery`); set it to
  a writable directory.

The archive contains no dataset rows, images, captions, or generated records, except short
excerpts of UltraChat and CNN/DailyMail outputs in the output-audit file.

## Environments

From the repository root:

```bash
# Main environment: MMIRAGE, SGLang, workload preparation, orchestration, analysis.
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[gpu,experiments]"

# One environment per competitor (vLLM 0.23.0 in each), pinned by lockfile.
for env in datatrove nemo_curator ray_data_llm; do
  uv venv -p 3.12 .venv-$env
  uv pip install -p .venv-$env/bin/python -r experiments/publication/environment/${env}_uv_lock.txt
done

# Only for the Data Designer client run (Setup 1, A100).
uv venv -p 3.12 .venv-data_designer
uv pip install -p .venv-data_designer/bin/python data-designer==1.2.0 transformers
```

The drivers find the competitor environments at `.venv-<name>/bin/python`, or at the paths in
`MMIRAGE_DATATROVE_PYTHON`, `MMIRAGE_NEMO_CURATOR_PYTHON`, `MMIRAGE_RAY_DATA_LLM_PYTHON`.
Run the drivers with the main environment activated.

## Run the experiments

**Work in a fresh copy of the archive.** The drivers delete the result directories they are
about to write, including the shipped measurements.

### Four H100 GPUs

```bash
export HF_TOKEN=...                       # or put it in ~/keys/hf_key.txt
export MMIRAGE_RECOVERY_ROOT=$PWD/../recovery-root
bash experiments/publication/run_h100.sh --dry-run   # prints every command, runs nothing
bash experiments/publication/run_h100.sh
```

The driver runs, in order: preflight checks; workload preparation for every setup; model
download at the pinned revisions, after which it switches Hugging Face to offline mode;
the publication manifest (code commit, workload hashes, revisions, GPU inventory); then
scaling, recovery, text shortening, VLM, and the endpoint benchmark at 1,000, 250 and
500 prompts. Each stage runs on its own; nothing overlaps on the GPUs.

### Four A100 GPUs

Copy the H100 checkout's `experiments/*/workload*/` directories to the A100 node without
modifying them (the driver checks their hashes against the H100 manifest, and that the code
commit matches), then:

```bash
bash experiments/publication/run_a100.sh --dry-run
bash experiments/publication/run_a100.sh                    # all stages
bash experiments/publication/run_a100.sh --stages text,vlm  # a subset
```

Stages: `scaling` (1, 2, 4 GPUs), `text`, `vlm`, `overhead` (1,000, 250, 500 prompts). There
is no recovery stage on A100. `PUBLICATION_RESUME=1` keeps existing results of a stage.

### Data Designer client run (Setup 1, A100)

Not part of the drivers. After the A100 `overhead` stage (which prepares nothing new: it reads
`experiments/sglang_overhead/workload/`):

```bash
B=experiments/sglang_overhead
REV=$(python -c 'import json; print(json.load(open("experiments/scaling/workload/model_revisions.json"))["Qwen/Qwen3-4B"])')
python $B/scripts/run.py --workload-dir $B/workload \
  --output-dir $B/results/a100_data_designer \
  --frameworks raw_sglang,mmirage_sglang,data_designer --rotate-order \
  --repetitions 3 --gpu-index 0 --concurrency 64 --max-tokens 1024 --temperature 0.0 \
  --model-revision "$REV" --data-designer-python .venv-data_designer/bin/python
```

`--rotate-order` shifts the order of the three clients by one position per repetition. To check
that Data Designer's prompts render identically to the workload's, run
`$B/scripts/data_designer_client.py --check-prompts` (see its `--help`); on CPU,
`apply_chat_template` reproduces all 1,000 workload prompts exactly.

### Endpoint benchmark alone

```bash
B=experiments/sglang_overhead
python $B/scripts/prepare_workload.py --output-dir $B/workload --num-rows 1000
python $B/scripts/run.py --workload-dir $B/workload --output-dir $B/results/h100 \
  --frameworks raw_sglang,mmirage_sglang --repetitions 3 --gpu-index 0 \
  --concurrency 64 --max-tokens 1024 --temperature 0.0
```

The 1,000-prompt workload is committed in `$B/workload/` (s1K-1.1 is MIT-licensed);
regenerating it reproduces the hashes in the publication manifest
(`prompts.jsonl` `25e645422447aa57…`, `warmup_prompts.jsonl` `7b031ad9f0fa9192…`).

## Outputs

| Setup | Results |
|---|---|
| 1 | `experiments/sglang_overhead/results/{h100,a100}{,_n250,_n500}/` and `a100_data_designer/`: `raw_results.csv` (one row per client and repetition), `summary.json`, per-repetition energy |
| 2 | `experiments/scaling/results/{h100,a100}/<framework>/`: `summary.json`, `summary.csv`, `runs/gpu_<N>/rep_<k>/` with run manifests and `gpu_energy.json` |
| 3 | `$MMIRAGE_RECOVERY_ROOT/{runs,native_competitors,results}/`, copied to `experiments/recovery/results/`; per-phase energy in `runs/<condition>/rep_<k>/energy/{initial,retry_1}/` |
| 4 | `experiments/{text_shortening,vlm_enrichment}/results{,_a100}/` |

Every timed run writes `gpu_energy.json`: the NVML energy-counter difference per GPU, the sum
over the allocated GPUs, and the integral of a 0.5 s power trace as a cross-check.

The output checks in `experiments/publication/checks/` (`out_audit.py`, `agreement.py`,
`vlm_diag.sh`) read the generated records, which only exist after a rerun; their results from the
paper's runs are the `.json` files next to them.

## Regenerate the results without GPUs

The archive ships the measurements: run summaries, per-run energy files, workload metadata, and
the recovery evidence under `experiments/recovery/publication_root/`. From the archive root:

```bash
uv run --no-project --with matplotlib --with pyyaml python experiments/publication/analyze.py \
  --recovery-root experiments/recovery/publication_root \
  --json /tmp/results.json --macros /tmp/results_macros.tex --figures /tmp/figures
diff /tmp/results_macros.tex experiments/publication/results/results_macros.tex && echo identical
```

`results_macros.tex` holds the measured values the paper prints through LaTeX macros (the paper
inputs this file directly); `figures/` holds Figures 2 and 3. The command above reproduces the
shipped files exactly.

## Limitations of the artifact

- The drivers assume one node with exactly four GPUs of one type, run as a single user; there is
  no Slurm submission script for the benchmarks.
- Rerunning gives close but not identical numbers: timing depends on the host, and greedy
  decoding is not bit-identical across batch compositions (see the output audit).
- The A100 run checks that the H100 workloads and code commit are unchanged; to run only the
  A100 suite, run the H100 driver's preparation first or adapt the manifest check.
- The output audit covers the first timed repetition of each four-GPU run; the other repetitions
  are checked only for complete row counts.
