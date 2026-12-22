# Reproducing the paper's experiments

This repository holds the MMIRAGE library (`src/mmirage/`), the benchmark harness used for the
paper (`experiments/`), and, in the review archive, the measurements the paper's numbers come
from. You can reproduce at two levels:

1. **Recompute the paper's numbers and figures from the stored measurements.** No GPU needed;
   it takes seconds. See [Recompute the numbers](#recompute-the-numbers-without-gpus).
2. **Rerun the experiments.** You need a node with four H100 80GB GPUs and, for the accelerator
   comparison, a node with four A100 80GB GPUs. See [Rerun the experiments](#rerun-the-experiments).

`experiments/publication/PROTOCOL.md` describes what each experiment measures and how;
`experiments/publication/ENVIRONMENTS.md` describes the Python environments.

## What was measured

| Paper | Directory | What runs |
|---|---|---|
| Setup 1: endpoint overhead (RQ1) | `experiments/sglang_overhead/` | raw SGLang client vs MMIRAGE (and NeMo Data Designer on A100) against a fresh SGLang server, 1 GPU, 250/500/1,000 s1K-1.1 prompts |
| Setup 2: scaling (RQ1) | `experiments/scaling/` | UltraChat rewriting with MMIRAGE, Direct SGLang, DataTrove, NeMo Curator on 1, 2, 4 GPUs |
| Setup 3: recovery (RQ2) | `experiments/recovery/` | 4,000 UltraChat rows in 16 shards; kill 1 or 4 shards, retry the incomplete ones |
| Setup 4: other tasks and accelerators (RQ3) | `experiments/text_shortening/`, `experiments/vlm_enrichment/` | CNN/DailyMail summaries (9,471 rows) and MedTrinity VLM reformatting (200 rows) on 4 H100 and 4 A100 |

Shared code is in `experiments/_shared/` (GPU energy meter, statistics, the competitor runners)
and `experiments/publication/` (drivers, orchestration, analysis, output checks, lockfiles).

**Code revision.** The library code (`src/`) is byte-identical to the commit the paper's runs
used. Later commits only added the analysis script, the output checks, the Data Designer client,
the `--rotate-order` and `--stages` options, and documentation and packaging fixes. The commit of
each run is recorded in `experiments/scaling/workload/publication_manifest.json` (anonymized in
the archive).

**Data in the archive.** The archive contains no UltraChat, CNN/DailyMail or MedTrinity rows,
images, captions or generated records, except short excerpts of UltraChat and CNN/DailyMail
outputs in `experiments/publication/checks/out_audit.json`. It does contain the 1,000 rendered
s1K-1.1 prompts of Setup 1 (`experiments/sglang_overhead/workload/`; s1K-1.1 is MIT-licensed).

## Recompute the numbers without GPUs

You need [uv](https://docs.astral.sh/uv/). From the directory that holds the archive:

```bash
unzip supplementary_code.zip
cd mmirage
uv run --no-project --with matplotlib --with pyyaml python experiments/publication/analyze.py \
  --recovery-root experiments/recovery/publication_root \
  --json /tmp/results.json --macros /tmp/results_macros.tex --figures /tmp/figures
diff /tmp/results_macros.tex experiments/publication/results/results_macros.tex && echo identical
```

The last line prints `identical`. `results_macros.tex` holds every measured value the paper
prints (the paper's LaTeX reads this file directly); `/tmp/figures/` holds Figures 2 and 3.
The inputs are the run summaries, per-run energy files and workload metadata under
`experiments/*/results*/`, and the recovery evidence under
`experiments/recovery/publication_root/`.

## Rerun the experiments

### 1. Check the prerequisites

- Linux with NVIDIA drivers and `nvidia-smi` (the paper's runs used driver 580.196.11).
- Exactly four GPUs on the node, all H100 (or, for step 5, all A100). The drivers stop if the
  count or the model differs.
- [uv](https://docs.astral.sh/uv/) and Python 3.12.
- `git`, `rsync`, `curl`, `unzip` and `diff`. The H100 driver calls `git` even though the archive
  has no git history.
- A Hugging Face token whose account has accepted the terms of the gated
  [`UCSC-VLAA/MedTrinity-25M`](https://huggingface.co/datasets/UCSC-VLAA/MedTrinity-25M) dataset.
- Disk space for two 4B-parameter models, the datasets and the recovery state.

### 2. Make a working copy

The drivers delete the result directories they are about to write, including the shipped
measurements, so work in a copy:

```bash
unzip supplementary_code.zip
cp -r mmirage mmirage-rerun
cd mmirage-rerun
```

All later commands run from `mmirage-rerun/`. The untouched `mmirage/` keeps the paper's
measurements and manifest, which [Dataset and model revisions](#dataset-and-model-revisions)
compares against.

### 3. Create the environments

```bash
# Main environment: MMIRAGE, SGLang, workload preparation, orchestration, analysis.
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[gpu,experiments]"

# One environment per competitor (vLLM 0.23.0 in each), pinned by lockfile.
for env in datatrove nemo_curator ray_data_llm; do
  uv venv -p 3.12 .venv-$env
  uv pip install -p .venv-$env/bin/python -r experiments/publication/environment/${env}_uv_lock.txt
done
```

Keep the main environment activated (`source .venv/bin/activate`) for every later command. The
drivers find the competitor environments at `.venv-<name>/bin/python`; to put them elsewhere, set
`MMIRAGE_DATATROVE_PYTHON`, `MMIRAGE_NEMO_CURATOR_PYTHON` and `MMIRAGE_RAY_DATA_LLM_PYTHON` to
their interpreters.

### 4. Run the H100 suite

```bash
export HF_TOKEN=hf_...                          # or put the token in ~/keys/hf_key.txt
export MMIRAGE_RECOVERY_ROOT=$PWD/../recovery-root
mkdir -p "$MMIRAGE_RECOVERY_ROOT"
bash experiments/publication/run_h100.sh --dry-run
bash experiments/publication/run_h100.sh
```

The dry run first runs the same checks as the real run (token, environments, four H100 GPUs), so
run it on the GPU node. It then prints the commands of the scaling, recovery, text and VLM stages
and a one-line summary of the endpoint stage, and changes no workload or result.

The real run executes, in order: those checks; workload preparation for every setup; model
download, after which it switches Hugging Face to offline mode; the publication manifest (code
commit, workload hashes, dataset and model revisions, GPU inventory); then scaling, recovery, text
shortening, VLM, and the endpoint benchmark at 1,000, 250 and 500 prompts. Stages run one after
the other; nothing overlaps on the GPUs. The Hugging Face cache and the recovery state go under
`$MMIRAGE_RECOVERY_ROOT`. The run ends with `=== H100 publication suite complete ===`.

### 5. Run the A100 suite

The A100 run reuses the H100 workloads and refuses to start if their hashes differ from the H100
manifest. Before any timed run, it also stops if the current Hub revision of either model differs
from the one the H100 run recorded (this check runs in the real run, not in the dry run). It also
compares the git commit, but a copy of the
archive has no git history, so both nodes report `no-git` and that check passes whatever the
code; making sure both nodes run the same code is up to you. On the A100 node:

1. Make a working copy of the same archive as in step 2, and create the main, `datatrove` and
   `nemo_curator` environments as in step 3.
2. Copy the workloads that the H100 run wrote, without modifying them. Replace `h100-node` and
   the path with yours:

   ```bash
   for d in scaling sglang_overhead text_shortening vlm_enrichment; do
     rsync -a --include='workload*/***' --exclude='*' \
       "h100-node:/path/to/mmirage-rerun/experiments/$d/" "experiments/$d/"
   done
   ```

3. Run:

   ```bash
   export HF_TOKEN=hf_...
   bash experiments/publication/run_a100.sh --dry-run
   bash experiments/publication/run_a100.sh
   ```

The run executes the stages `scaling` (1, 2, 4 GPUs), `text`, `vlm` and `overhead` (1,000, 250
and 500 prompts); there is no recovery stage on A100. It ends with
`=== A100 publication suite complete ===`. The Hugging Face cache goes to `$HF_HOME` (default
`~/.cache/huggingface`).

To run only some stages, use instead, for example:

```bash
bash experiments/publication/run_a100.sh --stages text,vlm
```

If a run stops halfway, rerun it with `PUBLICATION_RESUME=1` set: the driver then keeps the result
directories, skips the stage units recorded as completed in
`experiments/publication/status.json`, restarts the unit that failed, and runs the endpoint
stage again in full. Both drivers support it. A resumed H100 run prepares the workloads and
downloads the models again from the Hub, then rewrites the manifest. Save the interrupted run's
manifest first and compare after the resumed run:

```bash
cp experiments/scaling/workload/publication_manifest.json ../interrupted_manifest.json
PUBLICATION_RESUME=1 bash experiments/publication/run_h100.sh
diff ../interrupted_manifest.json experiments/scaling/workload/publication_manifest.json
```

If a workload hash or a revision differs, the results mix two inputs: start over without
`PUBLICATION_RESUME`.

### 6. Run the Data Designer client comparison (Setup 1, A100)

The drivers do not run this. Run it on the A100 node after step 5 (it uses the 1,000-prompt
workload that the H100 run prepared and step 5 copied):

```bash
uv venv -p 3.12 .venv-data_designer
uv pip install -p .venv-data_designer/bin/python data-designer==1.2.0 transformers

B=experiments/sglang_overhead
REV=$(python -c 'import json; print(json.load(open("experiments/scaling/workload/publication_manifest.json"))["models"]["Qwen/Qwen3-4B"])')
MODEL=$(python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-4B', revision='$REV'))")
python $B/scripts/run.py --workload-dir $B/workload \
  --output-dir $B/results/a100_data_designer \
  --frameworks raw_sglang,mmirage_sglang,data_designer --rotate-order \
  --repetitions 3 --gpu-index 0 --concurrency 64 --max-tokens 1024 --temperature 0.0 \
  --model-path "$MODEL" --model-revision "$REV" --data-designer-python .venv-data_designer/bin/python
```

`MODEL` is the local copy of the model revision that the H100 run recorded (the paper's, unless
the Hub moved; see [Dataset and model revisions](#dataset-and-model-revisions)); `--model-path`
makes the server, the clients and the tokenizer all load it. `--rotate-order` shifts the order
of the three clients by one position per repetition.

Data Designer sends each question as a chat message and lets the server apply the chat template.
To check that this gives the same prompts as the workload, run on any machine (no GPU needed):

```bash
.venv-data_designer/bin/python - "$REV" <<'PY'
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", revision=sys.argv[1])
rows = [json.loads(l) for l in open("experiments/sglang_overhead/workload/prompts.jsonl")]
bad = sum(tok.apply_chat_template([{"role": "user", "content": r["prompt_text"]}], tokenize=False,
          add_generation_prompt=True, enable_thinking=False) != r["prompt"] for r in rows)
print(f"{len(rows)} prompts, {bad} mismatches")
PY
```

On the paper's workload it prints `1000 prompts, 0 mismatches`.

### 7. Bring the results together and recompute the numbers

Copy the A100 results to the H100 node, next to the H100 results (the names do not collide):

```bash
# On the H100 node, in mmirage-rerun/. Replace a100-node and the path with yours.
A=a100-node:/path/to/mmirage-rerun/experiments
rsync -a $A/scaling/results/a100/ experiments/scaling/results/a100/
rsync -a $A/text_shortening/results_a100/ experiments/text_shortening/results_a100/
rsync -a $A/vlm_enrichment/results_a100/ experiments/vlm_enrichment/results_a100/
rsync -a --include='a100*/***' --exclude='*' $A/sglang_overhead/results/ experiments/sglang_overhead/results/
```

Then run the output checks. They read the generated records and write their results to
`experiments/publication/checks/*.json`, replacing the paper's (the untouched `mmirage/` keeps
those):

```bash
OUT=experiments/publication/checks/out_audit.json \
  python experiments/publication/checks/out_audit.py   # completeness, empty rows, cap hits
python experiments/publication/checks/agreement.py     # identical rows between paths
HF_HOME="$MMIRAGE_RECOVERY_ROOT/hf" HF_HUB_OFFLINE=1 \
  bash experiments/publication/checks/vlm_diag.sh      # needs two free GPUs; RES=results checks H100 instead of A100
```

`vlm_diag.sh` loads `Qwen/Qwen3-VL-4B-Instruct` offline from the Hugging Face cache that the H100
run filled with the recorded revision.
`analyze.py` reads `checks/vlm_diag.json` for four of the paper's numbers; if you skip
`vlm_diag.sh`, those four stay the paper's.

Finally, recompute the numbers and figures from your measurements:

```bash
mkdir -p rerun
python experiments/publication/analyze.py --recovery-root "$MMIRAGE_RECOVERY_ROOT" \
  --json rerun/results.json --macros rerun/results_macros.tex --figures rerun/figures
diff ../mmirage/experiments/publication/results/results_macros.tex rerun/results_macros.tex
```

The diff shows how your numbers differ from the paper's.

### Run only the endpoint benchmark

Setup 1 alone needs one GPU and only the main environment. Run it in your working copy
(step 2); it overwrites the files in `results/h100/`:

```bash
B=experiments/sglang_overhead
REV=$(python -c 'import json; print(json.load(open("experiments/scaling/workload/publication_manifest.json"))["models"]["Qwen/Qwen3-4B"])')
MODEL=$(python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-4B', revision='$REV'))")
python $B/scripts/run.py --workload-dir $B/workload --output-dir $B/results/h100 \
  --frameworks raw_sglang,mmirage_sglang --repetitions 3 --gpu-index 0 \
  --concurrency 64 --max-tokens 1024 --temperature 0.0 \
  --model-path "$MODEL" --model-revision "$REV"
```

As in step 6, `MODEL` pins the server, the clients and the tokenizer to the paper's model
revision.

The 1,000-prompt workload is committed in `$B/workload/`, so no preparation is needed. To
regenerate it, run
`python $B/scripts/prepare_workload.py --output-dir $B/workload --num-rows 1000 --dataset-revision 96c411f1fe4c49d20f0e2a1565f61e1a28b0b84d --model-revision "$REV"`;
the result has the hashes in the publication manifest (`prompts.jsonl` `25e645422447aa57…`,
`warmup_prompts.jsonl` `7b031ad9f0fa9192…`).

## Dataset and model revisions

The drivers download the revision that is current on the Hugging Face Hub when they run, then
record it in `experiments/scaling/workload/publication_manifest.json`. The paper's runs used:

| Repository | Revision |
|---|---|
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` |
| `cnn_dailymail` (3.0.0) | `96df5e686bee6baa90b8bee7c28b81fa3fa6223d` |
| `UCSC-VLAA/MedTrinity-25M` (`25M_demo`) | `89e5c684794e5c4cc1af9e8f1a7798af7c937dbf` |
| `simplescaling/s1K-1.1` | `96c411f1fe4c49d20f0e2a1565f61e1a28b0b84d` |

After the H100 run, compare the two manifests:

```bash
diff ../mmirage/experiments/scaling/workload/publication_manifest.json \
     experiments/scaling/workload/publication_manifest.json
```

The commit, GPU and commit-note fields always differ. If a hash or revision differs, a
repository has moved on the Hub, and the workloads or the model differ from the paper's.

## Outputs

| Setup | Results |
|---|---|
| 1 | `experiments/sglang_overhead/results/{h100,a100}{,_n250,_n500}/` and `a100_data_designer/`: `raw_results.csv` (one row per client and repetition), `summary.json`, per-repetition energy |
| 2 | `experiments/scaling/results/{h100,a100}/<framework>/`: `summary.json`, `summary.csv`, `runs/gpu_<N>/rep_<k>/` with run manifests and `gpu_energy.json` |
| 3 | `$MMIRAGE_RECOVERY_ROOT/{runs,native_competitors,results}/`, copied to `experiments/recovery/results/`; per-phase energy in `runs/<condition>/rep_<k>/energy/{initial,retry_1}/` |
| 4 | `experiments/{text_shortening,vlm_enrichment}/results{,_a100}/` |

Each metered window writes a `gpu_energy.json`: the NVML energy-counter difference per GPU, the
sum over the allocated GPUs, and the integral of a 0.5 s power trace as a cross-check. In
Setup 1 the files are under each client's `energy/` directory, in Setup 3 under each phase's.

The archive ships the paper's results of the output checks (`experiments/publication/checks/*.json`)
but not the generated records they read.

## Limitations of the artifact

- The drivers assume one node with exactly four GPUs of one type, run as a single user; there is
  no Slurm submission script for the benchmarks.
- Rerunning gives close but not identical numbers: timing depends on the host, and greedy
  decoding is not bit-identical across batch compositions (see the output audit).
- The A100 run needs the H100 run's workloads and manifest; to run only the A100 suite, run the
  H100 driver's preparation steps first or adapt the manifest check.
- The output audit covers the first timed repetition of each four-GPU run; the other repetitions
  are checked only for complete row counts.
