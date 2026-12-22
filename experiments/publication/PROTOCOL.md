# Experiment protocol

What each experiment measures and how. The executable settings are in the configs and in
`orchestrate.py`; `orchestrate.py --stage <stage> --hardware <h100|a100> --dry-run --json`
prints every command of a stage.

## Common rules

- Every reported cell is the mean and sample standard deviation of three timed repetitions.
  Setups 2 and 4 run each configuration once untimed first; Setup 1 warms up each fresh server
  with 16 prompts; Setup 3 has no warm-up.
- Timed runs execute one at a time on the node.
- Workloads are prepared and models downloaded before any timed run; the drivers then set
  `HF_HUB_OFFLINE=1`. The A100 suite reuses the H100 workloads and checks their hashes.
- Within a setup, all paths share the workload rows, the prompt template, the model and its
  revision, temperature and token cap, the GPU allocation, and at most 64 requests per GPU at a
  time. Text tasks use `Qwen/Qwen3-4B` (revision `1cfa9a720891`) with thinking disabled in every
  path (`enable_thinking: false` passed to the chat template).
- No statistical significance tests are run.

## Request handling per path

| Path | Engine | How requests are sent |
|---|---|---|
| MMIRAGE | SGLang 0.5.10, in-process | batches of 64 rows; each batch finishes before the next starts |
| Direct SGLang (Setups 2, 3) | SGLang 0.5.10, in-process | `engine.generate` on batches of 64 rows, same as above |
| Direct SGLang (Setup 4 VLM) | SGLang server | client keeps up to 64 requests open |
| DataTrove | vLLM 0.23.0 server | up to 64 requests open at any time |
| NeMo Curator (text) | vLLM 0.23.0 server | thread pool, up to 64 requests open |
| NeMo Curator (VLM) | vLLM 0.23.0 server | one row at a time |
| Ray Data LLM (Setup 3 only) | vLLM 0.23.0 | batch size 64 |

MMIRAGE uses `mem_fraction_static: 0.88`, Direct SGLang 0.85. Output tokens are SGLang's
`completion_tokens` for SGLang paths and the model tokenizer's count for vLLM paths; the output
audit recounts all paths with the tokenizer.

## Measurements

- Measured window: for complete runners, from the launch of the workers to the exit of the last
  one, model loading included, final merge excluded. For Setup 1: each client's request window,
  server start-up and warm-up excluded.
- GPU energy: the change in NVML's cumulative energy counter over the window, summed over
  every allocated GPU, including idle ones (`experiments/_shared/gpu_energy.py`). A power trace
  sampled every 0.5 s is integrated as a check: in the paper's runs the two agree within 2.7%
  per run and within 3.9% per GPU. Both come from NVML; there is no external meter, and CPUs,
  memory, storage, network and cooling are not measured.
- Derived values: allocated GPU time = GPUs × wall time; per-1,000-row values divide by the
  processed rows of the run (all runs processed every row). Mean power = energy / wall time.
  Speedup and efficiency are relative to the same framework's one-GPU mean.

## Setup 1: endpoint overhead, RQ1 (`sglang_overhead/`)

s1K-1.1 (revision `96c411f1fe4c`) questions, rendered once with the Qwen3 chat template with
thinking disabled; 250, 500 and 1,000 measured prompts. The 16 warm-up prompts are the next 16
questions at 250 and 500 prompts; s1K-1.1 has only 1,000 questions, so at 1,000 the warm-up
reuses the first 16 measured prompts. One GPU, temperature 0, at most 1,024 output tokens, 64
concurrent requests. Each client and repetition gets a fresh server with the same settings.
The raw client and MMIRAGE always run in that order; the A100 client run at 1,000 prompts adds
NeMo Data Designer 1.2.0 and rotates the order of the three clients by one position per
repetition.

Throughput loss is `1 - R` and wall-time overhead `1/R - 1`, with `R` the ratio of MMIRAGE's to
the raw client's throughput.

## Setup 2: scaling, RQ1 (`scaling/`)

5,430 UltraChat-200k rows (revision `8049631c405a`; train split shuffled with seed 20260813, then
the first 5,430 rows with distinct prompts), rewritten into
a 4–6-sentence assistant response; temperature 0, at most 256 tokens. 1, 2 and 4 GPUs on GPU 0,
GPUs 0–1 and GPUs 0–3, on H100 and on A100. Direct SGLang is a complete runner around the same
engine as MMIRAGE. DataTrove and NeMo Curator use vLLM, so their differences from MMIRAGE mix
engine and integration.

## Setup 3: recovery, RQ2 (`recovery/`)

The first 4,000 rows of the Setup 2 workload, in 16 shards of 250 rows, run in waves of four
shards, one per GPU, on four H100. In each wave that holds a target shard, `run_local.py` waits until the target shard
has marked itself running, waits 30 s more, then sends it SIGTERM: shard 3 (one failure), or
shards 1, 5, 9 and 13, all on GPU 1 (four failures).
A run is rejected if a target shard finishes before the kill. A shard writes its output only when
it completes, so a killed shard leaves nothing and its retry recomputes all of its rows. The
retry relaunches the shards that MMIRAGE's shard state marks incomplete, in one wave;
`mmirage merge-dir` then merges the outputs. Validation checks that every row id appears once,
in source order, and that completed shards' outputs are unchanged. Energy is metered per phase
(`initial`, `retry_1`) over all four GPUs. Conditions: no failure, one, four; three repetitions
each. Direct SGLang, DataTrove, NeMo Curator and Ray Data LLM ran the one- and four-failure
conditions under the same controller, which defines the shards for them; the paper does not
compare their recovery. A full restart was not measured.

## Setup 4: other tasks and accelerators, RQ3 (`text_shortening/`, `vlm_enrichment/`)

- Text shortening: 9,471 CNN/DailyMail 3.0.0 articles (train split shuffled with seed 20260813,
  then the first 9,471 with distinct prompts), two-to-three-sentence summaries, at most 128
  tokens. MMIRAGE, DataTrove, NeMo Curator.
- VLM: 200 rows of MedTrinity-25M `25M_demo` (train split, revision `89e5c684`), the first
  unique sample ids after a shuffle with seed 20260813, with their images.
  `Qwen/Qwen3-VL-4B-Instruct`, temperature 0, top-p 1, at most 1,024 tokens; the prompt asks to
  reformat the caption in markdown. Every path sends the image with the prompt: MMIRAGE attaches
  each `type: image` input to the engine request even when the prompt does not name it, and the
  other paths send it as an OpenAI-style `image_url` part. All paths use the model's own chat
  template. MMIRAGE, Direct SGLang,
  DataTrove, NeMo Curator. `checks/vlm_diag.json` records a check on ten rows: sent
  with the image, the prompt has 258 more tokens than without it, on both engines.

Both tasks run on four H100 and four A100 GPUs.

## Output audit (`checks/`)

`out_audit.py` reads the stored outputs of the first timed repetition of every four-GPU run and
counts missing and empty rows, rows starting with reasoning text (`<think>`, "Okay, the user",
"Okay, let me", "Let me ", "First, I need"), and rows whose answer reaches the token cap
(tokenizer count), and draws three rows per workload with seed 20261216 for reading.
`agreement.py` counts rows identical between paths. Neither judges output quality. The other
repetitions are checked only for complete row counts.

## Workload sizes

Sizes were fixed before the timed runs, from one calibration run on H100, so that each setup
fits a fixed time budget; they are the defaults in each experiment's `configs/workload_size.yaml`.
