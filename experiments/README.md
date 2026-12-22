# Experiments

The benchmarks of the paper. Start with `../REPRODUCE.md`; `publication/PROTOCOL.md` describes
each experiment.

| Directory | Paper |
|---|---|
| `sglang_overhead/` | Setup 1 (RQ1): endpoint overhead against raw SGLang requests (and NeMo Data Designer) |
| `scaling/` | Setup 2 (RQ1): UltraChat rewriting on 1, 2, 4 GPUs |
| `recovery/` | Setup 3 (RQ2): shard failure and recovery |
| `text_shortening/`, `vlm_enrichment/` | Setup 4 (RQ3): CNN/DailyMail summaries, MedTrinity VLM |
| `publication/` | drivers (`run_h100.sh`, `run_a100.sh`), `orchestrate.py`, `analyze.py`, output checks, lockfiles |
| `_shared/` | GPU energy meter, statistics, competitor runners |
