# Setup 2: scaling

`scripts/prepare_workload.py` samples the UltraChat rows. `scripts/run.py` runs MMIRAGE shards with `configs/execution.yaml` and `configs/semantic_recipe.yaml`. `scripts/run_{raw_sglang,datatrove,nemo_curator}_scaling.py` run the other paths (Ray Data LLM is used only in Setup 3). `scripts/plot.py` is not used for the paper figures (`../publication/analyze.py` draws them). See `../publication/PROTOCOL.md`.
