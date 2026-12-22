# Setup 4: VLM

`scripts/prepare_workload.py` downloads the 200 MedTrinity rows and their images (gated dataset: needs `HF_TOKEN`). `scripts/run_mmirage_vlm.py` runs the recipe `configs/mmirage_vlm.yaml`. `scripts/run_native_vlm_competitor.py` runs Direct SGLang, DataTrove and NeMo Curator. See `../publication/PROTOCOL.md`.
