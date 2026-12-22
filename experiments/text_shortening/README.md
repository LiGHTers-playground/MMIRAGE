# Setup 4: text shortening

`scripts/prepare_workload.py` selects the CNN/DailyMail articles. MMIRAGE runs with `configs/execution_4gpu.yaml`; DataTrove and NeMo Curator run through the scaling runners with `--prompt-style summarize`. See `../publication/PROTOCOL.md`.
