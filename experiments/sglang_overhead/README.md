# Setup 1: endpoint overhead

`scripts/prepare_workload.py` renders the s1K-1.1 prompts (the 1,000-prompt workload is committed in `workload/`). `scripts/run.py` starts a fresh SGLang server per client and repetition and runs `raw_sglang_client.py`, `run_mmirage_with_sglang_endpoint.py` and, optionally, `data_designer_client.py` against it. See `../publication/PROTOCOL.md` and `../../REPRODUCE.md`.
