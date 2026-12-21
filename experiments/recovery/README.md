# Setup 3: recovery

`scripts/run_local.py` is the controller: it runs the 16 shards in waves of four, kills the target shards, and retries the incomplete ones (`run_k8s.py` holds shared helpers and an unused Kubernetes variant). `scripts/run_native_recovery_publication.py` runs the other paths under the same controller; `scripts/extract_results.py` validates the merged outputs and writes the results. See `../publication/PROTOCOL.md`.
