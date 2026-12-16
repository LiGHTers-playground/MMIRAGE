"""Exact-match rates between paths on the same rows (first timed repetition, four GPUs).

Run from the repository root with .venv/bin/python; writes agreement.json next to this file.
"""

import json
import sys

sys.path.insert(0, "experiments/publication/checks")
from out_audit import load  # noqa: E402

res = {}
for hw in ("h100", "a100"):
    for wl, (_cap, _tk, _idf, paths) in load(hw).items():
        d = {
            path: {
                str(r.get("stable_id") or r.get("id")): str(fn(r) or "") for r in rows
            }
            for path, (rows, fn) in paths.items()
        }
        names = list(d)
        ids = set.intersection(*(set(x) for x in d.values()))
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                same = sum(d[a][k] == d[b][k] for k in ids)
                res[f"{hw}|{wl}|{a} vs {b}"] = (
                    f"{same}/{len(ids)} ({100 * same / len(ids):.1f}%)"
                )
                print(hw, wl, a, "vs", b, res[f"{hw}|{wl}|{a} vs {b}"], flush=True)
json.dump(res, open("experiments/publication/checks/agreement.json", "w"), indent=1)
