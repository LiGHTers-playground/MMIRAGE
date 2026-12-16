"""Audit the final outputs: completeness, empties, cap hits, token lengths, and seeded spot checks.

Run from the mmirage-pub clone root with .venv/bin/python. Reads repetition 1 of the
4-GPU run of every path (all repetitions have processed_rows == input rows, see the CSVs).
"""

import glob
import json
import os
import random
import statistics as st

import pyarrow as pa
from transformers import AutoTokenizer

E = "experiments"


def arrow_rows(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        out += pa.ipc.open_stream(pa.memory_map(p)).read_all().to_pylist()
    return out


def jsonl_rows(pattern):
    out = []
    for f in sorted(glob.glob(pattern, recursive=True)):
        out += [json.loads(line) for line in open(f)]
    return out


def vlm_answer(r):
    c = r["conversations"]
    c = c if isinstance(c, list) else eval(c)
    return c[-1]["content"]


WORK = {
    # name: (cap, tokenizer, input rows, id field, {path: (rows, answer fn)})
}
REASONING = ("<think>", "Okay, the user", "Okay, let me", "Let me ", "First, I need")


def a(r):
    return r.get("answer", "")


def load(hw):
    s = f"{E}/scaling/results/{hw}"
    t = f"{E}/text_shortening/{'results' if hw == 'h100' else 'results_a100'}"
    v = f"{E}/vlm_enrichment/{'results' if hw == 'h100' else 'results_a100'}"
    return {
        "UltraChat rewrite (Setup 2)": (
            256,
            "text",
            "id",
            {
                "MMIRAGE": (
                    arrow_rows(
                        f"{s}/mmirage/runs/gpu_4/rep_1/output/shard_*/data-*.arrow"
                    ),
                    a,
                ),
                "Direct SGLang": (
                    jsonl_rows(f"{s}/raw_sglang/runs/gpu_4/rep_1/**/output.jsonl"),
                    a,
                ),
                "DataTrove": (
                    jsonl_rows(f"{s}/datatrove/runs/gpu_4/rep_1/**/output.jsonl"),
                    a,
                ),
                "NeMo Curator": (
                    jsonl_rows(f"{s}/nemo_curator/runs/gpu_4/rep_1/**/output.jsonl"),
                    a,
                ),
            },
        ),
        "CNN/DM summary (Setup 4)": (
            128,
            "text",
            "id",
            {
                "MMIRAGE": (
                    arrow_rows(f"{t}/runs/gpu_4/rep_1/output/shard_*/data-*.arrow"),
                    a,
                ),
                "DataTrove": (
                    jsonl_rows(
                        f"{t}/native_competitors/datatrove/runs/gpu_4/rep_1/state/shard_*/output.jsonl"
                    ),
                    a,
                ),
                "NeMo Curator": (
                    jsonl_rows(
                        f"{t}/native_competitors/nemo_curator/runs/gpu_4/rep_1/state/shard_*/output.jsonl"
                    ),
                    a,
                ),
            },
        ),
        "MedTrinity VLM (Setup 4)": (
            1024,
            "vlm",
            "id",
            {
                "MMIRAGE": (
                    arrow_rows(f"{v}/runs/gpu_4/rep_1/output/shard_*/data-*.arrow"),
                    vlm_answer,
                ),
                "Direct SGLang": (
                    jsonl_rows(
                        f"{v}/native_competitors/sglang/runs/gpu_4/rep_1/state/shard_*/output.jsonl"
                    ),
                    lambda r: r.get("formatted_description", ""),
                ),
                "DataTrove": (
                    jsonl_rows(
                        f"{v}/native_competitors/datatrove/runs/gpu_4/rep_1/state/shard_*/output.jsonl"
                    ),
                    lambda r: r.get("formatted_description", ""),
                ),
                "NeMo Curator": (
                    jsonl_rows(
                        f"{v}/native_competitors/nemo_curator/runs/gpu_4/rep_1/state/shard_*/output.jsonl"
                    ),
                    lambda r: r.get("formatted_description", ""),
                ),
            },
        ),
    }


def main() -> None:
    tok = {
        "text": AutoTokenizer.from_pretrained("Qwen/Qwen3-4B"),
        "vlm": AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-4B-Instruct"),
    }
    report = {}
    spot = {}
    for hw in ("h100", "a100"):
        for wl, (cap, tk, idf, paths) in load(hw).items():
            texts_by_path = {}
            for path, (rows, fn) in paths.items():
                ids = [
                    str(r.get(idf, r.get("stable_id", r.get("source_index"))))
                    for r in rows
                ]
                texts = [str(fn(r) or "") for r in rows]
                lens = [
                    len(x)
                    for x in tok[tk](texts, add_special_tokens=False)["input_ids"]
                ]
                n = len(texts)
                stats = {
                    "rows": n,
                    "unique_ids": len(set(ids)),
                    "empty": sum(not x.strip() for x in texts),
                    "reasoning_like": sum(
                        x.lstrip().startswith(REASONING) or "<think>" in x
                        for x in texts
                    ),
                    "at_cap": sum(n_tok >= cap for n_tok in lens),
                    "cap": cap,
                    "tok_mean": round(st.fmean(lens), 1) if lens else None,
                    "tok_p50": sorted(lens)[n // 2] if lens else None,
                    "tok_p95": sorted(lens)[int(n * 0.95)] if lens else None,
                    "tok_max": max(lens) if lens else None,
                }
                report[f"{hw}|{wl}|{path}"] = stats
                texts_by_path[path] = dict(zip(ids, texts))
                print(hw, wl, path, stats, flush=True)
            if hw == "h100":
                common = sorted(
                    set.intersection(*(set(d) for d in texts_by_path.values()))
                )
                pick = random.Random(20261216).sample(common, 3)
                spot[wl] = {
                    i: {p: d[i][:600] for p, d in texts_by_path.items()} for i in pick
                }

    json.dump(
        {"stats": report, "spot_checks_seed_20261216": spot},
        open(os.environ.get("OUT", "/tmp/out_audit.json"), "w"),
        indent=1,
        ensure_ascii=False,
    )
    print("AUDIT_DONE")


if __name__ == "__main__":
    main()
