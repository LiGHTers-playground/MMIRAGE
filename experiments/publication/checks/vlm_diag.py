"""Diagnostic: does the image reach the VLM on each engine, and does MMIRAGE's output depend on it?

Run from the mmirage-pub clone root with any python (stdlib only). Expects:
  SGLang server on :30010 (engine of MMIRAGE and Direct SGLang)
  vLLM server on :30011   (engine of DataTrove and NeMo Curator)
"""

import base64
import glob
import json
import os
import urllib.request
from pathlib import Path

W = Path("experiments/vlm_enrichment/workload")
TEMPLATE = (
    "Reformat the image description with markdown without adding anything else.\n"
    "Add titles and structure your output.\n\nImage description:\n{caption}"
)
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
N = int(os.environ.get("N", "10"))

rows = [json.loads(line) for line in open(W / "rows.jsonl")]
missing = [r["image_path"] for r in rows if not (W / r["image_path"]).exists()]
print(f"workload rows={len(rows)} images_missing={len(missing)}")


def ask(port, row, image, max_tokens):
    content = []
    if image:
        p = W / row["image_path"]
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(p.read_bytes()).decode()
                },
            }
        )
    content.append({"type": "text", "text": TEMPLATE.format(caption=row["caption"])})
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return r["usage"]["prompt_tokens"], r["choices"][0]["message"]["content"]


def mmirage_outputs(res):
    import pyarrow as pa

    out = {}
    for p in glob.glob(
        f"experiments/vlm_enrichment/{res}/runs/gpu_4/rep_1/output/shard_*/data-*.arrow"
    ):
        t = pa.ipc.open_stream(pa.memory_map(p)).read_all().to_pylist()
        for r in t:
            conv = r["conversations"]
            conv = conv if isinstance(conv, list) else eval(conv)
            out[r["id"]] = conv[-1]["content"]
    return out


def competitor_outputs(res, fw):
    out = {}
    for f in glob.glob(
        f"experiments/vlm_enrichment/{res}/native_competitors/{fw}/runs/gpu_4/rep_1/state/shard_*/output.jsonl"
    ):
        for line in open(f):
            r = json.loads(line)
            out[r["id"]] = r["formatted_description"]
    return out


report = {"images_missing": len(missing), "rows": []}
for port, eng in ((30010, "sglang"), (30011, "vllm")):
    for row in rows[:N]:
        ti, _ = ask(port, row, True, 1)
        tt, _ = ask(port, row, False, 1)
        report["rows"].append(
            {
                "engine": eng,
                "id": row["id"],
                "prompt_tokens_with_image": ti,
                "prompt_tokens_text_only": tt,
            }
        )
for eng in ("sglang", "vllm"):
    d = [r for r in report["rows"] if r["engine"] == eng]
    print(eng, "prompt tokens with image:", [r["prompt_tokens_with_image"] for r in d])
    print(eng, "prompt tokens text only: ", [r["prompt_tokens_text_only"] for r in d])

# Does the benchmark's stored output match a with-image or a text-only generation?
if os.environ.get("RES"):
    res = os.environ["RES"]
    stored = {"mmirage": mmirage_outputs(res)}
    for fw in ("sglang", "datatrove", "nemo_curator"):
        stored[fw] = competitor_outputs(res, fw)
    gen = {}
    for port, eng in ((30010, "sglang"), (30011, "vllm")):
        for row in rows[:N]:
            gen[(eng, True, row["id"])] = ask(port, row, True, 1024)[1]
            gen[(eng, False, row["id"])] = ask(port, row, False, 1024)[1]
    for fw, eng in (
        ("mmirage", "sglang"),
        ("sglang", "sglang"),
        ("datatrove", "vllm"),
        ("nemo_curator", "vllm"),
    ):
        ids = [r["id"] for r in rows[:N]]
        wi = sum(stored[fw].get(i) == gen[(eng, True, i)] for i in ids)
        wo = sum(stored[fw].get(i) == gen[(eng, False, i)] for i in ids)
        print(
            f"{fw}: stored output equals fresh {eng} with-image generation {wi}/{len(ids)}, text-only {wo}/{len(ids)}"
        )
        report[f"{fw}_match_with_image"] = wi
        report[f"{fw}_match_text_only"] = wo
    # Cross-path agreement on all 200 rows.
    allids = [r["id"] for r in rows]
    for a, b in (
        ("mmirage", "sglang"),
        ("datatrove", "nemo_curator"),
        ("mmirage", "datatrove"),
    ):
        same = sum(stored[a].get(i) == stored[b].get(i) for i in allids)
        print(f"identical outputs {a} vs {b}: {same}/{len(allids)}")
        report[f"identical_{a}_{b}"] = same
json.dump(report, open(os.environ.get("OUT", "/tmp/vlm_diag.json"), "w"), indent=1)
