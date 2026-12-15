#!/usr/bin/env python3
"""Aggregate the publication results into one JSON file, LaTeX macros and figures.

Every number, table entry and figure in the paper comes from this script, so the
paper never carries hand-copied values. Inputs are the per-repetition
``raw_results.csv`` files written by the runners (with the GPU energy columns of
``experiments/_shared/gpu_energy.py``), the overhead runs and the recovery
extraction.

    python experiments/publication/analyze.py --recovery-root <MMIRAGE_RECOVERY_ROOT> \
        --macros paper/results_macros.tex --figures paper/assets --json experiments/publication/results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments"
FW_CODE = {
    "mmirage": "MM",
    "raw_sglang": "Direct",
    "sglang": "Direct",
    "datatrove": "Data",
    "nemo_curator": "Nemo",
}
FW_LABEL = {
    "MM": "MMIRAGE",
    "Direct": "Direct SGLang",
    "Data": "DataTrove",
    "Nemo": "NeMo Curator",
}
GPU_WORD = {1: "One", 2: "Two", 4: "Four"}
N_WORD = {250: "TwoFifty", 500: "FiveHundred", 1000: "Thousand"}
HW_PREFIX = {"h100": "H", "a100": "A"}


def read_csv(path: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(path.open())) if path.exists() else []


def num(value: Any) -> Optional[float]:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def mean_sd(values: List[Optional[float]]) -> Optional[Dict[str, float]]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {
        "mean": statistics.fmean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def per_rep_metrics(
    rows: List[Dict[str, str]],
) -> Dict[str, Optional[Dict[str, float]]]:
    """Mean and sample s.d. over repetitions of the metrics the paper reports."""
    keys = {
        "rows_s": "rows_s",
        "wall_s": "end_to_end_wall_seconds",
        "load_s": "model_loading_seconds",
        "gpu_seconds": "gpu_seconds",
        "gpu_s_per_1k": "gpu_seconds_per_1k_rows",
        "energy_wh": "gpu_energy_wh",
        "wh_per_1k": "gpu_energy_wh_per_1k_rows",
        "wh_per_mtok": "gpu_energy_wh_per_mtok",
        "power_w": "mean_gpu_power_w",
        "rows_per_wh": "rows_per_wh",
        "edp": "edp_wh_s",
        "out_tok": "total_output_tokens",
        "rows": "processed_rows",
    }
    out = {name: mean_sd([num(r.get(col)) for r in rows]) for name, col in keys.items()}
    toks = [num(r.get("total_output_tokens")) for r in rows]
    nrows = [num(r.get("processed_rows")) for r in rows]
    out["tok_per_row"] = mean_sd(
        [t / n if t and n else None for t, n in zip(toks, nrows)]
    )
    return out


def scaling(hw: str) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for fw in ("mmirage", "raw_sglang", "datatrove", "nemo_curator"):
        rows = read_csv(EXP / "scaling" / "results" / hw / fw / "raw_results.csv")
        by_gpu: Dict[int, List[Dict[str, str]]] = {}
        for r in rows:
            by_gpu.setdefault(int(r["gpu_count"]), []).append(r)
        res[fw] = {g: per_rep_metrics(rs) for g, rs in sorted(by_gpu.items())}
        one = res[fw].get(1, {}).get("rows_s")
        for g, m in res[fw].items():
            if one and m.get("rows_s"):
                m["speedup"] = m["rows_s"]["mean"] / one["mean"]
                m["efficiency"] = m["speedup"] / g
    return res


def task(name: str, hw: str) -> Dict[str, Any]:
    base = EXP / name / ("results" if hw == "h100" else f"results_{hw}")
    res = {"mmirage": per_rep_metrics(read_csv(base / "raw_results.csv"))}
    for fw_dir in sorted((base / "native_competitors").glob("*")):
        res[fw_dir.name] = per_rep_metrics(read_csv(fw_dir / "raw_results.csv"))
    return res


def overhead(hw: str) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for n, suffix in ((250, "_n250"), (500, "_n500"), (1000, "")):
        rows = read_csv(
            EXP / "sglang_overhead" / "results" / f"{hw}{suffix}" / "raw_results.csv"
        )
        if not rows:
            continue
        paths: Dict[str, Dict[str, Any]] = {}
        for path in ("raw_sglang", "mmirage_sglang"):
            pr = [r for r in rows if r["path"] == path]
            walls = [num(r.get("measured_wall_seconds")) for r in pr]
            paths[path] = {
                "wall_s": mean_sd(walls),
                "rows_s": mean_sd([n / w if w else None for w in walls]),
                "energy_wh": mean_sd([num(r.get("gpu_energy_wh")) for r in pr]),
                "power_w": mean_sd([num(r.get("mean_gpu_power_w")) for r in pr]),
                "out_tok": mean_sd([num(r.get("total_output_tokens")) for r in pr]),
                "walls": walls,
            }
        raw, mm = paths["raw_sglang"], paths["mmirage_sglang"]
        d: Dict[str, Any] = {"n": n, "paths": paths}
        if raw["wall_s"] and mm["wall_s"]:
            wr, wm = raw["wall_s"]["mean"], mm["wall_s"]["mean"]
            d["delta_wall_s"] = wm - wr
            d["throughput_loss_pct"] = 100 * (
                1 - wr / wm
            )  # 1 - T_mm/T_raw with T = n / wall
            d["wall_overhead_pct"] = 100 * (wm / wr - 1)
        if raw["energy_wh"] and mm["energy_wh"]:
            er, em = raw["energy_wh"]["mean"], mm["energy_wh"]["mean"]
            d["delta_energy_wh"] = em - er
            d["energy_overhead_pct"] = 100 * (em / er - 1)
        res[n] = d
    pts = [(n, d["delta_wall_s"]) for n, d in res.items() if "delta_wall_s" in d]
    if len(pts) >= 2:
        # Descriptive least-squares line delta_wall(N) = a + b N over the measured sizes only.
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
            (x - mx) ** 2 for x in xs
        )
        res["fit"] = {"a_s": my - b * mx, "b_ms_per_row": 1000 * b, "points": pts}
    return res


def recovery(root: Optional[Path]) -> Dict[str, Any]:
    if root is None:
        return {}
    rows = read_csv(root / "results" / "recovery_results.csv")
    res: Dict[str, Any] = {}
    for cond in ("baseline", "fail_1", "fail_4"):
        cr = [r for r in rows if r["condition"] == cond]
        res[cond] = {
            "wall_s": mean_sd(
                [num(r.get("failure_plus_recovery_wall_time_seconds")) for r in cr]
            ),
            "energy_wh": mean_sd([num(r.get("gpu_energy_wh")) for r in cr]),
            "gpu_seconds": mean_sd([num(r.get("gpu_seconds_spent")) for r in cr]),
            "reused": mean_sd([num(r.get("completed_shards_reused")) for r in cr]),
            "rows_recomputed": mean_sd([num(r.get("rows_recomputed")) for r in cr]),
            "unchanged": [
                r.get("completed_shard_outputs_unchanged_after_retry") for r in cr
            ],
            "missing": [r.get("missing_id_count") for r in cr],
            "duplicates": [r.get("duplicate_id_count") for r in cr],
            "order_ok": [
                r.get("order_after_merge_matches_original_input_order") for r in cr
            ],
        }
    base = res["baseline"]
    for cond in ("fail_1", "fail_4"):
        for k in ("wall_s", "energy_wh"):
            if base[k] and res[cond][k]:
                res[cond][f"{k}_delta_pct"] = 100 * (
                    res[cond][k]["mean"] / base[k]["mean"] - 1
                )
    return res


# ----------------------------------------------------------------- LaTeX macros


def fmt(m: Optional[Dict[str, float]], digits: int = 2, sd: bool = True) -> str:
    if not m:
        return "--"
    if sd:
        return f"{m['mean']:.{digits}f}\\(\\pm\\){m['sd']:.{digits}f}"
    return f"{m['mean']:.{digits}f}"


def macros(data: Dict[str, Any]) -> List[str]:
    out: List[str] = []

    def put(name: str, value: str) -> None:
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    for hw, p in HW_PREFIX.items():
        sc = data["scaling"].get(hw, {})
        for fw, by_gpu in sc.items():
            c = FW_CODE[fw]
            for g, m in by_gpu.items():
                w = GPU_WORD[g]
                put(f"{p}{c}{w}Rows", fmt(m["rows_s"]))
                put(f"{p}{c}{w}Wall", fmt(m["wall_s"]))
                put(f"{p}{c}{w}Energy", fmt(m["energy_wh"], 1))
                put(f"{p}{c}{w}WhPerK", fmt(m["wh_per_1k"], 2, sd=False))
                put(f"{p}{c}{w}GPUsPerK", fmt(m["gpu_s_per_1k"], 1, sd=False))
                put(f"{p}{c}{w}Power", fmt(m["power_w"], 0, sd=False))
                put(f"{p}{c}{w}TokPerRow", fmt(m["tok_per_row"], 0, sd=False))
                if "speedup" in m:
                    put(f"{p}{c}{w}Speedup", f"{m['speedup']:.2f}")
                    put(f"{p}{c}{w}Efficiency", f"{100 * m['efficiency']:.1f}")
            one, four = by_gpu.get(1, {}), by_gpu.get(4, {})
            for key, name in (("wh_per_1k", "EnergyRise"), ("gpu_s_per_1k", "GPUsRise")):
                if one.get(key) and four.get(key):
                    put(f"{p}{c}Four{name}", f"{100 * (four[key]['mean'] / one[key]['mean'] - 1):.0f}")
        mm4 = sc.get("mmirage", {}).get(4, {}).get("rows_s")
        d4 = sc.get("raw_sglang", {}).get(4, {}).get("rows_s")
        if mm4 and d4:
            put(f"{p}MMDirectRetention", f"{100 * mm4['mean'] / d4['mean']:.1f}")
        for tname, tcode in (("text_shortening", "Text"), ("vlm_enrichment", "VLM")):
            t = data["tasks"].get(hw, {}).get(tname, {})
            tp = "" if hw == "h100" else "A"
            for fw, m in t.items():
                c = FW_CODE.get(fw, fw)
                put(
                    f"{tp}{tcode}{c}Rows", fmt(m["rows_s"], 2 if tcode == "Text" else 3)
                )
                put(f"{tp}{tcode}{c}Wall", fmt(m["wall_s"]))
                put(
                    f"{tp}{tcode}{c}WhPerK",
                    fmt(m["wh_per_1k"], 2 if tcode == "Text" else 1, sd=False),
                )
                put(f"{tp}{tcode}{c}TokPerRow", fmt(m["tok_per_row"], 0, sd=False))
        ov = data["overhead"].get(hw, {})
        for n, d in ov.items():
            if n == "fit":
                continue
            nw = N_WORD[n]
            for key, name, digits in (
                ("throughput_loss_pct", "Loss", 1),
                ("wall_overhead_pct", "WallPct", 1),
                ("delta_wall_s", "DeltaSec", 1),
                ("delta_energy_wh", "DeltaWh", 2),
                ("energy_overhead_pct", "EnergyPct", 1),
            ):
                if key in d:
                    put(f"Ovh{p}{nw}{name}", f"{d[key]:.{digits}f}")
        if "fit" in ov:
            put(f"Ovh{p}FixedSec", f"{ov['fit']['a_s']:.1f}")
            put(f"Ovh{p}PerRowMs", f"{ov['fit']['b_ms_per_row']:.1f}")
    rec = data["recovery"]
    for cond, name in (
        ("baseline", "Baseline"),
        ("fail_1", "FailOne"),
        ("fail_4", "FailFour"),
    ):
        r = rec.get(cond)
        if not r:
            continue
        put(f"Rec{name}Wall", fmt(r["wall_s"]))
        put(f"Rec{name}Energy", fmt(r["energy_wh"], 1))
        put(f"Rec{name}GPUs", fmt(r["gpu_seconds"], 0, sd=False))
        for k, short in (
            ("wall_s_delta_pct", "Delta"),
            ("energy_wh_delta_pct", "EnergyDelta"),
        ):
            if k in r:
                put(f"Rec{name}{short}", f"{r[k]:.1f}")
    return out


# ----------------------------------------------------------------- figures


def figures(data: Dict[str, Any], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "MM": "#1f4e79",
        "Direct": "#7f7f7f",
        "Data": "#c55a11",
        "Nemo": "#548235",
    }
    markers = {"MM": "o", "Direct": "s", "Data": "^", "Nemo": "D"}
    plt.rcParams.update(
        {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
    )

    # Figure A: strong scaling, one panel per accelerator.
    hws = [hw for hw in ("h100", "a100") if data["scaling"].get(hw)]
    fig, axes = plt.subplots(1, len(hws), figsize=(3.3 * len(hws), 2.3), squeeze=False)
    for ax, hw in zip(axes[0], hws):
        for fw, by_gpu in data["scaling"][hw].items():
            c = FW_CODE[fw]
            gs = [g for g in by_gpu if by_gpu[g]["rows_s"]]
            ax.errorbar(
                gs,
                [by_gpu[g]["rows_s"]["mean"] for g in gs],
                yerr=[by_gpu[g]["rows_s"]["sd"] for g in gs],
                marker=markers[c],
                color=colors[c],
                label=FW_LABEL[c],
                capsize=2,
                lw=1,
                ms=4,
            )
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel("GPUs")
        ax.set_ylabel("rows/s")
        ax.set_title(hw.upper())
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_scaling.pdf")
    plt.close(fig)

    # Figure B: GPU-seconds and GPU energy per 1,000 rows against GPU count.
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for hw, ls in (("h100", "-"), ("a100", "--")):
        for fw, by_gpu in data["scaling"].get(hw, {}).items():
            c = FW_CODE[fw]
            gs = [g for g in by_gpu if by_gpu[g]["gpu_s_per_1k"]]
            for ax, key in zip(axes, ("gpu_s_per_1k", "wh_per_1k")):
                pts = [(g, by_gpu[g][key]) for g in gs if by_gpu[g][key]]
                if pts:
                    ax.errorbar(
                        [g for g, _ in pts],
                        [m["mean"] for _, m in pts],
                        yerr=[m["sd"] for _, m in pts],
                        marker=markers[c],
                        color=colors[c],
                        ls=ls,
                        capsize=2,
                        lw=1,
                        ms=4,
                        label=f"{FW_LABEL[c]} ({hw.upper()})",
                    )
    axes[0].set_ylabel("GPU-seconds per 1,000 rows")
    axes[1].set_ylabel("GPU energy (Wh) per 1,000 rows")
    for ax in axes:
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel("GPUs")
    axes[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_resource_energy.pdf")
    plt.close(fig)

    # Figure D: endpoint-matched overhead against workload size.
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2))
    for hw, mk in (("h100", "o"), ("a100", "s")):
        ov = {n: d for n, d in data["overhead"].get(hw, {}).items() if n != "fit"}
        ns = sorted(n for n in ov if "delta_wall_s" in ov[n])
        if not ns:
            continue
        axes[0].plot(
            ns, [ov[n]["delta_wall_s"] for n in ns], marker=mk, label=hw.upper()
        )
        axes[1].plot(
            ns,
            [ov[n].get("energy_overhead_pct") for n in ns],
            marker=mk,
            label=f"{hw.upper()} energy",
        )
        axes[1].plot(
            ns,
            [ov[n]["throughput_loss_pct"] for n in ns],
            marker=mk,
            ls="--",
            label=f"{hw.upper()} throughput loss",
        )
    axes[0].set_ylabel("MMIRAGE extra wall time (s)")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("prompts")
        ax.set_xticks([250, 500, 1000])
        ax.axhline(0, color="k", lw=0.5)
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_overhead.pdf")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recovery-root", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=EXP / "publication" / "results.json")
    ap.add_argument("--macros", type=Path, default=None)
    ap.add_argument("--figures", type=Path, default=None)
    args = ap.parse_args()
    data = {
        "scaling": {hw: scaling(hw) for hw in HW_PREFIX},
        "tasks": {
            hw: {t: task(t, hw) for t in ("text_shortening", "vlm_enrichment")}
            for hw in HW_PREFIX
        },
        "overhead": {hw: overhead(hw) for hw in HW_PREFIX},
        "recovery": recovery(args.recovery_root),
    }
    args.json.write_text(json.dumps(data, indent=2, default=str) + "\n")
    if args.macros:
        args.macros.write_text(
            "% Generated by experiments/publication/analyze.py; do not edit by hand.\n"
            + "\n".join(macros(data))
            + "\n"
        )
    if args.figures:
        figures(data, args.figures)
    print(
        f"wrote {args.json}"
        + (f", {args.macros}" if args.macros else "")
        + (f", figures in {args.figures}" if args.figures else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
