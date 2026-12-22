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
    in_toks = [num(r.get("total_input_tokens")) for r in rows]
    out["in_tok_per_row"] = mean_sd(
        [t / n if t and n else None for t, n in zip(in_toks, nrows)]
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
        # Each repetition runs raw then MMIRAGE, each against a fresh server: pair them by repetition.
        by_rep: Dict[str, Dict[str, Dict[str, str]]] = {}
        for r in rows:
            by_rep.setdefault(r["repetition"], {})[r["path"]] = r
        pairs = [v for v in by_rep.values() if len(v) == 2]
        dw = [
            num(v["mmirage_sglang"]["measured_wall_seconds"])
            - num(v["raw_sglang"]["measured_wall_seconds"])
            for v in pairs
        ]
        de = [
            num(v["mmirage_sglang"]["gpu_energy_wh"])
            - num(v["raw_sglang"]["gpu_energy_wh"])
            for v in pairs
        ]
        d["paired"] = {
            "n_pairs": len(pairs),
            "delta_wall_s": mean_sd(dw),
            "delta_energy_wh": mean_sd(de),
            "energy_pct": mean_sd(
                [
                    100
                    * (
                        num(v["mmirage_sglang"]["gpu_energy_wh"])
                        / num(v["raw_sglang"]["gpu_energy_wh"])
                        - 1
                    )
                    for v in pairs
                ]
            ),
            "loss_pct": mean_sd(
                [
                    100
                    * (
                        1
                        - num(v["raw_sglang"]["measured_wall_seconds"])
                        / num(v["mmirage_sglang"]["measured_wall_seconds"])
                    )
                    for v in pairs
                ]
            ),
            "pairs_mm_more_energy": sum(x > 0 for x in de),
            "pairs_mm_slower": sum(x > 0 for x in dw),
        }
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


def client_comparison() -> Dict[str, Any]:
    """Raw SGLang, MMIRAGE and Data Designer on one A100, each against a fresh server (1,000 prompts).

    The client order rotates by one position per repetition; differences are paired
    with the raw client of the same repetition.
    """
    rows = read_csv(
        EXP / "sglang_overhead" / "results" / "a100_data_designer" / "raw_results.csv"
    )
    if not rows:
        return {}
    by_rep: Dict[str, Dict[str, Dict[str, str]]] = {}
    for r in rows:
        by_rep.setdefault(r["repetition"], {})[r["path"]] = r
    res: Dict[str, Any] = {"n_reps": len(by_rep)}
    for path in ("raw_sglang", "mmirage_sglang", "data_designer"):
        walls = [num(v[path]["measured_wall_seconds"]) for v in by_rep.values()]
        energies = [num(v[path]["gpu_energy_wh"]) for v in by_rep.values()]
        raw_w = [num(v["raw_sglang"]["measured_wall_seconds"]) for v in by_rep.values()]
        raw_e = [num(v["raw_sglang"]["gpu_energy_wh"]) for v in by_rep.values()]
        res[path] = {
            "wall_s": mean_sd(walls),
            "rows_s": mean_sd([1000 / w for w in walls]),
            "energy_wh": mean_sd(energies),
            "delta_wall_s": mean_sd([w - r for w, r in zip(walls, raw_w)]),
            "energy_pct": mean_sd([100 * (e / r - 1) for e, r in zip(energies, raw_e)]),
            "slower_reps": sum(w > r for w, r in zip(walls, raw_w)),
        }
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
        # A non-zero s.d. is never rounded to zero: add digits until it shows.
        while m["sd"] > 0 and round(m["sd"], digits) == 0 and digits < 4:
            digits += 1
        return f"{m['mean']:.{digits}f}\\(\\pm\\){m['sd']:.{digits}f}"
    return f"{m['mean']:.{digits}f}"


def macros(data: Dict[str, Any]) -> List[str]:
    out: List[str] = []

    def put(name: str, value: str) -> None:
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    cc = data.get("clients") or {}
    for path, code in (
        ("raw_sglang", "Raw"),
        ("mmirage_sglang", "MM"),
        ("data_designer", "DD"),
    ):
        if path not in cc:
            continue
        m = cc[path]
        put(f"Clients{code}Wall", fmt(m["wall_s"], 1))
        put(f"Clients{code}Rows", fmt(m["rows_s"]))
        put(f"Clients{code}Energy", fmt(m["energy_wh"]))
        if path != "raw_sglang":
            put(f"Clients{code}DeltaSec", fmt(m["delta_wall_s"], 1))
            put(f"Clients{code}EnergyPct", fmt(m["energy_pct"], 1))
            put(f"Clients{code}SlowerReps", str(m["slower_reps"]))
    for hw, p in HW_PREFIX.items():
        sc = data["scaling"].get(hw, {})
        for fw, by_gpu in sc.items():
            c = FW_CODE[fw]
            for g, m in by_gpu.items():
                w = GPU_WORD[g]
                put(f"{p}{c}{w}Rows", fmt(m["rows_s"]))
                put(f"{p}{c}{w}Wall", fmt(m["wall_s"]))
                put(f"{p}{c}{w}Energy", fmt(m["energy_wh"], 1))
                put(f"{p}{c}{w}WhPerK", fmt(m["wh_per_1k"], 2))
                if m.get("load_s") and m.get("wall_s"):
                    put(
                        f"{p}{c}{w}LoadShare",
                        f"{100 * m['load_s']['mean'] / m['wall_s']['mean']:.0f}",
                    )
                    put(f"{p}{c}{w}LoadSec", f"{m['load_s']['mean']:.0f}")
                put(f"{p}{c}{w}GPUsPerK", fmt(m["gpu_s_per_1k"], 1, sd=False))
                put(f"{p}{c}{w}Power", fmt(m["power_w"], 0, sd=False))
                put(f"{p}{c}{w}TokPerRow", fmt(m["tok_per_row"], 0, sd=False))
                if "speedup" in m:
                    put(f"{p}{c}{w}Speedup", f"{m['speedup']:.2f}")
                    put(f"{p}{c}{w}Efficiency", f"{100 * m['efficiency']:.1f}")
            one, four = by_gpu.get(1, {}), by_gpu.get(4, {})
            for key, name in (
                ("wh_per_1k", "EnergyRise"),
                ("gpu_s_per_1k", "GPUsRise"),
            ):
                if one.get(key) and four.get(key):
                    put(
                        f"{p}{c}Four{name}",
                        f"{100 * (four[key]['mean'] / one[key]['mean'] - 1):.0f}",
                    )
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
                    fmt(m["wh_per_1k"], 2 if tcode == "Text" else 1),
                )
                put(f"{tp}{tcode}{c}TokPerRow", fmt(m["tok_per_row"], 0, sd=False))
                if c == "MM":
                    put(
                        f"{tp}{tcode}{c}InTokPerRow",
                        fmt(m["in_tok_per_row"], 0, sd=False),
                    )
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
        for n, d in ov.items():
            if n == "fit" or "paired" not in d:
                continue
            pd = d["paired"]
            for key, name, digits in (
                ("delta_wall_s", "DeltaSecPaired", 1),
                ("delta_energy_wh", "DeltaWhPaired", 2),
                ("energy_pct", "EnergyPctPaired", 1),
                ("loss_pct", "LossPaired", 1),
            ):
                put(f"Ovh{p}{N_WORD[n]}{name}", fmt(pd[key], digits))
        allp = [d["paired"] for n, d in ov.items() if n != "fit" and "paired" in d]
        if allp:
            put(f"Ovh{p}PairsTotal", str(sum(x["n_pairs"] for x in allp)))
            put(
                f"Ovh{p}PairsMoreEnergy",
                str(sum(x["pairs_mm_more_energy"] for x in allp)),
            )
            put(f"Ovh{p}PairsSlower", str(sum(x["pairs_mm_slower"] for x in allp)))
        if "fit" in ov:
            put(f"Ovh{p}FixedSec", f"{ov['fit']['a_s']:.1f}")
            put(f"Ovh{p}PerRowMs", f"{ov['fit']['b_ms_per_row']:.1f}")
    rises = []
    for hw in HW_PREFIX:
        for fw, by_gpu in data["scaling"].get(hw, {}).items():
            one, four = (
                by_gpu.get(1, {}).get("wh_per_1k"),
                by_gpu.get(4, {}).get("wh_per_1k"),
            )
            if one and four:
                rises.append(100 * (four["mean"] / one["mean"] - 1))
    if rises:
        put("EnergyRiseMin", f"{min(rises):.0f}")
        put("EnergyRiseMax", f"{max(rises):.0f}")
    diag = data.get("vlm_diag")
    if diag:
        with_img = [r["prompt_tokens_with_image"] for r in diag["rows"]]
        img = {
            r["prompt_tokens_with_image"] - r["prompt_tokens_text_only"]
            for r in diag["rows"]
        }
        put("VLMDiagRows", str(len({r["id"] for r in diag["rows"]})))
        put("VLMDiagPromptTokMin", str(min(with_img)))
        put("VLMDiagPromptTokMax", str(max(with_img)))
        if len(img) == 1:
            put("VLMDiagImageTok", str(img.pop()))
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
    from matplotlib.lines import Line2D

    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "MM": "#1f4e79",
        "Direct": "#7f7f7f",
        "Data": "#c55a11",
        "Nemo": "#548235",
    }
    markers = {"MM": "o", "Direct": "s", "Data": "^", "Nemo": "D"}
    style = {"h100": ("-", True), "a100": ("--", False)}  # line style, filled marker
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )

    # Scaling: throughput, allocated GPU time and GPU energy per 1,000 rows, both accelerators.
    panels = (
        ("rows_s", "Rows per second"),
        ("gpu_s_per_1k", "GPU-s per 1k rows"),
        ("wh_per_1k", "GPU energy per 1k rows (Wh)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for hw in ("h100", "a100"):
        ls, filled = style[hw]
        for fw, by_gpu in data["scaling"].get(hw, {}).items():
            c = FW_CODE[fw]
            for ax, (key, _) in zip(axes, panels):
                pts = [
                    (g, by_gpu[g][key]) for g in sorted(by_gpu) if by_gpu[g].get(key)
                ]
                if pts:
                    ax.errorbar(
                        [g for g, _ in pts],
                        [m["mean"] for _, m in pts],
                        yerr=[m["sd"] for _, m in pts],
                        marker=markers[c],
                        color=colors[c],
                        ls=ls,
                        capsize=2,
                        lw=1.2,
                        ms=5,
                        zorder=4 if c == "MM" else 2,
                        mfc=colors[c] if filled else "white",
                    )
    for ax, (_, label) in zip(axes, panels):
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel("GPUs")
        ax.set_ylabel(label)
    handles = [
        Line2D(
            [], [], color=colors[c], marker=markers[c], ls="", ms=6, label=FW_LABEL[c]
        )
        for c in ("MM", "Direct", "Data", "Nemo")
    ]
    handles += [
        Line2D([], [], color="k", ls="-", marker="o", ms=5, label="H100"),
        Line2D([], [], color="k", ls="--", marker="o", mfc="white", ms=5, label="A100"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out_dir / "fig_scaling.pdf")
    plt.close(fig)

    # Endpoint-matched overhead: paired differences, mean and s.d. over three pairs.
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.9), sharex=True)
    for hw, mk in (("h100", "o"), ("a100", "s")):
        ov = {
            n: d
            for n, d in data["overhead"].get(hw, {}).items()
            if n != "fit" and "paired" in d
        }
        ns = sorted(ov)
        if not ns:
            continue
        pr = [ov[n]["paired"] for n in ns]
        axes[0].errorbar(
            ns,
            [x["delta_wall_s"]["mean"] for x in pr],
            yerr=[x["delta_wall_s"]["sd"] for x in pr],
            marker=mk,
            capsize=2,
            lw=1.2,
            color="black" if hw == "h100" else "#8c8c8c",
            label=hw.upper(),
        )
        for key, ls, lab in (
            ("loss_pct", "-", "throughput loss"),
            ("energy_pct", ":", "extra GPU energy"),
        ):
            axes[1].errorbar(
                ns,
                [x[key]["mean"] for x in pr],
                yerr=[x[key]["sd"] for x in pr],
                marker=mk,
                ls=ls,
                capsize=2,
                lw=1.2,
                color="black" if hw == "h100" else "#8c8c8c",
                mfc="white" if key == "energy_pct" else None,
                label=f"{hw.upper()} {lab}",
            )
    axes[0].set_ylabel("Extra wall time (s)")
    axes[1].set_ylabel("MMIRAGE vs. raw (%)")
    axes[1].set_xlabel("Prompts per run")
    for ax in axes:
        ax.set_xticks([250, 500, 1000])
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    # Below the axes, so it cannot cover curves or error bars.
    axes[1].legend(
        frameon=False,
        fontsize=7.5,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.3),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_overhead.pdf", bbox_inches="tight")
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
        "clients": client_comparison(),
        "vlm_diag": json.loads(
            (EXP / "publication" / "checks" / "vlm_diag.json").read_text()
        ),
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
