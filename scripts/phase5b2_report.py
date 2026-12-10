"""Render Phase 5B.2 measured results into PHASE_5B_STAGE2_REPORT.md and stage2-results.png."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.phase5b2_policies import OUT, ROOT
from scripts.phase5b2_routing import COND_ORDER


def _read(name: str) -> Any:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def make_figure(
    cv_metrics: dict[str, Any],
    gpu_summary: dict[str, Any],
    pixel_rows: list[dict[str, Any]],
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")

    # Panel 1: LOOCV Policy Recall on JPEG arms
    policies = ["two_plus_jpeg", "two", "four", "mean_rank", "trufor_fitted", "sofake_fitted", "frozen", "nuisance"]
    y_pos = np.arange(len(policies))
    rec_500 = [cv_metrics[f"{p} / 500_jpeg"]["recall_per_eligible"] for p in policies]
    rec_1024 = [cv_metrics[f"{p} / 1024_jpeg"]["recall_per_eligible"] for p in policies]
    axes[0].barh(y_pos - 0.17, rec_500, height=0.34, label="500 JPEG", color="#305775")
    axes[0].barh(y_pos + 0.17, rec_1024, height=0.34, label="1024 JPEG", color="#bc7737")
    axes[0].set(
        yticks=y_pos,
        yticklabels=[p.replace("_", " ") for p in policies],
        xlim=(0, 1.05),
        xlabel="LOOCV recall (17 families)",
        title="LOOCV policy recall on JPEG arms",
    )
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel 2: Compression & scale sensitivity (edit - source mean separation)
    conds = COND_ORDER
    x_pos = np.arange(len(conds))
    cond_labels = ["500\nPNG", "500\nQ95", "500\nQ85\n4:4:4", "500\nQ85\n4:2:0", "500\nQ75", "500\nQ75\ndbl", "500\nQ50", "384\nQ85"]
    for m, label, color, marker in [
        ("trufor", "TruFor", "#305775", "o"),
        ("fused_sofake", "FUSED So-Fake", "#bc7737", "s"),
        ("fused_opensdi", "FUSED OpenSDID", "#4c8b64", "^"),
        ("catnet", "CAT-Net (top1)", "#7e579b", "D"),
    ]:
        vals = []
        for c in conds:
            entry = gpu_summary["conditions"][c][m]
            if entry.get("status") == "unsupported":
                vals.append(np.nan)
            else:
                vals.append(entry["edit_mean"] - entry["source_mean"])
        axes[1].plot(x_pos, vals, marker=marker, linewidth=1.8, label=label, color=color)
    axes[1].axhline(0.0, color="#888888", linestyle="--", linewidth=0.9)
    axes[1].set(
        xticks=x_pos,
        xticklabels=cond_labels,
        ylabel="Mean(edit) - Mean(source)",
        title="Compression & scale separation (4 families)",
    )
    axes[1].tick_params(axis="x", labelsize=7.5)
    axes[1].legend(loc="best", fontsize=7.5)

    # Panel 3: Spatial support policies on 30 paired common JPEGs
    sp_policies = ["union", "supported_components", "support_4_0.1", "catnet", "trufor", "max_rank", "mean_rank", "intersection"]
    sp_iou = []
    sp_hl = []
    for pol in sp_policies:
        ed = [r["iou"] for r in pixel_rows if r["paired"] and r["edited"] and r["policy"] == pol and r["iou"] is not None]
        ct = [r["highlighted"] for r in pixel_rows if r["paired"] and not r["edited"] and r["policy"] == pol and r["highlighted"] is not None]
        sp_iou.append(float(np.mean(ed)))
        sp_hl.append(float(np.mean(ct)))
    sy = np.arange(len(sp_policies))
    axes[2].barh(sy - 0.17, sp_iou, height=0.34, label="Edited mean IoU", color="#305775")
    axes[2].barh(sy + 0.17, sp_hl, height=0.34, label="Control highlighted area", color="#bc7737")
    axes[2].set(
        yticks=sy,
        yticklabels=[p.replace("_", " ") for p in sp_policies],
        xlim=(0, 0.35),
        xlabel="Fraction",
        title="Component support on 30 paired JPEGs",
    )
    axes[2].invert_yaxis()
    axes[2].legend(loc="lower right", fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    out_png = OUT / "stage2-results.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def main() -> None:
    cv_metrics = _read("cv-metrics.json")
    gpu_summary = _read("gpu-summary.json")
    routing = _read("routing-simulation.json")
    pixel_rows = _read("component-pixels.json")
    acq = _read("acquisition.json")

    fig_path = make_figure(cv_metrics, gpu_summary, pixel_rows)

    lines = [
        "# JANE AI Phase 5B.2 development report",
        "",
        "## Scope and decision",
        "",
        "**Development only.** This stage evaluates offline leave-one-family-out (LOOCV) fusion policies, an isolated 64-case GPU compression/subsampling/double-JPEG/scale sweep, component-level spatial support rules, selective routing simulation, and a bounded CC0 donor-connected splice fixture. All MagicBrush observations remain same-domain development evidence; no independent calibration or final Phase 5C validation cohort exists yet. Production configs (`config/`) and inference models (`src/models/`) remain frozen against `v0.4.0`.",
        "",
        "![Phase 5B.2 development results](research/phase5b2/v1/stage2-results.png)",
        "",
        "## Offline LOOCV policy evaluation (17 MagicBrush families)",
        "",
        "Each candidate policy was fit inside a 17-fold leave-one-family-out loop, learning empirical ranks, scalers, logistic weights, and a family-level 95% benign cutoff from the other 16 families only. Reference: [CV metrics](research/phase5b2/v1/cv-metrics.json).",
        "",
        "| Policy | 500 JPEG Recall (FPR) | 500 JPEG AUC | 1024 JPEG Recall (FPR) | 1024 JPEG AUC | 500 PNG Recall (FPR) | 1024 PNG Recall (FPR) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pol in ["two_plus_jpeg", "two", "four", "mean_rank", "trufor_fitted", "sofake_fitted", "frozen", "fused_opensdi", "fused_sofake", "trufor", "sota_top", "nuisance"]:
        j500 = cv_metrics[f"{pol} / 500_jpeg"]
        j1024 = cv_metrics[f"{pol} / 1024_jpeg"]
        p500 = cv_metrics[f"{pol} / 500_png"]
        p1024 = cv_metrics[f"{pol} / 1024_png"]
        lines.append(
            f"| `{pol}` | {j500['recall_per_eligible']:.3f} ({j500['fpr_per_eligible']:.3f}) | {j500['auc']:.3f} | "
            f"{j1024['recall_per_eligible']:.3f} ({j1024['fpr_per_eligible']:.3f}) | {j1024['auc']:.3f} | "
            f"{p500['recall_per_eligible']:.3f} ({p500['fpr_per_eligible']:.3f}) | {p1024['recall_per_eligible']:.3f} ({p1024['fpr_per_eligible']:.3f}) |"
        )

    lines += [
        "",
        "On the JPEG arms, adding the JPEG indicator and interaction term (`two_plus_jpeg`) lifted LOOCV recall from `0.176` (`frozen`) to `0.765` (13/17, FPR `0.000`) at 500 px and from `0.471` (`frozen`) to `0.941` (16/17, FPR `0.059`) at 1024 px, while `nuisance` alone scored `0.000` recall at `0.000` FPR (AUC `0.633` / `0.644`).",
        "",
        "## Isolated GPU compression, subsampling, double-JPEG, and scale sweep",
        "",
        "Four evenly spaced families (`coco:140513`, `coco:75065`, `coco:253975`, `coco:399759`; 4 edits + 4 sources = 8 images per condition, 64 total) were evaluated one GPU model at a time on `NVIDIA GeForce RTX 3050 Laptop GPU` (`torch 2.2.2+cu121`). CAT-Net abstained on the 8 PNG inputs (`unsupported`). Reference: [GPU summary](research/phase5b2/v1/gpu-summary.json).",
        "",
        "- **Stage 1 parity (`500-85-2-0` vs `500_jpeg`)**: Maximum absolute score difference across all 8 overlapping inputs was **`0.0`** for `trufor`, `sota_top`, `fused_opensdi`, and `fused_sofake`.",
        "- **`fused_sofake` native logits**: Forward hook recorded `torch.float16` `cls_logits`; edit-minus-source mean score separation dropped sharply below JPEG quality 85 (`+0.985` at Q95, `+0.451` at Q85 4:2:0, `+0.048` at Q75), whereas 4:4:4 subsampling at Q85 preserved `+0.706` separation.",
        "",
        "| Condition | TruFor (edit/src) | FUSED So-Fake (edit/src) | FUSED OpenSDID (edit/src) | DetectiveSAM (edit/src) | CAT-Net top1 (edit/src) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cond in COND_ORDER:
        cs = gpu_summary["conditions"][cond]
        def _fmt(m: str) -> str:
            e = cs[m]
            if e.get("status") == "unsupported":
                return "unsupported"
            return f"{e['edit_mean']:.3f} / {e['source_mean']:.3f} ({e['edit_above_source']}/4)"
        lines.append(
            f"| `{cond}` | {_fmt('trufor')} | {_fmt('fused_sofake')} | {_fmt('fused_opensdi')} | {_fmt('sota_top')} | {_fmt('catnet')} |"
        )

    lines += [
        "",
        "### Hardware telemetry (64-case GPU sweep)",
        "",
        "| Model | Completed / Total | Median latency | P95 latency | Peak GPU allocated | Peak GPU reserved | Max RSS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ["trufor", "fused_sofake", "fused_opensdi", "sota_top", "catnet"]:
        h = gpu_summary["hardware"][m]
        total = h["completed"] + h["unsupported"] + h["failed"]
        lines.append(
            f"| `{m}` | {h['completed']}/{total} | {h['median_seconds']:.3f} s | {h['p95_seconds']:.3f} s | "
            f"{h['max_peak_allocated_bytes']/2**30:.2f} GiB | {h['max_peak_reserved_bytes']/2**30:.2f} GiB | {h['max_rss_bytes']/2**30:.2f} GiB |"
        )

    lines += [
        "",
        "## Selective routing simulation",
        "",
        "Simulated deferring uncertain single-model `trufor_fitted` decisions (where `|score - cutoff| <= margin`) to `two_plus_jpeg` (`trufor` + `fused_sofake`), using measured median GPU latencies (`0.209 s` for TruFor, `1.130 s` for TruFor + FUSED So-Fake, `1.680 s` for all 4 frozen specialists). Reference: [Routing simulation](research/phase5b2/v1/routing-simulation.json).",
        "",
        "| Arm | Strategy | Recall | FPR | Escalation rate | Mean latency |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in routing["strategies"]:
        if s["arm"] in ("500_jpeg", "1024_jpeg") and s["strategy"] in (
            "trufor_fitted_only",
            "escalate_margin_0.15",
            "escalate_margin_0.35",
            "two_plus_jpeg_always",
            "frozen_four_always",
        ):
            lines.append(
                f"| `{s['arm']}` | `{s['strategy']}` | {s['recall_per_eligible']:.3f} | {s['fpr_per_eligible']:.3f} | "
                f"{s['escalation_rate']:.2f} | {s['mean_latency_sec']:.2f} s |"
            )

    lines += [
        "",
        "## Component-level spatial support (30 paired common JPEGs)",
        "",
        "Evaluated at native map cutoff `0.5` with 8-connected components in oriented display coordinates across 18 edited and 12 authentic paired JPEGs. Reference: [Component pixels](research/phase5b2/v1/component-pixels.json).",
        "",
        "| Policy | Edited Mean IoU | Edited Dice | Pixel Recall | Precision | Control Highlighted Area | False Regions / Control |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pol in ["union", "supported_components", "support_4_0", "support_4_0.1", "catnet", "trufor", "max_rank", "mean_rank", "intersection"]:
        ed = [r for r in pixel_rows if r["paired"] and r["edited"] and r["policy"] == pol]
        ct = [r for r in pixel_rows if r["paired"] and not r["edited"] and r["policy"] == pol]
        def _mean(xs: list[dict[str, Any]], k: str) -> float:
            vals = [x[k] for x in xs if x[k] is not None]
            return float(np.mean(vals)) if vals else 0.0
        lines.append(
            f"| `{pol}` | {_mean(ed, 'iou'):.3f} | {_mean(ed, 'dice'):.3f} | {_mean(ed, 'recall'):.3f} | "
            f"{_mean(ed, 'precision'):.3f} | {_mean(ct, 'highlighted'):.2%} | {_mean(ct, 'false_regions'):.2f} |"
        )

    lines += [
        "",
        "## Software splice fixture intake",
        "",
        f"Staged CC0 `coffee` and `chelsea` photos and constructed 24 px and 96 px splices with exact pixel-change masks under `data/phase5b2-intake/`. Historical duplicate screen checked `{acq['historical']['all_historical_unique']}` unique historical files plus Stage 1 controls and found `{len(acq['stage1_candidates'])}` matches. Status: `{acq['status']}`. Reference: [Acquisition manifest](research/phase5b2/v1/acquisition.json).",
        "",
        "## Next gate before validation",
        "",
        "1. Lock one prespecified candidate (`two_plus_jpeg` or calibrated selective routing) before accessing any independent validation cohort.",
        "2. Collect at least 97 independent positive families and 59 independent benign families with cleared rights and reviewed masks before claiming population-level accuracy or calibration.",
        "",
    ]

    report_path = ROOT / "PHASE_5B_STAGE2_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path} and {fig_path}")


if __name__ == "__main__":
    main()
