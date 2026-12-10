"""Offline Stage 2 analysis: GPU compression/scale summary and selective routing simulation."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.phase5b2_policies import OUT, ROOT, metrics, read5b1, save

COND_ORDER = [
    "500-None-0-0",
    "500-95-2-0",
    "500-85-0-0",
    "500-85-2-0",
    "500-75-2-0",
    "500-75-2-1",
    "500-50-2-0",
    "384-85-2-0",
]
GPU_MODELS = ["trufor", "fused_sofake", "fused_opensdi", "sota_top", "catnet"]


def summarize_gpu_experiment() -> dict[str, Any]:
    """Summarize the 64-case GPU compression, subsampling, double-JPEG, and scale run."""
    gm = json.loads((OUT / "gpu-manifest.json").read_text(encoding="utf-8"))
    cases = gm["cases"]
    model_records = {
        name: json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        for name in GPU_MODELS
    }

    # Stage 1 parity on overlapping 500-85-2-0 (500_jpeg)
    fac1 = {
        (r["family"], r["role"], r["arm"]): r
        for r in read5b1("factorial.json")
    }
    parity_deltas: dict[str, list[float]] = defaultdict(list)
    for c in cases:
        if c["condition"] == "500-85-2-0":
            ref = fac1[c["family"], c["role"], "500_jpeg"]
            for m in ("trufor", "sota_top", "fused_opensdi", "fused_sofake"):
                s2 = model_records[m][c["sha256"]]["score"]
                s1 = ref["scores"][m]
                parity_deltas[m].append(abs(float(s2) - float(s1)))

    # Per-condition, per-model breakdown
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        by_cond[c["condition"]].append(c)

    conditions_summary: dict[str, Any] = {}
    for cond in COND_ORDER:
        cond_cases = by_cond.get(cond, [])
        edits = [c for c in cond_cases if c["role"] == "edit"]
        srcs = [c for c in cond_cases if c["role"] == "source"]
        model_stats: dict[str, Any] = {}
        for m in GPU_MODELS:
            recs = model_records[m]
            if m == "catnet":
                e_vals = [
                    recs[c["sha256"]]["features"]["top1"]
                    for c in edits
                    if recs[c["sha256"]]["status"] == "completed"
                ]
                s_vals = [
                    recs[c["sha256"]]["features"]["top1"]
                    for c in srcs
                    if recs[c["sha256"]]["status"] == "completed"
                ]
                val_kind = "features.top1"
            else:
                e_vals = [recs[c["sha256"]]["score"] for c in edits]
                s_vals = [recs[c["sha256"]]["score"] for c in srcs]
                val_kind = "score"

            if e_vals and s_vals:
                paired_above = 0
                for e_case in edits:
                    s_case = next(s for s in srcs if s["family"] == e_case["family"])
                    ev = (
                        recs[e_case["sha256"]]["features"]["top1"]
                        if m == "catnet"
                        else recs[e_case["sha256"]]["score"]
                    )
                    sv = (
                        recs[s_case["sha256"]]["features"]["top1"]
                        if m == "catnet"
                        else recs[s_case["sha256"]]["score"]
                    )
                    if ev > sv:
                        paired_above += 1
                stat_entry: dict[str, Any] = {
                    "metric": val_kind,
                    "n_edits": len(e_vals),
                    "n_sources": len(s_vals),
                    "edit_mean": float(np.mean(e_vals)),
                    "source_mean": float(np.mean(s_vals)),
                    "edit_above_source": paired_above,
                }
                if m == "fused_sofake":
                    margins = [
                        float(recs[c["sha256"]]["logits"][1] - recs[c["sha256"]]["logits"][0])
                        for c in edits
                    ]
                    src_margins = [
                        float(recs[c["sha256"]]["logits"][1] - recs[c["sha256"]]["logits"][0])
                        for c in srcs
                    ]
                    stat_entry["edit_logit_margin_mean"] = float(np.mean(margins))
                    stat_entry["source_logit_margin_mean"] = float(np.mean(src_margins))
                    stat_entry["logit_dtypes"] = sorted(
                        {recs[c["sha256"]]["dtype"] for c in cond_cases}
                    )
                model_stats[m] = stat_entry
            else:
                model_stats[m] = {"status": "unsupported", "n_edits": 0, "n_sources": 0}
        conditions_summary[cond] = model_stats

    # Hardware telemetry per model
    hardware: dict[str, Any] = {}
    for m in GPU_MODELS:
        completed = [
            r for r in model_records[m].values() if r["status"] == "completed"
        ]
        secs = [float(r["seconds"]) for r in completed]
        hardware[m] = {
            "completed": len(completed),
            "unsupported": sum(1 for r in model_records[m].values() if r["status"] == "unsupported"),
            "failed": sum(1 for r in model_records[m].values() if r["status"] == "failed"),
            "median_seconds": float(np.median(secs)) if secs else None,
            "mean_seconds": float(np.mean(secs)) if secs else None,
            "p95_seconds": float(np.percentile(secs, 95)) if secs else None,
            "total_seconds": float(np.sum(secs)) if secs else 0.0,
            "max_peak_allocated_bytes": max((int(r["peak_allocated"]) for r in completed), default=0),
            "max_peak_reserved_bytes": max((int(r["peak_reserved"]) for r in completed), default=0),
            "max_rss_bytes": max((int(r["rss"]) for r in completed), default=0),
        }

    summary = {
        "gpu": gm.get("gpu"),
        "torch": gm.get("torch"),
        "pillow": gm.get("pillow"),
        "jpeg": gm.get("jpeg"),
        "total_cases": len(cases),
        "stage1_parity_500_85_2_0": {
            m: {"n": len(ds), "max_abs_delta": float(max(ds))}
            for m, ds in parity_deltas.items()
        },
        "conditions": conditions_summary,
        "hardware": hardware,
    }
    save(OUT / "gpu-summary.json", summary)
    return summary


def simulate_routing(
    cv_rows: list[dict[str, Any]],
    latencies_sec: dict[str, float],
    margins: tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.35),
) -> dict[str, Any]:
    """Simulate selective escalation from single-model TruFor to two_plus_jpeg.

    Uses out-of-fold LOOCV predictions from ``cv-predictions.json`` (no origin inference).
    """
    by_key: dict[tuple[str, str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in cv_rows:
        if r["policy"] in ("trufor_fitted", "two_plus_jpeg", "frozen"):
            by_key[r["family"], r["arm"], "edit" if r["y"] == 1 else "source", r["y"]][r["policy"]] = r

    t_trufor = float(latencies_sec.get("trufor", 0.0))
    t_sofake = float(latencies_sec.get("fused_sofake", 0.0))
    t_full_four = sum(
        float(latencies_sec.get(m, 0.0))
        for m in ("trufor", "fused_sofake", "fused_opensdi", "sota_top")
    )

    arms = ["500_jpeg", "1024_jpeg", "500_png", "1024_png"]
    strategies: list[dict[str, Any]] = []

    def _eval_rows(rows_for_eval: list[dict[str, Any]], latencies: list[float], escalated: list[bool]) -> dict[str, Any]:
        m = metrics(rows_for_eval)
        m["escalation_rate"] = float(np.mean(escalated)) if escalated else 0.0
        m["mean_latency_sec"] = float(np.mean(latencies)) if latencies else 0.0
        return m

    for arm in arms:
        arm_items = [
            v for (fam, a, role, y), v in by_key.items()
            if a == arm and "trufor_fitted" in v and "two_plus_jpeg" in v
        ]
        if not arm_items:
            continue
        # Baselines: trufor_fitted only, two_plus_jpeg always, frozen always
        for base_policy, base_lat in (
            ("trufor_fitted_only", t_trufor),
            ("two_plus_jpeg_always", t_trufor + t_sofake),
            ("frozen_four_always", t_full_four),
        ):
            key = "frozen" if base_policy == "frozen_four_always" else (
                "trufor_fitted" if base_policy == "trufor_fitted_only" else "two_plus_jpeg"
            )
            eval_list = [item[key] for item in arm_items]
            res = _eval_rows(
                eval_list,
                [base_lat] * len(eval_list),
                [base_policy != "trufor_fitted_only"] * len(eval_list),
            )
            strategies.append({"arm": arm, "strategy": base_policy, "margin": None, **res})

        # Selective escalation: escalate when |trufor_fitted.score - trufor_fitted.cutoff| <= margin
        for margin in margins:
            routed_rows = []
            routed_lats = []
            escalated = []
            for item in arm_items:
                tf = item["trufor_fitted"]
                dist = abs(float(tf["score"]) - float(tf["cutoff"]))
                if dist <= margin:
                    chosen = item["two_plus_jpeg"]
                    routed_lats.append(t_trufor + t_sofake)
                    escalated.append(True)
                else:
                    chosen = tf
                    routed_lats.append(t_trufor)
                    escalated.append(False)
                routed_rows.append(chosen)
            res = _eval_rows(routed_rows, routed_lats, escalated)
            strategies.append({
                "arm": arm,
                "strategy": f"escalate_margin_{margin:.2f}",
                "margin": margin,
                **res,
            })

    return {
        "latencies_sec": {
            "trufor": t_trufor,
            "fused_sofake": t_sofake,
            "trufor_plus_sofake": t_trufor + t_sofake,
            "full_four": t_full_four,
        },
        "strategies": strategies,
    }


def main() -> None:
    gpu_summary = summarize_gpu_experiment()
    latencies = {
        m: float(gpu_summary["hardware"][m]["median_seconds"] or 0.0)
        for m in ("trufor", "fused_sofake", "fused_opensdi", "sota_top")
    }
    cv_rows = json.loads((OUT / "cv-predictions.json").read_text(encoding="utf-8"))
    routing = simulate_routing(cv_rows, latencies)
    save(OUT / "routing-simulation.json", routing)
    print("Saved gpu-summary.json and routing-simulation.json")


if __name__ == "__main__":
    main()
