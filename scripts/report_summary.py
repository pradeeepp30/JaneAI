"""Render a self-contained summary from measured JSON reports, without stale values."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

STYLE = """body{margin:0;font-family:var(--font-sans,Arial,sans-serif);color:var(--foreground);font-size:14px;line-height:1.65}h3{font-size:16px;margin:0 0 18px}p{color:var(--muted-foreground,var(--foreground));margin:12px 0}section{border-top:1px solid var(--border);padding:20px 0}.row{display:grid;grid-template-columns:minmax(125px,1fr) minmax(80px,2fr) 65px;gap:12px;align-items:center;margin:15px 0}.track{height:9px;background:var(--secondary);overflow:hidden}.bar{height:100%;background:var(--foreground)}strong{text-align:right;font-variant-numeric:tabular-nums;font-weight:500}.note{font-size:13px}ul{padding-left:20px;font-size:13px;color:var(--muted-foreground,var(--foreground))}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px 5px;text-align:right;border-bottom:1px solid var(--border)}th:first-child,td:first-child{text-align:left}th{font-weight:500}.scroll{overflow:auto}@media(max-width:420px){.row{grid-template-columns:110px minmax(40px,1fr) 54px;gap:8px;font-size:12px}}"""


def short_name(name: str) -> str:
    return {"GenD CLIP-L/14 (WACV 2026)": "GenD", "Deep-Fake-Detector-v2 (ViT)": "ViT-v2 baseline",
            "original": "Original", "jpeg_quality_50": "JPEG 50", "resize_128": "128 px",
            "resize_128_jpeg_50": "128 px + JPEG 50"}.get(name, name)


def bars(values: list[tuple[str, float]]) -> str:
    return "".join(f'<div class="row"><span>{html.escape(short_name(name))}</span><div class="track"><div class="bar" style="width:{max(0, min(1, value)) * 100:.5f}%"></div></div><strong>{value * 100:.2f}%</strong></div>' for name, value in values)


def render_summary(source: Path, destination: Path) -> None:
    report = json.loads(source.read_text(encoding="utf-8"))
    if "held_out_metrics" in report:
        artifact = report["artifact"]
        metrics = report["held_out_metrics"]
        body = f'<p class="note">{artifact["calibration_samples"]} calibration images / {artifact["calibration_groups"]} source groups. Held out: {artifact["test_samples"]} images / {artifact["test_groups"]} different groups.</p>'
        body += '<section><h3>Held-out forced-decision accuracy</h3>' + bars([(entry["name"], entry["accuracy"]) for entry in metrics]) + '</section>'
        body += '<section><h3>Weights after per-model probability calibration</h3>' + bars([(name, parameters["weight"]) for name, parameters in artifact["models"].items()]) + '</section>'
        limitations = artifact["limitations"]
    elif "weights_unchanged" in report:
        metrics = report["metrics"]
        body = f'<p class="note">Fixed weights / {metrics[0]["n"]} previously examined held-out images per condition. Transformations precede face detection.</p>'
        body += '<section><h3>Forced-decision accuracy</h3>' + bars([(entry["variant"], entry["accuracy"]) for entry in metrics]) + '</section>'
        body += '<section><h3>Review policy and score stability</h3><div class="scroll"><table><thead><tr><th>Condition</th><th>AUC</th><th>Automatic coverage</th><th>Decision flips</th></tr></thead><tbody>'
        body += ''.join(f'<tr><td>{html.escape(short_name(entry["variant"]))}</td><td>{entry["roc_auc"]:.3f}</td><td>{entry["automatic_coverage"] * 100:.1f}%</td><td>{entry["decision_flips_vs_original"]}</td></tr>' for entry in metrics)
        body += '</tbody></table></div><p class="note">Automatic coverage is the fraction not referred for review; it is not an accuracy measure. Decision flips compare thresholded scores with the original image, independent of correctness.</p></section>'
        limitations = report["limitations"]
    else:
        raise ValueError("Unsupported evaluation report schema")
    body += '<ul>' + ''.join(f'<li>{html.escape(reason)}</li>' for reason in limitations) + '</ul>'
    destination.write_text('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>' + STYLE + '</style></head><body>' + body + '</body></html>', encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    render_summary(arguments.report, arguments.output)
