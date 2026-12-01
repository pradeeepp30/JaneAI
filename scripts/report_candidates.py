"""Render measured GPU comparison and current review coverage without refitting."""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.evaluate_robustness import VARIANTS
from src.models.calibration import read_artifact
from src.models.review import REVIEW_POLICY_VERSION, assess_review_reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/gpu_candidates"))
    parser.add_argument("--external", type=Path, default=Path("results/external_probe/report.json"))
    args = parser.parse_args()
    root = args.directory
    report = json.loads((root / "report.json").read_text())
    artifact = read_artifact(root / "ensemble.json")
    scope = json.loads((root / "input_scope.json").read_text())
    data = pd.read_csv(root / "predictions.csv", dtype={"group": str})
    test = data[data.split == "test"].copy()
    weights = {name: entry["weight"] for name, entry in artifact["models"].items()}
    reasons = []
    for _, row in test.iterrows():
        quantization = row.jpeg_quantization_mean if pd.notna(row.jpeg_quantization_mean) else None
        reasons.append(assess_review_reasons(row.robust_ensemble, (.4, .6),
            [{name: row[name] for name in weights}], weights, [(int(row.face_width), int(row.face_height))],
            minimum_face_side=scope["minimum_face_side"], jpeg_quantization=quantization,
            maximum_jpeg_quantization=scope["maximum_jpeg_quantization_mean"]))
    test["review_reasons"] = [json.dumps(value) for value in reasons]
    test["review_required"] = [bool(value) for value in reasons]
    coverage = {}
    for variant in VARIANTS:
        part = test[test.variant == variant]
        automatic = part[~part.review_required]
        coverage[variant] = {"samples": len(part), "review": int(part.review_required.sum()),
            "automatic_coverage": len(automatic) / len(part), "automatic_count": len(automatic),
            "automatic_accuracy": float(((automatic.robust_ensemble >= .5) == automatic.label).mean()) if len(automatic) else None}
    test.to_csv(root / "review_predictions.csv", index=False)
    (root / "review_coverage.json").write_text(json.dumps({"policy": REVIEW_POLICY_VERSION,
        "scope": scope, "conditions": coverage}, indent=2), encoding="utf-8")
    labels = {"original": "Original", "jpeg_quality_50": "JPEG 50", "resize_128": "128 px", "resize_128_jpeg_50": "128 px + JPEG 50"}
    blocks = []
    for variant in VARIANTS:
        measures = report["test"][variant]
        bars = []
        for index, (key, label) in enumerate([("previous_ensemble", "Previous"), ("robust_ensemble", "New fitted")]):
            value = measures[key]["accuracy"]
            bars.append(f'<div class="barrow"><span>{label}</span><div class="track"><i class="s{index}" style="width:{100*value:.3f}%"></i></div><b>{100*value:.1f}%</b></div>')
        blocks.append(f'<section><h3>{labels[variant]}</h3>{"".join(bars)}</section>')
    names = list(artifact["models"]) + ["robust_ensemble"]
    table = []
    for name in names:
        pretty = name.replace(" (WACV 2026)", "").replace(" (CVPR 2025)", "").replace("Deep-Fake-Detector-v2 (ViT)", "ViT-v2 baseline").replace("robust_ensemble", "New fitted ensemble")
        scores = [report["test"][variant][name]["roc_auc"] for variant in VARIANTS]
        table.append(f'<tr><td>{html.escape(pretty)}</td>{"".join(f"<td>{value:.3f}</td>" for value in scores)}</tr>')
    weight_rows = "".join(f'<tr><td>{html.escape(name)}</td><td>{100*entry["weight"]:.2f}%</td></tr>' for name, entry in artifact["models"].items())
    coverage_rows = "".join(f'<tr><td>{labels[variant]}</td><td>{entry["automatic_count"]}/{entry["samples"]}</td><td>{entry["review"]}</td></tr>' for variant, entry in coverage.items())
    external = ""
    if args.external.exists():
        probe = json.loads(args.external.read_text())
        probe_rows = []
        for name, entry in probe["metrics"]["overall"].items():
            pretty = name.replace("robust_ensemble", "Face-fitted ensemble")
            probe_rows.append(f'<tr><td>{html.escape(pretty)}</td><td>{entry["accuracy"]*100:.1f}%</td><td>{entry["roc_auc"]:.3f}</td></tr>')
        external = f'<h2>Separate whole-image probe</h2><p>{probe["samples"]} real/generated images from two fixed Community Forensics shards. No refitting. Different task and preprocessing; this is not the full benchmark or app face-crop protocol.</p><table><thead><tr><th>Model</th><th>Accuracy</th><th>AUC</th></tr></thead><tbody>{"".join(probe_rows)}</tbody></table>'
    page = f'''<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}body{{margin:0;color:var(--foreground);font-family:var(--font-sans)}}
    h2{{font-size:17px;margin:24px 0 14px}}h3{{font-size:14px;margin:0 0 10px}}p,li{{font-size:12px;line-height:1.6;color:var(--muted-foreground)}}
    section{{padding:14px 0;border-bottom:1px solid var(--border)}}.barrow{{display:flex;gap:12px;align-items:center;height:30px;font-size:12px}}.barrow span{{width:74px;flex:none}}.barrow b{{width:48px;text-align:right;font-weight:500}}.track{{height:9px;flex:1;background:var(--secondary)}}i{{display:block;height:9px}}.s0{{background:var(--muted-foreground)}}.s1{{background:var(--foreground)}}
    table{{width:100%;border-collapse:collapse;font-size:11px}}td,th{{padding:11px 6px;text-align:right;border-bottom:1px solid var(--border)}}td:first-child,th:first-child{{text-align:left}}th{{font-weight:500}}.scroll{{overflow-x:auto}}ul{{padding-left:18px}}
    </style></head><body>
    <p>CUDA / RTX 3050 4 GB · {report["test_source_images"]} held-out face images · {report["test_groups"]} separate source groups · threshold 0.5. Corruptions precede face detection.</p>
    <h2>Forced-decision accuracy</h2>{"".join(blocks)}
    <h2>Discrimination across conditions (ROC-AUC)</h2><div class="scroll"><table><thead><tr><th>Model</th><th>Original</th><th>JPEG</th><th>128 px</th><th>Both</th></tr></thead><tbody>{"".join(table)}</tbody></table></div>
    <h2>Weights learned on fitting groups only</h2><table><tbody>{weight_rows}</tbody></table>
    <p>Raw scores receive nonnegative Platt calibration before weighting. Zero weight means the fixed fitting objective found no contribution; models are not given votes merely to enlarge the ensemble.</p>
    <h2>Conservative review policy</h2><table><thead><tr><th>Condition</th><th>Automatic decisions</th><th>Review</th></tr></thead><tbody>{coverage_rows}</tbody></table>
    <p>Accuracy above includes forced decisions on every test image. Review coverage is separate; abstaining does not repair classifier errors. Input bounds still come from unmodified fitting images.</p>
    {external}<h2>Limits of this experiment</h2><ul>{"".join(f"<li>{html.escape(value)}</li>" for value in report["limitations"])}</ul>
    </body></html>'''
    (root / "summary.html").write_text(page, encoding="utf-8")
    print(root / "summary.html")


if __name__ == "__main__":
    main()
