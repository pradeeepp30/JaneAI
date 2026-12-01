"""Stress-test the fixed fitted ensemble; never fit or modify its coefficients.

The existing held-out images are reused for post-development diagnostics, not a
new independent validation set. Transformations happen before face detection.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from scripts.calibrate_ensemble import metrics
from scripts.report_summary import render_summary
from src.data.faces import FaceDetector
from src.models.calibration import DEFAULT_ARTIFACT, apply_calibration, model_fingerprint, preprocessing_fingerprint, read_artifact
from src.models.registry import load_app_config
from src.models.review import REVIEW_POLICY_VERSION, assess_review_reasons
from src.models.wrapper import ModelWrapper
from src.models.input_scope import jpeg_quantization_mean, read_input_scope

VARIANTS = ("original", "jpeg_quality_50", "resize_128", "resize_128_jpeg_50")


def transform_image(image: Image.Image, variant: str) -> Image.Image:
    """Return a deterministic upload-like transformation without changing labels."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    result = ImageOps.exif_transpose(image).convert("RGB")
    quantization = jpeg_quantization_mean(image)
    if "resize_128" in variant:
        result.thumbnail((128, 128), Image.Resampling.BICUBIC)
    if "jpeg" in variant:
        buffer = io.BytesIO()
        result.save(buffer, format="JPEG", quality=50, subsampling=2)
        with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
            quantization = jpeg_quantization_mean(decoded)
            result = decoded.convert("RGB")
    result.info["scope_jpeg_quantization_mean"] = quantization
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/ensemble_evaluation/predictions.csv"))
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/robustness"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--review-only-from", type=Path, help="Replay saved single-region predictions with current review rules; no model inference")
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.monotonic()
    artifact_bytes = args.artifact.read_bytes()
    artifact_hash = hashlib.sha256(artifact_bytes).hexdigest()
    artifact = read_artifact(args.artifact)
    scope = read_input_scope(artifact, path=args.scope or args.artifact.parent / "input_scope.json", artifact_path=args.artifact)
    cfg = load_app_config()
    if artifact["preprocessing_fingerprint"] != preprocessing_fingerprint(cfg.face_detection):
        raise ValueError("Preprocessing no longer matches the fitted artifact")
    registry = {spec.name: spec for spec in cfg.models}
    specs = [registry[name] for name in artifact["models"]]
    for spec in specs:
        if model_fingerprint(spec) != artifact["models"][spec.name]["fingerprint"]:
            raise ValueError(f"Model definition changed: {spec.name}")
    frame = pd.read_csv(args.predictions, dtype={"group": str})
    frame = frame[frame.split == "test"].reset_index(drop=True)
    if len(frame) != artifact["test_samples"] or frame.sha256.duplicated().any():
        raise ValueError("The held-out prediction records do not match this artifact")
    detector = FaceDetector(**asdict(cfg.face_detection))
    targets, records = [], []
    for variant in VARIANTS:
        for _, row in frame.iterrows():
            if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
                raise ValueError(f"Benchmark image changed: {row.path}")
            with Image.open(row.path) as source:
                image = transform_image(source, variant)
            image.thumbnail((1600, 1600))
            faces = detector.detect_faces(image)
            crops = [face.crop for face in faces] or [image]
            indices = list(range(len(targets), len(targets) + len(crops)))
            targets.extend(crops)
            records.append({"variant": variant, "path": row.path, "group": row.group,
                "label": int(row.label), "original_score": float(row.ensemble),
                "jpeg_quantization_mean": image.info.get("scope_jpeg_quantization_mean"),
                "face_count": len(faces), "indices": indices})
        print(f"Prepared {variant}: {len(frame)} images", flush=True)
    predictions = {}
    if args.review_only_from:
        previous = json.loads((args.review_only_from / "report.json").read_text())
        if previous["artifact_sha256"] != artifact_hash:
            raise ValueError("Cached raw predictions use different fitted weights")
        cache = pd.read_csv(args.review_only_from / "predictions.csv").set_index(["variant", "path"])
        if not cache.index.is_unique or len(cache) != len(records) or any(len(record["indices"]) != 1 for record in records):
            raise ValueError("Review replay requires the exact single-region records")
        for record in records:
            if cache.loc[(record["variant"], record["path"]), "face_count"] != record["face_count"]:
                raise ValueError("Face detection changed; recompute inference")
        for spec in specs:
            predictions[spec.name] = [float(cache.loc[(record["variant"], record["path"]), f"raw:{spec.name}"]) for record in records]
        print(f"Replaying {len(records)} cached region scores per detector; no inference or fitting", flush=True)
    else:
        for spec in specs:
            wrapper = ModelWrapper(spec)
            wrapper.load()
            values = []
            for start in range(0, len(targets), 16):
                values.extend(wrapper.predict_proba(targets[start:start + 16], batch_size=2).tolist())
                print(f"{spec.name}: {min(start + 16, len(targets))}/{len(targets)} regions", flush=True)
            predictions[spec.name] = values
            del wrapper
    outputs = []
    for record in records:
        regions = []
        for index in record["indices"]:
            raw = {name: values[index] for name, values in predictions.items()}
            score, details = apply_calibration(raw, artifact)
            regions.append((index, score, raw, details))
        index, score, raw, details = max(regions, key=lambda item: item[1])
        reasons = assess_review_reasons(score, (artifact["uncertain_low"], artifact["uncertain_high"]),
            [raw], details["weights"], [targets[index].size], full_image=record["face_count"] == 0,
            minimum_face_side=scope["minimum_face_side"], jpeg_quantization=record["jpeg_quantization_mean"],
            maximum_jpeg_quantization=scope.get("maximum_jpeg_quantization_mean"))
        outputs.append({key: value for key, value in record.items() if key != "indices"} | {
            "ensemble": score, "review_required": bool(reasons), "review_reasons": "; ".join(reasons),
            "region_minimum_side": min(targets[index].size),
            "verdict": "Uncertain" if reasons else "Likely Fake" if score >= artifact["threshold"] else "Likely Real",
            **{f"raw:{name}": value for name, value in raw.items()}})
    scored = pd.DataFrame(outputs)
    original = scored[scored.variant == "original"].set_index("path").ensemble
    baseline_difference = np.max(np.abs(scored[scored.variant == "original"].ensemble.to_numpy() - frame.ensemble.to_numpy()))
    if baseline_difference > 1e-5:
        raise ValueError(f"Original pipeline no longer reproduces saved predictions: max delta {baseline_difference}")
    rows = []
    for variant in VARIANTS:
        subset = scored[scored.variant == variant]
        labels, scores = subset.label.to_numpy(), subset.ensemble.to_numpy()
        covered = ~subset.review_required.to_numpy()
        base_scores = subset.path.map(original).to_numpy()
        rows.append({"variant": variant, **metrics(labels, scores, threshold=artifact["threshold"]),
            "automatic_coverage": float(covered.mean()), "review_count": int((~covered).sum()),
            "automatic_accuracy": float(((scores[covered] >= artifact["threshold"]) == labels[covered]).mean()) if covered.any() else None,
            "decision_flips_vs_original": int(((scores >= artifact["threshold"]) != (base_scores >= artifact["threshold"])).sum()),
            "mean_absolute_score_shift": float(np.abs(scores - base_scores).mean()),
            "no_face_count": int((subset.face_count == 0).sum())})
    if args.artifact.read_bytes() != artifact_bytes:
        raise RuntimeError("Artifact changed during evaluation; refusing mixed-version results")
    report = {"artifact_id": artifact["artifact_id"], "artifact_sha256": artifact_hash,
        "input_scope": scope, "inference_recomputed": not bool(args.review_only_from),
        "review_policy_version": REVIEW_POLICY_VERSION, "weights_unchanged": True,
        "protocol": "Fixed weights, fixed review policy, all existing held-out samples; transformations applied before MTCNN and model preprocessing. No fitting or threshold selection in this script.",
        "limitations": ["This is post-development reuse of a previously examined small test sample, not new independent validation.",
            *artifact["limitations"]], "metrics": rows, "elapsed_seconds": time.monotonic() - started,
        "max_original_reproduction_delta": float(baseline_difference)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    render_summary(args.output / "report.json", args.output / "summary.html")
    scored.to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(args.output / "metrics.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    labels = ["Original", "JPEG 50", "128 px", "128 px + JPEG 50"]
    x = np.arange(len(rows))
    axes[0].bar(x - .17, [row["accuracy"] for row in rows], width=.34, color=".2", label="Forced accuracy")
    axes[0].bar(x + .17, [row["automatic_coverage"] for row in rows], width=.34, color=".65", label="Automatic coverage")
    axes[0].set(ylim=(0, 1), xticks=x, xticklabels=labels, title="Fixed ensemble / 46 images per condition")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=8)
    axes[1].bar(x, [row["decision_flips_vs_original"] for row in rows], color=".3")
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Count", title="Decision flips vs original")
    axes[1].tick_params(axis="x", rotation=25)
    figure.savefig(args.output / "robustness.png", dpi=180)
    plt.close(figure)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
