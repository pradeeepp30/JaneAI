"""Fit nonnegative ensemble weights on calibration groups; evaluate once on held-out groups.

Usage: python scripts/calibrate_ensemble.py --manifest data/public_benchmark/manifest.csv
All reported scores come from actual model inference. Public sample artifacts are exploratory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold

from src.data.faces import FaceDetector
from src.models.calibration import calibrate_probability, model_fingerprint, preprocessing_fingerprint
from src.models.registry import load_app_config
from src.models.wrapper import ModelWrapper
from scripts.report_summary import render_summary
from src.models.input_scope import jpeg_quantization_mean, write_input_scope
from src.models.review import REVIEW_POLICY_VERSION, assess_review_reasons


def fit_platt(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """Constrain slope to be nonnegative: calibration cannot reverse class meanings."""
    logits = logit(np.clip(probabilities, 1e-6, 1 - 1e-6))
    def objective(parameters):
        slope, intercept = parameters
        return log_loss(labels, expit(slope * logits + intercept), labels=[0, 1]) + 0.002 * ((slope - 1) ** 2 + intercept ** 2)
    result = minimize(objective, [1.0, 0.0], method="L-BFGS-B", bounds=[(0.0, 10.0), (-10.0, 10.0)])
    if not result.success:
        raise RuntimeError(f"Probability calibration failed: {result.message}")
    return {"slope": float(result.x[0]), "intercept": float(result.x[1])}


def fit_weights(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Minimize out-of-fold log loss with a small fixed equal-weight regularizer."""
    count = probabilities.shape[1]
    prior = np.full(count, 1 / count)
    def objective(weights):
        return log_loss(labels, probabilities @ weights, labels=[0, 1]) + 0.01 * np.sum((weights - prior) ** 2)
    result = minimize(objective, prior, method="SLSQP", bounds=[(0, 1)] * count,
                      constraints={"type": "eq", "fun": lambda values: values.sum() - 1}, options={"ftol": 1e-10, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"Weight fitting failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = probabilities >= threshold
    return {"n": len(labels), "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist()}


def group_auc_interval(labels, probabilities, groups) -> list[float]:
    rng = np.random.RandomState(2026)
    unique = np.unique(groups)
    scores = []
    for _ in range(500):
        selected = rng.choice(unique, len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in selected])
        if len(np.unique(labels[indices])) == 2:
            scores.append(roc_auc_score(labels[indices], probabilities[indices]))
    return np.percentile(scores, [2.5, 97.5]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/ensemble_evaluation"))
    parser.add_argument("--artifact", type=Path, default=Path("config/ensemble.json"))
    parser.add_argument("--sources", nargs="+", help="Explicit registry source IDs; otherwise use enabled models")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.manifest, dtype={"group": str})
    required = {"path", "label", "group", "split"}
    if not required <= set(frame) or not set(frame.label) <= {0, 1}:
        raise ValueError("Manifest requires path, label (0=real/1=fake), group, and split columns")
    if set(frame[frame.split == "calibration"].group) & set(frame[frame.split == "test"].group):
        raise ValueError("Source groups overlap between calibration and held-out test")
    if frame.path.duplicated().any() or ("sha256" in frame and frame.sha256.duplicated().any()):
        raise ValueError("Duplicate images in manifest")
    provenance_file = args.manifest.parent / "provenance.json"
    provenance = json.loads(provenance_file.read_text()) if provenance_file.exists() else {"dataset": "local user-labeled dataset", "limitations": []}
    cfg = load_app_config()
    specs = [spec for spec in cfg.models if spec.source in args.sources] if args.sources else [spec for spec in cfg.models if spec.enabled]
    if args.sources and set(args.sources) != {spec.source for spec in specs}:
        raise ValueError("Every requested source must exist in the model registry")
    started = time.monotonic()
    targets = []
    selected_rows = []
    excluded = []
    detector = FaceDetector(**asdict(cfg.face_detection))
    for index, row in frame.iterrows():
        with Image.open(row.path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb.thumbnail((1600, 1600))
            faces = detector.detect_faces(rgb)
        if len(faces) != 1:
            excluded.append({"path": row.path, "reason": f"expected exactly one detected face, found {len(faces)}"})
            continue
        targets.append(faces[0].crop)
        selected_rows.append(index)
    frame = frame.loc[selected_rows].reset_index(drop=True)
    # Keep paired groups to preserve the same class mix after detection exclusions.
    paired = set(frame.groupby("group").filter(lambda group: set(group.label) == {0, 1}).group)
    keep = [i for i, row in frame.iterrows() if row.group in paired]
    targets = [targets[i] for i in keep]
    frame = frame.iloc[keep].reset_index(drop=True)
    calibration = (frame.split == "calibration").to_numpy()
    test = (frame.split == "test").to_numpy()
    if frame[calibration].group.nunique() < 10 or frame[test].group.nunique() < 8:
        raise ValueError("Too few face-containing source groups after exclusions")
    predictions = {}
    for spec in specs:
        print(f"Running {spec.name} on {len(targets)} real benchmark face crops", flush=True)
        wrapper = ModelWrapper(spec)
        wrapper.load()
        predictions[spec.name] = wrapper.predict_proba(targets, batch_size=2)
        del wrapper
    names = list(predictions)
    raw = np.column_stack([predictions[name] for name in names])
    labels = frame.label.to_numpy()
    groups = frame.group.to_numpy()
    oof = np.zeros_like(raw[calibration])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    for train_indices, validation_indices in splitter.split(raw[calibration], labels[calibration], groups[calibration]):
        for column in range(len(names)):
            params = fit_platt(raw[calibration][train_indices, column], labels[calibration][train_indices])
            oof[validation_indices, column] = calibrate_probability(raw[calibration][validation_indices, column], params)
    weights = fit_weights(oof, labels[calibration])
    parameters = {name: {**fit_platt(raw[calibration, column], labels[calibration]),
        "weight": float(weights[column]), "fingerprint": model_fingerprint(specs[column]),
        "source": specs[column].source, "revision": specs[column].revision}
        for column, name in enumerate(names)}
    calibrated = np.column_stack([calibrate_probability(raw[:, column], parameters[name]) for column, name in enumerate(names)])
    fused = calibrated @ weights
    curves = {**predictions, "Equal-weight mean": raw.mean(axis=1), "Fitted ensemble": fused}
    rows = []
    for name, scores in curves.items():
        measured = metrics(labels[test], scores[test])
        measured["auc_95_group_bootstrap"] = group_auc_interval(labels[test], scores[test], groups[test])
        rows.append({"name": name, **measured})
    held_out = next(row for row in rows if row["name"] == "Fitted ensemble")
    # A fixed review policy, not a threshold tuned on the held-out test.
    minimum_side = min(min(target.size) for index, target in enumerate(targets) if calibration[index])
    quantization = []
    for path in frame.path:
        with Image.open(path) as source:
            quantization.append(jpeg_quantization_mean(source))
    fitting_quantization = [value for index, value in enumerate(quantization) if calibration[index] and value is not None]
    maximum_quantization = max(fitting_quantization) if fitting_quantization else None
    review = np.array([bool(assess_review_reasons(float(score), (.4, .6),
        [{name: float(raw[index, column]) for column, name in enumerate(names)}],
        {name: parameters[name]["weight"] for name in names}, [targets[index].size],
        minimum_face_side=minimum_side, jpeg_quantization=quantization[index], maximum_jpeg_quantization=maximum_quantization))
        for index, score in enumerate(fused)])
    covered = test & ~review
    held_out["automatic_coverage"] = float((~review[test]).mean())
    held_out["review_count"] = int(review[test].sum())
    held_out["accuracy_on_automatic_decisions"] = float(accuracy_score(labels[covered], fused[covered] >= 0.5)) if covered.any() else None
    artifact = {"schema_version": 1, "status": "experimental", "created_at": datetime.now(timezone.utc).isoformat(),
        "review_policy_version": REVIEW_POLICY_VERSION,
        "preprocessing_fingerprint": preprocessing_fingerprint(cfg.face_detection),
        "artifact_id": hashlib.sha256((args.manifest.read_text() + json.dumps(parameters, sort_keys=True)).encode()).hexdigest()[:16],
        "dataset": provenance.get("dataset"), "dataset_revision": provenance.get("revision"),
        "models": parameters, "held_out": held_out, "threshold": 0.5, "uncertain_low": 0.4, "uncertain_high": 0.6,
        "calibration_groups": int(frame[calibration].group.nunique()), "test_groups": int(frame[test].group.nunique()),
        "calibration_samples": int(calibration.sum()), "test_samples": int(test.sum()),
        "limitations": provenance.get("limitations", []) + ["Exploratory weights fitted on a small face-only sample; broader validation is required before a production accuracy claim."]}
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")
    write_input_scope(frame.loc[calibration, "path"].tolist(), [target.size for index, target in enumerate(targets) if calibration[index]],
                      artifact_path=args.artifact, output=args.artifact.parent / "input_scope.json")
    report = {"provenance": provenance, "artifact": artifact, "held_out_metrics": rows,
              "detection_exclusions": excluded, "elapsed_seconds": time.monotonic() - started}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    render_summary(args.output / "report.json", args.output / "summary.html")
    pd.DataFrame(rows).to_csv(args.output / "metrics.csv", index=False)
    for column, name in enumerate(names):
        frame[f"raw:{name}"] = raw[:, column]
        frame[f"calibrated:{name}"] = calibrated[:, column]
    frame["ensemble"] = fused
    frame["review_required"] = review
    frame.to_csv(args.output / "predictions.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for index, (name, scores) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(labels[test], scores[test])
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(labels[test], scores[test]):.3f})", color=str(0.12 + index * 0.19), linestyle=['-', '--', ':', '-.'][index % 4])
    axes[0].plot([0, 1], [0, 1], color="0.8", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out source groups · ROC")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].barh([name.replace(" (WACV 2026)", "") for name in names], weights, color="0.25")
    axes[1].set(xlim=(0, 1), xlabel="Fitted weight", title="Weights fitted on calibration groups only")
    figure.savefig(args.output / "evaluation.png", dpi=180)
    plt.close(figure)
    print(json.dumps({"weights": {name: params["weight"] for name, params in parameters.items()}, "held_out": held_out,
                      "groups": {"calibration": artifact["calibration_groups"], "test": artifact["test_groups"]}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
