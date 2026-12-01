"""Evaluate official local detectors on the prepared external test-only probe."""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.detectivesam import DetectiveSAM
from src.models.edit_ensemble import apply_edit_review, read_edit_ensemble
from src.models.fused import FusedDetector
from src.models.local_edits import LocalEditDetector, read_local_profile
from src.models.mvssnet import MVSSNet, sha256


def mask_iou(path, prediction, size):
    with Image.open(path) as source:
        truth = np.asarray(source.convert("L").resize(size, Image.Resampling.NEAREST)) > 127
    binary = cv2.resize(prediction, size) >= .5
    return float((truth & binary).sum() / max(1, (truth | binary).sum()))


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cohort"], row["model"]].append(row)
    results = []
    for (cohort, model), group in grouped.items():
        y = np.asarray([r["label"] for r in group])
        score = np.asarray([r["score"] for r in group])
        predicted = np.asarray([r["flag"] for r in group], dtype=bool)
        precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, average="binary", zero_division=0)
        ious = [r["iou"] for r in group if r["iou"] is not None]
        results.append(dict(cohort=cohort, model=model, positives=int(y.sum()), negatives=int((1-y).sum()),
                            missed=int(((y == 1) & ~predicted).sum()), false_alarms=int(((y == 0) & predicted).sum()),
                            precision=float(precision) if y.sum() else None, recall=float(recall) if y.sum() else None,
                            f1=float(f1) if len(set(y)) == 2 else None,
                            auroc=float(roc_auc_score(y, score)) if len(set(y)) == 2 else None,
                            mask_iou=float(np.mean(ious)) if ious else None, masks=len(ious),
                            median_seconds=float(np.median([r["seconds"] for r in group]))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/hybrid_probe/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/hybrid_probe"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        parser.error("This benchmark reproduces the pinned CUDA calibration protocol.")
    profile = read_edit_ensemble()
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    if not samples or len({row["sha256"] for row in samples}) != len(samples):
        raise ValueError("Empty fixture manifest or duplicate image hashes.")
    for sample in samples:
        if sha256(Path(sample["path"])) != sample["sha256"]:
            raise ValueError("Fixture differs from its recorded hash.")
    factories = {
        "trufor": (lambda: LocalEditDetector(device), read_local_profile()["review_threshold"]),
        "sota_top": (lambda: DetectiveSAM("sota", device), profile["test"]["sota_top"]["threshold"]),
        "fused_opensdi": (lambda: FusedDetector("opensdi", device), profile["test"]["fused_opensdi"]["threshold"]),
        "fused_sofake": (lambda: FusedDetector("sofake", device), profile["test"]["fused_sofake"]["threshold"]),
        "mvssnet": (lambda: MVSSNet(device), .5),
    }
    predictions = []
    vectors = [dict() for _ in samples]
    latencies = np.zeros(len(samples))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (create, threshold) in factories.items():
        started = time.perf_counter()
        detector = create()
        print(f"{name} loaded in {time.perf_counter()-started:.2f}s", flush=True)
        try:
            for index, row in enumerate(samples):
                with Image.open(row["path"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                start = time.perf_counter()
                out = detector.predict(image)
                torch.cuda.synchronize()
                duration = time.perf_counter() - start
                score = out["score"]
                vectors[index][name] = score
                if name != "mvssnet":
                    latencies[index] += duration
                label = int(row["label"])
                iou = mask_iou(row["mask"], out["anomaly"], image.size) if label and row["mask"] else None
                predictions.append({**row, "label": label, "model": name, "score": score,
                                    "flag": score > threshold, "iou": iou, "seconds": duration})
        finally:
            detector.offload()
            del detector
            torch.cuda.empty_cache()
        print(f"{name} completed {len(samples)} images", flush=True)
        (args.output / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    for index, row in enumerate(samples):
        score, branches, _ = apply_edit_review(vectors[index], profile)
        predictions.append({**row, "label": int(row["label"]), "model": "fitted_local_review",
                            "score": score, "flag": any(branch["review_required"] for branch in branches.values()),
                            "iou": None, "seconds": float(latencies[index])})
    report = {"device": torch.cuda.get_device_name(), "rows": len(samples),
              "limitations": [
                "Small fixed test-only convenience cohorts. Viewer assets may be recompressed.",
                "CASIA may overlap the official MVSS-Net training source. Pretraining overlap is unknown.",
                "IMD2020 mirror is a processed inpainting subset, with no claim about real-world IMD performance.",
                "Single-label cohorts report counts rather than AUROC or F1. Mask IoU uses the fixed 0.5 mask cutoff.",
                "Latency measures warm per-image model inference, excluding I/O and map encoding.",
                "The local binary review thresholds came from prior validation. This probe fits no models.",
              ], "metrics": summarize(predictions)}
    (args.output / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
