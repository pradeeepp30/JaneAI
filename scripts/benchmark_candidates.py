"""GPU-only, grouped fitting and locked evaluation of research detector candidates.

Fit calibration and nonnegative weights on fitting groups and fixed corruptions.
Never use test labels for fitting, model selection, or thresholds. Results and
per-image predictions are retained, including models that perform poorly.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

from scripts.calibrate_ensemble import fit_platt, group_auc_interval, metrics
from scripts.evaluate_robustness import VARIANTS, transform_image
from src.data.faces import FaceDetector
from src.models.calibration import (apply_calibration, calibrate_probability, model_fingerprint,
                                    preprocessing_fingerprint, read_artifact)
from src.models.input_scope import write_input_scope
from src.models.registry import load_app_config
from src.models.review import REVIEW_POLICY_VERSION
from src.models.wrapper import ModelWrapper

CANDIDATE_ARCHITECTURES = {"gend_clip", "gend_pe", "community_forensics", "vit"}
CANDIDATE_SOURCES = {"yermandy/GenD_CLIP_L_14", "yermandy/GenD_PE_L",
    "OwensLab/commfor-model-384", "prithivMLmods/Deep-Fake-Detector-v2-Model"}


def robust_weights(probabilities: np.ndarray, labels: np.ndarray, variants: np.ndarray) -> np.ndarray:
    """Fixed objective: equal condition mean + 0.5 worst-condition log loss + L2 prior."""
    prior = np.full(probabilities.shape[1], 1 / probabilities.shape[1])
    masks = [variants == name for name in VARIANTS]
    def objective(weights):
        scores = probabilities @ weights
        losses = [log_loss(labels[mask], scores[mask], labels=[0, 1]) for mask in masks]
        return np.mean(losses) + .5 * max(losses) + .01 * np.sum((weights - prior) ** 2)
    result = minimize(objective, prior, method="SLSQP", bounds=[(0, 1)] * len(prior),
        constraints={"type": "eq", "fun": lambda values: values.sum() - 1},
        options={"ftol": 1e-9, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Robust weight fitting failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/candidate_benchmark/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/gpu_candidates"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--prior-artifact", type=Path, default=Path("config/archive/initial_ensemble.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; CPU fallback is deliberately disabled")
    torch.set_num_threads(4)
    torch.manual_seed(2027)
    np.random.seed(2027)
    # Float32, no autocast or TF32: record and preserve the numerical policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    frame = pd.read_csv(args.manifest, dtype={"group": str})
    if set(frame.split) != {"calibration", "test"} or not set(frame.label) == {0, 1}:
        raise ValueError("Manifest requires calibration/test and both real/fake labels")
    if set(frame[frame.split == "calibration"].group) & set(frame[frame.split == "test"].group):
        raise ValueError("Source groups cross the split boundary")
    if frame.sha256.duplicated().any() or frame.path.duplicated().any():
        raise ValueError("Duplicate image records")
    cfg = load_app_config()
    specs = [spec for spec in cfg.models if spec.source in CANDIDATE_SOURCES]
    if len(specs) != 4:
        raise ValueError("This preregistered experiment requires exactly four named candidates")
    prior = read_artifact(args.prior_artifact)
    plan = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "models": {s.name: model_fingerprint(s) for s in specs}, "variants": list(VARIANTS),
        "objective": "equal-condition mean logloss + 0.5 worst-condition logloss + 0.01 L2 equal-weight prior",
        "threshold": .5, "review_band": [.4, .6], "seed": 2027,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "precision": "float32; no autocast; TF32 disabled", "batch_size": args.batch_size,
        "preprocessing_fingerprint": preprocessing_fingerprint(cfg.face_detection),
        "prior_artifact_id": prior["artifact_id"]}
    plan_file = args.output / "experiment.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Experiment changed; choose a new output directory")
    plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps(plan), flush=True)
    detector = FaceDetector(**asdict(cfg.face_detection))
    targets, records, exclusions = [], [], []
    for variant in VARIANTS:
        for _, row in frame.iterrows():
            if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
                raise ValueError(f"Image changed: {row.path}")
            with Image.open(row.path) as image:
                transformed = transform_image(image, variant)
                transformed.thumbnail((1600, 1600))
                faces = detector.detect_faces(transformed)
            if len(faces) != 1:
                exclusions.append({"group": row.group, "variant": variant, "label": int(row.label),
                    "reason": f"Expected exactly one face, found {len(faces)}"})
                continue
            crop = faces[0].crop
            targets.append(crop)
            records.append({**row.to_dict(), "variant": variant, "face_width": crop.width,
                "face_height": crop.height, "jpeg_quantization_mean": transformed.info.get("scope_jpeg_quantization_mean")})
        print(f"Preprocessed {variant}; {len(targets)} regions", flush=True)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    data = pd.DataFrame(records)
    # Use the same paired groups across every condition; report all dropped groups.
    complete = set(data.groupby("group").filter(lambda group: len(group) == len(VARIANTS) * 2).group)
    keep = [index for index, row in data.iterrows() if row.group in complete]
    targets = [targets[index] for index in keep]
    data = data.iloc[keep].reset_index(drop=True)
    if data[data.split == "calibration"].group.nunique() < 15 or data[data.split == "test"].group.nunique() < 10:
        raise ValueError("Too few complete source groups after face detection")
    for column, spec in enumerate(specs):
        cache = args.output / f"model_{column}.csv"
        metadata = args.output / f"model_{column}.json"
        if cache.exists() and metadata.exists():
            saved = pd.read_csv(cache)
            if list(saved.sha256) != list(data.sha256) or list(saved.variant) != list(data.variant):
                raise ValueError("Cached prediction rows changed")
            scores = saved.p_fake.to_numpy()
            print(f"Reusing recorded CUDA inference: {spec.name}", flush=True)
        else:
            print(f"CUDA inference: {spec.name}, {len(targets)} images", flush=True)
            torch.cuda.reset_peak_memory_stats()
            wrapper = ModelWrapper(spec, device=torch.device("cuda"))
            model_started = time.monotonic()
            wrapper.load()
            def progress(done, total):
                if done % 100 == 0 or done == total:
                    print(f"{spec.name}: {done}/{total}", flush=True)
            scores = wrapper.predict_proba(targets, batch_size=args.batch_size, progress_callback=progress)
            model_metadata = {"name": spec.name, "source": spec.source, "revision": spec.revision,
                "fingerprint": model_fingerprint(spec), "label_mapping": wrapper.label_mapping.summary(),
                "device": str(next(wrapper.model.parameters()).device),
                "seconds": time.monotonic() - model_started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
            wrapper.offload()
            del wrapper
            gc.collect()
            torch.cuda.empty_cache()
            data[["sha256", "variant"]].assign(p_fake=scores).to_csv(cache, index=False)
            metadata.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")
        data[spec.name] = scores
    names = [s.name for s in specs]
    raw = data[names].to_numpy()
    labels, groups, variants = data.label.to_numpy(), data.group.to_numpy(), data.variant.to_numpy()
    fitting, test = (data.split == "calibration").to_numpy(), (data.split == "test").to_numpy()
    oof = np.zeros_like(raw[fitting])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2027)
    for train_indices, validation_indices in splitter.split(raw[fitting], labels[fitting], groups[fitting]):
        for column in range(len(names)):
            params = fit_platt(raw[fitting][train_indices, column], labels[fitting][train_indices])
            oof[validation_indices, column] = calibrate_probability(raw[fitting][validation_indices, column], params)
    weights = robust_weights(oof, labels[fitting], variants[fitting])
    fitted = {name: {**fit_platt(raw[fitting, i], labels[fitting]), "weight": float(weights[i]),
        "fingerprint": model_fingerprint(specs[i])} for i, name in enumerate(names)}
    provenance = json.loads((args.manifest.parent / "provenance.json").read_text())
    artifact = {"schema_version": 1, "status": "experimental", "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": provenance["dataset"], "dataset_revision": provenance["revision"],
        "models": fitted, "preprocessing_fingerprint": plan["preprocessing_fingerprint"],
        "calibration_samples": int(fitting.sum() / len(VARIANTS)), "test_samples": int(test.sum() / len(VARIANTS)),
        "calibration_groups": int(data[fitting].group.nunique()), "test_groups": int(data[test].group.nunique()),
        "fitting_observations": int(fitting.sum()), "fitting_variants": list(VARIANTS),
        "review_policy_version": REVIEW_POLICY_VERSION, "protocol": plan,
        "limitations": provenance["limitations"] + ["Still experimental. Test results cannot establish universal or production robustness."]}
    artifact["artifact_id"] = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:16]
    # Freeze learned coefficients BEFORE examining test-label metrics.
    artifact_path = args.output / "ensemble.json"
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    ensemble = np.array([apply_calibration(dict(zip(names, row)), artifact)[0] for row in raw])
    previous = np.array([apply_calibration(dict(zip(names, row)), prior)[0] for row in raw])
    data["robust_ensemble"] = ensemble
    data["previous_ensemble"] = previous
    data["equal_mean"] = raw.mean(axis=1)
    evaluated = names + ["equal_mean", "previous_ensemble", "robust_ensemble"]
    reports, rows = {}, []
    for variant in VARIANTS:
        mask = test & (variants == variant)
        reports[variant] = {}
        for name in evaluated:
            probabilities = data[name].to_numpy()[mask]
            measured = metrics(labels[mask], probabilities)
            measured["auc_95_group_bootstrap"] = group_auc_interval(labels[mask], probabilities, groups[mask])
            reports[variant][name] = measured
            rows.append({"variant": variant, "model": name, **{k: v for k, v in measured.items() if not isinstance(v, list)}})
    artifact["held_out"] = reports["original"]["robust_ensemble"]
    artifact["held_out_conditions"] = {variant: reports[variant]["robust_ensemble"] for variant in VARIANTS}
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    originals = data[fitting & (variants == "original")]
    write_input_scope(originals.path.tolist(), list(zip(originals.face_width, originals.face_height)),
        artifact_path=artifact_path, output=args.output / "input_scope.json")
    data.to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(args.output / "metrics.csv", index=False)
    report = {"experiment": plan, "provenance": provenance, "artifact_id": artifact["artifact_id"],
        "weights": fitted, "test": reports, "exclusions": exclusions,
        "complete_groups": len(complete), "excluded_groups": sorted(set(frame.group) - complete),
        "test_source_images": artifact["test_samples"], "test_groups": artifact["test_groups"],
        "seconds": time.monotonic() - started, "limitations": artifact["limitations"]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"weights": fitted, "test_conditions": artifact["held_out_conditions"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
