"""Fit source-disjoint whole-image + face stacking and retain all test-domain failures."""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

from scripts.calibrate_ensemble import metrics
from src.data.faces import FaceDetector
from src.models.calibration import preprocessing_fingerprint
from src.models.combined import (FACE_ARCHITECTURES, WHOLE_ARCHITECTURES, apply_combined,
                                  combined_fingerprint)
from src.models.registry import load_app_config
from src.models.wrapper import ModelWrapper


def weighted_fit(values, labels, has_face, groups, domains):
    """Fixed regularization and group/domain balancing; test labels are never passed."""
    design = np.column_stack([logit(np.clip(np.nan_to_num(values, nan=.5), 1e-6, 1-1e-6)), has_face, np.ones(len(values))])
    weight = np.zeros(len(values))
    for domain in np.unique(domains):
        mask = domains == domain
        unique = np.unique(groups[mask])
        for group in unique:
            selected = mask & (groups == group)
            weight[selected] = 1 / (len(np.unique(domains)) * len(unique) * selected.sum())
    def objective(parameters):
        return log_loss(labels, expit(design @ parameters), sample_weight=weight, labels=[0, 1]) + .002 * np.sum(parameters**2)
    result = minimize(objective, np.r_[np.full(values.shape[1], .25), 0., 0.], method="L-BFGS-B",
        bounds=[(0, 5)]*values.shape[1] + [(-10, 10), (-10, 10)], options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Stack fitting failed: {result.message}")
    return result.x


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_app_config()
    specs = [s for s in cfg.models if s.architecture in WHOLE_ARCHITECTURES | FACE_ARCHITECTURES]
    out = Path("results/combined_evaluation")
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv("results/gpu_candidates/predictions.csv", dtype={"group": str})
    face = old[old.variant == "original"].copy()
    face["domain"] = "face_manipulation"
    face["group"] = "face:" + face.group
    viral = pd.read_csv("data/viral_benchmark/manifest.csv", dtype={"group": str})
    viral["domain"] = "viral_images"
    probe = pd.read_csv("data/external_probe/manifest.csv")
    probe["domain"], probe["split"], probe["group"] = "synthetic_probe", "test", "probe:" + probe.sha256
    data = pd.concat([part[["path", "sha256", "group", "split", "label", "domain"]] for part in [face, viral, probe]], ignore_index=True)
    if data.sha256.duplicated().any() or set(data[data.split == "calibration"].group) & set(data[data.split == "test"].group):
        raise ValueError("Image duplicates or source overlap")
    plan = {"manifest_sha256": hashlib.sha256(data.to_csv(index=False).encode()).hexdigest(),
        "models": {s.name: combined_fingerprint(s) for s in specs}, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "precision": "float32; TF32 disabled", "seed": 2028,
        "bfree_identical_view_reuse": True,
        "protocol": "Nonnegative logistic stack, fixed L2=.002, source/domain-balanced fitting. Whole-image native transforms, largest model score across all faces. Missing face branches are neutral logit features plus a presence indicator. Test labels never enter fitting.",
        "preprocessing_fingerprint": preprocessing_fingerprint(cfg.face_detection)}
    plan_file = out / "experiment.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Experiment changed; retain the old results and use a different directory")
    plan_file.write_text(json.dumps(plan, indent=2))
    images, faces, records = [], [], []
    detector = FaceDetector(**asdict(cfg.face_detection))
    for _, row in data.iterrows():
        if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
            raise ValueError("Image bytes changed")
        with Image.open(row.path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1600, 1600))
        detected = detector.detect_faces(image)
        images.append(image)
        faces.append([face.crop for face in detected])
        records.append({"has_face": bool(detected), "face_count": len(detected), "width": image.width, "height": image.height})
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    for column in records[0]:data[column] = [record[column] for record in records]
    whole_cache_path = Path("results/whole_candidates/predictions.csv")
    whole_metadata_path = Path("results/whole_candidates/metadata.json")
    whole_cache = pd.read_csv(whole_cache_path) if whole_cache_path.exists() else pd.DataFrame()
    cache_metadata = json.loads(whole_metadata_path.read_text()) if whole_metadata_path.exists() else {"models": {}}
    face_cache = old[old.variant == "original"].set_index("sha256")
    for index, spec in enumerate(specs):
        cache = out / f"model_{index}.csv"
        if cache.exists():
            saved = pd.read_csv(cache)
            if saved.sha256.tolist() != data.sha256.tolist():raise ValueError("Cache rows changed")
            data[spec.name] = saved.p_fake.to_numpy()
            continue
        print(f"CUDA {spec.name}", flush=True)
        scores = np.full(len(data), np.nan)
        pending = []
        known = whole_cache.set_index("sha256")[spec.name].to_dict() if spec.name in whole_cache and cache_metadata["models"].get(spec.name) == combined_fingerprint(spec) else {}
        for i, row in data.iterrows():
            if spec.architecture in WHOLE_ARCHITECTURES and row.sha256 in known:
                scores[i] = known[row.sha256]
            elif spec.architecture in FACE_ARCHITECTURES and row.sha256 in face_cache.index and len(faces[i]) == 1:
                previous = face_cache.loc[row.sha256]
                if faces[i][0].size != (previous.face_width, previous.face_height):
                    raise ValueError("Face crop geometry differs from the CUDA cache")
                scores[i] = previous[spec.name]
            elif spec.architecture in WHOLE_ARCHITECTURES or faces[i]:
                pending.append(i)
        wrapper = ModelWrapper(spec)
        wrapper.load()
        for done, i in enumerate(pending, 1):
            targets = [images[i]] if spec.architecture in WHOLE_ARCHITECTURES else faces[i]
            scores[i] = float(wrapper.predict_proba(targets, batch_size=1).max())
            if not np.isfinite(scores[i]):raise ValueError(f"Non-finite output from {spec.name}")
            if done % 30 == 0 or done == len(pending):print(f"{done}/{len(pending)}", flush=True)
        wrapper.offload()
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()
        data[spec.name] = scores
        data[["sha256"]].assign(p_fake=scores).to_csv(cache, index=False)
    names = [s.name for s in specs]
    fitting = (data.split == "calibration").to_numpy()
    raw, labels = data[names].to_numpy(), data.label.to_numpy()
    groups, domains, has_face = data.group.to_numpy(), data.domain.to_numpy(), data.has_face.to_numpy().astype(float)
    oof = np.zeros(fitting.sum())
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2028)
    for train, validation in splitter.split(raw[fitting], labels[fitting], groups[fitting]):
        parameters = weighted_fit(raw[fitting][train], labels[fitting][train], has_face[fitting][train], groups[fitting][train], domains[fitting][train])
        design = np.column_stack([logit(np.clip(np.nan_to_num(raw[fitting][validation], nan=.5), 1e-6, 1-1e-6)), has_face[fitting][validation], np.ones(len(validation))])
        oof[validation] = expit(design @ parameters)
    params = weighted_fit(raw[fitting], labels[fitting], has_face[fitting], groups[fitting], domains[fitting])
    artifact = {"schema_version": 1, "method": "logistic_stack", "dataset": "Public face sources + B-Free viral sources",
        "models": {s.name: {"fingerprint": combined_fingerprint(s), "coefficient": float(params[i]),
            "scope": "image" if s.architecture in WHOLE_ARCHITECTURES else "face"} for i, s in enumerate(specs)},
        "intercept": float(params[-1]), "has_face_coefficient": float(params[-2]),
        "preprocessing_fingerprint": plan["preprocessing_fingerprint"], "protocol": plan,
        "minimum_image_side": 128, "fit_images": int(fitting.sum()), "fit_groups": int(data[fitting].group.nunique()),
        "limitations": ["Experimental mixed-task stack fitted on a small source-disjoint public sample.",
            "Existing face and synthetic-probe test sets are reused for development diagnostics, not fresh validation.",
            "Viral test stories are source-disjoint; only 14 held-out stories with correlated web versions.",
            "Labels, identity independence and detector training-data overlap are not independently audited.",
            "No temporal video validation. B-Free has a nonprofit informational/research license."]}
    artifact["artifact_id"] = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:16]
    # Freeze parameters before calculating any held-out-label metrics.
    (out / "combined.json").write_text(json.dumps(artifact, indent=2))
    data["combined"] = [apply_combined({name: row[name] for name in names if pd.notna(row[name])}, bool(row.has_face), artifact)[0] for _, row in data.iterrows()]
    reports = {}
    for domain in sorted(data.domain.unique()):
        part = data[(data.domain == domain) & (data.split == "test")]
        reports[domain] = {"combined": metrics(part.label.to_numpy(), part.combined.to_numpy())}
        for name in names:
            valid = part[part[name].notna()]
            if valid.label.nunique() == 2:reports[domain][name] = metrics(valid.label.to_numpy(), valid[name].to_numpy())
    data.to_csv(out / "predictions.csv", index=False)
    report = {"experiment": plan, "artifact": artifact, "fitting_oof": metrics(labels[fitting], oof), "test": reports,
        "counts": data.groupby(["domain", "split", "label"]).size().to_dict().__str__()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":main()
