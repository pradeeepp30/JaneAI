"""Versioned JSON ensemble calibration with strict provenance and input checks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.special import expit, logit

from src.models.registry import PROJECT_ROOT

DEFAULT_ARTIFACT = PROJECT_ROOT / "config" / "ensemble.json"


def preprocessing_fingerprint(config) -> str:
    from dataclasses import asdict
    payload = {"face_detection": asdict(config), "max_image_side": 1600, "policy": "single-face-v1"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def model_fingerprint(spec) -> str:
    payload = {key: getattr(spec, key) for key in ("source", "revision", "architecture", "fake_labels", "real_labels")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def read_artifact(path: Path | str = DEFAULT_ARTIFACT) -> dict:
    """Reject malformed calibration rather than silently applying arbitrary weights."""
    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")
    with Path(path).open(encoding="utf-8") as source:
        artifact = json.load(source, parse_constant=reject_constant)
    if not isinstance(artifact, dict) or artifact.get("schema_version") != 1 or not isinstance(artifact.get("models"), dict) or not artifact["models"]:
        raise ValueError("Unsupported or empty ensemble calibration artifact")
    if artifact.get("status") not in {"experimental", "validated"}:
        raise ValueError("Calibration status must be experimental or validated")
    total = 0.0
    for name, model in artifact["models"].items():
        if not isinstance(name, str) or not name or not isinstance(model, dict):
            raise ValueError("Malformed model calibration entry")
        values = [model.get(key) for key in ("weight", "slope", "intercept")]
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite calibration coefficients for {name}")
        if model["weight"] < 0 or model["slope"] < 0:
            raise ValueError("Calibration may not invert label semantics or use negative weights")
        total += model["weight"]
    if not math.isclose(total, 1.0, abs_tol=1e-5):
        raise ValueError("Ensemble weights must sum to one")
    return artifact


def calibrate_probability(probability: float | np.ndarray, model: Mapping) -> np.ndarray:
    values = np.asarray(probability, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1]")
    return expit(model["slope"] * logit(np.clip(values, 1e-6, 1 - 1e-6)) + model["intercept"])


def apply_calibration(probabilities: Mapping[str, float], artifact: dict) -> tuple[float, dict]:
    """Renormalize surviving fitted weights, and explicitly mark missing models."""
    expected = {name for name, params in artifact["models"].items() if params["weight"] > 1e-8}
    missing = sorted(expected - probabilities.keys())
    used = {name: params for name, params in artifact["models"].items()
            if name in probabilities and params["weight"] > 1e-8}
    total = sum(params["weight"] for params in used.values())
    if total <= 0:
        raise ValueError("No models from the fitted ensemble are available")
    calibrated = {name: float(calibrate_probability(probabilities[name], params)) for name, params in used.items()}
    weights = {name: params["weight"] / total for name, params in used.items()}
    result = sum(calibrated[name] * weights[name] for name in used)
    return float(result), {"status": "degraded" if missing else artifact.get("status", "experimental"),
        "calibrated_probabilities": calibrated, "weights": weights, "missing_models": missing,
        "dataset": artifact.get("dataset"), "artifact_id": artifact.get("artifact_id"),
        "held_out": artifact.get("held_out"),
        "held_out_review_policy": artifact.get("review_policy_version", "face-review-v1"),
        "limitations": artifact.get("limitations", [])}
