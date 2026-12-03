"""Fingerprint-checked stacking of whole-image and face-specific detector evidence."""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from src.models.calibration import model_fingerprint, preprocessing_fingerprint
from src.models.registry import PROJECT_ROOT, load_app_config, resolve_project_path

DEFAULT_COMBINED = PROJECT_ROOT / "config/combined.json"
WHOLE_ARCHITECTURES = {"dda", "bfree"}
FACE_ARCHITECTURES = {"gend_pe", "gend_clip"}


@lru_cache(maxsize=16)
def _file_hash(path: str, modified: int, size: int) -> str:
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
        return digest.hexdigest()


def combined_fingerprint(spec) -> str:
    """Include adapter label metadata and local weights, beyond the Hub revision."""
    payload = {"base": model_fingerprint(spec)}
    paths = []
    if spec.architecture == "dda":
        paths.append(PROJECT_ROOT / "config/model_configs/dda.json")
    if spec.architecture == "bfree":
        root = resolve_project_path(spec.source)
        paths.extend([root / "config.json", root / "model.safetensors"])
    for path in paths:
        stat = path.stat()
        payload[path.name] = _file_hash(str(path), stat.st_mtime_ns, stat.st_size)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def read_combined(path: Path = DEFAULT_COMBINED, *, allow_missing: bool = False) -> dict:
    artifact = json.loads(path.read_text(encoding="utf8"))
    if artifact.get("schema_version") != 1 or artifact.get("method") != "logistic_stack":
        raise ValueError("Unsupported combined calibration artifact")
    cfg = load_app_config()
    specs = {spec.name: spec for spec in cfg.models}
    if artifact["preprocessing_fingerprint"] != preprocessing_fingerprint(cfg.face_detection):
        raise ValueError("Combined detector preprocessing changed")
    for name, entry in artifact["models"].items():
        try:
            fingerprint = combined_fingerprint(specs[name]) if name in specs else None
        except FileNotFoundError:
            if not allow_missing:
                raise
            fingerprint = None
        if allow_missing and fingerprint != entry["fingerprint"]:
            artifact.setdefault("unavailable_models", []).append(name)
        elif fingerprint != entry["fingerprint"]:
            raise ValueError(f"Combined detector definition changed: {name}")
        if not isinstance(entry["coefficient"], (int, float)) or not math.isfinite(entry["coefficient"]) or entry["coefficient"] < 0:
            raise ValueError("Combined coefficients must be finite and nonnegative")
        if entry["scope"] not in {"image", "face"}:
            raise ValueError("Unknown detector input scope")
    if not all(math.isfinite(artifact[key]) for key in ("intercept", "has_face_coefficient")):
        raise ValueError("Invalid combined calibration intercept")
    return artifact


def apply_combined(probabilities: dict[str, float], has_face: bool, artifact: dict) -> tuple[float, dict]:
    value = artifact["intercept"] + artifact["has_face_coefficient"] * int(has_face)
    missing, neutral, coefficients, contributions = [], [], {}, {}
    for name, entry in artifact["models"].items():
        coefficient = entry["coefficient"]
        if name not in probabilities:
            neutral.append(name)
            if coefficient > 1e-8 and (entry["scope"] == "image" or has_face):
                missing.append(name)
            continue
        probability = probabilities[name]
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid detector probability")
        contribution = coefficient * float(logit(np.clip(probability, 1e-6, 1 - 1e-6)))
        coefficients[name] = coefficient
        contributions[name] = contribution
        value += contribution
    return float(expit(value)), {"status": "degraded" if missing else "experimental",
        "method": "logistic_stack", "coefficients": coefficients, "logit_contributions": contributions,
        "intercept": artifact["intercept"], "has_face_contribution": artifact["has_face_coefficient"] * int(has_face),
        "weights": {}, "calibrated_probabilities": {}, "missing_models": missing,
        "neutral_missing_features": neutral, "artifact_id": artifact["artifact_id"],
        "dataset": artifact["dataset"], "limitations": artifact["limitations"]}
