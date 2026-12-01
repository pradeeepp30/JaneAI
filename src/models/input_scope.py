"""Observed input bounds from fitting images; these are scope checks, not accuracy guarantees."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from PIL import Image

from src.models.calibration import DEFAULT_ARTIFACT, read_artifact
from src.models.registry import PROJECT_ROOT

DEFAULT_SCOPE = PROJECT_ROOT / "config" / "input_scope.json"


def jpeg_quantization_mean(image: Image.Image) -> float | None:
    tables = getattr(image, "quantization", None)
    if image.format != "JPEG" or not tables:
        return None
    values = [value for table in tables.values() for value in table]
    return sum(values) / len(values) if values else None


def write_input_scope(paths: Sequence[str], region_sizes: Sequence[tuple[int, int]],
                      artifact_path: Path = DEFAULT_ARTIFACT, output: Path = DEFAULT_SCOPE) -> dict:
    """Use only fitting inputs and sizes. No labels or held-out performance enter these bounds."""
    if not paths or len(paths) != len(region_sizes):
        raise ValueError("One region size is required for every fitting image")
    artifact = read_artifact(artifact_path)
    quantization = []
    hashes = []
    for path in paths:
        hashes.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
        with Image.open(path) as image:
            value = jpeg_quantization_mean(image)
        if value is not None:
            quantization.append(value)
    profile = {"schema_version": 1, "status": "observed_bounds_only", "artifact_id": artifact["artifact_id"],
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "preprocessing_fingerprint": artifact["preprocessing_fingerprint"], "fitting_samples": len(paths),
        "fitting_image_hashes_sha256": hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest(),
        "minimum_face_side": min(min(size) for size in region_sizes),
        "maximum_jpeg_quantization_mean": max(quantization) if quantization else None,
        "jpeg_samples": len(quantization),
        "limitations": ["Observed minima and maxima are conservative scope bounds, not statistical accuracy guarantees.",
            "JPEG table strength is encoder-dependent; non-JPEG files can still contain earlier compression artifacts.",
            "Passing these checks does not establish that an image is in the model's training distribution."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8")
    return profile


def read_input_scope(artifact: dict, path: Path = DEFAULT_SCOPE, artifact_path: Path = DEFAULT_ARTIFACT) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("Malformed input-scope profile")
    if profile.get("schema_version") != 1 or profile.get("artifact_id") != artifact["artifact_id"]:
        raise ValueError("Input-scope profile does not match the fitted ensemble")
    if profile.get("artifact_sha256") != hashlib.sha256(artifact_path.read_bytes()).hexdigest():
        raise ValueError("Calibration artifact changed after input-scope profiling")
    if profile.get("preprocessing_fingerprint") != artifact["preprocessing_fingerprint"]:
        raise ValueError("Input-scope preprocessing does not match")
    minimum = profile.get("minimum_face_side")
    quantization = profile.get("maximum_jpeg_quantization_mean")
    if not isinstance(minimum, int) or not 1 <= minimum <= 10000:
        raise ValueError("Invalid observed face-resolution bound")
    if quantization is not None and (not isinstance(quantization, (int, float)) or not 0 < quantization <= 65535):
        raise ValueError("Invalid observed JPEG quantization bound")
    return profile
