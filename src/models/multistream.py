"""Independent image assessment from a fitted, versioned set of detector streams."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from scipy.special import softmax

from src.models.registry import PROJECT_ROOT

logger = logging.getLogger(__name__)
PROFILE = PROJECT_ROOT / "config/multistream.json"
VERSION = 1
CLASSES = ("Likely authentic", "Fully AI-generated", "Locally manipulated", "Mixed manipulation")
EDIT_METHODS = ("AI editing", "Traditional editing")
PIXEL_LOCAL = frozenset({"trufor", "catnet", "srm"})
STREAM_NAMES = ("global", "trufor", "catnet", "srm", "agreement", "provenance")


def ready(signature: str, features: dict[str, float]) -> dict:
    if not signature or not features or not np.isfinite(list(features.values())).all():
        raise ValueError("Invalid stream features or signature.")
    return {"status": "available", "signature": signature, "features": features}


def unavailable(reason: str, status: str = "unavailable") -> dict:
    return {"status": status, "reason": reason}


def stream_signature(streams: dict, names: list[str]) -> dict:
    """Bind feature names and detector protocol to the calibration artifact."""
    signature = {}
    if len(set(names)) != len(names) or not set(names) <= set(STREAM_NAMES):
        raise ValueError("Unknown or duplicate streams in calibration.")
    for name in names:
        stream = streams.get(name, {})
        if stream.get("status") != "available":
            raise ValueError(f"Required stream {name} did not provide evidence.")
        signature[name] = {"signature": stream["signature"], "fields": sorted(stream["features"])}
    return signature


def feature_vector(streams: dict, names: list[str]) -> np.ndarray:
    values = []
    for name in names:
        features = streams[name]["features"]
        values.extend(features[field] for field in sorted(features))
    vector = np.asarray(values, dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite fusion features.")
    return vector


def score_profile(profile: dict, features: np.ndarray, class_count: int = len(CLASSES)) -> np.ndarray:
    coefficients = np.asarray(profile["coefficients"], dtype=float)
    bias = np.asarray(profile["intercept"], dtype=float)
    temperature = float(profile["temperature"])
    if (coefficients.shape != (class_count, features.size) or bias.shape != (class_count,)
            or not np.isfinite(coefficients).all() or not np.isfinite(bias).all()
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid fusion parameters.")
    logits = (coefficients @ features + bias) / temperature
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite fusion logits.")
    return softmax(logits)


def assess_editing_method(profile: dict, streams: dict) -> dict:
    method = profile.get("editing_method_profile") or {}
    if "cutoff" not in method:
        return {}
    try:
        names = method["streams"]
        cutoff = float(method["cutoff"])
        if (tuple(method["classes"]) != EDIT_METHODS or not 0 <= cutoff <= 1
                or "provenance" in names or not PIXEL_LOCAL.intersection(names)
                or stream_signature(streams, names) != method["signature"]):
            return {}
        probabilities = score_profile(method, feature_vector(streams, names), len(EDIT_METHODS))
        winner = int(probabilities.argmax())
        if probabilities[winner] >= cutoff:
            return {"editing_method": EDIT_METHODS[winner],
                    "editing_method_probabilities": dict(zip(EDIT_METHODS, probabilities.tolist()))}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        logger.info("Editing method profile unavailable: %s", exc)
    return {}


def assess(streams: dict, localizations: dict, path: Path | None = None) -> dict:
    """Abstain for unsupported feature sets, while returning independent evidence."""
    path = PROFILE if path is None else path
    result = {"classification": "Inconclusive", "streams": streams, "localizations": localizations,
              "editing_method": "Undetermined"}
    if not path.is_file():
        return {**result, "reason": "No held-out calibrated profile is installed for multi-stream fusion."}
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        payload = {key: value for key, value in profile.items() if key != "profile_id"}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        if digest != profile.get("profile_id"):
            raise ValueError("The fitted profile checksum differs.")
        names = profile["streams"]
        cutoff = float(profile["cutoff"])
        if (profile["version"] != VERSION or tuple(profile["classes"]) != CLASSES
                or "global" not in names or not PIXEL_LOCAL.intersection(names) or not 0 <= cutoff <= 1):
            raise ValueError("Unsupported fusion calibration profile.")
        if stream_signature(streams, names) != profile["signature"]:
            raise ValueError("The active detector protocols differ from the fitted profile.")
        probabilities = score_profile(profile, feature_vector(streams, names))
        winner = int(probabilities.argmax())
        result.update(probabilities=dict(zip(CLASSES, probabilities.tolist())), used_streams=names,
                      profile_id=profile["profile_id"], cutoff=cutoff)
        if probabilities[winner] < cutoff:
            return {**result, "reason": "The strongest class score falls below the held-out acceptance cutoff."}
        if CLASSES[winner] == "Locally manipulated":
            result.update(assess_editing_method(profile, streams))
        return {**result, "classification": CLASSES[winner],
                "reason": "The active detector streams match the fitted profile and meet its acceptance cutoff."}
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        logger.info("Multi-stream profile unavailable: %s", exc)
        return {**result, "reason": f"Calibrated fusion unavailable. {exc}"}


def provenance_stream(properties: dict) -> dict:
    """Separate editable declarations from trusted signed source assertions."""
    credentials = properties.get("credentials") or {}
    status = credentials.get("status", "unavailable")
    has_editor = any(item.get("source") == "EXIF software" for item in properties.get("findings", []))
    assertions = {str(item.get("digitalSourceType", "")).rsplit("/", 1)[-1].lower()
                  for item in credentials.get("actions", []) if status == "trusted"}
    if status not in {"trusted", "valid", "invalid", "not_present"}:
        return {**unavailable("Provenance could not be verified for this upload."),
                "credentials_status": status, "exif_editor_declared": has_editor}
    return {**ready("exif-editor-c2pa-trusted-actions-v1", {
        "exif_editor_declared": float(has_editor),
        "trusted_capture": float("digitalcapture" in assertions),
        "trusted_trained_algorithmic": float("trainedalgorithmicmedia" in assertions),
        "trusted_composite": float("compositewithtrainedalgorithmicmedia" in assertions),
    }), "credentials_status": status,
        "reason": "EXIF declarations are editable. Signed source types are taken from trusted Content Credentials."}
