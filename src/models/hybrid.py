"""Optional held-out calibrated image taxonomy. Metadata and diagnostics are excluded."""
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from src.models.registry import PROJECT_ROOT

CLASSES = (
    "Likely authentic", "Fully AI-generated", "AI-edited",
    "Traditionally manipulated", "Mixed manipulation",
)
PROFILE = PROJECT_ROOT / "config/hybrid.json"
FEATURES = ("synthesis_face", "trufor", "sota_top", "fused_opensdi", "fused_sofake", "mvssnet")


def feature_vector(result):
    evidence = result.get("local_edits") or {}
    if result.get("errors") or result.get("calibration", {}).get("missing_models") or evidence.get("status") != "completed":
        raise ValueError("The taxonomy requires all configured detectors to complete.")
    scores = {entry["feature"]: entry["score"] for entry in evidence.get("detectors", [])}
    scores.update({"mvssnet": item["score"] for item in result.get("forensics", {}).get("optional_models", [])
                   if item["name"] == "MVSS-Net" and "score" in item})
    vector = np.asarray([result["p_fake"], *(scores[name] for name in FEATURES[1:])], dtype=float)
    if not np.isfinite(vector).all() or np.any((vector < 0) | (vector > 1)):
        raise ValueError("Invalid taxonomy input scores.")
    return vector


def profile_signature(result):
    return {
        "synthesis": result.get("calibration", {}).get("artifact_id"),
        "local": (result.get("local_edits") or {}).get("profile_id"),
        "fusion": result.get("fusion_used"),
        "device": (result.get("local_edits") or {}).get("device"),
        "mvssnet": next((item.get("weights_sha256") for item in result.get("forensics", {}).get("optional_models", [])
                         if item["name"] == "MVSS-Net"), None),
    }


def assess_hybrid(result, path: Path = PROFILE):
    fallback = {"classification": "Inconclusive"}
    if not path.is_file():
        return {**fallback, "reason": "There is no fitted taxonomy profile for these five image types. See the synthesis and local-edit results below."}
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        if (profile["signature"] != profile_signature(result) or tuple(profile["features"]) != FEATURES
                or tuple(profile["classes"]) != CLASSES or not 0 <= profile["cutoff"] <= 1
                or not 0 < profile["temperature"] < float("inf")):
            raise ValueError("The fitted profile does not match the active detectors.")
        logits = np.asarray(profile["coefficients"]) @ feature_vector(result) + np.asarray(profile["intercept"])
        if logits.shape != (len(CLASSES),) or not np.isfinite(logits).all():
            raise ValueError("The fitted profile has invalid coefficients.")
        probabilities = softmax(logits / profile["temperature"])
        winner = int(probabilities.argmax())
        return {
            "classification": CLASSES[winner] if probabilities[winner] >= profile["cutoff"] else "Inconclusive",
            "reason": "Classification uses the fitted validation profile and its abstention cutoff.",
            "probabilities": dict(zip(CLASSES, probabilities.tolist())),
            "cutoff": profile["cutoff"],
        }
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return {**fallback, "reason": f"The taxonomy profile or detector inputs are unavailable. {exc}"}
