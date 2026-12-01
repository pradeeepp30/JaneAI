"""Ensemble probability fusion, disagreement metric, and verdict classification."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class VerdictResult:
    """Fused ensemble probability, disagreement, and thresholded verdict."""

    p_fake: float
    verdict: str
    disagreement_std: float
    fusion_method: str


def soft_vote(probs_by_model: Mapping[str, float]) -> float:
    """Compute unweighted arithmetic mean of ``p_fake`` across models."""
    if not probs_by_model:
        raise ValueError("Cannot fuse empty per-model probabilities.")
    values = [float(v) for v in probs_by_model.values()]
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Probabilities must be finite values in [0, 1]")
    return float(np.clip(np.mean(values), 0.0, 1.0))


def weighted_vote(
    probs_by_model: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    """Compute weighted mean of ``p_fake`` across models using registry weights."""
    if not probs_by_model:
        raise ValueError("Cannot fuse empty per-model probabilities.")

    num = 0.0
    denom = 0.0
    for model_name, prob in probs_by_model.items():
        w = float(weights.get(model_name, 1.0))
        if not np.isfinite(prob) or not 0 <= prob <= 1:
            raise ValueError("Probabilities must be finite values in [0, 1]")
        if not np.isfinite(w) or w < 0:
            raise ValueError(f"Negative weight {w} for model '{model_name}'.")
        num += w * float(prob)
        denom += w

    if denom <= 0.0:
        raise ValueError("Total fusion weight must be positive.")
    return float(np.clip(num / denom, 0.0, 1.0))


def load_stacking_artifact(meta_path: Path | str) -> tuple[object, list[str] | None]:
    """Load a fitted scikit-learn stacking meta-classifier from ``meta.pkl``."""
    path = Path(meta_path)
    if not path.is_file():
        raise FileNotFoundError(f"Stacking meta-classifier not found: {path}")

    with path.open("rb") as fh:
        artifact = pickle.load(fh)

    if isinstance(artifact, dict) and "model" in artifact:
        feature_names = artifact.get("feature_names")
        return artifact["model"], list(feature_names) if feature_names else None
    return artifact, None


def stacking_vote(
    probs_by_model: Mapping[str, float],
    meta_path: Path | str,
) -> float:
    """Predict fused ``p_fake`` using a trained LogisticRegression meta-classifier."""
    if not probs_by_model:
        raise ValueError("Cannot fuse empty per-model probabilities.")

    meta_model, feature_names = load_stacking_artifact(meta_path)
    if feature_names:
        missing = [name for name in feature_names if name not in probs_by_model]
        if missing:
            raise ValueError(
                f"Stacking meta-model expects predictions from {feature_names}, missing: {missing}."
            )
        ordered = [float(probs_by_model[name]) for name in feature_names]
    else:
        ordered = [float(probs_by_model[name]) for name in sorted(probs_by_model)]

    features = np.asarray([ordered], dtype=np.float64)
    if hasattr(meta_model, "predict_proba"):
        proba = meta_model.predict_proba(features)
        classes = getattr(meta_model, "classes_", np.array([0, 1]))
        fake_col = int(np.where(classes == 1)[0][0]) if 1 in classes else -1
        return float(np.clip(proba[0, fake_col], 0.0, 1.0))
    pred = float(meta_model.predict(features)[0])
    return float(np.clip(pred, 0.0, 1.0))


def compute_disagreement(probs_by_model: Mapping[str, float]) -> float:
    """Compute standard deviation of ``p_fake`` across models."""
    if len(probs_by_model) <= 1:
        return 0.0
    values = [float(v) for v in probs_by_model.values()]
    return float(np.std(values, ddof=0))


def classify_verdict(
    p_fake: float,
    threshold: float = 0.50,
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
) -> str:
    """Map fused ``p_fake`` into 'Likely Fake', 'Likely Real', or 'Uncertain'."""
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in (p_fake, threshold, uncertain_low, uncertain_high)):
        raise ValueError("Scores, threshold, and review band must be finite values in [0, 1]")
    if uncertain_low > uncertain_high:
        raise ValueError(f"Invalid uncertain band: [{uncertain_low}, {uncertain_high}].")
    if uncertain_low <= p_fake <= uncertain_high:
        return "Uncertain"
    return "Likely Fake" if p_fake >= threshold else "Likely Real"


def fuse_predictions(
    probs_by_model: Mapping[str, float],
    method: str = "weighted_vote",
    weights: Mapping[str, float] | None = None,
    meta_path: Path | str | None = None,
    threshold: float = 0.50,
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
    calibration_path: Path | str | None = None,
    calibration_artifact: dict | None = None,
) -> VerdictResult:
    """Fuse per-model ``p_fake`` scores, compute disagreement, and classify verdict."""
    norm_method = method.strip().lower()
    degraded = False
    if norm_method == "calibrated_vote":
        from src.models.calibration import DEFAULT_ARTIFACT, apply_calibration, read_artifact
        artifact = calibration_artifact or read_artifact(calibration_path or DEFAULT_ARTIFACT)
        fused, details = apply_calibration(probs_by_model, artifact)
        degraded = bool(details["missing_models"])
    elif norm_method == "soft_vote":
        fused = soft_vote(probs_by_model)
    elif norm_method == "weighted_vote":
        fused = weighted_vote(probs_by_model, weights or {})
    elif norm_method == "stacking":
        if meta_path is None:
            raise ValueError("meta_path is required when fusion method is 'stacking'.")
        fused = stacking_vote(probs_by_model, meta_path)
    else:
        raise ValueError(f"Unknown fusion method '{method}'. Expected soft_vote, weighted_vote, or stacking.")

    std = compute_disagreement(probs_by_model)
    verdict = classify_verdict(
        fused,
        threshold=threshold,
        uncertain_low=uncertain_low,
        uncertain_high=uncertain_high,
    )
    if degraded:
        verdict = "Uncertain"
    return VerdictResult(
        p_fake=fused,
        verdict=verdict,
        disagreement_std=std,
        fusion_method=norm_method,
    )
