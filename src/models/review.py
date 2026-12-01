"""Shared, explicit review policy for the API and offline evaluation."""
from __future__ import annotations

from typing import Mapping, Sequence

REVIEW_POLICY_VERSION = "face-review-v2"


def assess_review_reasons(
    score: float,
    review_band: tuple[float, float],
    raw_region_scores: Sequence[Mapping[str, float]],
    weights: Mapping[str, float],
    region_sizes: Sequence[tuple[int, int]],
    *,
    full_image: bool = False,
    missing_models: bool = False,
    video_without_validation: bool = False,
    minimum_face_side: int = 64,
    jpeg_quantization: float | None = None,
    maximum_jpeg_quantization: float | None = None,
    scope_unavailable: bool = False,
) -> list[str]:
    """Apply fixed scope/quality rules without fitting thresholds on evaluation labels."""
    reasons = []
    if video_without_validation:
        reasons.append("These fitted weights were evaluated on still face images, not labeled videos. Video-level validation is required.")
    if full_image:
        reasons.append("No face was detected in at least one input region. Full-image scores are outside the face-only validation domain.")
    if missing_models:
        reasons.append("One or more required detectors are missing or failed; the available scores are shown with renormalized weights.")
    influential = [name for name, weight in weights.items() if weight >= 0.1]
    if len(influential) > 1 and any(
        max(scores[name] for name in influential if name in scores) - min(scores[name] for name in influential if name in scores) > 0.6
        for scores in raw_region_scores if sum(name in scores for name in influential) > 1
    ):
        reasons.append("The contributing detectors disagree substantially (raw probability range exceeds 0.60).")
    if review_band[0] <= score <= review_band[1]:
        reasons.append("The ensemble score is inside the configured review band.")
    if any(min(size) < minimum_face_side for size in region_sizes):
        reasons.append(f"An analyzed face is smaller than {minimum_face_side} pixels on one side; this is outside the observed resolution bound.")
    if jpeg_quantization is not None and maximum_jpeg_quantization is not None and jpeg_quantization > maximum_jpeg_quantization + 1e-6:
        reasons.append("JPEG compression is stronger than in the fitting images. This input quality has not been validated.")
    if scope_unavailable:
        reasons.append("No matching observed input-scope profile is available for these fitted weights.")
    return reasons
