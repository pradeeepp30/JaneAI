"""End-to-end smoke test on synthetic face-like image and synthetic short video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.data.faces import FaceDetector
from src.data.video import aggregate_frame_scores, extract_sampled_frames_from_path
from src.models.fusion import fuse_predictions
from src.models.registry import load_app_config
from src.utils.labels import extract_p_fake, resolve_label_mapping
from src.utils.report import build_report_payload, report_to_csv_bytes, report_to_json_bytes


def _make_synthetic_portrait(size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Create a deterministic synthetic portrait image."""
    img = Image.new("RGB", size, color=(215, 200, 190))
    draw = ImageDraw.Draw(img)
    # Face oval, eyes, nose, mouth
    draw.ellipse([58, 38, 198, 218], fill=(235, 195, 165), outline=(120, 85, 65), width=2)
    draw.ellipse([88, 95, 112, 113], fill=(40, 40, 45))
    draw.ellipse([144, 95, 168, 113], fill=(40, 40, 45))
    draw.line([128, 112, 128, 148], fill=(150, 105, 85), width=3)
    draw.arc([102, 152, 154, 182], start=10, end=170, fill=(170, 75, 75), width=3)
    return img


def test_smoke_registry_and_pipeline(tmp_path: Path) -> None:
    cfg = load_app_config()
    assert len(cfg.models) >= 2
    enabled = [m for m in cfg.models if m.enabled]
    assert len(enabled) >= 2

    # Verify label mapping works for every configured model without hardcoding
    for spec in cfg.models:
        sample_id2label = {0: spec.real_labels[0], 1: spec.fake_labels[0]}
        mapping = resolve_label_mapping(sample_id2label, spec.fake_labels, spec.real_labels)
        p_fake = extract_p_fake(np.array([[0.25, 0.75]]), mapping)
        assert p_fake[0] == 0.75

    # Synthetic image face detection (may return 0 faces on cartoon, verify no crash)
    img = _make_synthetic_portrait()
    detector = FaceDetector(min_confidence=0.85, margin_ratio=0.25)
    faces = detector.detect_faces(img)
    target = faces[0].crop if faces else img
    assert target.size[0] > 0 and target.size[1] > 0

    # Synthetic video sampling + aggregation
    vid_path = tmp_path / "smoke.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (256, 256))
    assert writer.isOpened()
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    for _ in range(12):
        writer.write(arr)
    writer.release()

    sampled = extract_sampled_frames_from_path(vid_path, num_frames=6, max_duration_sec=30)
    assert len(sampled.frames) == 6
    frame_scores = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    assert aggregate_frame_scores(frame_scores, method="mean") == pytest.approx(0.55)

    # Fusion + Report export
    verdict = fuse_predictions(
        probs_by_model={"ModelA": 0.72, "ModelB": 0.68},
        method="weighted_vote",
        weights={"ModelA": 1.0, "ModelB": 1.0},
    )
    assert verdict.verdict == "Likely Fake"
    payload = build_report_payload(
        filename="smoke.png",
        media_type="image",
        verdict=verdict.verdict,
        fused_p_fake=verdict.p_fake,
        disagreement_std=verdict.disagreement_std,
        fusion_method=verdict.fusion_method,
        threshold=0.5,
        uncertain_band=(0.4, 0.6),
        per_model_probs={"ModelA": 0.72, "ModelB": 0.68},
        label_summaries={"ModelA": "0: real -> REAL | 1: fake -> FAKE"},
    )
    assert b"Likely Fake" in report_to_json_bytes(payload)
    assert b"ModelA" in report_to_csv_bytes(payload)
