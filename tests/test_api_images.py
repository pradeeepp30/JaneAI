"""Regression coverage for images without faces, using actual pretrained inference."""
from __future__ import annotations

import io
import time

from PIL import Image
import pytest

pytest.importorskip("fastapi", reason="Install requirements-api.txt to run API regression tests")

from src.api.server import Options, run_analysis
from src.models.registry import load_app_config


def _analyze_nonface(full_image: bool | None = None) -> dict:
    """Run the API pipeline without fabricating any model probabilities."""
    names = [model.name for model in load_app_config().models if model.enabled]
    settings = Options(models=names) if full_image is None else Options(models=names, full_image=full_image)
    image = io.BytesIO()
    Image.new("RGB", (256, 256), (73, 115, 91)).save(image, format="PNG")
    job = {"id": "regression", "filename": "no-face.png", "created": time.time(),
           "status": "queued", "progress": 0, "events": [], "result": None,
           "error": None, "cancelled": False}
    run_analysis(job, image.getvalue(), ".png", settings)
    return job


def test_default_image_analysis_returns_real_probabilities_without_faces() -> None:
    job = _analyze_nonface()
    assert job["status"] == "completed", job["error"]
    result = job["result"]
    assert result["options"]["full_image"] is True
    assert len(result["faces"]) == 1
    assert result["faces"][0]["full_image"] is True
    assert result["faces"][0]["confidence"] is None
    assert result["models"] and all(0 <= value <= 1 for value in result["models"].values())
    assert result["labels"].keys() == result["models"].keys()
    assert 0 <= result["p_fake"] <= 1
    assert result["warnings"]
    assert result["verdict"] == "Uncertain"
    assert result["review_reasons"]
    assert any("full image" in event["message"] for event in job["events"])
    fusion = result["multistream_assessment"]
    assert fusion["classification"] == "Inconclusive"
    assert fusion["streams"]["global"]["status"] == "unavailable"
    assert fusion["streams"]["catnet"]["status"] == "unsupported"
    if fusion["streams"]["trufor"]["status"] == "available":
        assert fusion["localizations"]["trufor"]["original_size"] == [256, 256]
        assert fusion["localizations"]["trufor"]["heatmap"].startswith("data:image/png;base64,")


def test_face_only_mode_reports_why_no_prediction_was_returned() -> None:
    job = _analyze_nonface(full_image=False)
    assert job["status"] == "failed"
    assert "No faces detected" in job["error"]
    assert job["result"] is None


def test_cancelling_a_queued_job_releases_its_uploaded_bytes() -> None:
    from src.api import server
    job_id = "queued-regression"
    server.jobs[job_id] = {"created": time.time(), "cancelled": False}
    server.pending_uploads[job_id] = b"private-upload"
    assert server.delete_job(job_id) == {"cleared": True}
    assert job_id not in server.jobs and job_id not in server.pending_uploads
    # The executor may still hold the ID; it must not decode or infer after deletion.
    server.process_queued_upload(job_id, ".png", Options(models=["not-loaded"]))
