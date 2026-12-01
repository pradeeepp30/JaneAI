"""Observed-domain checks derived without fake/real labels."""
import json

import pytest
from PIL import Image

from src.models.input_scope import jpeg_quantization_mean, read_input_scope, write_input_scope
from src.models.review import assess_review_reasons


def _inputs(tmp_path):
    artifact = {"schema_version": 1, "status": "experimental", "artifact_id": "test",
                "preprocessing_fingerprint": "test", "models": {"a": {"weight": 1, "slope": 1, "intercept": 0}}}
    artifact_path = tmp_path / "ensemble.json"
    artifact_path.write_text(json.dumps(artifact))
    path = tmp_path / "fitting.jpg"
    Image.new("RGB", (224, 224), (70, 80, 90)).save(path, quality=95)
    profile_path = tmp_path / "input_scope.json"
    profile = write_input_scope([str(path)], [(224, 200)], artifact_path, profile_path)
    return artifact, artifact_path, profile, profile_path


def test_observed_scope_uses_image_properties_not_labels(tmp_path):
    artifact, artifact_path, profile, profile_path = _inputs(tmp_path)
    assert profile["minimum_face_side"] == 200 and profile["fitting_samples"] == 1
    assert read_input_scope(artifact, profile_path, artifact_path) == profile
    assert "label" not in profile


def test_stronger_compression_and_low_resolution_require_review_even_for_high_scores(tmp_path):
    _, _, profile, _ = _inputs(tmp_path)
    path = tmp_path / "compressed.jpg"
    Image.new("RGB", (128, 128), (70, 80, 90)).save(path, quality=50)
    with Image.open(path) as source:
        quantization = jpeg_quantization_mean(source)
    reasons = assess_review_reasons(.99, (.4, .6), [{"a": .99}], {"a": 1}, [(128, 128)],
        minimum_face_side=profile["minimum_face_side"], jpeg_quantization=quantization,
        maximum_jpeg_quantization=profile["maximum_jpeg_quantization_mean"])
    assert len(reasons) == 2


def test_scope_rejects_a_changed_artifact_and_does_not_infer_jpeg_quality_from_png(tmp_path):
    artifact, artifact_path, _, profile_path = _inputs(tmp_path)
    artifact_path.write_text(json.dumps({**artifact, "note": "changed"}))
    with pytest.raises(ValueError): read_input_scope(artifact, profile_path, artifact_path)
    image = Image.new("RGB", (224, 224))
    assert jpeg_quantization_mean(image) is None
