"""Fusion math and artifact integrity tests; fixtures are mathematical test inputs."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.calibrate_ensemble import fit_platt, fit_weights
from src.models.calibration import apply_calibration, model_fingerprint, read_artifact
from src.models.fusion import fuse_predictions, soft_vote, weighted_vote
from src.models.registry import ModelSpec


def _artifact():
    return {"schema_version": 1, "status": "experimental", "models": {
        "a": {"weight": 0.75, "slope": 1.0, "intercept": 0.0},
        "b": {"weight": 0.25, "slope": 1.0, "intercept": 0.0}}}


def test_identity_calibration_and_missing_model_review():
    value, details = apply_calibration({"a": 0.9, "b": 0.1}, _artifact())
    assert value == pytest.approx(0.7)
    assert sum(details["weights"].values()) == pytest.approx(1)
    value, details = apply_calibration({"a": 0.9}, _artifact())
    assert value == pytest.approx(0.9)
    assert details["status"] == "degraded" and details["missing_models"] == ["b"]
    result = fuse_predictions({"a": 0.9}, method="calibrated_vote", calibration_artifact=_artifact())
    assert result.verdict == "Uncertain"


@pytest.mark.parametrize("mutation", ["negative", "nan", "sum", "slope"])
def test_artifact_rejects_unsafe_coefficients(tmp_path, mutation):
    artifact = _artifact()
    if mutation == "negative": artifact["models"]["a"]["weight"] = -1
    if mutation == "nan": artifact["models"]["a"]["intercept"] = float("nan")
    if mutation == "sum": artifact["models"]["a"]["weight"] = 0.9
    if mutation == "slope": artifact["models"]["a"]["slope"] = -1
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError): read_artifact(path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_scores_never_become_a_verdict(value):
    with pytest.raises(ValueError): soft_vote({"a": value})
    with pytest.raises(ValueError): weighted_vote({"a": value}, {"a": 1})
    with pytest.raises(ValueError): apply_calibration({"a": value}, _artifact())


def test_weights_are_fitted_and_calibration_does_not_reverse_semantics():
    labels = np.tile([0, 1], 30)
    good = np.where(labels, 0.9, 0.1)
    bad = 1 - good
    weights = fit_weights(np.column_stack([good, bad]), labels)
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= 0 and weights[0] > weights[1]
    assert fit_platt(bad, labels)["slope"] >= 0


def test_model_definition_changes_invalidate_provenance():
    spec = ModelSpec("a", "repo/model", "vit", True, 1, ("fake",), ("real",))
    assert model_fingerprint(spec) != model_fingerprint(replace(spec, revision="new-revision"))
    assert model_fingerprint(spec) != model_fingerprint(replace(spec, fake_labels=("real",), real_labels=("fake",)))
