"""Fusion and region tests use deterministic arrays and labeled toy fixtures."""
import hashlib
import json

import numpy as np
import pytest

from scripts.fit_multistream import SPLITS, fit_profile
from src.api.multistream import global_stream
from src.models.manipulation_regions import spatial_agreement, summarize
from src.models.multistream import CLASSES, assess, provenance_stream, ready, unavailable


def test_patch_pooling_distinguishes_regions_from_isolated_maxima():
    single = np.zeros((80, 80), np.float32)
    single[0, 0] = .9
    patch = single.copy()
    patch[:20, :20] = .9
    a = summarize(single, (800, 400))
    b = summarize(patch, (800, 400))
    assert a.features["max_response"] == b.features["max_response"]
    assert a.features["top_patch_mean"] < b.features["top_patch_mean"]
    assert b.regions[0]["box"] == [0, 0, 200, 100]
    assert b.features["largest_region"] == 400 / 6400
    shifted = summarize(np.roll(patch, 40, axis=0), (800, 400))
    assert spatial_agreement(b, shifted) == 0
    assert spatial_agreement(b, b) == 1


def test_reliability_suppresses_a_region_and_components_capture_fragmentation():
    map_ = np.zeros((32, 32), np.float32)
    map_[1:5, 1:5] = .9
    map_[25:28, 25:28] = .8
    certainty = np.ones_like(map_)
    certainty[1:5, 1:5] = .1
    assert len(summarize(map_, (32, 32)).regions) == 2
    adjusted = summarize(map_, (32, 32), certainty)
    assert adjusted.regions[0]["box"] == [25, 25, 28, 28]
    assert adjusted.features["region_consistency"] == 1
    with pytest.raises(ValueError, match="Reliability"):
        summarize(map_, (32, 32), certainty[:16])


def test_provenance_keeps_unsigned_claims_out_of_trusted_features():
    properties = {"findings": [{"source": "EXIF software"}],
                  "credentials": {"status": "valid", "actions": [
                      {"digitalSourceType": "https://example.org/trainedAlgorithmicMedia"}]}}
    values = provenance_stream(properties)["features"]
    assert values["exif_editor_declared"] == 1
    assert values["trusted_trained_algorithmic"] == 0
    properties["credentials"]["status"] = "trusted"
    assert provenance_stream(properties)["features"]["trusted_trained_algorithmic"] == 1


def sample_rows():
    rows = []
    for split in SPLITS:
        for label, (global_score, local_score) in zip(CLASSES, ((0, 0), (1, 0), (0, 1), (1, 1))):
            for index in range(6):
                group = f"{split}-{label}-{index}"
                rows.append({"split": split, "source_group": group, "label": label,
                             "sha256": hashlib.sha256(group.encode()).hexdigest(),
                             "streams": {"global": ready("global-v1", {"response": global_score}),
                                         "trufor": ready("trufor-v1", {"response": local_score})}})
    return rows


def test_fitted_profile_serves_four_classes_and_abstains_on_missing_required_stream(tmp_path):
    rows = sample_rows()
    profile = fit_profile(rows, ["global", "trufor"], .1, 12)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    for i, label in enumerate(CLASSES):
        streams = {**rows[i * 6]["streams"], "catnet": unavailable("optional")}
        result = assess(streams, {}, path)
        assert result["classification"] == label
        assert "catnet" not in result["used_streams"]
    missing = assess({"global": rows[0]["streams"]["global"]}, {}, path)
    assert missing["classification"] == "Inconclusive"
    assert "trufor" in missing["reason"]
    assert "probabilities" not in missing


def test_group_leakage_and_provenance_only_fit_are_rejected():
    rows = sample_rows()
    rows[-1]["source_group"] = rows[0]["source_group"]
    with pytest.raises(ValueError, match="cannot cross"):
        fit_profile(rows, ["global", "trufor"], .1, 4)
    with pytest.raises(ValueError, match="pixel"):
        fit_profile(rows, ["global", "provenance"], .1, 4)


def test_edit_type_requires_separately_calibrated_method_labels(tmp_path):
    rows = sample_rows()
    for i, row in enumerate(rows):
        is_local = row["label"] == "Locally manipulated"
        row["streams"]["trufor"]["features"]["method_axis"] = float(is_local and i % 2 == 1)
        if is_local:
            row["edit_method"] = "Traditional editing" if i % 2 == 1 else "AI editing"
    profile = fit_profile(rows, ["global", "trufor"], .1, 6)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    for i in (12, 13):
        assessed = assess(rows[i]["streams"], {}, path)
        assert assessed["editing_method"] == rows[i]["edit_method"]
    assert assess(rows[0]["streams"], {}, path)["editing_method"] == "Undetermined"


def test_global_stream_selects_whole_image_scores_independently():
    result = {"models": {"world": .12, "photo": .23, "face": .99},
              "model_metadata": {name: {"architecture": arch}
                                 for name, arch in (("world", "bfree"), ("photo", "dda"), ("face", "gend_clip"))},
              "fusion_used": "combined_vote", "p_fake": .89, "verdict": "Likely Fake",
              "calibration": {"artifact_id": "baseline"}}
    before = json.dumps(result)
    assert global_stream(result)["features"] == {"bfree": .12, "dda": .23}
    assert json.dumps(result) == before
