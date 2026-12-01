"""Stack mathematics, absent-face semantics, LoRA conversion, and crop-coordinate accuracy."""
import numpy as np
import pytest
import torch
from scipy.special import expit, logit

from src.models.combined import apply_combined
from src.models.dda import merge_dda_state
from src.xai.gradcam import map_center_crop_heatmap


def artifact():
    return {"intercept": -.4, "has_face_coefficient": .2,
        "models": {"whole": {"coefficient": .8, "scope": "image"}, "face": {"coefficient": .6, "scope": "face"}},
        "artifact_id": "math-fixture", "dataset": "unit test", "limitations": []}


def test_stack_reconstructs_from_actual_logit_contributions():
    score, details = apply_combined({"whole": .8, "face": .3}, True, artifact())
    assert score == pytest.approx(expit(-.4 + .2 + .8*logit(.8) + .6*logit(.3)))
    assert score == pytest.approx(expit(details["intercept"] + details["has_face_contribution"] + sum(details["logit_contributions"].values())))


def test_absent_faces_are_not_fake_predictions_or_detector_failures():
    score, details = apply_combined({"whole": .8}, False, artifact())
    assert score == pytest.approx(expit(-.4 + .8*logit(.8)))
    assert not details["missing_models"] and "face" in details["neutral_missing_features"]
    assert "face" not in details["logit_contributions"]
    _, failed = apply_combined({"whole": .8}, True, artifact())
    assert failed["status"] == "degraded" and failed["missing_models"] == ["face"]


def test_stack_rejects_nonfinite_detector_outputs():
    with pytest.raises(ValueError):apply_combined({"whole": np.nan}, False, artifact())


def test_lora_merge_preserves_the_official_residual_function():
    torch.manual_seed(2)
    w, a, b = torch.randn(3,4), torch.randn(8,4), torch.randn(3,8)
    prefix = "base_model.model.blocks.0.attn.qkv"
    merged = merge_dda_state({prefix+".original_layer.weight": w, prefix+".lora.lora_A": a, prefix+".lora.lora_B": b})
    x = torch.randn(5,4)
    torch.testing.assert_close(x @ merged["backbone.blocks.0.attn.qkv.weight"].T, x@w.T + ((x@a.T)@b.T)/8)


def test_crop_heatmaps_do_not_claim_attention_outside_analyzed_pixels():
    heatmap = map_center_crop_heatmap(np.ones((24,24),np.float32), (700,500), 336)
    assert heatmap.shape == (500,700)
    assert heatmap.sum() == 336*336
    assert not heatmap[:82].any() and not heatmap[:,:182].any()
    small = map_center_crop_heatmap(np.ones((24,24),np.float32), (65,63), 336)
    np.testing.assert_allclose(small, 1., atol=5e-7)
