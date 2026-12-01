"""Check the GenD adapter's architecture, label semantics, and XAI on a tiny model."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionConfig

from src.models.gend import GenDCLIP, GenDConfig
from src.models.registry import ModelSpec
from src.models.wrapper import ModelWrapper
from src.utils.labels import resolve_label_mapping
from src.xai.gradcam import compute_gradcam
from src.xai.rollout import compute_attention_rollout


def _wrapper() -> ModelWrapper:
    torch.manual_seed(17)
    # Deliberately reverse the published class ordering to catch index assumptions.
    config = GenDConfig(head="LinearNorm", id2label={0: "fake", 1: "real"})
    vision = CLIPVisionConfig(hidden_size=32, intermediate_size=64, projection_dim=16,
                            num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=16)
    vision._attn_implementation = "eager"
    model = GenDCLIP(config, vision).eval()
    spec = ModelSpec("tiny-GenD", "tiny", "gend_clip", True, 1.0, ("fake",), ("real",))
    wrapper = ModelWrapper(spec, device=torch.device("cpu"))
    wrapper._model = model
    wrapper._processor = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    wrapper._label_mapping = resolve_label_mapping(config.id2label, spec.fake_labels, spec.real_labels)
    return wrapper


def test_gend_matches_normalized_feature_head_and_config_labels() -> None:
    wrapper = _wrapper()
    image = Image.new("RGB", (64, 48), (120, 80, 50))
    pixels = wrapper.preprocess_tensor(image)
    with torch.no_grad():
        features = wrapper.model.feature_extractor.vision_model(pixels).pooler_output
        expected = wrapper.model.model.linear(torch.nn.functional.normalize(features, p=2, dim=1))
        actual = wrapper.model(pixel_values=pixels).logits
    torch.testing.assert_close(actual, expected)
    np.testing.assert_allclose(wrapper.predict_proba([image]), expected.softmax(-1)[:, 0].numpy(), atol=1e-6)
    assert "feature_extractor.visual_projection.weight" in wrapper.model.state_dict()
    assert "model.linear.weight" in wrapper.model.state_dict()


def test_gend_supports_real_gradients_and_attention_rollout() -> None:
    wrapper = _wrapper()
    image = Image.new("RGB", (64, 48), (120, 80, 50))
    for result in (compute_gradcam(wrapper, image), compute_attention_rollout(wrapper, image)):
        assert result.heatmap.shape == (48, 64)
        assert np.isfinite(result.heatmap).all()
        assert 0 <= result.heatmap.min() <= result.heatmap.max() <= 1


def test_prediction_reports_real_batch_progress_and_honors_cancellation() -> None:
    wrapper = _wrapper()
    images = [Image.new("RGB", (64, 48), (120, 80, 50))] * 3
    calls = []
    values = wrapper.predict_proba(images, batch_size=2, progress_callback=lambda done, total: calls.append((done, total)))
    assert len(values) == 3 and calls == [(2, 3), (3, 3)]
    import pytest
    def cancel(done, total):
        raise InterruptedError("cancelled between batches")
    with pytest.raises(InterruptedError):
        wrapper.predict_proba(images, batch_size=1, progress_callback=cancel)
