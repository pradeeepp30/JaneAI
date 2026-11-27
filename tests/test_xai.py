"""Unit tests for Grad-CAM and Attention Rollout across ViT, Swin, and distilled DeiT."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import (
    DeiTConfig,
    DeiTForImageClassificationWithTeacher,
    SwinConfig,
    SwinForImageClassification,
    ViTConfig,
    ViTForImageClassification,
)

from src.models.registry import ModelSpec
from src.models.wrapper import ModelWrapper
from src.utils.labels import resolve_label_mapping
from src.xai.gradcam import XAIError, compute_gradcam
from src.xai.rollout import compute_attention_rollout


class _DummyProcessor:
    def __call__(self, images, return_tensors: str = "pt"):
        if not isinstance(images, list):
            images = [images]
        tensors = []
        for img in images:
            arr = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        return {"pixel_values": torch.stack(tensors, dim=0)}


def _wrap_tiny(model: torch.nn.Module, arch: str, id2label: dict[int, str]) -> ModelWrapper:
    spec = ModelSpec(
        name=f"tiny-{arch}",
        source="tiny",
        architecture=arch,
        enabled=True,
        weight=1.0,
        fake_labels=("fake",),
        real_labels=("real",),
    )
    wrapper = ModelWrapper(spec=spec, device=torch.device("cpu"))
    wrapper._model = model.eval()
    wrapper._processor = _DummyProcessor()
    wrapper._label_mapping = resolve_label_mapping(id2label, ("fake",), ("real",))
    return wrapper


def test_vit_gradcam_and_rollout() -> None:
    torch.manual_seed(42)
    cfg = ViTConfig(
        image_size=224,
        patch_size=16,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        num_labels=2,
        id2label={0: "real", 1: "fake"},
        attn_implementation="eager",
    )
    wrapper = _wrap_tiny(ViTForImageClassification(cfg), "vit", cfg.id2label)
    img = Image.new("RGB", (120, 120), color=(180, 140, 120))

    gc = compute_gradcam(wrapper, img, opacity=0.5)
    assert gc.heatmap.shape == (120, 120)
    assert gc.overlay.size == (120, 120)

    ro = compute_attention_rollout(wrapper, img, opacity=0.5)
    assert ro.heatmap.shape == (120, 120)
    assert float(ro.heatmap.max()) > 0.0


def test_distilled_deit_gradcam_and_rollout() -> None:
    torch.manual_seed(42)
    cfg = DeiTConfig(
        image_size=224,
        patch_size=16,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        num_labels=2,
        id2label={0: "real", 1: "fake"},
        attn_implementation="eager",
    )
    wrapper = _wrap_tiny(DeiTForImageClassificationWithTeacher(cfg), "deit", cfg.id2label)
    img = Image.new("RGB", (100, 100), color=(90, 130, 170))

    gc = compute_gradcam(wrapper, img)
    assert gc.heatmap.shape == (100, 100)
    assert float(gc.heatmap.max()) > 0.0

    ro = compute_attention_rollout(wrapper, img)
    assert ro.heatmap.shape == (100, 100)
    assert float(ro.heatmap.max()) > 0.0


def test_swin_gradcam_and_rollout_unsupported() -> None:
    torch.manual_seed(42)
    cfg = SwinConfig(
        image_size=224,
        patch_size=4,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[2, 2],
        window_size=7,
        num_labels=2,
        id2label={0: "real", 1: "fake"},
    )
    wrapper = _wrap_tiny(SwinForImageClassification(cfg), "swin", cfg.id2label)
    img = Image.new("RGB", (110, 110), color=(200, 180, 160))

    gc = compute_gradcam(wrapper, img)
    assert gc.heatmap.shape == (110, 110)

    with pytest.raises(XAIError):
        compute_attention_rollout(wrapper, img)
