"""Verify binary-logit semantics, original transforms, and robust fusion constraints."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import PretrainedConfig

from scripts.benchmark_candidates import robust_weights
from scripts.evaluate_robustness import VARIANTS
from src.models.research import CommunityForensics, TransformProcessor
from src.models.registry import ModelSpec
from src.models.wrapper import ModelWrapper
from src.utils.labels import extract_p_fake, resolve_label_mapping


def test_binary_head_matches_author_sigmoid_and_obeys_config_mapping(monkeypatch) -> None:
    # A one-logit classifier has two class probabilities; YAML still decides which is fake.
    monkeypatch.setattr("src.models.research.timm.create_model", lambda *args, **kwargs: nn.Linear(3, 1))
    model = CommunityForensics(PretrainedConfig(input_size=384, id2label={0: "fake", 1: "real"}))
    inputs = torch.tensor([[.2, -.7, 1.3], [.1, .2, -.3]])
    with torch.no_grad():
        positive = model.vit(inputs).sigmoid().squeeze(1)
        probabilities = model(inputs).logits.softmax(-1)
    torch.testing.assert_close(probabilities[:, 1], positive)
    mapping = resolve_label_mapping(model.config.id2label, ("fake",), ("real",))
    np.testing.assert_allclose(extract_p_fake(probabilities.numpy(), mapping), 1 - positive.numpy(), atol=1e-6)


def test_processor_preserves_authors_transform_for_single_and_batch() -> None:
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    processor = TransformProcessor(transform)
    image = Image.new("RGB", (431, 287), (40, 100, 220))
    torch.testing.assert_close(processor(image)["pixel_values"][0], transform(image))
    assert processor([image, image])["pixel_values"].shape == (2, 3, 224, 224)


def test_robust_weights_are_nonnegative_and_reject_confidently_wrong_detector() -> None:
    labels = np.tile([0, 1] * 10, len(VARIANTS))
    variants = np.repeat(VARIANTS, 20)
    good = np.where(labels == 1, .85, .15)
    wrong = 1 - good
    weights = robust_weights(np.column_stack([good, wrong]), labels, variants)
    assert np.all(weights >= 0) and abs(weights.sum() - 1) < 1e-8
    assert weights[0] > .99


def test_timm_explanations_use_real_attentions_and_remove_hooks(monkeypatch) -> None:
    from timm.models.vision_transformer import VisionTransformer
    from torchvision import transforms
    from src.xai.gradcam import compute_gradcam
    from src.xai.rollout import compute_attention_rollout
    backbone = VisionTransformer(img_size=32, patch_size=16, embed_dim=32, depth=2, num_heads=4, num_classes=1)
    monkeypatch.setattr("src.models.research.timm.create_model", lambda *args, **kwargs: backbone)
    config = PretrainedConfig(input_size=224)
    model = CommunityForensics(config).eval()
    states = [block.attn.fused_attn for block in backbone.blocks]
    with torch.no_grad():
        output = model(torch.rand(1, 3, 32, 32), output_attentions=True)
    assert len(output.attentions) == 2 and output.attentions[0].shape == (1, 4, 5, 5)
    torch.testing.assert_close(output.attentions[0].sum(-1), torch.ones(1, 4, 5))
    assert [block.attn.fused_attn for block in backbone.blocks] == states
    assert not any(block.attn.attn_drop._forward_hooks for block in backbone.blocks)
    spec = ModelSpec("tiny-commfor", "tiny", "community_forensics", True, 1, ("LABEL_1",), ("LABEL_0",))
    wrapper = ModelWrapper(spec, device=torch.device("cpu"))
    wrapper._model, wrapper._processor = model, TransformProcessor(transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()]))
    wrapper._label_mapping = resolve_label_mapping(config.id2label, spec.fake_labels, spec.real_labels)
    image = Image.new("RGB", (64, 48), (70, 120, 90))
    for explanation in (compute_gradcam(wrapper, image), compute_attention_rollout(wrapper, image)):
        assert explanation.heatmap.shape == (48, 64)
        assert np.isfinite(explanation.heatmap).all()
