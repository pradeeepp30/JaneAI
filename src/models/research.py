"""Local, strict safetensors adapters for published research checkpoints.

Architectures and transforms follow yermandy/GenD and
JeongsooP/Community-Forensics. No remote Python is executed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import timm
import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from transformers import PretrainedConfig
from transformers.modeling_outputs import ImageClassifierOutput

from src.models.gend import GenDConfig


def _forward_timm(backbone, inputs, output_attentions):
    """Collect actual post-softmax attention, restoring fused kernels and hooks afterwards."""
    if not output_attentions:
        return backbone(inputs), None
    collected, hooks, original = [], [], []
    try:
        for block in backbone.blocks:
            attention = block.attn
            original.append((attention, attention.fused_attn))
            attention.fused_attn = False
            hooks.append(attention.attn_drop.register_forward_hook(
                lambda module, arguments, output: collected.append(output.detach())))
        features = backbone(inputs)
        if len(collected) != len(backbone.blocks):
            raise RuntimeError("The timm backbone did not expose every attention matrix")
        return features, tuple(collected)
    finally:
        for hook in hooks:
            hook.remove()
        for attention, fused in original:
            attention.fused_attn = fused


class TransformProcessor:
    """Expose an author's torchvision preprocessing through the wrapper API."""

    def __init__(self, transform) -> None:
        self.transform = transform

    def __call__(self, images: Image.Image | Sequence[Image.Image], return_tensors: str = "pt") -> dict:
        if return_tensors != "pt":
            raise ValueError("Research adapters support PyTorch tensors only")
        batch = [images] if isinstance(images, Image.Image) else images
        return {"pixel_values": torch.stack([self.transform(image.convert("RGB")) for image in batch])}


class GenDPE(nn.Module):
    """Official PE backbone, L2-normalized representation, and two-class head."""

    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        self.config = config
        self.feature_extractor = nn.Module()
        self.feature_extractor.backbone = timm.create_model(
            config.backbone, pretrained=False, dynamic_img_size=True)
        self.feature_extractor.backbone.head = nn.Identity()
        self.model = nn.Module()
        self.model.linear = nn.Linear(self.feature_extractor.backbone.num_features, len(config.id2label))

    def forward(self, pixel_values: torch.Tensor, output_attentions: bool = False) -> ImageClassifierOutput:
        features, attentions = _forward_timm(self.feature_extractor.backbone, pixel_values, output_attentions)
        if self.config.head == "LinearNorm":
            features = F.normalize(features, p=2, dim=1)
        return ImageClassifierOutput(logits=self.model.linear(features), attentions=attentions)


class CommunityForensics(nn.Module):
    """Author's timm ViT-S/16 binary-logit classifier, represented as two logits."""

    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        self.config = config
        self.vit = timm.create_model(
            f"vit_small_patch16_{config.input_size}.augreg_in21k_ft_in1k", pretrained=False, num_classes=1)

    def forward(self, pixel_values: torch.Tensor, output_attentions: bool = False) -> ImageClassifierOutput:
        logit, attentions = _forward_timm(self.vit, pixel_values, output_attentions)
        # softmax([0, z])[1] equals the author's sigmoid(z), without inferring labels here.
        return ImageClassifierOutput(logits=torch.cat([torch.zeros_like(logit), logit], dim=1), attentions=attentions)


def load_research_model(source: str, architecture: str, revision: str | None = None):
    """Load known architectures and fail on any missing or unexpected tensor key."""
    if architecture == "gend_pe":
        config = GenDConfig.from_pretrained(source, revision=revision)
        if config.backbone != "vit_pe_core_large_patch14_336" or config.head not in {"linear", "LinearNorm"}:
            raise ValueError("Unsupported GenD PE architecture")
        with init_empty_weights():
            model = GenDPE(config)
        data_config = timm.data.resolve_model_data_config(model.feature_extractor.backbone)
        data_config["input_size"] = (3, 224, 224)  # Explicit override in the official detector.
        transform = timm.data.create_transform(**data_config, is_training=False)
    elif architecture == "community_forensics":
        config = PretrainedConfig.from_pretrained(source, revision=revision)
        if config.model_size != "small" or config.patch_size != 16 or config.input_size not in {224, 384}:
            raise ValueError("Unsupported Community Forensics architecture")
        with init_empty_weights():
            model = CommunityForensics(config)
        transform = transforms.Compose([
            transforms.Resize(256 if config.input_size == 224 else 440),
            transforms.CenterCrop(config.input_size), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        raise ValueError(f"Unknown research architecture: {architecture}")
    weights = (str(Path(source) / "model.safetensors") if Path(source).is_dir() else
               hf_hub_download(source, "model.safetensors", revision=revision))
    model.load_state_dict(load_file(weights, device="cpu"), strict=True, assign=True)
    return model, TransformProcessor(transform)
