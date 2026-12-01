"""B-Free native-resolution five-view inference (nonprofit research license).

Follows grip-unina/B-Free at c6a9f898782fb466b29af01f21960b67415afb0e.
The checkpoint is loaded strictly, without executing release-supplied Python.
"""
from __future__ import annotations

import math
from pathlib import Path

import timm
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from torch import nn
from torchvision import transforms
from transformers import PretrainedConfig
from transformers.modeling_outputs import ImageClassifierOutput

from src.models.research import TransformProcessor


class BFree(nn.Module):
    """Share patch convolution, then average center and four corner view logits."""

    def __init__(self, backbone: nn.Module, config: PretrainedConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.patch_embed = backbone.patch_embed
        backbone.patch_embed = nn.Identity()

    def forward(self, pixel_values: torch.Tensor) -> ImageClassifierOutput:
        size = self.patch_embed.grid_size
        patches = self.patch_embed.proj(pixel_values)
        if patches.shape[-2] < size[0] or patches.shape[-1] < size[1]:
            patches = patches.repeat(1, 1, max(1, math.ceil(size[0] / patches.shape[-2])),
                                     max(1, math.ceil(size[1] / patches.shape[-1])))
            patches = patches[..., :size[0], :size[1]]
        if patches.shape[-2:] == size:
            # All five official views are identical here; evaluate the shared view once.
            tokens = self.patch_embed.norm(patches.flatten(2).transpose(1, 2))
            logit = self.backbone(tokens)
            return ImageClassifierOutput(logits=torch.cat([torch.zeros_like(logit), logit], dim=1))
        # Match the author's replicate_wrap: when padding either dimension, truncate both to grid_size.
        h, w = max((patches.shape[-2] - size[0]) // 2, 0), max((patches.shape[-1] - size[1]) // 2, 0)
        views = torch.cat([patches[:, :, h:h+size[0], w:w+size[1]], patches[:, :, :size[0], :size[1]],
            patches[:, :, -size[0]:, :size[1]], patches[:, :, -size[0]:, -size[1]:],
            patches[:, :, :size[0], -size[1]:]], dim=0)
        views = self.patch_embed.norm(views.flatten(2).transpose(1, 2))
        scores = self.backbone(views)
        logit = torch.stack(torch.split(scores, pixel_values.shape[0], dim=0)).mean(0)
        return ImageClassifierOutput(logits=torch.cat([torch.zeros_like(logit), logit], dim=1))


def load_bfree(source: str) -> tuple[BFree, TransformProcessor]:
    config = PretrainedConfig.from_pretrained(source)
    if getattr(config, "architecture_id", None) != "vit_base_patch14_reg4_dinov2.lvd142m":
        raise ValueError("Unsupported B-Free architecture metadata")
    with init_empty_weights():
        backbone = timm.create_model(config.architecture_id, pretrained=False, num_classes=1, img_size=504)
    backbone.load_state_dict(load_file(str(Path(source) / "model.safetensors")), strict=True, assign=True)
    model = BFree(backbone, config)
    processor = TransformProcessor(transforms.Compose([transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])]))
    return model, processor
