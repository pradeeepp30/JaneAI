"""Strict local adapter for the official DDA NeurIPS 2025 checkpoint.

Follows roy-ch/Dual-Data-Alignment (Apache-2.0). LoRA is algebraically merged;
only tensor weights are deserialized. No torch.hub or remote Python is executed.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import MethodType

import timm
import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from transformers import PretrainedConfig
from transformers.modeling_outputs import ImageClassifierOutput

from src.models.registry import PROJECT_ROOT
from src.models.research import TransformProcessor, _forward_timm


def dino_position_embedding(self, tokens: torch.Tensor) -> torch.Tensor:
    """Match native DINOv2's bicubic positional interpolation (offset .1, no AA)."""
    side = math.isqrt(tokens.shape[1])
    stored_side = math.isqrt(self.pos_embed.shape[1] - 1)
    patches = self.pos_embed[:, 1:].float().reshape(1, stored_side, stored_side, -1).permute(0, 3, 1, 2)
    if side != stored_side:
        patches = F.interpolate(patches, scale_factor=((side + .1) / stored_side,) * 2,
                                mode="bicubic", antialias=False)
    patches = patches.permute(0, 2, 3, 1).reshape(1, side * side, -1)
    position = torch.cat([self.pos_embed[:, :1].float(), patches], dim=1).to(tokens.dtype)
    tokens = torch.cat([self.cls_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
    return self.pos_drop(tokens + position)


def merge_dda_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Preserve every released backbone/head tensor and merge rank-8 LoRA updates."""
    merged = {}
    consumed = set()
    for key, value in state.items():
        if key in consumed:
            continue
        if ".lora." in key:
            continue
        if ".original_layer.weight" in key:
            prefix = key.removesuffix(".original_layer.weight")
            a_key, b_key = prefix + ".lora.lora_A", prefix + ".lora.lora_B"
            a, b = state[a_key], state[b_key]
            if a.shape[0] != 8 or b.shape[1] != 8:
                raise ValueError("Unexpected DDA LoRA rank")
            value = value + (b @ a) / 8
            consumed.update([a_key, b_key])
        output_key = key.replace("base_model.model.", "backbone.").replace("base_model.fc.", "classifier.")
        output_key = output_key.replace(".original_layer.", ".")
        merged[output_key] = value
        consumed.add(key)
    if consumed != set(state):
        raise ValueError(f"Unconsumed DDA tensors: {set(state) - consumed}")
    return merged


class DDA(nn.Module):
    """DINOv2-L/14 CLS token and binary classifier using the official 336 crop."""

    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False,
                                         num_classes=0, dynamic_img_size=False)
        self.backbone.patch_embed.strict_img_size = False
        self.backbone.register_parameter("mask_token", nn.Parameter(torch.zeros(1, 1024)))
        self.backbone._pos_embed = MethodType(dino_position_embedding, self.backbone)
        self.classifier = nn.Linear(1024, 1)

    def forward(self, pixel_values: torch.Tensor, output_attentions: bool = False) -> ImageClassifierOutput:
        features, attentions = _forward_timm(self.backbone, pixel_values, output_attentions)
        logit = self.classifier(features)
        return ImageClassifierOutput(logits=torch.cat([torch.zeros_like(logit), logit], dim=1), attentions=attentions)


def load_dda(source: str, revision: str | None = None):
    config = PretrainedConfig.from_json_file(str(PROJECT_ROOT / "config/model_configs/dda.json"))
    if source != config.checkpoint_source or revision != config.checkpoint_revision:
        raise ValueError("DDA adapter metadata does not match the selected checkpoint")
    weights = hf_hub_download(source, "DDA_ckpt.pth", revision=revision, local_files_only=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    with init_empty_weights():
        model = DDA(config)
    model.load_state_dict(merge_dda_state(state), strict=True, assign=True)
    processor = TransformProcessor(transforms.Compose([transforms.CenterCrop(336), transforms.ToTensor(),
        transforms.Normalize([.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711])]))
    return model, processor
