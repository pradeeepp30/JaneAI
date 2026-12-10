"""Checkpoint-compatible adapter for the official WACV 2026 GenD CLIP model.

Architecture and preprocessing follow https://github.com/yermandy/GenD.
See THIRD_PARTY_NOTICES.md for the upstream MIT notice. This adapter loads
only safetensors and known transformers classes; it never runs Hub Python code.
Class meanings are resolved by ModelWrapper from config.id2label and YAML.
"""
from __future__ import annotations

from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel, PretrainedConfig
from transformers.modeling_outputs import ImageClassifierOutput


class GenDConfig(PretrainedConfig):
    """Read the released config without relying on an unregistered AutoConfig type."""

    model_type = "GenD"


class GenDCLIP(nn.Module):
    """Preserve the author's checkpoint keys and normalized pooled-feature head."""

    def __init__(self, config: PretrainedConfig, vision_config: CLIPVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.feature_extractor = nn.Module()
        self.feature_extractor.vision_model = CLIPVisionModel(vision_config).vision_model
        # Present in the official checkpoint, although the detector uses unprojected features.
        self.feature_extractor.visual_projection = nn.Linear(
            vision_config.hidden_size, vision_config.projection_dim, bias=False)
        self.model = nn.Module()
        self.model.linear = nn.Linear(vision_config.hidden_size, len(config.id2label))
        self.normalize_inputs = config.head == "LinearNorm"

    def forward(self, pixel_values: torch.Tensor, output_attentions: bool = False) -> ImageClassifierOutput:
        outputs = self.feature_extractor.vision_model(
            pixel_values=pixel_values, output_attentions=output_attentions, return_dict=True)
        features = outputs.pooler_output
        if self.normalize_inputs:
            features = F.normalize(features, p=2, dim=1)
        return ImageClassifierOutput(logits=self.model.linear(features), attentions=outputs.attentions)


def load_gend_clip(source: str, revision: str | None = None) -> tuple[GenDCLIP, CLIPImageProcessor]:
    """Load full official weights without downloading redundant base-model weights."""
    config = GenDConfig.from_pretrained(source, revision=revision)
    if getattr(config, "model_type", None) != "GenD":
        raise ValueError("The selected checkpoint is not a GenD model")
    if getattr(config, "backbone", None) != "openai/clip-vit-large-patch14":
        raise ValueError("This adapter supports only the released GenD CLIP-L/14 checkpoint")
    if getattr(config, "head", None) not in {"linear", "LinearNorm"}:
        raise ValueError(f"Unsupported GenD head: {getattr(config, 'head', None)}")
    from src.models.checkpoints import CLIP, manifest
    pin = manifest()[CLIP]["revision"]
    vision_config = CLIPVisionConfig.from_pretrained(CLIP, revision=pin, local_files_only=True)
    vision_config._attn_implementation = "eager"
    processor = CLIPImageProcessor.from_pretrained(CLIP, revision=pin, local_files_only=True)
    weights = (str(Path(source) / "model.safetensors") if Path(source).is_dir() else
               hf_hub_download(source, "model.safetensors", revision=revision))
    # Avoid holding both randomly initialized 304M parameters and loaded weights in RAM.
    with init_empty_weights():
        model = GenDCLIP(config, vision_config)
    state = load_file(weights, device="cpu")
    model.load_state_dict(state, strict=True, assign=True)
    return model, processor
