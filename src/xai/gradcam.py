"""Architecture-aware Grad-CAM explanations for ViT, DeiT, Swin, and SigLIP models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.models.wrapper import ModelWrapper


class XAIError(RuntimeError):
    """Raised when an explainability method fails or is unsupported for an architecture."""


@dataclass(frozen=True)
class ExplanationResult:
    """Normalized saliency heatmap in [0, 1] and blended overlay image."""

    method: str
    model_name: str
    target_class_label: str
    heatmap: np.ndarray  # float32 (H, W) in [0, 1]
    overlay: Image.Image


class _HFLogitsWrapper(torch.nn.Module):
    """Adapt Hugging Face ImageClassifierOutput to a raw logits tensor for pytorch-grad-cam."""

    def __init__(self, hf_model: torch.nn.Module) -> None:
        super().__init__()
        self.hf_model = hf_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.hf_model(pixel_values=x)
        logits = getattr(outputs, "logits", outputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return logits


def _reshape_vit_tokens(tensor: torch.Tensor, drop_tokens: int) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.ndim != 3:
        raise XAIError(f"Expected 3D token tensor for Grad-CAM reshape, got shape {tuple(tensor.shape)}.")

    patches = tensor[:, drop_tokens:, :]
    n_patches = patches.size(1)
    side = math.isqrt(n_patches)
    if side * side != n_patches:
        raise XAIError(
            f"Patch token count {n_patches} (after dropping {drop_tokens} prefix tokens) is not a square."
        )
    result = patches.reshape(tensor.size(0), side, side, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2).contiguous()


def _reshape_deit_tokens(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    n_tokens = tensor.size(1)
    if math.isqrt(max(0, n_tokens - 2)) ** 2 == (n_tokens - 2):
        # Distilled DeiT: [CLS, DIST, patch_1, ...]
        return _reshape_vit_tokens(tensor, drop_tokens=2)
    # Standard non-distilled DeiT: [CLS, patch_1, ...]
    return _reshape_vit_tokens(tensor, drop_tokens=1)


def _reshape_swin_tokens(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        # Already (B, H, W, C)
        return tensor.permute(0, 3, 1, 2).contiguous()
    return _reshape_vit_tokens(tensor, drop_tokens=0)


def _get_target_layer_and_transform(
    hf_model: torch.nn.Module,
    architecture: str,
) -> tuple[list[torch.nn.Module], Callable[[torch.Tensor], torch.Tensor]]:
    arch = architecture.strip().lower()
    if arch == "dda":
        return [hf_model.backbone.blocks[-1].norm1], lambda t: _reshape_vit_tokens(t, 1)
    if arch == "bfree":
        raise XAIError("B-Free uses five native-resolution views; its spatial explanation is not implemented. Select DDA for a whole-image explanation.")
    if arch in {"gend_pe", "community_forensics"}:
        backbone = hf_model.feature_extractor.backbone if arch == "gend_pe" else hf_model.vit
        # Both released timm backbones have a CLS prefix; use the actual count.
        return [backbone.blocks[-1].norm1], lambda t: _reshape_vit_tokens(t, backbone.num_prefix_tokens)
    if arch == "gend_clip":
        layer = hf_model.feature_extractor.vision_model.encoder.layers[-1].layer_norm1
        return [layer], lambda t: _reshape_vit_tokens(t, drop_tokens=1)
    if arch == "vit":
        layer = hf_model.vit.encoder.layer[-1].layernorm_before
        return [layer], lambda t: _reshape_vit_tokens(t, drop_tokens=1)
    if arch == "deit":
        layer = hf_model.deit.encoder.layer[-1].layernorm_before
        return [layer], _reshape_deit_tokens
    if arch == "swin":
        layer = hf_model.swin.encoder.layers[-1].blocks[-1].layernorm_before
        return [layer], _reshape_swin_tokens
    if arch == "siglip":
        layer = hf_model.vision_model.encoder.layers[-1].layer_norm1
        return [layer], lambda t: _reshape_vit_tokens(t, drop_tokens=0)

    # Generic fallback by inspecting attributes
    if hasattr(hf_model, "vit"):
        return [hf_model.vit.encoder.layer[-1].layernorm_before], lambda t: _reshape_vit_tokens(t, 1)
    if hasattr(hf_model, "deit"):
        return [hf_model.deit.encoder.layer[-1].layernorm_before], _reshape_deit_tokens
    if hasattr(hf_model, "swin"):
        return [hf_model.swin.encoder.layers[-1].blocks[-1].layernorm_before], _reshape_swin_tokens
    raise XAIError(f"Unsupported architecture '{architecture}' for Grad-CAM.")


def render_heatmap_overlay(
    image: Image.Image,
    heatmap: np.ndarray,
    opacity: float = 0.45,
) -> Image.Image:
    """Resize normalized ``[0, 1]`` heatmap to ``image.size`` and alpha-blend JET colormap."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    if hm.shape != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_CUBIC)
        hm = np.clip(hm, 0.0, 1.0)

    hm_u8 = np.uint8(np.round(hm * 255.0))
    jet_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    alpha = float(np.clip(opacity, 0.0, 1.0))
    blended = (1.0 - alpha) * rgb + alpha * jet_rgb
    return Image.fromarray(np.uint8(np.clip(blended, 0.0, 255.0)))


def compute_gradcam(
    wrapper: ModelWrapper,
    image: Image.Image,
    opacity: float = 0.45,
) -> ExplanationResult:
    """Compute Grad-CAM saliency map targeting the model's FAKE class."""
    wrapper.load()
    hf_model = wrapper.model
    mapping = wrapper.label_mapping
    fake_idx = mapping.primary_fake_index

    try:
        target_layers, reshape_fn = _get_target_layer_and_transform(hf_model, wrapper.spec.architecture)
    except AttributeError as exc:
        raise XAIError(
            f"Could not locate target layer for '{wrapper.spec.name}' ({wrapper.spec.architecture}): {exc}"
        ) from exc

    input_tensor = wrapper.preprocess_tensor(image)
    logits_model = _HFLogitsWrapper(hf_model)

    trainable = [parameter.requires_grad for parameter in hf_model.parameters()]
    try:
        # Parameter gradients are unnecessary for activation saliency and cost >1 GB on ViT-L.
        hf_model.requires_grad_(False)
        input_tensor.requires_grad_(True)
        with torch.enable_grad():
            with GradCAM(model=logits_model, target_layers=target_layers, reshape_transform=reshape_fn) as cam:
                grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(fake_idx)])[0]
    finally:
        for parameter, required in zip(hf_model.parameters(), trainable):parameter.requires_grad_(required)

    hm = np.asarray(grayscale_cam, dtype=np.float32)
    hm_min, hm_max = float(hm.min()), float(hm.max())
    if hm_max > hm_min:
        hm = (hm - hm_min) / (hm_max - hm_min)
    else:
        hm = np.zeros_like(hm, dtype=np.float32)

    orig_rgb = image.convert("RGB")
    if wrapper.spec.architecture == "dda":
        hm_resized = map_center_crop_heatmap(hm, orig_rgb.size, 336)
    else:
        hm_resized = cv2.resize(hm, orig_rgb.size, interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0).astype(np.float32)
    overlay = render_heatmap_overlay(orig_rgb, hm_resized, opacity=opacity)
    if wrapper.spec.architecture == "dda":
        overlay = restrict_center_overlay(orig_rgb, overlay, 336)

    return ExplanationResult(
        method="Grad-CAM",
        model_name=wrapper.spec.name,
        target_class_label=f"{fake_idx}: {mapping.id2label[fake_idx]} (FAKE)" + (" · center 336 px only" if wrapper.spec.architecture == "dda" else ""),
        heatmap=hm_resized,
        overlay=overlay,
    )


def map_center_crop_heatmap(heatmap: np.ndarray, size: tuple[int, int], crop: int) -> np.ndarray:
    """Place crop saliency at its true coordinates, removing CenterCrop's zero padding."""
    width, height = size
    resized = cv2.resize(heatmap, (crop, crop), interpolation=cv2.INTER_CUBIC)
    result = np.zeros((height, width), dtype=np.float32)
    source_x, source_y = max(0, (crop-width)//2), max(0, (crop-height)//2)
    target_x, target_y = max(0, round((width-crop)/2)), max(0, round((height-crop)/2))
    w, h = min(width, crop), min(height, crop)
    result[target_y:target_y+h, target_x:target_x+w] = resized[source_y:source_y+h, source_x:source_x+w]
    return result


def restrict_center_overlay(original: Image.Image, overlay: Image.Image, crop: int) -> Image.Image:
    """Leave pixels outside the model's actual center crop untouched."""
    left, top = max(0, round((original.width-crop)/2)), max(0, round((original.height-crop)/2))
    box = (left, top, left+min(original.width,crop), top+min(original.height,crop))
    result = original.copy()
    result.paste(overlay.crop(box), box)
    return result
