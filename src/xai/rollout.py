"""Attention Rollout explainability for ViT and DeiT models."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from PIL import Image

from src.models.wrapper import ModelWrapper
from src.xai.gradcam import ExplanationResult, XAIError, render_heatmap_overlay, map_center_crop_heatmap, restrict_center_overlay


def compute_attention_rollout(
    wrapper: ModelWrapper,
    image: Image.Image,
    opacity: float = 0.45,
    discard_ratio: float = 0.1,
) -> ExplanationResult:
    """Compute Abnar & Zuidema (2020) Attention Rollout for ViT/DeiT architectures."""
    arch = wrapper.spec.architecture.strip().lower()
    if arch not in {"vit", "deit", "gend_clip", "gend_pe", "community_forensics", "dda"}:
        raise XAIError(
            f"Attention Rollout applies to global-attention ViT/DeiT models, not '{wrapper.spec.architecture}'. "
            "Use Grad-CAM or SHAP for this architecture."
        )

    wrapper.load()
    hf_model = wrapper.model
    input_tensor = wrapper.preprocess_tensor(image)

    with torch.no_grad():
        outputs = hf_model(pixel_values=input_tensor, output_attentions=True)

    attentions = getattr(outputs, "attentions", None)
    if not attentions:
        raise XAIError(
            f"Model '{wrapper.spec.name}' did not return attention matrices. "
            "Ensure it was loaded with attn_implementation='eager'."
        )

    num_tokens = attentions[0].size(-1)
    result = torch.eye(num_tokens, device="cpu", dtype=torch.float32)

    for layer_attn in attentions:
        # layer_attn shape: (1, num_heads, N, N) -> mean across heads
        attn_heads_fused = layer_attn[0].detach().float().cpu().mean(dim=0)

        if discard_ratio > 0.0:
            flat = attn_heads_fused.view(-1)
            k = int(flat.numel() * discard_ratio)
            if k > 0:
                _, low_indices = torch.topk(flat, k, largest=False)
                # Preserve CLS token self-attention
                low_indices = low_indices[low_indices != 0]
                flat[low_indices] = 0.0

        eye = torch.eye(num_tokens, dtype=torch.float32)
        aug = 0.5 * attn_heads_fused + 0.5 * eye
        aug = aug / torch.clamp(aug.sum(dim=-1, keepdim=True), min=1e-8)
        result = torch.matmul(aug, result)

    # Determine prefix tokens (1 for ViT/standard DeiT, 2 for distilled DeiT)
    if arch == "deit" and math.isqrt(max(0, num_tokens - 2)) ** 2 == (num_tokens - 2):
        drop_tokens = 2
    else:
        drop_tokens = 1

    cls_to_patches = result[0, drop_tokens:]
    n_patches = cls_to_patches.numel()
    side = math.isqrt(n_patches)
    if side * side != n_patches:
        raise XAIError(f"Unexpected patch token count {n_patches} in Attention Rollout.")

    mask = cls_to_patches.reshape(side, side).numpy().astype(np.float32)
    m_min, m_max = float(mask.min()), float(mask.max())
    if m_max > m_min:
        mask = (mask - m_min) / (m_max - m_min)
    else:
        mask = np.zeros_like(mask, dtype=np.float32)

    orig_rgb = image.convert("RGB")
    hm_resized = map_center_crop_heatmap(mask, orig_rgb.size, 336) if arch == "dda" else cv2.resize(mask, orig_rgb.size, interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0).astype(np.float32)
    overlay = render_heatmap_overlay(orig_rgb, hm_resized, opacity=opacity)
    if arch == "dda":overlay = restrict_center_overlay(orig_rgb, overlay, 336)

    fake_idx = wrapper.label_mapping.primary_fake_index
    return ExplanationResult(
        method="Attention Rollout",
        model_name=wrapper.spec.name,
        target_class_label=f"{fake_idx}: {wrapper.label_mapping.id2label[fake_idx]} (CLS rollout)",
        heatmap=hm_resized,
        overlay=overlay,
    )
