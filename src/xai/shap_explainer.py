"""On-demand SHAP image explanations using partition masking (slow, gated in UI)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.models.wrapper import ModelWrapper
from src.xai.gradcam import ExplanationResult, XAIError, render_heatmap_overlay


def compute_shap_explanation(
    wrapper: ModelWrapper,
    image: Image.Image,
    max_evals: int = 64,
    opacity: float = 0.45,
) -> ExplanationResult:
    """Run SHAP Partition Explainer on a resized 224x224 face crop for P(Fake)."""
    try:
        import shap
    except ImportError as exc:
        raise XAIError("The 'shap' library is not installed in this environment.") from exc

    wrapper.load()
    orig_rgb = image.convert("RGB")
    work_size = (224, 224)
    img_224 = np.asarray(orig_rgb.resize(work_size, Image.Resampling.BILINEAR), dtype=np.uint8)

    def predict_fn(images_np: np.ndarray) -> np.ndarray:
        pil_batch = [
            Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
            for arr in images_np
        ]
        p_fake = wrapper.predict_proba(pil_batch, batch_size=16)
        p_real = 1.0 - p_fake
        return np.stack([p_real, p_fake], axis=1)

    try:
        masker = shap.maskers.Image("inpaint_telea", img_224.shape)
    except Exception:
        masker = shap.maskers.Image("blur(16,16)", img_224.shape)

    explainer = shap.Explainer(predict_fn, masker, output_names=["Real", "Fake"])
    shap_values = explainer(
        img_224[np.newaxis, ...],
        max_evals=max(32, int(max_evals)),
        batch_size=16,
        outputs=[1],
        silent=True,
    )

    # shap_values.values shape: (1, 224, 224, 3, 1) or (1, 224, 224, 3)
    vals = np.asarray(shap_values.values[0], dtype=np.float32)
    if vals.ndim == 4:
        vals = vals[..., 0]
    # Positive contributions pushing prediction toward FAKE, summed across RGB channels
    pos_map = np.maximum(vals, 0.0).sum(axis=-1)
    scale = float(np.percentile(pos_map, 99.0)) if pos_map.size else 0.0
    if scale > 1e-8:
        hm_224 = np.clip(pos_map / scale, 0.0, 1.0)
    else:
        abs_map = np.abs(vals).sum(axis=-1)
        max_val = float(abs_map.max())
        hm_224 = np.clip(abs_map / max_val, 0.0, 1.0) if max_val > 1e-8 else np.zeros(work_size, dtype=np.float32)

    hm_pil = Image.fromarray(np.uint8(hm_224 * 255.0)).resize(orig_rgb.size, Image.Resampling.BICUBIC)
    hm_resized = np.asarray(hm_pil, dtype=np.float32) / 255.0
    overlay = render_heatmap_overlay(orig_rgb, hm_resized, opacity=opacity)

    fake_idx = wrapper.label_mapping.primary_fake_index
    return ExplanationResult(
        method=f"SHAP (max_evals={max_evals})",
        model_name=wrapper.spec.name,
        target_class_label=f"{fake_idx}: {wrapper.label_mapping.id2label[fake_idx]} (FAKE)",
        heatmap=hm_resized,
        overlay=overlay,
    )
