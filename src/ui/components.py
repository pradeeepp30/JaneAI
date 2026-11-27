"""Reusable Streamlit UI components for verdicts, face galleries, calibration, and ethics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import streamlit as st
from PIL import Image

from src.models.fusion import VerdictResult

LIMITATIONS_ITEMS = [
    "Pretrained checkpoints may not generalise well beyond their original training datasets or unseen generators.",
    "Videos are analysed frame-by-frame with no temporal or audio-visual consistency model.",
    "The output score is a statistical probability estimate, not forensic proof of manipulation.",
    "Do not use this tool alone for legal, journalistic verification, or other high-stakes decisions.",
]


def render_header() -> None:
    st.markdown(
        """
        <div class="dfd-header">
            <h1>Ensemble ViT Deepfake Detector</h1>
            <p>Local multi-model Vision Transformer inference with face detection, video frame sampling, and Explainable AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_card(verdict: VerdictResult, subtitle: str = "") -> None:
    """Render a colour-coded verdict card showing fused P(Fake) and disagreement."""
    v = verdict.verdict
    if v == "Likely Fake":
        variant = "fake"
    elif v == "Likely Real":
        variant = "real"
    else:
        variant = "uncertain"

    extra_line = f" &bull; {subtitle}" if subtitle else ""
    st.markdown(
        f"""
        <div class="verdict-card verdict-card--{variant}">
            <div class="verdict-badge verdict-badge--{variant}">{v}</div>
            <div class="verdict-score">{verdict.p_fake:.1%} <span style="font-size:0.95rem;font-weight:500;opacity:0.75;">P(Fake)</span></div>
            <div class="verdict-meta">
                Fusion: <strong>{verdict.fusion_method}</strong> &bull;
                Model disagreement (std): <strong>{verdict.disagreement_std:.3f}</strong>{extra_line}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_per_model_table(
    probs_by_model: Mapping[str, float],
    weights: Mapping[str, float],
    label_summaries: Mapping[str, str],
    threshold: float,
) -> None:
    rows = []
    for name, p_fake in probs_by_model.items():
        rows.append(
            {
                "Model": name,
                "P(Fake)": round(float(p_fake), 4),
                "Confidence %": f"{float(p_fake):.1%}",
                "Weight": weights.get(name, 1.0),
                "Model Lean": "Fake" if p_fake >= threshold else "Real",
                "Label Mapping": label_summaries.get(name, ""),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_face_gallery(
    faces_data: Sequence[dict[str, Any]],
    selected_idx: int = 0,
) -> int:
    """Display detected face crops with per-face verdicts and let user pick one for inspection."""
    if not faces_data:
        return 0

    cols = st.columns(min(4, len(faces_data)))
    for i, item in enumerate(faces_data):
        col = cols[i % len(cols)]
        with col:
            crop: Image.Image = item["crop"]
            verdict: VerdictResult = item["verdict"]
            conf: float | None = item.get("det_confidence")
            caption = f"Face #{i + 1}: {verdict.verdict} ({verdict.p_fake:.1%})"
            if conf is not None:
                caption += f" | det {conf:.0%}"
            st.image(crop, caption=caption, use_container_width=True)

    if len(faces_data) > 1:
        options = list(range(len(faces_data)))
        selected_idx = st.selectbox(
            "Select face to inspect in detail & explain",
            options=options,
            index=min(selected_idx, len(options) - 1),
            format_func=lambda idx: (
                f"Face #{idx + 1} — {faces_data[idx]['verdict'].verdict} "
                f"({faces_data[idx]['verdict'].p_fake:.1%})"
            ),
        )
    return selected_idx


def render_limitations_panel() -> None:
    """Render limitations and responsible-use guidance."""
    st.subheader("Limitations & Responsible Use")
    for item in LIMITATIONS_ITEMS:
        st.markdown(f"- {item}")
    st.info(
        "All uploaded images and videos are processed locally in memory or temporary files "
        "that are deleted immediately after inference. No uploads are stored on disk."
    )
