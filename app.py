"""Ensemble ViT Deepfake Detector - Streamlit entry point."""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.ingestion import Evidence, IngestionError, safe_name
from src.data.faces import DetectedFace, FaceDetector, draw_face_boxes
from src.data.video import (
    VideoProcessingError,
    aggregate_frame_scores,
    extract_sampled_frames_from_bytes,
)
from src.models.fusion import VerdictResult, fuse_predictions
from src.models.registry import (
    AppConfig,
    ModelSpec,
    load_app_config,
    resolve_project_path,
    stacking_checkpoint_exists,
)
from src.models.wrapper import ModelLoadError, ModelWrapper
from src.ui.charts import (
    build_model_bar_chart,
    build_probability_gauge,
    build_video_timeline_chart,
)
from src.ui.components import (
    render_face_gallery,
    render_header,
    render_limitations_panel,
    render_per_model_table,
    render_verdict_card,
)
from src.ui.styles import inject_custom_css
from src.utils.device import get_device, get_environment_info
from src.utils.report import build_report_payload, report_to_csv_bytes, report_to_json_bytes
from src.xai.gradcam import XAIError, compute_gradcam, render_heatmap_overlay
from src.xai.rollout import compute_attention_rollout
from src.xai.shap_explainer import compute_shap_explanation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}


@st.cache_resource(show_spinner=False)
def get_cached_config() -> AppConfig:
    return load_app_config()


@st.cache_resource(show_spinner=False)
def get_cached_face_detector(
    min_confidence: float,
    margin_ratio: float,
    min_face_size: int,
) -> FaceDetector:
    return FaceDetector(
        min_confidence=min_confidence,
        margin_ratio=margin_ratio,
        min_face_size=min_face_size,
    )


@st.cache_resource(show_spinner=False)
def load_cached_model_wrapper(
    name: str,
    source: str,
    architecture: str,
    weight: float,
    fake_labels: tuple[str, ...],
    real_labels: tuple[str, ...],
    is_local: bool,
    replacements: tuple[str, ...],
    revision: str | None = None,
) -> tuple[ModelWrapper | None, str | None, tuple[str, ...]]:
    """Load and cache a single ModelWrapper; return (wrapper, error_msg, replacements)."""
    spec = ModelSpec(
        name=name,
        source=source,
        architecture=architecture,
        enabled=True,
        weight=weight,
        fake_labels=fake_labels,
        real_labels=real_labels,
        is_local=is_local,
        replacements=replacements,
        revision=revision,
    )
    wrapper = ModelWrapper(spec=spec, device=get_device())
    try:
        wrapper.load()
        return wrapper, None, ()
    except ModelLoadError as exc:
        return None, str(exc), exc.replacements
    except Exception as exc:
        return None, f"Unexpected error loading '{name}': {exc}", replacements


def load_selected_models(
    selected_specs: list[ModelSpec],
) -> tuple[dict[str, ModelWrapper], dict[str, tuple[str, tuple[str, ...]]]]:
    """Load all enabled models, isolating per-model load errors."""
    loaded: dict[str, ModelWrapper] = {}
    failed: dict[str, tuple[str, tuple[str, ...]]] = {}
    for spec in selected_specs:
        wrapper, err, replacements = load_cached_model_wrapper(
            name=spec.name,
            source=spec.source,
            architecture=spec.architecture,
            weight=spec.weight,
            fake_labels=spec.fake_labels,
            real_labels=spec.real_labels,
            is_local=spec.is_local,
            replacements=spec.replacements,
            revision=spec.revision,
        )
        if wrapper is not None:
            loaded[spec.name] = wrapper
        else:
            failed[spec.name] = (err or "Unknown load error", replacements)
    return loaded, failed


def _init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None
    if "no_face_detected" not in st.session_state:
        st.session_state["no_face_detected"] = False
    if "analyze_full_image" not in st.session_state:
        st.session_state["analyze_full_image"] = False
    if "xai_cache" not in st.session_state:
        st.session_state["xai_cache"] = {}


def _run_ensemble_on_images(
    images: list[Image.Image],
    wrappers: dict[str, ModelWrapper],
    weights: dict[str, float],
    fusion_method: str,
    meta_path: Path,
    threshold: float,
    uncertain_band: tuple[float, float],
) -> tuple[list[dict[str, float]], list[VerdictResult], dict[str, str]]:
    """Run all loaded models on a list of face/full images and fuse per-image scores."""
    per_model_arrays: dict[str, list[float]] = {}
    label_summaries: dict[str, str] = {}

    for name, wrapper in wrappers.items():
        probs = wrapper.predict_proba(images, batch_size=16)
        per_model_arrays[name] = [float(x) for x in probs.tolist()]
        label_summaries[name] = wrapper.label_mapping.summary()

    per_image_model_probs: list[dict[str, float]] = []
    per_image_verdicts: list[VerdictResult] = []
    for idx in range(len(images)):
        model_probs = {name: per_model_arrays[name][idx] for name in wrappers}
        verdict = fuse_predictions(
            probs_by_model=model_probs,
            method=fusion_method,
            weights=weights,
            meta_path=meta_path if fusion_method == "stacking" else None,
            threshold=threshold,
            uncertain_low=uncertain_band[0],
            uncertain_high=uncertain_band[1],
        )
        per_image_model_probs.append(model_probs)
        per_image_verdicts.append(verdict)

    return per_image_model_probs, per_image_verdicts, label_summaries


def _analyze_image(
    file_bytes: bytes,
    filename: str,
    wrappers: dict[str, ModelWrapper],
    detector: FaceDetector,
    weights: dict[str, float],
    fusion_method: str,
    meta_path: Path,
    threshold: float,
    uncertain_band: tuple[float, float],
    allow_full_image: bool,
    mime: str | None = None,
) -> dict[str, Any] | None:
    t0 = time.perf_counter()
    try:
        original = Evidence.ingest(file_bytes, filename, mime)
        filename = original.filename
        with Image.open(io.BytesIO(original.original)) as image:
            pil_img = ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Could not decode image '{filename}': {exc}")
        return None

    faces: list[DetectedFace] = detector.detect_faces(pil_img)
    used_full_image = False

    if not faces:
        st.session_state["no_face_detected"] = True
        if not allow_full_image:
            st.warning(
                "No face was detected in this image with sufficient confidence. "
                "Enable **'Analyse full image anyway'** below if you still want to run the ensemble."
            )
            return None
        used_full_image = True
        target_images = [pil_img]
        det_confidences: list[float | None] = [None]
    else:
        st.session_state["no_face_detected"] = False
        target_images = [f.crop for f in faces]
        det_confidences = [f.confidence for f in faces]

    per_face_probs, per_face_verdicts, label_summaries = _run_ensemble_on_images(
        images=target_images,
        wrappers=wrappers,
        weights=weights,
        fusion_method=fusion_method,
        meta_path=meta_path,
        threshold=threshold,
        uncertain_band=uncertain_band,
    )

    faces_data = []
    for i, crop in enumerate(target_images):
        faces_data.append(
            {
                "face_index": i,
                "crop": crop,
                "det_confidence": det_confidences[i],
                "model_probs": per_face_probs[i],
                "verdict": per_face_verdicts[i],
            }
        )

    # Primary verdict = highest p_fake among detected faces (most suspicious face)
    primary_idx = max(range(len(faces_data)), key=lambda i: faces_data[i]["verdict"].p_fake)
    primary_verdict = faces_data[primary_idx]["verdict"]
    primary_probs = faces_data[primary_idx]["model_probs"]

    annotated_img = (
        draw_face_boxes(
            pil_img,
            faces,
            labels=[
                f"Face #{i + 1}: {faces_data[i]['verdict'].p_fake:.0%}"
                for i in range(len(faces))
            ],
        )
        if faces
        else pil_img
    )

    elapsed = time.perf_counter() - t0
    report = build_report_payload(
        filename=filename,
        media_type="image",
        verdict=primary_verdict.verdict,
        fused_p_fake=primary_verdict.p_fake,
        disagreement_std=primary_verdict.disagreement_std,
        fusion_method=fusion_method,
        threshold=threshold,
        uncertain_band=uncertain_band,
        per_model_probs=primary_probs,
        label_summaries=label_summaries,
        extra={
            "faces_detected": len(faces),
            "used_full_image_fallback": used_full_image,
            "elapsed_sec": round(elapsed, 3),
        },
    )
    return {
        "media_type": "image",
        "filename": filename,
        "original_image": pil_img,
        "annotated_image": annotated_img,
        "faces_data": faces_data,
        "primary_face_idx": primary_idx,
        "verdict": primary_verdict,
        "model_probs": primary_probs,
        "label_summaries": label_summaries,
        "used_full_image": used_full_image,
        "elapsed_sec": elapsed,
        "report": report,
    }


def _analyze_video(
    file_bytes: bytes,
    filename: str,
    suffix: str,
    wrappers: dict[str, ModelWrapper],
    detector: FaceDetector,
    weights: dict[str, float],
    fusion_method: str,
    meta_path: Path,
    threshold: float,
    uncertain_band: tuple[float, float],
    num_frames: int,
    video_agg: str,
    app_cfg: AppConfig,
    allow_full_frame: bool,
) -> dict[str, Any] | None:
    t0 = time.perf_counter()
    progress = st.progress(0.0, text="Decoding video frames...")
    try:
        sampled = extract_sampled_frames_from_bytes(
            video_bytes=file_bytes,
            suffix=suffix,
            num_frames=num_frames,
            max_file_size_mb=app_cfg.video.max_file_size_mb,
            max_duration_sec=app_cfg.video.max_duration_sec,
            progress_callback=lambda done, total, msg: progress.progress(
                min(0.35, 0.35 * done / max(1, total)), text=msg
            ),
        )
    except VideoProcessingError as exc:
        progress.empty()
        st.error(f"Video error: {exc}")
        return None

    frame_crops: list[Image.Image] = []
    frame_indices: list[int] = []
    timestamps_sec: list[float] = []
    faces_found_frames = 0

    for i, (frame, f_idx, ts) in enumerate(
        zip(sampled.frames, sampled.frame_indices, sampled.timestamps_sec)
    ):
        progress.progress(
            0.35 + 0.30 * (i + 1) / max(1, len(sampled.frames)),
            text=f"Detecting faces in frame {i + 1}/{len(sampled.frames)}...",
        )
        detected = detector.detect_faces(frame)
        if detected:
            faces_found_frames += 1
            # Use highest-confidence face per frame for temporal tracking
            frame_crops.append(detected[0].crop)
            frame_indices.append(f_idx)
            timestamps_sec.append(ts)
        elif allow_full_frame:
            frame_crops.append(frame)
            frame_indices.append(f_idx)
            timestamps_sec.append(ts)

    if not frame_crops:
        progress.empty()
        st.session_state["no_face_detected"] = True
        st.warning(
            "No faces were detected in any sampled video frame. "
            "Enable **'Analyse full image anyway'** to score full frames instead."
        )
        return None

    st.session_state["no_face_detected"] = False
    progress.progress(0.70, text="Running ensemble ViT inference across sampled frames...")

    per_frame_model_probs, per_frame_verdicts, label_summaries = _run_ensemble_on_images(
        images=frame_crops,
        wrappers=wrappers,
        weights=weights,
        fusion_method=fusion_method,
        meta_path=meta_path,
        threshold=threshold,
        uncertain_band=uncertain_band,
    )
    progress.progress(1.0, text="Done")
    progress.empty()

    per_frame_fused = [v.p_fake for v in per_frame_verdicts]
    agg_p_fake = aggregate_frame_scores(
        per_frame_fused,
        method=video_agg,
        topk_ratio=app_cfg.video.topk_ratio,
    )

    # Aggregate each model across frames with the same aggregation rule
    agg_model_probs = {
        name: aggregate_frame_scores(
            [row[name] for row in per_frame_model_probs],
            method=video_agg,
            topk_ratio=app_cfg.video.topk_ratio,
        )
        for name in wrappers
    }
    overall_verdict = fuse_predictions(
        probs_by_model=agg_model_probs,
        method=fusion_method,
        weights=weights,
        meta_path=meta_path if fusion_method == "stacking" else None,
        threshold=threshold,
        uncertain_low=uncertain_band[0],
        uncertain_high=uncertain_band[1],
    )
    # Keep aggregated frame score aligned with per-frame aggregation method
    overall_verdict = VerdictResult(
        p_fake=agg_p_fake,
        verdict=fuse_predictions(
            probs_by_model={"__agg__": agg_p_fake},
            method="soft_vote",
            threshold=threshold,
            uncertain_low=uncertain_band[0],
            uncertain_high=uncertain_band[1],
        ).verdict,
        disagreement_std=overall_verdict.disagreement_std,
        fusion_method=f"{fusion_method} + {video_agg}",
    )

    # Top-4 most suspicious frames for face-crop gallery & explanation
    ranked_indices = sorted(
        range(len(frame_crops)), key=lambda idx: per_frame_fused[idx], reverse=True
    )
    top_faces_data = [
        {
            "face_index": rank,
            "frame_idx": frame_indices[idx],
            "timestamp_sec": timestamps_sec[idx],
            "crop": frame_crops[idx],
            "det_confidence": None,
            "model_probs": per_frame_model_probs[idx],
            "verdict": per_frame_verdicts[idx],
        }
        for rank, idx in enumerate(ranked_indices[:4])
    ]

    elapsed = time.perf_counter() - t0
    report = build_report_payload(
        filename=filename,
        media_type="video",
        verdict=overall_verdict.verdict,
        fused_p_fake=overall_verdict.p_fake,
        disagreement_std=overall_verdict.disagreement_std,
        fusion_method=overall_verdict.fusion_method,
        threshold=threshold,
        uncertain_band=uncertain_band,
        per_model_probs=agg_model_probs,
        label_summaries=label_summaries,
        extra={
            "sampled_frames": len(sampled.frames),
            "frames_analyzed": len(frame_crops),
            "faces_detected_frames": faces_found_frames,
            "duration_sec": round(sampled.duration_sec, 2),
            "fps": round(sampled.fps, 2),
            "video_aggregation": video_agg,
            "elapsed_sec": round(elapsed, 3),
        },
    )

    return {
        "media_type": "video",
        "filename": filename,
        "faces_data": top_faces_data,
        "primary_face_idx": 0,
        "verdict": overall_verdict,
        "model_probs": agg_model_probs,
        "label_summaries": label_summaries,
        "timeline": {
            "frame_indices": frame_indices,
            "timestamps_sec": timestamps_sec,
            "scores": per_frame_fused,
            "duration_sec": sampled.duration_sec,
            "fps": sampled.fps,
            "sampled_count": len(sampled.frames),
            "faces_found_frames": faces_found_frames,
        },
        "elapsed_sec": elapsed,
        "report": report,
    }


def _render_calibration_panel(wrappers: dict[str, ModelWrapper]) -> None:
    st.subheader("Label Calibration Check")
    st.caption(
        "Upload one known-real face image and one known-fake face image to verify how each "
        "model's config.id2label maps to REAL / FAKE probabilities."
    )
    c1, c2 = st.columns(2)
    with c1:
        real_file = st.file_uploader(
            "Known REAL image", type=sorted(IMAGE_EXTENSIONS), key="cal_real"
        )
    with c2:
        fake_file = st.file_uploader(
            "Known FAKE image", type=sorted(IMAGE_EXTENSIONS), key="cal_fake"
        )

    if st.button("Run Calibration Check", disabled=not (real_file and fake_file and wrappers)):
        try:
            samples = []
            for upload in (real_file, fake_file):
                evidence = Evidence.ingest(upload.getvalue(), upload.name, upload.type)
                with Image.open(io.BytesIO(evidence.original)) as image:
                    samples.append(ImageOps.exif_transpose(image).convert("RGB"))
            real_img, fake_img = samples
        except IngestionError as exc:
            st.error(str(exc))
            return

        rows = []
        with st.spinner("Running calibration check across loaded models..."):
            for name, wrapper in wrappers.items():
                details = wrapper.predict_detailed([real_img, fake_img])
                real_det, fake_det = details[0], details[1]
                passed = fake_det.p_fake > real_det.p_fake
                rows.append(
                    {
                        "Model": name,
                        "id2label Mapping": wrapper.label_mapping.summary(),
                        "Known-Real P(Fake)": f"{real_det.p_fake:.4f}",
                        "Known-Real Top Label": f"{real_det.predicted_raw_label} ({real_det.predicted_canonical})",
                        "Known-Fake P(Fake)": f"{fake_det.p_fake:.4f}",
                        "Known-Fake Top Label": f"{fake_det.predicted_raw_label} ({fake_det.predicted_canonical})",
                        "Calibration Check": "PASS (Fake > Real)" if passed else "CHECK MAPPING",
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="JANE AI",
        page_icon="🛡️",
        layout="wide",
    )
    inject_custom_css()
    _init_session_state()

    app_cfg = load_app_config()
    meta_path = resolve_project_path(app_cfg.fusion.stacking_model_path)
    has_stacking = stacking_checkpoint_exists(app_cfg.fusion.stacking_model_path)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("Configuration")

        st.subheader("Ensemble Models")
        selected_specs: list[ModelSpec] = []
        for spec in app_cfg.models:
            missing_local = spec.auto_enable_if_exists and not spec.auto_enabled and not spec.enabled
            if spec.auto_enabled:
                badge = " (auto-enabled local)"
            elif missing_local:
                badge = " (not trained yet)"
            elif spec.is_local:
                badge = " (local)"
            else:
                badge = ""

            help_text = (
                f"Local checkpoint not found at '{spec.source}'. "
                f"Run `python scripts/train.py --arch {spec.architecture}` to train and auto-enable."
                if missing_local
                else f"Source: {spec.source} | Arch: {spec.architecture} | Weight: {spec.weight}"
            )
            toggle_key = f"model_toggle_{spec.name}"
            if missing_local:
                st.session_state[toggle_key] = False

            checked = st.checkbox(
                f"{spec.name}{badge}",
                value=spec.enabled,
                disabled=missing_local,
                key=toggle_key,
                help=help_text,
            )
            if checked and not missing_local:
                selected_specs.append(spec)

        st.divider()
        st.subheader("Fusion & Thresholds")
        fusion_options = ["weighted_vote", "soft_vote"]
        if has_stacking:
            fusion_options.append("stacking")

        default_fusion_idx = (
            fusion_options.index(app_cfg.fusion.default_method)
            if app_cfg.fusion.default_method in fusion_options
            else 0
        )
        fusion_method = st.selectbox(
            "Fusion method",
            options=fusion_options,
            index=default_fusion_idx,
            format_func=lambda m: {
                "weighted_vote": "Weighted Vote (from YAML)",
                "soft_vote": "Soft Vote (Mean)",
                "stacking": "Stacking (meta.pkl)",
            }[m],
        )

        threshold = st.slider(
            "Decision threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(app_cfg.thresholds.decision_threshold),
            step=0.01,
        )
        uncertain_band = st.slider(
            "Uncertain band",
            min_value=0.0,
            max_value=1.0,
            value=(
                float(app_cfg.thresholds.uncertain_low),
                float(app_cfg.thresholds.uncertain_high),
            ),
            step=0.02,
        )

        st.divider()
        st.subheader("Video & Explainability")
        num_frames = st.slider(
            "Frames per video",
            min_value=4,
            max_value=48,
            value=int(app_cfg.video.default_num_frames),
            step=2,
        )
        video_agg = st.selectbox(
            "Video score aggregation",
            options=["mean", "topk_mean"],
            index=0 if app_cfg.video.default_aggregation == "mean" else 1,
            format_func=lambda x: "Mean across frames" if x == "mean" else "Top-K mean (peak frames)",
        )
        xai_method = st.selectbox(
            "Explanation method",
            options=["Grad-CAM", "Attention Rollout", "SHAP (on-demand)"],
        )

    # ---------------- Main ----------------
    render_header()

    if not selected_specs:
        st.warning("Select at least one model in the sidebar to run inference.")
        return

    with st.spinner("Loading selected ViT models..."):
        loaded_wrappers, failed_models = load_selected_models(selected_specs)

    for failed_name, (err_msg, replacements) in failed_models.items():
        sug = ", ".join(replacements) if replacements else "prithivMLmods/Deep-Fake-Detector-v2-Model"
        st.error(f"**{failed_name}**: {err_msg}")
        st.info(f"Suggested replacement from huggingface.co: `{sug}`")

    if not loaded_wrappers:
        st.error("No models could be loaded. Please check your network or local checkpoints.")
        return

    detector = get_cached_face_detector(
        min_confidence=app_cfg.face_detection.min_confidence,
        margin_ratio=app_cfg.face_detection.margin_ratio,
        min_face_size=app_cfg.face_detection.min_face_size,
    )
    weights = {s.name: s.weight for s in selected_specs if s.name in loaded_wrappers}

    uploaded_file = st.file_uploader(
        "Upload a face image or short video",
        type=sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
        help=(
            f"Images: {', '.join(sorted(IMAGE_EXTENSIONS))} | "
            f"Videos: {', '.join(sorted(VIDEO_EXTENSIONS))} "
            f"(max {app_cfg.video.max_file_size_mb} MB / {app_cfg.video.max_duration_sec}s)"
        ),
    )

    col_btn, col_toggle = st.columns([1, 2])
    with col_btn:
        analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)
    with col_toggle:
        allow_full_image = st.toggle(
            "Analyse full image anyway (if no face detected)",
            value=st.session_state.get("analyze_full_image", False),
            key="analyze_full_image",
        )

    if analyze_clicked:
        if uploaded_file is None:
            st.warning("Please upload an image or video first.")
        else:
            ext = Path(uploaded_file.name).suffix.lower().lstrip(".")
            file_bytes = uploaded_file.getvalue()
            if ext in IMAGE_EXTENSIONS:
                with st.spinner("Detecting faces and running ensemble inference..."):
                    res = _analyze_image(
                        file_bytes=file_bytes,
                        filename=safe_name(uploaded_file.name),
                        mime=uploaded_file.type,
                        wrappers=loaded_wrappers,
                        detector=detector,
                        weights=weights,
                        fusion_method=fusion_method,
                        meta_path=meta_path,
                        threshold=threshold,
                        uncertain_band=uncertain_band,
                        allow_full_image=allow_full_image,
                    )
            elif ext in VIDEO_EXTENSIONS:
                res = _analyze_video(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                    suffix=f".{ext}",
                    wrappers=loaded_wrappers,
                    detector=detector,
                    weights=weights,
                    fusion_method=fusion_method,
                    meta_path=meta_path,
                    threshold=threshold,
                    uncertain_band=uncertain_band,
                    num_frames=num_frames,
                    video_agg=video_agg,
                    app_cfg=app_cfg,
                    allow_full_frame=allow_full_image,
                )
            else:
                st.error(f"Unsupported file type '.{ext}'.")
                res = None

            if res is not None:
                st.session_state["analysis_result"] = res
                st.session_state["history"].insert(
                    0,
                    {
                        "File": res["filename"],
                        "Type": res["media_type"],
                        "Verdict": res["verdict"].verdict,
                        "P(Fake)": round(res["verdict"].p_fake, 4),
                        "Std": round(res["verdict"].disagreement_std, 4),
                        "Fusion": res["verdict"].fusion_method,
                        "Time (s)": round(res["elapsed_sec"], 2),
                    },
                )

    result = st.session_state.get("analysis_result")

    tab_result, tab_xai, tab_timeline, tab_details, tab_models = st.tabs(
        ["Result", "Explanation", "Video timeline", "Details", "Models & Calibration"]
    )

    with tab_result:
        if result is None:
            st.info("Upload an image or video and click **Analyze** to view results.")
        else:
            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
                subtitle = (
                    f"{len(result['faces_data'])} face(s) analysed"
                    if result["media_type"] == "image"
                    else f"{len(result['timeline']['scores'])} frames analysed"
                )
                render_verdict_card(result["verdict"], subtitle=f"{subtitle} &bull; Runtime: {result['elapsed_sec']:.2f}s")
            with c_right:
                st.plotly_chart(
                    build_probability_gauge(
                        result["verdict"].p_fake,
                        uncertain_low=uncertain_band[0],
                        uncertain_high=uncertain_band[1],
                        threshold=threshold,
                    ),
                    use_container_width=True,
                )

            st.subheader("Per-Model Breakdown")
            st.plotly_chart(
                build_model_bar_chart(result["model_probs"], threshold=threshold),
                use_container_width=True,
            )
            render_per_model_table(
                probs_by_model=result["model_probs"],
                weights=weights,
                label_summaries=result["label_summaries"],
                threshold=threshold,
            )

            st.subheader(
                "Detected Faces Gallery" if result["media_type"] == "image" else "Top Suspicious Frames"
            )
            if result["media_type"] == "image" and result.get("annotated_image") is not None:
                with st.expander("View full image with face bounding boxes", expanded=False):
                    st.image(result["annotated_image"], use_container_width=True)

            selected_idx = render_face_gallery(
                result["faces_data"],
                selected_idx=result.get("primary_face_idx", 0),
            )
            result["selected_face_idx"] = selected_idx

    with tab_xai:
        if result is None:
            st.info("Run an analysis first to inspect Grad-CAM, Attention Rollout, or SHAP explanations.")
        else:
            st.warning(
                "Note: Explanation heatmaps show **where the model focused its attention**, "
                "not forensic proof of manipulation."
            )
            sel_idx = int(result.get("selected_face_idx", result.get("primary_face_idx", 0)))
            sel_idx = min(sel_idx, len(result["faces_data"]) - 1)
            face_entry = result["faces_data"][sel_idx]
            target_crop: Image.Image = face_entry["crop"]

            ctrl1, ctrl2 = st.columns([1.4, 1.0])
            with ctrl1:
                xai_model_name = st.selectbox(
                    "Model to explain",
                    options=list(loaded_wrappers.keys()),
                    key="xai_model_selector",
                )
            with ctrl2:
                opacity = st.slider(
                    "Heatmap opacity",
                    min_value=0.10,
                    max_value=0.90,
                    value=0.45,
                    step=0.05,
                    key="xai_opacity",
                )

            xai_wrapper = loaded_wrappers[xai_model_name]
            cache_key = (result["filename"], sel_idx, xai_model_name, xai_method)
            xai_cache: dict[tuple[Any, ...], Any] = st.session_state["xai_cache"]

            if xai_method == "SHAP (on-demand)":
                st.caption(
                    "SHAP estimates per-region pixel contributions via repeated masked forward passes. "
                    "This can take 20–90 seconds on CPU."
                )
                shap_col1, shap_col2 = st.columns([1.4, 1.0])
                with shap_col1:
                    max_evals = st.slider(
                        "SHAP max evaluations (lower = faster)",
                        min_value=32,
                        max_value=200,
                        value=64,
                        step=16,
                        key="shap_max_evals",
                    )
                with shap_col2:
                    run_shap = st.button("Run SHAP (slow)", type="primary", use_container_width=True)

                if run_shap:
                    with st.spinner(f"Computing SHAP explanation (max_evals={max_evals})..."):
                        try:
                            xai_res = compute_shap_explanation(
                                xai_wrapper,
                                target_crop,
                                max_evals=max_evals,
                                opacity=opacity,
                            )
                            xai_cache[cache_key] = xai_res
                        except XAIError as exc:
                            st.error(str(exc))
            else:
                if cache_key not in xai_cache:
                    with st.spinner(f"Computing {xai_method} for {xai_model_name}..."):
                        try:
                            if xai_method == "Grad-CAM":
                                xai_cache[cache_key] = compute_gradcam(
                                    xai_wrapper, target_crop, opacity=opacity
                                )
                            else:
                                xai_cache[cache_key] = compute_attention_rollout(
                                    xai_wrapper, target_crop, opacity=opacity
                                )
                        except XAIError as exc:
                            st.warning(str(exc))

            xai_res = xai_cache.get(cache_key)
            if xai_res is not None:
                blended_overlay = render_heatmap_overlay(
                    target_crop, xai_res.heatmap, opacity=opacity
                )
                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    st.image(
                        target_crop,
                        caption=f"Original ({'Face #' + str(sel_idx + 1)})",
                        use_container_width=True,
                    )
                with img_c2:
                    st.image(
                        blended_overlay,
                        caption=f"{xai_res.method} — {xai_model_name} | Target: {xai_res.target_class_label}",
                        use_container_width=True,
                    )

    with tab_timeline:
        if result is None or result["media_type"] != "video":
            st.info("Upload and analyse a video to view its per-frame P(Fake) timeline.")
        else:
            tl = result["timeline"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Duration", f"{tl['duration_sec']:.1f}s")
            m2.metric("FPS", f"{tl['fps']:.1f}")
            m3.metric("Frames Sampled", str(tl["sampled_count"]))
            m4.metric("Frames w/ Face", str(tl["faces_found_frames"]))

            st.plotly_chart(
                build_video_timeline_chart(
                    timestamps_sec=tl["timestamps_sec"],
                    frame_indices=tl["frame_indices"],
                    scores=tl["scores"],
                    uncertain_low=uncertain_band[0],
                    uncertain_high=uncertain_band[1],
                    threshold=threshold,
                ),
                use_container_width=True,
            )

    with tab_details:
        if result is None:
            st.info("No active analysis result yet.")
        else:
            st.subheader("Download Report")
            d1, d2 = st.columns(2)
            base_name = Path(result["filename"]).stem
            with d1:
                st.download_button(
                    label="Download JSON Report",
                    data=report_to_json_bytes(result["report"]),
                    file_name=f"{base_name}_deepfake_report.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    label="Download CSV Report",
                    data=report_to_csv_bytes(result["report"]),
                    file_name=f"{base_name}_deepfake_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            st.subheader("Raw Label Mappings & Report Payload")
            st.json(result["report"])

        st.subheader("Session History (in memory only)")
        if st.session_state["history"]:
            st.dataframe(
                pd.DataFrame(st.session_state["history"]),
                use_container_width=True,
                hide_index=True,
            )
            if st.button("Clear Session History"):
                st.session_state["history"] = []
                st.rerun()
        else:
            st.caption("No items analysed in this session yet.")

    with tab_models:
        st.subheader("Loaded Ensemble Models")
        model_rows = []
        for spec in app_cfg.models:
            w = loaded_wrappers.get(spec.name)
            if w:
                status = "Loaded"
            elif spec.name in failed_models:
                status = "Failed"
            elif spec.auto_enable_if_exists and not spec.auto_enabled:
                status = "Not trained yet"
            else:
                status = "Disabled"
            model_rows.append(
                {
                    "Name": spec.name,
                    "Architecture": spec.architecture.upper(),
                    "Source": spec.source,
                    "Status": status,
                    "Weight": spec.weight,
                    "Resolved id2label": w.label_mapping.summary() if w else "—",
                }
            )
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

        _render_calibration_panel(loaded_wrappers)

        st.divider()
        env_info = get_environment_info(get_device())
        st.subheader("Runtime & Library Versions")
        c_dev, c_ver = st.columns([1, 2])
        with c_dev:
            st.markdown(f"**Compute device:** `{env_info['device']}`")
            if env_info["gpu_name"]:
                st.markdown(f"**GPU:** `{env_info['gpu_name']}` ({env_info['gpu_vram_gb']} GB)")
            st.markdown(f"**Python:** `{env_info['python']}` ({env_info['os']})")
        with c_ver:
            ver_df = pd.DataFrame(
                [{"Library": k, "Version": v} for k, v in env_info["versions"].items()]
            )
            st.dataframe(ver_df, use_container_width=True, hide_index=True)

        st.divider()
        render_limitations_panel()


if __name__ == "__main__":
    main()
