"""In-memory analysis jobs. Run with uvicorn src.api.server:app --port 8000."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, model_validator

from src.data.faces import FaceDetector
from src.data.investigation import validate_image
from src.data.properties import inspect_image
from src.data.video import extract_sampled_frames_from_bytes
from src.models.fusion import classify_verdict, fuse_predictions
from src.models.calibration import DEFAULT_ARTIFACT, apply_calibration, model_fingerprint, preprocessing_fingerprint, read_artifact
from src.models.registry import load_app_config, resolve_project_path, stacking_checkpoint_exists, is_valid_local_checkpoint
from src.models.wrapper import ModelWrapper
from src.models.review import REVIEW_POLICY_VERSION, assess_review_reasons
from src.models.input_scope import jpeg_quantization_mean, read_input_scope
from src.utils.device import get_device

logger = logging.getLogger(__name__)
jobs: dict[str, dict] = {}
pending_uploads: dict[str, bytes] = {}
wrappers: dict[str, ModelWrapper] = {}
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")
lock = threading.RLock()
TTL = max(60, min(86400, int(os.getenv("JANE_RETENTION_SECONDS", "1800"))))
MAX_JOBS = 8
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Expire retained media even when there are no new HTTP requests."""
    import asyncio

    async def cleanup():
        while True:
            await asyncio.sleep(30)
            with lock:
                for key in list(jobs):
                    job = jobs[key]
                    if time.time() - job["created"] > TTL:
                        job["cancelled"] = True
                        jobs.pop(key, None)
                        pending_uploads.pop(key, None)
    task = asyncio.create_task(cleanup())
    yield
    task.cancel()
    with lock:
        for job in jobs.values():
            job["cancelled"] = True
        jobs.clear()
        pending_uploads.clear()
    pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="JANE AI — Image Analysis API", version="1.0.0", lifespan=lifespan)


class Options(BaseModel):
    models: list[str] = Field(min_length=1)
    fusion: Literal["weighted_vote", "soft_vote", "stacking", "calibrated_vote", "combined_vote"] = "weighted_vote"
    threshold: float = Field(default=0.5, ge=0, le=1)
    uncertain_low: float = Field(default=0.4, ge=0, le=1)
    uncertain_high: float = Field(default=0.6, ge=0, le=1)
    frames: int = Field(default=16, ge=4, le=48)
    aggregation: Literal["mean", "topk_mean"] = "mean"
    full_image: bool = True
    mvssnet: bool = False
    native_tiles: bool = False
    scan_mode: Literal["quick", "deep", "forensic"] = "deep"

    @model_validator(mode="after")
    def validate_band(self):
        if self.uncertain_low > self.uncertain_high:
            raise ValueError("Uncertain band minimum must be below maximum")
        if self.scan_mode == "quick" and self.fusion != "combined_vote":
            raise ValueError("Quick Scan requires the whole-image and face pipeline.")
        if self.scan_mode == "forensic" and "native_tiles" not in self.model_fields_set:
            self.native_tiles = True
        return self


class ExplainOptions(BaseModel):
    model: str
    face: int = Field(default=0, ge=0)
    method: Literal["gradcam", "rollout", "shap"] = "gradcam"
    opacity: float = Field(default=0.45, ge=0, le=1)


def encode_image(image: Image.Image) -> str:
    output = io.BytesIO()
    image = image.copy()
    image.thumbnail((640, 640))
    image.save(output, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode()


def event(job: dict, message: str, progress: float, level: str = "info") -> None:
    with lock:
        job["events"].append({"message": message, "time": time.time(), "level": level})
        job["progress"] = max(job["progress"], progress)


def check_cancel(job: dict) -> None:
    if job["cancelled"]:
        raise InterruptedError("Analysis cancelled")


def process_queued_upload(job_id: str, suffix: str, options: Options) -> None:
    """Queued work items retain IDs, so cancelling a queued job releases its upload."""
    with lock:
        job = jobs.get(job_id)
        content = pending_uploads.pop(job_id, None)
    if job is not None and content is not None:
        run_analysis(job, content, suffix, options)


def current_calibration() -> tuple[dict | None, str | None]:
    """Use fitted weights only with the exact model definitions used to fit them."""
    if not DEFAULT_ARTIFACT.is_file():
        return None, None
    try:
        artifact = read_artifact()
        cfg = load_app_config()
        specs = {spec.name: spec for spec in cfg.models}
        if artifact.get("preprocessing_fingerprint") != preprocessing_fingerprint(cfg.face_detection):
            raise ValueError("Face preprocessing settings changed after weight fitting")
        for name, params in artifact["models"].items():
            if name not in specs or params.get("fingerprint") != model_fingerprint(specs[name]):
                raise ValueError(f"Fitted weights do not match the current model definition: {name}")
        return artifact, None
    except (ValueError, OSError, KeyError) as exc:
        return None, f"Fitted ensemble unavailable: {exc}. Re-run calibration for these models."


def run_analysis(job: dict, content: bytes, suffix: str, options: Options) -> None:
    if options.fusion == "combined_vote":
        from src.api.unified import run_combined_analysis
        return run_combined_analysis(job, content, suffix, options)
    started = time.monotonic()
    try:
        job["status"] = "running"
        cfg = load_app_config()
        artifact, calibration_error = current_calibration()
        scope = None
        scope_error = None
        if options.fusion == "calibrated_vote" and artifact is not None:
            try:
                scope = read_input_scope(artifact)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                scope_error = str(exc)
        if options.fusion == "calibrated_vote" and artifact is None:
            raise ValueError(calibration_error or "No fitted ensemble artifact is installed")
        specs = [s for s in cfg.models if s.name in options.models and s.architecture not in {"dda", "bfree"}]
        active = {}
        errors = []
        for spec in cfg.models:
            if spec.name in options.models and spec.architecture in {"dda", "bfree"}:
                errors.append({"model": spec.name, "error": "Whole-image detectors require the Whole image + faces fusion method", "replacements": []})
        for i, spec in enumerate(specs):
            check_cancel(job)
            event(job, f"Loading {spec.name}", 0.05 + i / len(specs) * 0.15)
            try:
                wrapper = wrappers.get(spec.name)
                if wrapper is None or wrapper.spec != spec:
                    wrapper = ModelWrapper(spec)
                    wrapper.load()
                    wrappers[spec.name] = wrapper
                active[spec.name] = wrapper
                event(job, f"Ready · {spec.name} · {wrapper.label_mapping.summary()}", 0.2)
                wrapper.offload()
            except Exception as exc:
                errors.append({"model": spec.name, "error": str(exc), "replacements": list(spec.replacements)})
                event(job, f"{spec.name}: {exc}", 0.2, "warning")
        if not active:
            raise ValueError("No selected models could load. See the activity feed for errors and replacements.")
        check_cancel(job)
        quantization = None
        file_properties = None
        local_input = None
        jpeg_content = None
        if suffix in IMAGES:
            event(job, "Decoding image", 0.23)
            file_properties = inspect_image(content, job["filename"])
            if file_properties["mime_type"] == "image/jpeg":
                jpeg_content = content
            from src.data.credentials import verify_credentials
            file_properties["credentials"] = verify_credentials(content, file_properties["mime_type"])

            with Image.open(io.BytesIO(content)) as source:
                quantization = jpeg_quantization_mean(source)
                if source.width * source.height > 25_000_000:
                    raise ValueError("Image exceeds the 25 megapixel limit")
                image = ImageOps.exif_transpose(source).convert("RGB")
                local_input = image.copy()
            frames, timestamps, frame_indices = [image], [0.0], [0]
            duration = None
        else:
            event(job, "Sampling video frames uniformly", 0.23)
            sampled = extract_sampled_frames_from_bytes(content, suffix=suffix, num_frames=options.frames,
                max_file_size_mb=cfg.video.max_file_size_mb, max_duration_sec=cfg.video.max_duration_sec)
            frames, timestamps, frame_indices = sampled.frames, sampled.timestamps_sec, sampled.frame_indices
            duration = sampled.duration_sec
        content = b""
        detector = FaceDetector(**asdict(cfg.face_detection))
        targets, evidence, groups = [], [], []
        for i, frame in enumerate(frames):
            check_cancel(job)
            event(job, f"Detecting faces · frame {i + 1}/{len(frames)}", 0.25 + 0.2 * (i + 1) / len(frames))
            # Bound detector memory on large uploads while preserving crop coordinates within this frame.
            frame.thumbnail((1600, 1600))
            faces = detector.detect_faces(frame)
            indices = []
            crops = [(f.crop, f.confidence, f.box) for f in faces]
            if not crops and options.full_image:
                event(job, f"No face in frame {i + 1}; analyzing the full image instead", job["progress"], "warning")
                crops = [(frame, None, None)]
            for crop, confidence, box in crops:
                if len(targets) >= 192:
                    raise ValueError("Too many faces. Reduce sampled frames or use a shorter video.")
                indices.append(len(targets))
                targets.append(crop)
                evidence.append({"image": encode_image(crop), "confidence": confidence, "box": box,
                    "frame": frame_indices[i], "timestamp": timestamps[i], "full_image": confidence is None})
            groups.append(indices)
        if not targets:
            raise ValueError("No faces detected. Enable ‘Full-image fallback’ in Pipeline settings and upload the image again.")
        per_model = {}
        for i, (name, wrapper) in enumerate(active.items()):
            check_cancel(job)
            event(job, f"Running inference · {name}", 0.48 + 0.36 * i / len(active))
            def progress(done: int, total: int) -> None:
                check_cancel(job)
                event(job, f"{name}: analyzed {done}/{total} regions",
                      0.48 + 0.36 * (i + done / total) / len(active))
            try:
                per_model[name] = wrapper.predict_proba(targets, batch_size=2, progress_callback=progress).tolist()
            except InterruptedError:
                raise
            except Exception as exc:
                errors.append({"model": name, "error": str(exc), "replacements": list(wrapper.spec.replacements)})
                event(job, f"Inference failed · {name}: {exc}", 0.8, "warning")
            finally:
                wrapper.offload()
        if not per_model:
            raise ValueError("All models failed during inference")
        effective_fusion = options.fusion
        fitted_models_missing = []
        if options.fusion == "calibrated_vote":
            fitted_models_missing = [name for name, params in artifact["models"].items()
                                     if params["weight"] > 1e-8 and name not in per_model]
            if not any(name in per_model and params["weight"] > 1e-8 for name, params in artifact["models"].items()):
                effective_fusion = "weighted_vote"
                event(job, "Fitted detectors unavailable; showing remaining raw scores for manual review", 0.85, "warning")
        event(job, "Fusing model predictions and assembling evidence", 0.9)
        weights = {s.name: s.weight for s in specs}
        scores = []
        for i, item in enumerate(evidence):
            probabilities = {name: values[i] for name, values in per_model.items()}
            verdict = fuse_predictions(probabilities, method=effective_fusion, weights=weights,
                meta_path=resolve_project_path(cfg.fusion.stacking_model_path), threshold=options.threshold,
                uncertain_low=options.uncertain_low, uncertain_high=options.uncertain_high,
                calibration_artifact=artifact)
            scores.append(verdict.p_fake)
            item.update(asdict(verdict), models=probabilities)
            if item["full_image"]:
                item["verdict"] = "Uncertain"
            if effective_fusion == "calibrated_vote":
                item["calibration"] = apply_calibration(probabilities, artifact)[1]
        timeline = [{"time": timestamps[i], "frame": frame_indices[i],
            "score": max(scores[j] for j in group) if group else None} for i, group in enumerate(groups)]
        if suffix in IMAGES:
            selected_regions = [max(range(len(scores)), key=scores.__getitem__)]
        else:
            selected_regions = [max(group, key=scores.__getitem__) for group in groups if group]
            if options.aggregation == "topk_mean":
                count = max(1, math.ceil(len(selected_regions) * cfg.video.topk_ratio))
                selected_regions = sorted(selected_regions, key=scores.__getitem__, reverse=True)[:count]
        # The same faces/frames contribute to all model summaries and the final score.
        p_fake = sum(scores[index] for index in selected_regions) / len(selected_regions)
        model_scores = {name: sum(values[index] for index in selected_regions) / len(selected_regions)
                        for name, values in per_model.items()}
        if effective_fusion == "calibrated_vote":
            calibration = dict(evidence[selected_regions[0]]["calibration"])
            calibration["calibrated_probabilities"] = {name: sum(
                evidence[index]["calibration"]["calibrated_probabilities"][name]
                for index in selected_regions) / len(selected_regions) for name in calibration["weights"]}
        else:
            raw_weights = {name: (1.0 if options.fusion == "soft_vote" else weights[name]) for name in model_scores}
            total = sum(raw_weights.values())
            calibration = {"status": "degraded" if fitted_models_missing else "uncalibrated", "weights": {name: value / total for name, value in raw_weights.items()} if total > 0 and effective_fusion != "stacking" else {},
                "calibrated_probabilities": {}, "missing_models": fitted_models_missing, "dataset": None,
                "limitations": ["Configured weights are not fitted or calibrated on labeled data."]}
        review_reasons = assess_review_reasons(
            p_fake, (options.uncertain_low, options.uncertain_high),
            [item["models"] for item in evidence], calibration["weights"],
            [target.size for target in targets],
            full_image=any(item["full_image"] for item in evidence),
            missing_models=bool(errors or calibration["missing_models"]),
            video_without_validation=suffix in VIDEOS,
            minimum_face_side=scope["minimum_face_side"] if scope else 64,
            jpeg_quantization=quantization,
            maximum_jpeg_quantization=scope.get("maximum_jpeg_quantization_mean") if scope else None,
            scope_unavailable=options.fusion == "calibrated_vote" and scope is None)
        import numpy as np
        result = {"filename": job["filename"], "media_type": "image" if suffix in IMAGES else "video",
            "p_fake": p_fake, "verdict": "Uncertain" if review_reasons else classify_verdict(p_fake, options.threshold, options.uncertain_low, options.uncertain_high),
            "calibration": calibration, "review_reasons": review_reasons, "file_properties": file_properties,
            "review_policy_version": REVIEW_POLICY_VERSION,
            "input_scope": {"profile": scope, "jpeg_quantization_mean": quantization, "profile_error": scope_error},
            "disagreement": float(np.std(list(model_scores.values()))), "models": model_scores,
            "labels": {name: active[name].label_mapping.summary() for name in per_model},
            "model_metadata": {name: {"source": active[name].spec.source,
                "revision": active[name].spec.revision, "architecture": active[name].spec.architecture,
                "paper_url": active[name].spec.paper_url} for name in per_model},
            "faces": evidence, "timeline": timeline, "duration": duration, "elapsed": time.monotonic() - started,
            "options": options.model_dump(), "errors": errors,
            "fusion_used": effective_fusion,
            "warnings": (["No face was detected in one or more images or frames. Full-image predictions are shown; these checkpoints were trained for face deepfakes and are not validated as universal AI-image detectors."]
                         if any(item["full_image"] for item in evidence) else []),
            "aggregation_note": "Image: most suspicious face. Video: maximum face score per frame, then selected frame aggregation; frames without faces are skipped."}
        if effective_fusion == "calibrated_vote":
            unused = set(per_model) - set(artifact["models"])
            if unused:
                result["warnings"].append("These detectors are displayed but not included in the fitted ensemble; refit to include them: " + ", ".join(sorted(unused)))
        from src.api.local_edits import check_local_edits, attach_local_evidence
        measurements = {}
        attach_local_evidence(result, check_local_edits(job, local_input, measurements))
        check_cancel(job)
        if file_properties is not None:
            from src.api.image_evidence import attach_image_evidence
            attach_image_evidence(job, result, local_input, measurements, jpeg_content)
            from src.models.source_attribution import attribute_source
            event(job, "Checking generator family", .98)
            file_properties["source_attribution"] = attribute_source(
                local_input, result["local_edits"], result["verdict"], result=result
            )

        result["elapsed"] = time.monotonic()-started
        check_cancel(job)
        with lock:
            job["crops"] = targets
            job["result"] = result
            job["status"] = "completed"
        event(job, "Investigation complete · evidence ready", 1)
    except InterruptedError:
        job["status"] = "cancelled"
        event(job, "Analysis cancelled; uploaded media released", job["progress"])
    except Exception as exc:
        logger.exception("Analysis failed")
        job["status"] = "failed"
        job["error"] = str(exc)
        event(job, str(exc), job["progress"], "error")


def get_job(job_id: str) -> dict:
    with lock:
        job = jobs.get(job_id)
        if not job or time.time() - job["created"] > TTL:
            if job:
                job["cancelled"] = True
            jobs.pop(job_id, None)
            pending_uploads.pop(job_id, None)
            raise HTTPException(404, "Analysis expired or was cleared. Upload again to continue.")
        return job


@app.get("/health")
def health():
    from src.utils.device import get_environment_info
    return {"status": "ok", **get_environment_info(), "retention_minutes": TTL // 60, "processing": "local"}


@app.get("/models")
def models():
    cfg = load_app_config()
    artifact, calibration_error = current_calibration()
    from src.models.combined import read_combined
    from src.models.edit_ensemble import edit_registry
    from huggingface_hub import try_to_load_from_cache

    def catalog_item(spec):
        root = resolve_project_path(spec.source) if spec.is_local else None
        weight = root / "model.safetensors" if root else try_to_load_from_cache(
            spec.source, "model.safetensors", revision=spec.revision)
        path = Path(weight) if isinstance(weight, (Path, str)) else None
        wrapper = wrappers.get(spec.name)
        return {**asdict(spec), "enabled": spec.enabled and (combined is not None or spec.architecture not in {"dda", "bfree"}),
                "available": not spec.is_local or is_valid_local_checkpoint(root),
                "loaded": bool(wrapper and wrapper.is_loaded), "cached": bool(path and path.is_file()),
                "weight_bytes": path.stat().st_size if path and path.is_file() else None,
                "parameters": sum(parameter.numel() for parameter in wrapper.model.parameters())
                    if wrapper and wrapper.is_loaded else None}
    try:
        combined = read_combined()
        combined_error = None
    except (OSError, ValueError, KeyError) as exc:
        combined, combined_error = None, str(exc)
    return {"models": [catalog_item(spec) for spec in cfg.models], "stacking": stacking_checkpoint_exists(),
        "calibration": {"status": artifact["status"], "dataset": artifact.get("dataset"),
            "weights": {name: values["weight"] for name, values in artifact["models"].items()},
            "held_out": artifact.get("held_out")} if artifact else None,
        "calibration_error": calibration_error, "combined": {"status": "experimental", "artifact_id": combined["artifact_id"]} if combined else None,
        "combined_error": combined_error, "local_edits": edit_registry(),
        "limits": asdict(cfg.video), "defaults": {
            "fusion": "combined_vote" if combined else "calibrated_vote" if artifact else cfg.fusion.default_method,
            "threshold": cfg.thresholds.decision_threshold,
            "uncertain_low": cfg.thresholds.uncertain_low,
            "uncertain_high": cfg.thresholds.uncertain_high,
            "frames": cfg.video.default_num_frames,
            "aggregation": cfg.video.default_aggregation,
            "full_image": True}}


@app.post("/jobs", status_code=202)
async def create_job(file: UploadFile = File(...), options: str = Form(...)):
    try:
        settings = Options.model_validate(json.loads(options))
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    cfg = load_app_config()
    available = {s.name for s in cfg.models if not s.is_local or is_valid_local_checkpoint(resolve_project_path(s.source))}
    if set(settings.models) - available:
        raise HTTPException(422, "Unknown model or missing local checkpoint")
    if settings.fusion == "stacking" and not stacking_checkpoint_exists():
        raise HTTPException(422, "No stacking checkpoint is installed")
    if settings.fusion == "calibrated_vote":
        artifact, error = current_calibration()
        if artifact is None:
            raise HTTPException(422, error or "No fitted ensemble is installed")
    if settings.fusion == "combined_vote":
        from src.models.combined import read_combined
        try:
            read_combined()
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(422, f"Combined ensemble unavailable: {exc}") from exc
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGES | VIDEOS:
        raise HTTPException(415, "Unsupported file type")
    content = await file.read(cfg.video.max_file_size_mb * 1024 * 1024 + 1)
    await file.close()
    if not content or len(content) > cfg.video.max_file_size_mb * 1024 * 1024:
        raise HTTPException(413, f"Upload must be nonempty and under {cfg.video.max_file_size_mb} MB")
    if suffix in IMAGES:
        try:
            await asyncio.to_thread(validate_image, content)
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise HTTPException(422, "Invalid image, unsupported format, or decoded dimensions exceed the limit.") from exc
    else:
        family = (b"RIFF" == content[:4] and content[8:12] == b"AVI " if suffix == ".avi"
                  else content.startswith(b"\x1a\x45\xdf\xa3") if suffix in {".mkv", ".webm"}
                  else content[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"})
        if not family:
            raise HTTPException(422, "The video container signature does not match its extension.")
    filename = (file.filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    filename = re.sub(r"[\x00-\x1f\x7f]", "", filename)[:255] or "upload"
    with lock:
        for key in list(jobs):
            if time.time() - jobs[key]["created"] > TTL and jobs[key]["status"] not in {"queued", "running"}:
                jobs.pop(key)
                pending_uploads.pop(key, None)
        if len(jobs) >= MAX_JOBS:
            raise HTTPException(429, "Session capacity reached. Clear a previous investigation first.")
        job_id = uuid.uuid4().hex
        job = {"id": job_id, "filename": filename, "created": time.time(),
            "status": "queued", "progress": 0, "events": [], "result": None, "error": None, "cancelled": False,
            "options": settings.model_dump()}
        jobs[job_id] = job
        pending_uploads[job_id] = content
        event(job, "Upload received · queued for local processing", 0)
        pool.submit(process_queued_upload, job_id, suffix, settings)
    return job_status(job_id)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    with lock:
        return {k: v for k, v in get_job(job_id).items() if k not in {"crops", "cancelled"}}


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    with lock:
        job = get_job(job_id)
        job["cancelled"] = True
        jobs.pop(job_id, None)
        pending_uploads.pop(job_id, None)
    return {"cleared": True}


@app.post("/jobs/{job_id}/explain")
def explain(job_id: str, options: ExplainOptions):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Finish the investigation first")
    if options.model not in job["result"]["models"] or options.face >= len(job["crops"]):
        raise HTTPException(422, "Choose a model and face from this investigation")
    if options.model not in job["result"]["faces"][options.face]["models"]:
        raise HTTPException(422, "Choose a whole-image detector for the full image, or a face detector for a face region")
    # Queue explanations with inference so Grad-CAM hooks cannot race model forward passes.
    def compute():
        from src.xai.gradcam import compute_gradcam, render_heatmap_overlay
        from src.xai.rollout import compute_attention_rollout
        from src.xai.shap_explainer import compute_shap_explanation
        fn = {"gradcam": compute_gradcam, "rollout": compute_attention_rollout, "shap": compute_shap_explanation}[options.method]
        crop = job["crops"][options.face]
        wrapper = wrappers[options.model]
        try:
            result = fn(wrapper, crop, opacity=options.opacity)
        finally:
            wrapper.offload()
        return {"overlay": encode_image(result.overlay),
            "method": result.method, "target": result.target_class_label}
    try:
        return pool.submit(compute).result()
    except Exception as exc:
        raise HTTPException(422, str(exc)) from exc

from src.api.investigations import router as investigations_router
app.include_router(investigations_router)
