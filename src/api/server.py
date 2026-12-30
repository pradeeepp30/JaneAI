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
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from collections import deque
from src.api.runtime import BoundedWorker, MAX_JOBS, TIMEOUT, configure_gpu, expired, gpu_peaks, memory_snapshot, trim_cache
from src.utils.privacy import safe_error
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from src.data.faces import FaceDetector
from src.data.ingestion import Evidence, IngestionError, MAX_BYTES, safe_name
from src.api.provenance import ForensicEvidence, complete_evidence, inspect_original
from src.data.video import extract_sampled_frames_from_bytes
from src.models.fusion import classify_verdict, fuse_predictions
from src.models.calibration import DEFAULT_ARTIFACT, apply_calibration, model_fingerprint, preprocessing_fingerprint, read_artifact
from src.models.registry import load_app_config, resolve_project_path, stacking_checkpoint_exists, is_valid_local_checkpoint
from src.models.wrapper import ModelWrapper
from src.models.execution import execute, finish_records, record
from src.models.assessment import dimensions
from src.models.review import REVIEW_POLICY_VERSION, assess_review_reasons
from src.models.input_scope import read_input_scope
from src.utils.device import get_device

logger = logging.getLogger(__name__)
jobs: dict[str, dict] = {}
pending_uploads: dict[str, bytes] = {}
wrappers: dict[str, ModelWrapper] = {}
pool = BoundedWorker(MAX_JOBS + 2)
recent_timings = deque(maxlen=128)
lock = threading.RLock()
TTL = max(60, min(86400, int(os.getenv("JANE_RETENTION_SECONDS", "1800"))))
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Expire retained media even when there are no new HTTP requests."""
    global pool

    async def cleanup():
        while True:
            await asyncio.sleep(30)
            with lock:
                for key in list(jobs):
                    job = jobs[key]
                    if expired(job, TTL):
                        job["cancelled"] = True
                        jobs.pop(key, None)
                        pending_uploads.pop(key, None)
    from src.api import case_batches
    try:
        await asyncio.to_thread(case_batches.recover_all)
    except (OSError, sqlite3.Error, ValueError) as exc:
        logger.warning("Case recovery unavailable: %s",safe_error(exc))
    configure_gpu()
    task = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        task.cancel()
        case_batches.shutdown()
        with lock:
            for job in jobs.values():
                job["cancelled"] = True
            jobs.clear()
            pending_uploads.clear()
        await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
        # A subsequent lifespan in this process needs a fresh, serialized worker.
        pool = BoundedWorker(MAX_JOBS + 2)


from src.models.localization import inventory as localization_inventory
from src.api.ingress import UploadGuard

app = FastAPI(title="JANE AI — Image Analysis API", version="1.0.0", lifespan=lifespan)
from src.api import identity
app.include_router(identity.router)
app.add_middleware(identity.SessionGuard)
app.add_middleware(UploadGuard)


@app.exception_handler(RequestValidationError)
async def validation_failure(request, exc):
    # Never echo submitted notes, identifiers, input bytes or parser context.
    return JSONResponse({"detail": "Invalid request fields or values."}, status_code=422)


class Options(BaseModel):
    models: list[str] = Field(min_length=1, max_length=64)
    fusion: Literal["weighted_vote", "soft_vote", "stacking", "calibrated_vote", "combined_vote"] = "weighted_vote"
    threshold: float = Field(default=0.5, ge=0, le=1)
    uncertain_low: float = Field(default=0.4, ge=0, le=1)
    uncertain_high: float = Field(default=0.6, ge=0, le=1)
    frames: int = Field(default=16, ge=4, le=48)
    aggregation: Literal["mean", "topk_mean"] = "mean"
    full_image: bool = True
    mvssnet: bool = False
    tile_side: int = Field(default=512, ge=64, le=512)
    tile_overlap: int = Field(default=128, ge=0, lt=512)
    localization_threshold: float = Field(default=0.5, gt=0, lt=1)
    localizers: list[Literal["trufor", "catnet"]] | None = Field(default=None, max_length=2)
    native_tiles: bool = False
    scan_mode: Literal["quick", "deep", "forensic"] = "deep"

    @model_validator(mode="after")
    def validate_band(self):
        if len(set(self.models)) != len(self.models) or any(len(name) > 256 for name in self.models):
            raise ValueError("Invalid or duplicate model names.")
        if self.tile_overlap >= self.tile_side:
            raise ValueError("Overlap must be smaller than the tile.")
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
    if max(image.size) > 640:
        image = image.copy()
        image.thumbnail((640, 640))
    image.save(output, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode()


def event(job: dict, message: str, progress: float, level: str = "info") -> None:
    with lock:
        message = safe_error(message)
        job["events"].append({"message": message, "time": time.time(), "level": level})
        job["progress"] = max(job["progress"], progress)


def check_cancel(job: dict) -> None:
    if TIMEOUT and time.monotonic() > job.get("_deadline", float("inf")):
        job["failure"] = {"code": "timeout", "message": "Analysis exceeded its time budget."}
        raise InterruptedError("Analysis exceeded its time budget")
    if job["cancelled"]:
        raise InterruptedError("Analysis cancelled")


def process_queued_upload(job_id: str, suffix: str, options: Options) -> None:
    """Queued work items retain IDs, so cancelling a queued job releases its upload."""
    with lock:
        job = jobs.get(job_id)
        content = pending_uploads.pop(job_id, None)
    if job is not None and content is not None:
        try:
            run_analysis(job, content, suffix, options)
        except Exception as exc:
            logger.error("Worker failed: %s", type(exc).__name__)
            with lock:
                for key in ("_original","_localization_arrays","crops"):
                    job.pop(key,None)
                job.update(status="failed",phase="failed",result=None,finished=time.time(),
                           error="Worker failed. Retry the analysis.")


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
        return None, f"Fitted ensemble unavailable: {safe_error(exc)}. Re-run calibration for these models."


def completion_phase(status: str, result: dict | None, rows: list[dict]) -> str:
    if result and (result["errors"] or any(row["status"] == "failed" for row in rows)
                   or (result.get("local_edits") or {}).get("status") in {"error", "degraded"}):
        return "partially_completed"
    if status == "failed" and any(row["status"] == "completed" for row in rows):
        return "partially_completed"
    return status


def run_analysis(job: dict, content: bytes, suffix: str, options: Options) -> None:
    started = time.monotonic()
    job.setdefault("_deadline", started + TIMEOUT)
    job["detector_runs"] = {s.name: record(s) for s in load_app_config().models if s.name in options.models}
    start_memory = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start_memory = memory_snapshot()
        check_cancel(job)
        if options.fusion == "combined_vote":
            from src.api.unified import run_combined_analysis
            run_combined_analysis(job, content, suffix, options)
        else:
            run_face_analysis(job, content, suffix, options)
    except InterruptedError:
        job["status"] = "cancelled"
    except Exception as exc:
        job.update(status="failed", error=safe_error(exc))
    finally:
        trim_cache(wrappers)
        if job.get("status") in {"cancelled", "failed"} and torch.cuda.is_available():
            torch.cuda.empty_cache()
        rows = list(job["detector_runs"].values())
        for row in rows:
            if row["status"] == "queued":
                row["status"] = "not_run"
        result = job.get("result")
        if job.get("failure", {}).get("code") == "timeout":
            job.update(status="failed", error="Analysis exceeded its time budget.")
        if job["status"] == "failed":
            job.setdefault("failure", {"code": "analysis_failed", "message": job.get("error")})
        phase = completion_phase(job['status'], result, rows)
        gpu_peaks(job)
        completed_at = time.time()
        if result:
            complete_evidence(job, result, completed_at)
        timing = {"forensics_seconds":job.get('_forensics_seconds'),
                  "classifier_inference_seconds":sum(row.get('inference_seconds') or 0 for row in rows if row['specialization'] in {'generation','facial'}),
                  "peak_allocated_bytes": job.get('_gpu', {}).get('peak_allocated_bytes'),
                  "peak_reserved_bytes": job.get('_gpu', {}).get('peak_reserved_bytes'),
                  "total_seconds": time.monotonic()-started, "memory_before": start_memory,
                  "memory_after": memory_snapshot(), "cache_hits": sum(r["cache_hit"] is True for r in rows),
                  "cache_misses": sum(r["cache_hit"] is False for r in rows),
                  "completed_detectors": sum(r["status"] == "completed" for r in rows),
                  "failed_detectors": sum(r["status"] == "failed" for r in rows)}
        with lock:
            job.update(finished=completed_at, phase=phase, performance=timing)
            if job["status"] == "cancelled" or (job["status"] == "failed" and not result):
                job.pop("_original", None)
                job.pop("_localization_arrays", None)
                job.pop("crops", None)
            if result:
                result["performance"] = timing
                recent_timings.append((identity.owner(),timing["total_seconds"]))


def run_face_analysis(job: dict, content: bytes, suffix: str, options: Options) -> None:
    started = time.monotonic()
    try:
        job["status"] = "running"
        job["phase"] = "validating"
        cfg = load_app_config()
        artifact, calibration_error = current_calibration()
        scope = None
        scope_error = None
        if options.fusion == "calibrated_vote" and artifact is not None:
            try:
                scope = read_input_scope(artifact)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                scope_error = safe_error(exc)
        if options.fusion == "calibrated_vote" and artifact is None:
            raise ValueError(calibration_error or "No fitted ensemble artifact is installed")
        specs = [s for s in cfg.models if s.name in options.models and s.architecture not in {"dda", "bfree"}]
        active = {}
        errors = []
        for spec in cfg.models:
            if spec.name in options.models and spec.architecture in {"dda", "bfree"}:
                errors.append({"model": spec.name, "error": "Whole-image detectors require the Whole image + faces fusion method", "replacements": []})
        for spec in specs:
            wrapper = wrappers.get(spec.name)
            if wrapper is None or wrapper.spec != spec:
                wrapper = ModelWrapper(spec)
                wrappers[spec.name] = wrapper
            active[spec.name] = wrapper
        check_cancel(job)
        quantization = None
        file_properties = None
        local_input = None
        jpeg_content = None
        if suffix in IMAGES:
            event(job, "Decoding image", 0.23)
            with Image.open(io.BytesIO(content)) as source:
                file_properties, image = inspect_original(content, source, job)
                quantization = file_properties["jpeg_quantization_mean"]
            if file_properties["mime_type"] == "image/jpeg":
                jpeg_content = content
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
        detected_faces = 0
        for i, frame in enumerate(frames):
            check_cancel(job)
            event(job, f"Detecting faces · frame {i + 1}/{len(frames)}", 0.25 + 0.2 * (i + 1) / len(frames))
            # Bound detector memory on large uploads while preserving crop coordinates within this frame.
            frame.thumbnail((1600, 1600))
            faces = detector.detect_faces(frame)
            detected_faces += len(faces)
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
        if not targets and not any(w.spec.architecture == "community_forensics" for w in active.values()):
            raise ValueError("No faces detected. Enable ‘Full-image fallback’ in Pipeline settings and upload the image again.")
        per_model, generation_scores = {}, {}
        for i, (name, wrapper) in enumerate(active.items()):
            check_cancel(job)
            event(job, f"Running inference · {name}", 0.48 + 0.36 * i / len(active))
            def progress(done: int, total: int) -> None:
                check_cancel(job)
                event(job, f"{name}: analyzed {done}/{total} regions",
                      0.48 + 0.36 * (i + done / total) / len(active))
            try:
                if wrapper.spec.architecture == "community_forensics":
                    generation_scores[name] = execute(wrapper, frames, job, progress, check_cancel, wrappers)
                elif targets:
                    per_model[name] = execute(wrapper, targets, job, progress, check_cancel, wrappers)
            except InterruptedError:
                raise
            except Exception as exc:
                errors.append({"model": name, "error": safe_error(exc), "replacements": list(wrapper.spec.replacements)})
                event(job, f"Inference failed · {name}: {exc}", 0.8, "warning")
        def frame_evidence(i):
            return {"image": encode_image(frames[i]), "confidence": None, "box": None,
                    "frame": frame_indices[i], "timestamp": timestamps[i], "full_image": True, "scope": "image"}

        # A generation detector on the whole frame answers a different question from a face classifier.
        if not per_model and generation_scores:
            per_model, generation_scores = generation_scores, {}
            targets = list(frames)
            evidence = [frame_evidence(i) for i in range(len(frames))]
            groups = [[i] for i in range(len(frames))]
        if not per_model:
            raise ValueError("All models failed during inference")
        job["phase"] = "aggregating_results"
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
            "input_scope": {"detected_faces": detected_faces, "profile": scope, "jpeg_quantization_mean": quantization, "profile_error": scope_error},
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
        if generation_scores:
            selected_frames = {evidence[j]["frame"] for j in selected_regions}
            for name, values in generation_scores.items():
                spec = active[name].spec
                result["models"][name] = float(np.mean([v for f, v in zip(frame_indices, values) if f in selected_frames]))
                result["labels"][name] = active[name].label_mapping.summary()
                result["model_metadata"][name] = {"source": spec.source, "architecture": spec.architecture,
                        "revision": spec.revision, "scope": "image", "paper_url": spec.paper_url}
            for i, frame in enumerate(frames):
                raw = {name: values[i] for name, values in generation_scores.items()}
                # Community Forensics is the only independent whole-image model in the manual path.
                response = next(iter(raw.values()))
                evidence.append({**frame_evidence(i), "p_fake": response, "verdict": "Uncertain", "models": raw})
                targets.append(frame)
            result["warnings"].append("Whole-image generation scores are separate from the selected face fusion.")
        from src.api.local_edits import check_local_edits, attach_local_evidence
        measurements = {}
        attach_local_evidence(result, check_local_edits(job, local_input, measurements, options.localizers))
        check_cancel(job)
        if file_properties is not None:
            from src.api.image_evidence import attach_image_evidence
            attach_image_evidence(job, result, local_input, measurements, jpeg_content)
            from src.models.source_attribution import attribute_source
            event(job, "Checking generator family", .98)
            file_properties["source_attribution"] = attribute_source(
                local_input, result["local_edits"], result["verdict"], result=result
            )

        finish_records(job, result, cfg.models)
        result["assessment"] = dimensions(result)
        if "evidence" in job:
            result["evidence"] = job["evidence"]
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
        logger.error("Analysis failed: %s", safe_error(exc))
        job["status"] = "failed"
        job["error"] = safe_error(exc)
        event(job, safe_error(exc), job["progress"], "error")


def get_job(job_id: str) -> dict:
    with lock:
        job = jobs.get(job_id)
        if job and job.get("_owner") != identity.owner():
            raise HTTPException(404, "Analysis expired or was cleared. Upload again to continue.")
        if not job or expired(job, TTL):
            if job:
                job["cancelled"] = True
            jobs.pop(job_id, None)
            pending_uploads.pop(job_id, None)
            raise HTTPException(404, "Analysis expired or was cleared. Upload again to continue.")
        return job


@app.get("/health")
def health():
    from src.utils.device import get_environment_info
    import numpy as np
    with lock:
        samples = [value for account,value in recent_timings if account == identity.owner()]
    latency = {"samples": len(samples), "p50_seconds": float(np.median(samples)) if len(samples)>=5 else None,
               "p95_seconds": float(np.percentile(samples,95)) if len(samples)>=20 else None}
    return {"status": "ok", "latency": latency, **get_environment_info(), "retention_minutes": TTL // 60, "processing": "local"}


@app.get("/models")
def models():
    cfg = load_app_config()
    artifact, calibration_error = current_calibration()
    from src.models.combined import read_combined
    from src.models.edit_ensemble import edit_registry
    from src.models.checkpoints import inventory
    from src.models.execution import specialization

    def catalog_item(spec):
        wrapper = wrappers.get(spec.name)
        return {**asdict(spec), **inventory(spec), "specialization": specialization(spec),
                "enabled": spec.enabled and (combined is not None or spec.architecture not in {"dda", "bfree"}),
                "loaded": bool(wrapper and wrapper.is_loaded),
                "parameters": wrapper.parameter_count if wrapper else None,
                "resident_weight_bytes": wrapper.resident_weight_bytes if wrapper else None,
                "device": str(get_device()), "load_error": wrapper.load_error if wrapper else None}
    try:
        combined = read_combined(allow_missing=True)
        combined_error = None
    except (OSError, ValueError, KeyError) as exc:
        combined, combined_error = None, safe_error(exc)
    return {"models": [catalog_item(spec) for spec in cfg.models], "stacking": stacking_checkpoint_exists(),
        "calibration": {"status": artifact["status"], "dataset": artifact.get("dataset"),
            "weights": {name: values["weight"] for name, values in artifact["models"].items()},
            "held_out": artifact.get("held_out")} if artifact else None,
        "calibration_error": calibration_error, "combined": {"status": "experimental", "artifact_id": combined["artifact_id"]} if combined else None,
        "localization_registry": localization_inventory(), "combined_error": combined_error, "local_edits": edit_registry(),
        "limits": asdict(cfg.video), "defaults": {
            "fusion": "combined_vote" if combined else "calibrated_vote" if artifact else cfg.fusion.default_method,
            "threshold": cfg.thresholds.decision_threshold,
            "uncertain_low": cfg.thresholds.uncertain_low,
            "uncertain_high": cfg.thresholds.uncertain_high,
            "frames": cfg.video.default_num_frames,
            "aggregation": cfg.video.default_aggregation,
            "full_image": True}}


def validate_analysis_settings(settings: Options):
    cfg = load_app_config()
    registered = {s.name for s in cfg.models}
    available = {s.name for s in cfg.models if not s.is_local or is_valid_local_checkpoint(resolve_project_path(s.source))}
    if set(settings.models) - registered or not available.intersection(settings.models):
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
            read_combined(allow_missing=True)
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(422, f"Combined ensemble unavailable: {safe_error(exc)}") from exc
    return cfg


@app.post("/jobs", status_code=202)
async def create_job(file: UploadFile = File(...), options: str = Form(...)):
    try:
        if len(options) > 65536:
            raise ValueError("Oversized settings.")
        settings = Options.model_validate(json.loads(options))
    except (ValueError, TypeError, RecursionError) as exc:
        raise HTTPException(422, "Invalid analysis settings.") from exc
    cfg = validate_analysis_settings(settings)
    with lock:
        if sum(not expired(item, TTL) for item in jobs.values()) >= MAX_JOBS:
            raise HTTPException(429, "Session capacity reached. Clear a previous investigation first.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGES | VIDEOS:
        raise HTTPException(415, "Unsupported file type")
    byte_limit = MAX_BYTES if suffix in IMAGES else cfg.video.max_file_size_mb * 1024**2
    content = await file.read(byte_limit + 1)
    await file.close()
    if not content or len(content) > byte_limit:
        raise HTTPException(413, {"code": "file_size", "message": "Upload is empty or exceeds the configured byte limit."})
    original = None
    if suffix in IMAGES:
        try:
            original = await asyncio.to_thread(Evidence.ingest, content, file.filename, file.content_type)
        except IngestionError as exc:
            raise HTTPException(exc.status, {"code": exc.code, "message": safe_error(exc)}) from exc
    else:
        family = (b"RIFF" == content[:4] and content[8:12] == b"AVI " if suffix == ".avi"
                  else content.startswith(b"\x1a\x45\xdf\xa3") if suffix in {".mkv", ".webm"}
                  else content[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"})
        if not family:
            raise HTTPException(422, "The video container signature does not match its extension.")
    filename = safe_name(file.filename or "upload")
    with lock:
        for key in list(jobs):
            if expired(jobs[key], TTL):
                jobs.pop(key)
                pending_uploads.pop(key, None)
        retained_limit = max(1,int(os.getenv("JANE_TEMP_IMAGE_MIB","256"))) * 1024**2
        retained = sum(len(saved["_original"].original) for saved in jobs.values() if "_original" in saved)
        if original and retained + len(original.original) > retained_limit:
            raise HTTPException(429,"Temporary image retention limit reached. Clear an earlier job.")
        if sum(item.get("_owner")==identity.owner() for item in jobs.values()) >= 4:
            raise HTTPException(429, "Clear a previous analysis. Four retained jobs per account.")
        if len(jobs) >= MAX_JOBS:
            raise HTTPException(429, "Session capacity reached. Clear a previous investigation first.")
        job_id = uuid.uuid4().hex
        job = {"id": job_id, "_owner": identity.owner(), "filename": filename, "created": time.time(),
            "phase": "queued", "_deadline": time.monotonic()+TIMEOUT, "status": "queued", "progress": 0, "events": [], "result": None, "error": None, "cancelled": False,
            "options": settings.model_dump()}
        if original:
            duplicate = any(old.get("_owner")==identity.owner() and old.get("evidence", {}).get("sha256") == original.sha256 for old in jobs.values())
            job["_original"] = original
            job["_ingested_at"] = time.time()
            job["evidence"] = original.summary(duplicate)
        jobs[job_id] = job
        pending_uploads[job_id] = content
        event(job, "Upload received · queued for local processing", 0)
        try:
            pool.submit(process_queued_upload, job_id, suffix, settings)
        except (HTTPException, RuntimeError):
            jobs.pop(job_id, None)
            pending_uploads.pop(job_id, None)
            raise
    return job_status(job_id)


@app.get("/jobs")
def my_jobs():
    with lock:
        return [{key:job.get(key) for key in ("id","filename","phase","status","created","progress")}
                for job in jobs.values() if job.get("_owner")==identity.owner() and not expired(job,TTL)]


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    with lock:
        snapshot = {k: v for k, v in get_job(job_id).items() if k not in {"crops", "cancelled"} and not k.startswith("_")}
        snapshot['events'] = list(snapshot['events'])
        snapshot['detector_runs'] = {name: dict(row) for name, row in snapshot.get('detector_runs', {}).items()}
        if snapshot['status'] == 'completed' and 'finished' not in snapshot:
            snapshot.update(status='running', result=None)
        return snapshot


@app.get("/jobs/{job_id}/maps/{detector}/{kind}")
def localization_array(job_id: str, detector: Literal["trufor","catnet"], kind: Literal["anomaly","reliability","tiled_anomaly"]):
    """Download a retained continuous model response without filesystem lookup."""
    import numpy as np
    from fastapi.responses import Response
    job = get_job(job_id)
    array = job.get("_localization_arrays", {}).get((detector,kind))
    if array is None or job.get("status") != "completed" or "finished" not in job:
        raise HTTPException(404, "This localization raster is unavailable.")
    buf = io.BytesIO()
    np.save(buf,array,allow_pickle=False)
    return Response(buf.getvalue(),media_type="application/octet-stream",
                    headers={"Cache-Control":"no-store","Content-Disposition":f'attachment; filename="{detector}-{kind}.npy"'})


@app.get("/jobs/{job_id}/evidence", response_model=ForensicEvidence)
def job_evidence(job_id: str, include_gps: bool = False):
    data = (job_status(job_id).get("result") or {}).get("forensic_evidence")
    if data is None:
        raise HTTPException(404, "Completed still-image evidence is unavailable.")
    if include_gps:
        from src.data.properties import read_gps
        original = get_job(job_id).get("_original")
        if original:
            return {**data, "gps": read_gps(original.original)}
    return data


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with lock:
        job = get_job(job_id)
        if job["status"] in {"queued", "running"}:
            job["cancelled"] = True
            if pending_uploads.pop(job_id, None) is not None:
                job.pop("_original", None)
                job.update(status="cancelled", phase="cancelled", finished=time.time())
            event(job, "Cancellation requested", job["progress"])
        return job_status(job_id)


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
        trim_cache(wrappers, keep=wrapper, reserve=0 if wrapper.is_loaded else wrapper.parameter_count * 4)
        try:
            result = fn(wrapper, crop, opacity=options.opacity)
        finally:
            wrapper.offload()
            trim_cache(wrappers)
        explanation = {"overlay":encode_image(result.overlay),
                       "method":result.method,"target":result.target_class_label}
        with lock:
            history = job.setdefault("_saved_explanations",[])
            history.append({**explanation,"parameters":options.model_dump(),"created":time.time(),
                            "coordinate_space":"analyzed face or full-image crop"})
            del history[:-4]
        return explanation
    try:
        return pool.submit(compute).result()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, safe_error(exc)) from exc

from src.api.investigations import router as investigations_router
app.include_router(investigations_router)
from src.api.case_routes import router as case_router
app.include_router(case_router)
