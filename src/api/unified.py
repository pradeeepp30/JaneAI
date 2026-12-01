"""Whole-image synthesis and per-face manipulation inference on one serialized worker."""
from __future__ import annotations

import io
import math
import time
import logging
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image, ImageOps

from src.data.faces import FaceDetector
from src.data.properties import inspect_image
from src.data.video import extract_sampled_frames_from_bytes
from src.models.calibration import apply_calibration
from src.models.combined import FACE_ARCHITECTURES, WHOLE_ARCHITECTURES, apply_combined, read_combined
from src.models.fusion import classify_verdict
from src.models.input_scope import jpeg_quantization_mean
from src.models.registry import load_app_config
from src.models.wrapper import ModelWrapper
if TYPE_CHECKING:
    from src.api.server import Options
logger = logging.getLogger(__name__)


def gpu_exhausted(error: BaseException) -> bool:
    while error is not None:
        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
        error = error.__cause__
    return False


def run_combined_analysis(job: dict, content: bytes, suffix: str, options: Options) -> None:
    from src.api.server import (IMAGES, VIDEOS, check_cancel, current_calibration, encode_image,
                                event, lock, wrappers)
    started = time.monotonic()
    try:
        job["status"] = "running"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        artifact = read_combined()
        cfg = load_app_config()
        face_artifact, _ = current_calibration()
        event(job, "Decoding input for whole-image and face checks", .03)
        quantization = None
        file_properties = None
        local_input = None
        jpeg_content = None
        if suffix in IMAGES:
            file_properties = inspect_image(content, job["filename"])
            if file_properties["mime_type"] == "image/jpeg":
                jpeg_content = content
            from src.data.credentials import verify_credentials
            file_properties["credentials"] = verify_credentials(content, file_properties["mime_type"])

            event(job, f"Inspected original {file_properties['format']} file properties and editable metadata", .04)
            with Image.open(io.BytesIO(content)) as image:
                if image.width * image.height > 25_000_000:
                    raise ValueError("Image exceeds the 25 megapixel limit")
                quantization = jpeg_quantization_mean(image)
                frames = [ImageOps.exif_transpose(image).convert("RGB")]
                local_input = frames[0].copy()
            timestamps, frame_indices, duration = [0.], [0], None
        else:
            sampled = extract_sampled_frames_from_bytes(content, suffix=suffix, num_frames=options.frames,
                max_file_size_mb=cfg.video.max_file_size_mb, max_duration_sec=cfg.video.max_duration_sec)
            frames, timestamps, frame_indices, duration = sampled.frames, sampled.timestamps_sec, sampled.frame_indices, sampled.duration_sec
        content = b""
        detector = FaceDetector(**asdict(cfg.face_detection))
        faces, face_frames = [], []
        quick = options.scan_mode == "quick"
        for i, frame in enumerate(frames):
            check_cancel(job)
            frame.thumbnail((1600, 1600))
            detected = [] if quick else detector.detect_faces(frame)
            faces.extend(detected)
            face_frames.extend([i] * len(detected))
            if len(faces) > 192:
                raise ValueError("Too many faces; reduce sampled frames")
            event(job, f"Found {len(detected)} faces in frame {i+1}/{len(frames)}; whole-image check retained", .05 + .15*(i+1)/len(frames))
        del detector
        global_scores, face_scores, active, errors, telemetry = {}, {}, {}, [], {}
        specs = [s for s in cfg.models if s.name in options.models and s.name in artifact["models"]]
        for spec in cfg.models:
            if spec.name in options.models and spec.name not in artifact["models"]:
                errors.append({"model": spec.name, "error": "This detector is not part of the fitted image/face stack; refit the stack to include it.", "replacements": []})
        for index, spec in enumerate(specs):
            check_cancel(job)
            whole = spec.architecture in WHOLE_ARCHITECTURES
            if quick and not whole:
                continue
            targets = frames if whole else [face.crop for face in faces]
            if not targets:
                continue  # Absence is recorded, never replaced with a fabricated face prediction.
            event(job, f"Loading {spec.name} for {'whole images' if whole else 'face regions'}", .22 + .6*index/max(1,len(specs)))
            wrapper = wrappers.get(spec.name)
            try:
                if wrapper is None or wrapper.spec != spec:
                    wrapper = ModelWrapper(spec)
                    wrappers[spec.name] = wrapper
                def progress(done, total):
                    check_cancel(job)
                    event(job, f"{spec.name}: analyzed {done}/{total} regions", .22 + .6*(index+done/total)/max(1,len(specs)))
                started_model = time.monotonic()
                if wrapper.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(wrapper.device)
                fallback = False
                try:
                    wrapper.load()
                    values = wrapper.predict_proba(targets, batch_size=2, progress_callback=progress).tolist()
                except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                    if wrapper.device.type != "cuda" or not gpu_exhausted(exc):
                        raise
                    fallback = True
                if fallback:
                    wrapper.offload()
                    torch.cuda.empty_cache()
                    check_cancel(job)
                    event(job, f"{spec.name}: CUDA memory exhausted, retrying on CPU", job["progress"], "warning")
                    wrapper.device = torch.device("cpu")
                    wrapper.load()
                    values = wrapper.predict_proba(targets, batch_size=1, progress_callback=progress).tolist()
                active[spec.name] = wrapper
                telemetry[spec.name] = {"device": str(wrapper.device), "seconds": time.monotonic() - started_model,
                    "peak_bytes": torch.cuda.max_memory_allocated(wrapper.device) if wrapper.device.type == "cuda" else None,
                    "fallback": fallback}
                (global_scores if whole else face_scores)[spec.name] = values
            except InterruptedError:
                raise
            except Exception as exc:
                errors.append({"model": spec.name, "error": str(exc), "replacements": list(spec.replacements)})
                event(job, f"{spec.name}: {exc}", job["progress"], "warning")
            finally:
                if wrapper is not None:wrapper.offload()
        if not global_scores and not face_scores:
            raise ValueError("No selected combined-ensemble detector returned predictions")
        evidence, crops, frame_results, frame_details = [], [], [], []
        frame_predictions = []
        for i, frame in enumerate(frames):
            indices = [j for j, frame_index in enumerate(face_frames) if frame_index == i]
            raw = {name: values[i] for name, values in global_scores.items()}
            raw.update({name: max(values[j] for j in indices) for name, values in face_scores.items()} if indices else {})
            if not raw:raise ValueError("No valid scores for an input frame")
            score, details = apply_combined(raw, bool(indices), artifact)
            frame_results.append(score)
            frame_details.append(details)
            frame_predictions.append(raw)
            evidence.append({"image": encode_image(frame), "confidence": None, "box": None,
                "frame": frame_indices[i], "timestamp": timestamps[i], "full_image": True,
                "scope": "image", "p_fake": score,
                "verdict": classify_verdict(score, options.threshold, options.uncertain_low, options.uncertain_high),
                "models": {name: values[i] for name, values in global_scores.items()}})
            crops.append(frame)
            for j in indices:
                probabilities = {name: values[j] for name, values in face_scores.items()}
                if not probabilities:continue
                face_score = apply_calibration(probabilities, face_artifact)[0] if face_artifact else float(np.mean(list(probabilities.values())))
                face = faces[j]
                evidence.append({"image": encode_image(face.crop), "confidence": face.confidence,
                    "box": face.box, "frame": frame_indices[i], "timestamp": timestamps[i],
                    "full_image": False, "scope": "face", "p_fake": face_score,
                    "verdict": classify_verdict(face_score, options.threshold, options.uncertain_low, options.uncertain_high),
                    "models": probabilities})
                crops.append(face.crop)
        chosen = list(range(len(frames)))
        if options.aggregation == "topk_mean" and suffix in VIDEOS:
            count = max(1, math.ceil(len(chosen)*cfg.video.topk_ratio))
            chosen = sorted(chosen, key=lambda i:frame_results[i], reverse=True)[:count]
        score = float(np.mean([frame_results[i] for i in chosen]))
        model_scores = {name: float(np.mean([frame_predictions[i][name] for i in chosen if name in frame_predictions[i]]))
            for name in active if any(name in frame_predictions[i] for i in chosen)}
        missing = sorted({name for details in frame_details for name in details["missing_models"]})
        reasons = []
        if options.uncertain_low <= score <= options.uncertain_high:reasons.append("The combined score is inside the configured review band.")
        if missing or errors:reasons.append("One or more required detectors failed or were disabled; partial evidence requires review.")
        if any(min(frame.size) < artifact["minimum_image_side"] for frame in frames):reasons.append("An input image is too small for the evaluated whole-image crop protocol.")
        if quantization is not None and artifact.get("maximum_jpeg_quantization") is not None and quantization > artifact["maximum_jpeg_quantization"] + 1e-6:
            reasons.append("JPEG compression is stronger than in the mixed-task fitting inputs; this quality requires review.")
        if any(np.asarray(frame.resize((64,64)), dtype=float).std(axis=(0,1)).max() < 2 for frame in frames):
            reasons.append("The image is almost uniform; there is insufficient visual detail for a reliable assessment.")
        if any(min(face.crop.size) < 64 for face in faces):reasons.append("An analyzed face is smaller than 64 pixels; face evidence is unreliable.")
        if suffix in VIDEOS:reasons.append("The mixed-task ensemble has no labeled video-level validation; video summaries require review.")
        if quick:reasons.append("Quick Scan provides preliminary whole-image evidence only.")
        if any(item["device"] != "cuda" for item in telemetry.values()):
            reasons.append("Some detectors ran outside the fitted CUDA protocol. Review the raw evidence.")
        calibration = {**frame_details[chosen[0]], "missing_models": missing,
            "status": "degraded" if missing or errors else "experimental", "frame_details": frame_details,
            "aggregation": "mean of selected frame probabilities"}
        metadata = {name: {"source": active[name].spec.source, "revision": active[name].spec.revision,
            "architecture": active[name].spec.architecture, "scope": artifact["models"][name]["scope"],
            "paper_url": active[name].spec.paper_url} for name in model_scores}
        result = {"filename": job["filename"], "media_type": "image" if suffix in IMAGES else "video",
            "p_fake": score, "verdict": "Uncertain" if reasons else classify_verdict(score, options.threshold, options.uncertain_low, options.uncertain_high),
            "calibration": calibration, "review_reasons": reasons, "review_policy_version": "combined-review-v1",
            "file_properties": file_properties,
            "input_scope": {"whole_image_checks": True, "detected_faces": len(faces), "jpeg_quantization_mean": quantization,
                "minimum_image_side": artifact["minimum_image_side"]},
            "disagreement": float(np.std(list(model_scores.values()))), "models": model_scores,
            "labels": {name: active[name].label_mapping.summary() for name in model_scores},
            "model_metadata": metadata, "detector_telemetry": telemetry, "faces": evidence,
            "timeline": [{"time": timestamps[i], "frame": frame_indices[i], "score": frame_results[i]} for i in range(len(frames))],
            "duration": duration, "elapsed": time.monotonic()-started, "options": options.model_dump(),
            "errors": errors, "fusion_used": "combined_vote",
            "warnings": ["Whole-image detectors check synthesis; face detectors check manipulation. Their raw scores answer different questions."],
            "aggregation_note": "Each frame combines whole-image scores with the maximum score across detected faces. Video uses the selected frame aggregation. No-face inputs retain the whole-image check."}
        from src.api.local_edits import check_local_edits, attach_local_evidence
        measurements = {}
        if quick:
            result["local_edits"] = {"status": "not_run", "message": "Local detection is skipped in Quick Scan.",
                                     "limitations": "Run Deep Scan to collect local manipulation evidence."}
        else:
            attach_local_evidence(result, check_local_edits(job, local_input, measurements))
        check_cancel(job)
        if file_properties is not None and not quick:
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
            job["crops"], job["result"], job["status"] = crops, result, "completed"
        event(job, "Image and face checks complete", 1.)
    except InterruptedError:
        job["status"] = "cancelled"
        event(job, "Analysis cancelled", job["progress"])
    except Exception as exc:
        logger.exception("Combined image/face analysis failed")
        job["status"], job["error"] = "failed", str(exc)
        event(job, str(exc), job["progress"], "error")
