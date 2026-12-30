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
from PIL import Image

from src.data.faces import FaceDetector
from src.api.provenance import inspect_original
from src.data.video import extract_sampled_frames_from_bytes
from src.models.calibration import apply_calibration
from src.models.combined import FACE_ARCHITECTURES, WHOLE_ARCHITECTURES, apply_combined, read_combined
from src.models.fusion import classify_verdict
from src.models.registry import load_app_config
from src.api.runtime import WorkerClassifier
from src.models.execution import execute, finish_records
from src.utils.privacy import safe_error
from src.models.assessment import dimensions
if TYPE_CHECKING:
    from src.api.server import Options
logger = logging.getLogger(__name__)


def run_combined_analysis(job: dict, content: bytes, suffix: str, options: Options) -> None:
    from src.api.server import (IMAGES, VIDEOS, check_cancel, current_calibration, encode_image,
                                event, lock, wrappers)
    started = time.monotonic()
    try:
        job["status"] = "running"
        job["phase"] = "validating"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        artifact = read_combined(allow_missing=True)
        cfg = load_app_config()
        check_cancel(job)
        event(job, "Decoding input for whole-image and face checks", .03)
        quantization = None
        file_properties = None
        local_input = None
        jpeg_content = None
        if suffix in IMAGES:
            with Image.open(io.BytesIO(content)) as image:
                file_properties, oriented = inspect_original(content, image, job)
                quantization = file_properties["jpeg_quantization_mean"]
            frames = [oriented]
            if options.scan_mode != "quick":
                local_input = oriented
                if max(oriented.size) > 1600:
                    frames = [oriented.copy()]
                if file_properties["mime_type"] == "image/jpeg":
                    jpeg_content = content
            event(job, "Inspected original metadata, fingerprints and Content Credentials", .04)
            timestamps, frame_indices, duration = [0.], [0], None
        else:
            sampled = extract_sampled_frames_from_bytes(content, suffix=suffix, num_frames=options.frames,
                max_file_size_mb=cfg.video.max_file_size_mb, max_duration_sec=cfg.video.max_duration_sec)
            frames, timestamps, frame_indices, duration = sampled.frames, sampled.timestamps_sec, sampled.frame_indices, sampled.duration_sec
        content = b""
        detector = None if options.scan_mode == "quick" else FaceDetector(**asdict(cfg.face_detection))
        faces, face_frames = [], []
        quick = options.scan_mode == "quick"
        for i, frame in enumerate(frames):
            check_cancel(job)
            if max(frame.size) > 1600:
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
            if spec.name in artifact.get("unavailable_models", []):
                errors.append({"model": spec.name, "error": "Missing or incompatible fitted checkpoint.", "replacements": []})
                continue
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
                    wrapper = WorkerClassifier(spec)
                    wrappers[spec.name] = wrapper
                def progress(done, total):
                    check_cancel(job)
                    event(job, f"{spec.name}: analyzed {done}/{total} regions", .22 + .6*(index+done/total)/max(1,len(specs)))
                started_model = time.monotonic()
                if isinstance(wrapper, WorkerClassifier):
                    wrapper.cancel_check = lambda: check_cancel(job)
                    wrapper.fallback_cache = wrappers
                try:
                    values = execute(wrapper, targets, job, progress, check_cancel, wrappers)
                finally:
                    if isinstance(wrapper, WorkerClassifier):
                        wrapper.cancel_check = None
                        wrapper.fallback_cache = None
                active[spec.name] = wrapper
                entry = job["detector_runs"][spec.name]
                telemetry[spec.name] = {"device": entry["device"], "seconds": time.monotonic() - started_model,
                    "peak_bytes": entry.get("peak_allocated_bytes"), "fallback": entry["fallback"]}
                (global_scores if whole else face_scores)[spec.name] = values
            except InterruptedError:
                raise
            except Exception as exc:
                errors.append({"model": spec.name, "error": safe_error(exc), "replacements": list(spec.replacements)})
                event(job, f"{spec.name}: {exc}", job["progress"], "warning")

        if not global_scores and not face_scores:
            raise ValueError("No selected combined-ensemble detector returned predictions")
        job["phase"] = "aggregating_results"
        evidence, crops, frame_results, frame_details = [], [], [], []
        frame_predictions = []
        face_artifact = current_calibration()[0] if face_scores else None
        for i, frame in enumerate(frames):
            check_cancel(job)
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
        quality_reason_start = len(reasons)
        if any(min(frame.size) < artifact["minimum_image_side"] for frame in frames):reasons.append("An input image is too small for the evaluated whole-image crop protocol.")
        if quantization is not None and artifact.get("maximum_jpeg_quantization") is not None and quantization > artifact["maximum_jpeg_quantization"] + 1e-6:
            reasons.append("JPEG compression is stronger than in the mixed-task fitting inputs; this quality requires review.")
        if any(np.asarray(frame.resize((64,64)), dtype=float).std(axis=(0,1)).max() < 2 for frame in frames):
            reasons.append("The image is almost uniform; there is insufficient visual detail for a reliable assessment.")
        # Record image quality independently from later facial/local review decisions.
        image_quality_issue = len(reasons) > quality_reason_start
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
            "input_scope": {"whole_image_checks": True, "missing_tasks": sorted({artifact["models"][name]["scope"] for name in missing}), "quality_issue": image_quality_issue, "detected_faces": len(faces), "jpeg_quantization_mean": quantization,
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
        check_cancel(job)
        if quick:
            result["local_edits"] = {"status": "not_run", "message": "Local detection is skipped in Quick Scan.",
                                     "limitations": "Run Deep Scan to collect local manipulation evidence."}
        else:
            attach_local_evidence(result, check_local_edits(job, local_input, measurements, options.localizers))
        check_cancel(job)
        if file_properties is not None and not quick:
            from src.api.image_evidence import attach_image_evidence
            attach_image_evidence(job, result, local_input, measurements, jpeg_content)
            check_cancel(job)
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
            job["crops"], job["result"], job["status"] = crops, result, "completed"
        event(job, "Image and face checks complete", 1.)
    except InterruptedError:
        job["status"] = "cancelled"
        event(job, "Analysis cancelled", job["progress"])
    except Exception as exc:
        logger.error("Combined image/face analysis failed: %s", safe_error(exc))
        job["status"], job["error"] = "failed", safe_error(exc)
        event(job, safe_error(exc), job["progress"], "error")
