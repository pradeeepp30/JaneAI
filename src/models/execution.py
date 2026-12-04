"""Shared execution contract for the registered global and facial classifiers."""
from __future__ import annotations

import time
from dataclasses import asdict
from typing import Callable, Protocol, Sequence

import numpy as np
from PIL import Image

import torch

from src.models.registry import ModelSpec, resolve_project_path, is_valid_local_checkpoint
from src.utils.labels import LabelMapping
from src.utils.privacy import safe_error


class ClassifierAdapter(Protocol):
    """The worker consumes this interface. Each adapter owns its released image transform."""
    spec: ModelSpec
    device: torch.device
    checkpoint_revision: str | None

    @property
    def is_loaded(self) -> bool: ...
    @property
    def processor(self): ...
    @property
    def label_mapping(self) -> LabelMapping: ...
    def load(self) -> None: ...
    def predict_proba(self, images: Sequence[Image.Image], batch_size: int,
                      progress_callback: Callable | None) -> np.ndarray: ...
    def offload(self) -> None: ...


def specialization(spec: ModelSpec) -> str:
    return "generation" if spec.architecture in {"bfree", "dda", "community_forensics"} else "facial"


def record(spec: ModelSpec) -> dict:
    return detector_record(spec.source, spec.name, spec.architecture, spec.revision, specialization(spec))


def detector_record(source, name, architecture, revision, task):
    return dict(model_id=source, name=name, architecture=architecture,
                checkpoint_revision=revision, specialization=task,
                predicted_class=None, raw_score=None, calibrated_probability=None,
                class_label_mapping=None, preprocessing=None, inference_seconds=None, load_seconds=None,
                device=None, status="queued", localization_map_ref=None, reliability_map_ref=None,
                error=None, cache_hit=None, fallback=False)


def exhausted(error):
    while error is not None:
        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
        error = error.__cause__
    return False


def execute(wrapper: ClassifierAdapter, targets, job, progress, check_cancel, cache=None):
    """Preserve the released processor and labels. Always restore the configured device."""
    entry = job.setdefault("detector_runs", {}).setdefault(wrapper.spec.name, record(wrapper.spec))
    from src.api.runtime import trim_cache, gpu_peaks
    from src.models.checkpoints import inventory

    preferred = wrapper.device
    try:
        if wrapper.spec.is_local and not is_valid_local_checkpoint(resolve_project_path(wrapper.spec.source)):
            raise ValueError("Required local checkpoint files are missing.")
        if cache is not None:
            reserve = 0 if wrapper.is_loaded else inventory(wrapper.spec).get("weight_bytes") or 0
            trim_cache(cache, keep=wrapper, reserve=reserve)
        entry["cache_hit"] = wrapper.is_loaded
        if preferred.type == "cuda":
            gpu_peaks(job)
            torch.cuda.reset_peak_memory_stats(preferred)
        for device in ([preferred, torch.device("cpu")] if preferred.type == "cuda" else [preferred]):
            check_cancel(job)
            wrapper.device = device
            entry.update(status="loading_model", device=str(device))
            job["phase"] = "loading_model"
            started = time.perf_counter()
            try:
                wrapper.load()
                entry["checkpoint_revision"] = wrapper.checkpoint_revision
                entry["load_seconds"] = time.perf_counter() - started
                proc = wrapper.processor
                entry["preprocessing"] = {"processor": type(proc).__name__,
                    "settings": proc.to_dict() if hasattr(proc, "to_dict") else str(proc.transform),
                    "input_sizes": [list(image.size) for image in targets]}
                entry["class_label_mapping"] = asdict(wrapper.label_mapping)
                job["phase"] = entry["status"] = "running_inference"
                started = time.perf_counter()
                values = wrapper.predict_proba(targets, batch_size=1, progress_callback=progress).tolist()
                entry["inference_seconds"] = time.perf_counter() - started
                entry["region_scores"] = values
                if len(values) == 1:
                    entry["raw_score"] = values[0]
                entry["status"] = "completed"
                return values
            except RuntimeError as exc:
                if device.type != "cuda" or not exhausted(exc):
                    raise
            finally:
                if device.type == "cuda":
                    entry.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            wrapper.offload()
            torch.cuda.empty_cache()
            entry["fallback"] = True
    except InterruptedError:
        entry["status"] = "cancelled"
        raise
    except Exception as exc:
        entry.update(status="failed", error=safe_error(exc))
        raise
    finally:
        entry['finished_at'] = time.time()
        wrapper.offload()
        wrapper.device = preferred
        if cache is not None:
            trim_cache(cache)


def finish_records(job, result, specs):
    runs = job.setdefault("detector_runs", {})
    errors = {item["model"]: item["error"] for item in result["errors"]}
    calibrated = (result.get("calibration") or {}).get("calibrated_probabilities", {})
    for spec in specs:
        if spec.name not in result["options"]["models"]:
            continue
        row = runs.setdefault(spec.name, record(spec))
        if spec.name in result["models"]:
            score = result["models"][spec.name]
            row.update(raw_score=score, predicted_class="fake" if score >= .5 else "real",
                       calibrated_probability=calibrated.get(spec.name))
        elif row["status"] == "queued":
            row.update(status="failed" if spec.name in errors else "not_applicable",
                       error=errors.get(spec.name))
    result["detector_results"] = list(runs.values())
