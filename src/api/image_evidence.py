"""Attach independent forensic evidence to still-image results."""
import logging
from src.utils.privacy import safe_error
import time

import cv2
from src.data.forensics import inspect_forensics, overlay, png_url
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)


def attach_image_evidence(job, result, image, measurements=None, jpeg_content=None):
    from src.api.server import check_cancel, event
    from src.models.hybrid import assess_hybrid
    from src.api.multistream import collect_assessment

    check_cancel(job)
    started = time.monotonic()
    event(job, "Measuring image forensic traces", .975)
    try:
        result["forensics"] = inspect_forensics(image, result["file_properties"]["mime_type"])
    except (cv2.error, OSError, ValueError, RuntimeError) as exc:
        logger.warning("Forensic diagnostics unavailable: %s", type(exc).__name__)
        result["forensics"] = {"items": [], "error": "Forensic measurements could not be completed."}
    result["forensics"]["elapsed_seconds"] = time.monotonic() - started
    check_cancel(job)
    preview = image
    if max(image.size) > 640:
        preview = image.copy()
        preview.thumbnail((640, 640))
    optional = []
    if result["options"].get("mvssnet"):
        from src.models.mvssnet import MVSSNet, WEIGHTS_SHA
        from src.utils.device import get_device
        detector = None
        try:
            event(job, "Running optional MVSS-Net", .976)
            detector = MVSSNet(str(get_device()))
            measured = detector.predict(image)
            optional.append(evidence_map(preview, measured["anomaly"], "MVSS-Net",
                                         "Raw score is the maximum mask response in the official protocol.",
                                         score=measured["score"], weights_sha256=WEIGHTS_SHA))
        except (cv2.error, OSError, ValueError, RuntimeError, ImportError) as exc:
            optional.append({"name": "MVSS-Net", "description": safe_error(exc)})
        finally:
            if detector is not None:
                detector.offload()
    if result["options"].get("native_tiles") and (result["options"].get("localizers") is None or "trufor" in result["options"]["localizers"]):
        from src.api.local_edits import _detector
        from src.models.tiled_edits import tiled_map
        detector = None
        try:
            event(job, "Running native-scale TruFor tiles", .977)
            detector = _detector()
            import torch
            tile_side = result["options"].get("tile_side",512)
            overlap = result["options"].get("tile_overlap",128)
            # Below the measured 375x500 CUDA footprint, use smaller probe windows.
            if detector.device.type == "cuda" and torch.cuda.mem_get_info()[0] < 677380096 and tile_side > 256:
                overlap = round(overlap * 256 / tile_side)
                tile_side = 256
                overlap = min(overlap,tile_side-1)
            heat, windows = tiled_map(detector, image, image.size, lambda: check_cancel(job),
                                      tile=tile_side, overlap=overlap,
                                      progress=lambda n,total:event(job,f"TruFor tile {n}/{total}",.977))
            tile_info = evidence_map(preview, heat, "TruFor native tiles",
                                     f"{windows} windows blended at overlaps. The tiled map is experimental.",
                                     tile_side=tile_side, overlap=overlap,
                                     oriented_size=list(image.size), windows=windows)
            if job.get("id"):
                job.setdefault("_localization_arrays", {})["trufor","tiled_anomaly"] = heat
                tile_info["artifact"] = f"/jobs/{job['id']}/maps/trufor/tiled_anomaly"
            optional.append(tile_info)
        except InterruptedError:
            raise
        except (cv2.error, OSError, ValueError, RuntimeError, ImportError) as exc:
            optional.append({"name": "TruFor native tiles", "description": safe_error(exc)})
        finally:
            if detector is not None:
                detector.offload()
    result["forensics"]["optional_models"] = optional
    check_cancel(job)
    result["hybrid_assessment"] = assess_hybrid(result)
    try:
        result["multistream_assessment"] = collect_assessment(
            job, result, image, preview, measurements or {}, jpeg_content)
    except InterruptedError:
        raise
    except (cv2.error, OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        logger.warning("Multi-stream assessment could not be completed: %s", type(exc).__name__)
        result["multistream_assessment"] = {
            "classification": "Inconclusive", "editing_method": "Undetermined",
            "reason": "Multi-stream evidence could not be collected.", "streams": {}, "localizations": {},
        }
    from src.models.localization import release_idle_models
    result["forensics"]["evicted_idle_localizers"] = release_idle_models()
    check_cancel(job)


def evidence_map(preview, signal, name, description, **metrics):
    mask = Image.fromarray(np.rint(np.clip(signal, 0, 1) * 255).astype(np.uint8))
    return {"name": name, "description": description, **metrics,
            "map": png_url(mask.resize(preview.size, Image.Resampling.BILINEAR)),
            "overlay": png_url(overlay(preview, signal))}
