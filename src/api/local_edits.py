"""Serialized-worker local editing check; media and maps stay in memory."""
from __future__ import annotations

import logging
import io
import base64
from functools import lru_cache

import numpy as np
from PIL import Image

from src.models.local_edits import LocalEditDetector, needs_local_review, read_local_profile
from src.utils.device import get_device

logger = logging.getLogger(__name__)
LIMITATION = "Local editing can be missed, especially skin retouching, clothes/background changes, small edits, or recompressed images. These checks do not establish whether an AI tool was used."


@lru_cache(maxsize=1)
def _detector() -> LocalEditDetector:
    from src.models.localization import load_trufor
    return load_trufor(str(get_device()))


def check_local_edits(job: dict, image: Image.Image | None, measurements: dict | None = None, selected=None) -> dict:
    """Return explicit unavailable/error states; never manufacture clean evidence."""
    from src.api.server import check_cancel, event
    if image is None:
        return {"status":"not_run", "message":"Local editing detection currently runs on still images only.", "limitations":LIMITATION}
    if selected is not None:
        return {"status":"not_run", "message":"Custom localization selection. The fitted local ensemble was skipped.", "limitations":LIMITATION}
    detector = None
    try:
        from src.models.edit_ensemble import PROFILE
        if PROFILE.is_file():
            from src.api.advanced_edits import run_advanced_check
            return run_advanced_check(job, image, measurements)
        check_cancel(job)
        event(job,"Checking the full image for localized manipulation traces",.91)
        profile = read_local_profile()
        detector = _detector()
        if any(profile[key] != detector.metadata[key] for key in ("weights_sha256","source_revision")):
            raise ValueError("TruFor release differs from the evaluated local edit profile")
        if profile["label_mapping"] != detector.mapping.summary():
            raise ValueError("TruFor label mapping differs from the evaluated profile")
        result = detector.predict(image, max_side=profile["max_side"])
        if measurements is not None:
            measurements["trufor"] = (result, detector.metadata["weights_sha256"], str(detector.device))
        check_cancel(job)
        def encode_png(value: Image.Image) -> str:
            buffer = io.BytesIO()
            value.save(buffer,format="PNG")
            return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()
        def map_image(values: np.ndarray) -> str:
            # Absolute 0..1 scale, never per-image contrast normalization.
            return encode_png(Image.fromarray(np.rint(values*255).astype(np.uint8),mode="L"))
        preview = image.copy()
        preview.thumbnail(tuple(result["analyzed_size"]),Image.Resampling.LANCZOS)
        flagged = needs_local_review(result["score"],profile["review_threshold"])
        return {"status":"completed", "model":"TruFor", "score":result["score"],
            "review_threshold":profile["review_threshold"], "review_required":flagged,
            "message":"Possible localized editing; inspect the maps and source image." if flagged else "No strong local editing signal. This does not rule out edits.",
            "original":encode_png(preview), "anomaly_map":map_image(result["anomaly"]),
            "reliability_map":map_image(result["reliability"]),
            "original_size":result["original_size"], "analyzed_size":result["analyzed_size"], "resized":result["resized"],
            "label_mapping":detector.mapping.summary(), "profile_id":profile["profile_id"],
            "source_revision":profile["source_revision"], "weights_sha256":profile["weights_sha256"],
            "used_in_ensemble_score":False, "limitations":LIMITATION,
            "benchmark":profile["test"], "license":"Informational and nonprofit use only"}
    except InterruptedError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        logger.error("Local editing check failed: %s", type(exc).__name__)
        event(job,f"Local editing check unavailable: {exc}",.94,"warning")
        return {"status":"error", "message":safe_error(exc), "limitations":LIMITATION,
                "recovery":"Install with python scripts/install_trufor.py and restore config/local_edits.json, or rerun the documented public-data benchmark."}
    finally:
        if detector is not None:
            detector.offload()


def attach_local_evidence(result: dict, evidence: dict) -> None:
    """Apply a review gate without modifying the fitted ensemble probability."""
    result["local_edits"] = evidence
    result.setdefault("warnings",[]).append(LIMITATION)
    if evidence["status"] in {"error","degraded"}:
        reason = "One or more local editing detectors failed; the local assessment is incomplete."
    elif evidence.get("review_required"):
        reason = "Local editing models found possible localized manipulation. Verify the source and editing history; the editing tool cannot be established."
    else:
        return
    result.setdefault("review_reasons",[]).append(reason)
    if evidence["status"] != "completed" or result["verdict"] != "Likely Fake":
        result["verdict"] = "Uncertain"
    result["review_policy_version"] += "+advanced-local-edits-v1" if evidence.get("detectors") else "+local-edits-v1"
