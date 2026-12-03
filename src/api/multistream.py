"""Collect and explain independent streams without mutating the legacy verdict."""
import logging
import time

from src.models.execution import detector_record
from src.utils.privacy import safe_error

import cv2

from src.models.combined import WHOLE_ARCHITECTURES
from src.models.manipulation_regions import render_localization, spatial_agreement, summarize
from src.models.multistream import assess, provenance_stream, ready, unavailable
from src.utils.device import get_device

logger = logging.getLogger(__name__)


def global_stream(result: dict) -> dict:
    metadata = result.get("model_metadata", {})
    scores = {data["architecture"]: result["models"][name] for name, data in metadata.items()
              if name in result["models"] and data["architecture"] in WHOLE_ARCHITECTURES}
    artifact = (result.get("calibration") or {}).get("artifact_id")
    if (result.get("fusion_used") != "combined_vote" or not artifact
            or set(scores) != WHOLE_ARCHITECTURES):
        return unavailable("The fitted whole-image classifier pair did not complete.")
    if any(item.get("fallback") or item.get("device") != str(get_device())
           for item in result.get("detector_telemetry", {}).values()):
        return unavailable("A detector fell back to CPU outside the fitted execution protocol.")
    return ready(f"combined-whole-only-v1:{artifact}:{get_device()}", scores)


def collect_assessment(job, result, image, preview, measurements, jpeg_content):
    from src.api.local_edits import _detector
    from src.api.server import check_cancel, event
    from src.models.catnet import FILES, TILE, STRIDE, run_catnet

    check_cancel(job)
    streams = {"global": global_stream(result),
               "provenance": provenance_stream(result["file_properties"]),
               "srm": unavailable("No validated SRM model is installed.")}
    maps, localizations = {}, {}

    def add_map(name, measured, signature, description, include_score=False):
        local = summarize(measured["anomaly"], image.size, measured.get("reliability"))
        display = render_localization(preview, local, image.size)
        features = {**local.features}
        if include_score:
            features["image_score"] = measured["score"]
        streams[name] = {**ready(signature, features), "reason": description}
        maps[name] = local
        localizations[name] = {**display, "description": description}

    detector = None
    try:
        if "trufor" in measurements:
            measured, digest, device = measurements["trufor"]
        else:
            event(job, "Collecting independent TruFor localization", .978)
            detector = _detector()
            measured = detector.predict(image)
            digest, device = detector.metadata["weights_sha256"], str(detector.device)
        add_map("trufor", measured, f"trufor-1024-f32-reliable-v1:{digest}:{device}",
                "Each TruFor anomaly pixel is scaled by the model's reliability at that pixel.", True)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, cv2.error) as exc:
        logger.warning("TruFor stream unavailable: %s", exc)
        streams["trufor"] = unavailable("TruFor did not return a valid image score and localization map.")
    finally:
        if detector is not None:
            detector.offload()

    check_cancel(job)
    cat = detector_record("catnet", "CAT-Net v2", "CAT-Net v2", "sha256:"+FILES["model.safetensors"], "localization")
    job.setdefault("detector_runs", {})[cat["name"]] = cat
    if jpeg_content is None:
        cat["status"] = "not_applicable"
        streams["catnet"] = unavailable("CAT-Net v2 requires original JPEG coefficients.", "unsupported")
    else:
        event(job, "Tracing native JPEG artifacts with CAT-Net v2", .979)
        try:
            job["phase"] = cat["status"] = "running_inference"
            cat.update(device=str(get_device()), preprocessing={"tile":TILE,"stride":STRIDE,"original_jpeg":True})
            start = time.perf_counter()
            measured, signature = run_catnet(jpeg_content, str(get_device()), lambda: check_cancel(job))
            cat.update(status="completed", inference_seconds=time.perf_counter()-start,
                       localization_map_ref="/multistream_assessment/localizations/catnet/heatmap")
            add_map("catnet", measured, signature,
                    "CAT-Net analyzes quantized JPEG coefficients and aligned RGB pixels.")
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError, KeyError, ImportError, cv2.error) as exc:
            cat.update(status="failed", error=safe_error(exc), localization_map_ref=None)
            logger.warning("CAT-Net stream unavailable: %s", safe_error(exc))
            streams["catnet"] = unavailable(safe_error(exc))

    if "trufor" in maps and "catnet" in maps:
        signature = ":".join(streams[name]["signature"] for name in ("trufor", "catnet"))
        streams["agreement"] = {**ready(f"continuous-overlap-v1:{signature}", {
            "soft_overlap": spatial_agreement(maps["trufor"], maps["catnet"]),
        }), "reason": "Measures spatial overlap of the aligned local responses."}
    else:
        streams["agreement"] = unavailable("Spatial overlap requires both localization maps.")
    return assess(streams, localizations)
