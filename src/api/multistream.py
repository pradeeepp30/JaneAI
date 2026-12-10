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
    from src.api.server import check_cancel, event
    from src.models.localization import run_localizer

    check_cancel(job)
    streams = {"global": global_stream(result),
               "provenance": provenance_stream(result["file_properties"]),
               "srm": unavailable("No validated SRM model is installed.")}
    from src.models.localization import spatial_record
    selected = result["options"].get("localizers")
    maps, localizations, raw_masks = {}, {}, {}

    def add_map(name, measured, signature, description, include_score=False):
        local = summarize(measured["anomaly"], image.size, measured.get("reliability"))
        display = render_localization(preview, local, image.size)
        threshold = result["options"].get("localization_threshold", .5)
        raw_masks[name] = measured["anomaly"] >= threshold
        features = {**local.features}
        if include_score:
            features["image_score"] = measured["score"]
        streams[name] = {**ready(signature, features), "reason": description}
        maps[name] = local
        localizations[name] = {**display, "description": description, **spatial_record(
            name, measured, result["file_properties"], image.size, result["options"].get("localization_threshold", .5))}
        if job.get("id"):
            arrays = job.setdefault("_localization_arrays", {})
            links = {}
            for kind in ("anomaly","reliability"):
                if kind in measured:
                    arrays[name,kind] = measured[kind]
                    links[kind] = f"/jobs/{job['id']}/maps/{name}/{kind}"
            localizations[name]["artifacts"] = links

    import torch
    from src.models.localization import CATALOG

    for name, title in (("trufor", "TruFor"), ("catnet", "CAT-Net v2")):
        check_cancel(job)
        runs = job.setdefault("detector_runs", {})
        run = runs.setdefault(title, detector_record(name, title, CATALOG[name]["architecture"],
                                                     CATALOG[name]["revision"], "localization"))
        if selected is not None and name not in selected:
            run["status"] = "skipped"
            streams[name] = unavailable(f"{title} disabled in scan settings.")
            continue
        if name=="catnet" and jpeg_content is None:
            run["status"] = "not_applicable"
            streams[name] = unavailable("CAT-Net v2 requires original JPEG coefficients.", "unsupported")
            continue
        event(job, f"Collecting independent {title} localization", .978)
        device = str(get_device())

        try:
            if name in measurements:
                measured, digest, device = measurements[name]
                signature = f"trufor-1024-f32-reliable-v1:{digest}:{device}"
            else:
                run.update(status="running_inference", device=device)
                job["phase"] = "running_inference"
                if device.startswith("cuda"):
                    from src.api.runtime import gpu_peaks
                    gpu_peaks(job)
                    torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                retry = False
                try:
                    measured, signature = run_localizer(name,device,image,jpeg_content,lambda:check_cancel(job))
                except torch.cuda.OutOfMemoryError:
                    if not device.startswith("cuda"):
                        raise
                    retry = True
                if retry:
                    torch.cuda.empty_cache()
                    check_cancel(job)
                    device = "cpu"
                    run.update(device=device, fallback=True)
                    measured, signature = run_localizer(name,device,image,jpeg_content,lambda:check_cancel(job))
                if str(get_device()).startswith("cuda"):
                    run.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                run["inference_seconds"] = time.perf_counter()-started
            description = ("Each TruFor anomaly pixel is scaled by the model's reliability at that pixel."
                           if name=="trufor" else "CAT-Net analyzes quantized JPEG coefficients and aligned RGB pixels.")
            started = time.perf_counter()
            add_map(name, measured, signature, description, name=="trufor")
            path = f"/multistream_assessment/localizations/{name}"
            run.update(status="completed",device=device,raw_score=measured.get("score"),
                       preprocessing=localizations[name]["coordinates"],localization_map_ref=path+"/raw_map",
                       reliability_map_ref=path+"/reliability" if "reliability" in measured else None,
                       postprocess_seconds=time.perf_counter()-started)
        except InterruptedError:
            run["status"] = "cancelled"
            raise
        except (OSError, ValueError, RuntimeError, KeyError, ImportError, cv2.error) as exc:
            run.update(status="failed",error=safe_error(exc),localization_map_ref=None,reliability_map_ref=None)
            maps.pop(name, None)
            localizations.pop(name, None)
            streams[name] = unavailable(safe_error(exc))
        finally:
            run["finished_at"] = time.time()

    if "trufor" in maps and "catnet" in maps:
        signature = ":".join(streams[name]["signature"] for name in ("trufor", "catnet"))
        streams["agreement"] = {**ready(f"continuous-overlap-v1:{signature}", {
            "soft_overlap": spatial_agreement(maps["trufor"], maps["catnet"]),
        }), "reason": "Measures spatial overlap of the aligned local responses."}
    else:
        streams["agreement"] = unavailable("Spatial overlap requires both localization maps.")
    assessment = assess(streams, localizations)
    if all(name in localizations for name in ("trufor","catnet")):
        import numpy as np
        from PIL import Image
        from src.data.forensics import png_url
        # Both arrays describe the entire oriented extent. Align binary membership with nearest neighbor.
        trufor = cv2.resize(raw_masks["trufor"].astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST).astype(bool)
        catnet = raw_masks["catnet"]
        if catnet.shape == trufor.shape:
            joint = trufor & catnet
            union = trufor | catnet
            codes = trufor.astype(np.uint8) + 2*catnet.astype(np.uint8)
            assessment["spatial_agreement"] = dict(threshold=result["options"].get("localization_threshold", .5),
                iou=float(joint.sum()/union.sum()) if union.any() else None,
                both_pixels=int(joint.sum()),trufor_only=int((codes==1).sum()),catnet_only=int((codes==2).sum()),
                map=png_url(Image.fromarray(codes*85)),legend={"0":"neither","85":"TruFor","170":"CAT-Net","255":"both"},
                semantics="Experimental threshold agreement in oriented pixels; uncalibrated.")
    return assessment
