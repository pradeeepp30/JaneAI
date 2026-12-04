"""Spatial evidence contract shared by the learned manipulation localizers."""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.data.forensics import png_url
from src.models.manipulation_regions import summarize
from src.models.catnet import FILES, REVISION, tile_starts
from src.models.registry import PROJECT_ROOT

TRUFOR_DIGEST = "7bcbcd31fc896f60cac56654cdf1d739a3aefb72b29fd583939d9cc6b0d92b4e"
CATALOG = {
    "trufor": dict(architecture="Noiseprint++ / SegFormer B2", revision="ae54475df6f41a491d7615100feb19263dec13f7",
                   digest=TRUFOR_DIGEST, formats=["JPEG", "PNG", "WEBP", "BMP"], outputs=["anomaly", "reliability", "image_score"],
                   repository="https://github.com/grip-unina/TruFor", license="Informational / nonprofit"),
    "catnet": dict(architecture="CAT-Net v2 RGB/DCT", revision=REVISION, digest=FILES["model.safetensors"],
                   formats=["JPEG"], outputs=["anomaly"], repository="https://github.com/mjkwon2021/CAT-Net",
                   license="Apache-2.0 code / CC BY 4.0 weights; upstream component notices apply"),
}


def load_trufor(device):
    """Verify the manifest pin before the existing loader checks the tensor bytes."""
    import json
    from src.models.local_edits import LocalEditDetector
    manifest = json.loads((PROJECT_ROOT / "checkpoints/trufor/config.json").read_text())
    if manifest.get("weights_sha256") != TRUFOR_DIGEST or manifest.get("source_revision") != CATALOG["trufor"]["revision"]:
        raise ValueError("TruFor installation differs from its release manifest.")
    return LocalEditDetector(device)


def inventory():
    entries = []
    for name, spec in CATALOG.items():
        files = ["config.json", "model.safetensors"] if name == "trufor" else FILES
        present = all((PROJECT_ROOT / "checkpoints" / name / file).is_file() for file in files)
        entries.append(dict(id=name, category="manipulation_localization", files_present=present, **spec))
    return entries


def map_png(values):
    """Lossless PNG encoding of a fixed-scale 16-bit display raster."""
    raster = np.rint(values * 65535).astype(np.uint16)
    return png_url(Image.fromarray(raster))


def spatial_record(name, measured, properties, display_size, threshold):
    """Describe the encoded-to-display transform and the unweighted model output."""
    anomaly = measured["anomaly"]
    reliability = measured.get("reliability")
    if reliability is not None:
        if reliability.shape != anomaly.shape or not np.isfinite(reliability).all() or reliability.min()<0 or reliability.max()>1:
            raise ValueError("Invalid reliability raster")
    raw = summarize(anomaly, display_size, threshold=threshold, regional_reliability=reliability)
    encoded = [properties["width"], properties["height"]]
    coords = dict(encoded_size=encoded, exif_orientation=int((properties.get("exif") or {}).get("orientation") or 1),
                  display_size=list(display_size), output_size=list(anomaly.shape[::-1]),
                  axis_order="xy", box_convention="half-open, oriented display pixels")
    if name == "catnet":
        width, height = (max(64, (v+7)//8*8) for v in encoded)
        coords.update(model_input_space="encoded JPEG padded on right and bottom", padded_size=[width,height],
                      tile_origins_x=tile_starts(width), tile_origins_y=tile_starts(height), tile_max_side=512, windows=measured.get("windows"),
                      reconstruction="bilinear logits then softmax; tapered overlap; unpad then EXIF transpose")
    else:
        coords.update(model_input_space="oriented RGB", input_size=measured["analyzed_size"],
                      reconstruction="full frame, Lanczos thumbnail up to 1024; display scales to original extent")
    return dict(detector=name, semantics="learned manipulation response", coordinates=coords,
                raw_map=map_png(anomaly), reliability=map_png(reliability) if reliability is not None else None,
                jpeg_coefficients=measured.get("jpeg_coefficients"), image_score=measured.get("score"), threshold=threshold, raw_regions=raw.regions,
                scale="linear 0..65535 PNG, representing model response 0..1")

def run_localizer(name, device, image, jpeg_content, check_cancel):
    """Execute one approved localizer on the worker and leave its weights on CPU."""
    check_cancel()
    if name == "catnet":
        from src.models.catnet import run_catnet
        if jpeg_content is None:
            raise ValueError("CAT-Net requires the original JPEG bytes.")
        return run_catnet(jpeg_content, device, check_cancel)
    if name != "trufor":
        raise ValueError("Unknown localization model")
    from src.api.local_edits import _detector
    from src.utils.device import get_device
    detector = _detector() if device == str(get_device()) else load_trufor(device)
    try:
        measured = detector.predict(image)
        return measured, f"trufor-1024-f32-reliable-v1:{detector.metadata['weights_sha256']}:{device}"
    finally:
        detector.offload()


def release_idle_models():
    """Drop CPU-side localizer caches at a job boundary under host memory pressure."""
    import os
    import psutil
    from src.models.catnet import load_catnet
    from src.api.local_edits import _detector
    from src.api.advanced_edits import advanced_detector
    reserve = max(0, int(os.getenv("JANE_HOST_RESERVE_MIB", "1024"))) * 1024 ** 2
    if psutil.virtual_memory().available < reserve:
        load_catnet.cache_clear()
        _detector.cache_clear()
        advanced_detector.cache_clear()
        return True
    return False
