"""Measure local detector responses in a common, oriented image coordinate space."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from src.data.forensics import overlay, png_url

PATCHES_PER_AXIS = 8
TOP_PATCHES = 4
REGION_LEVEL = 0.5  # Raw map level for feature extraction and display, not a verdict threshold.


@dataclass
class Localization:
    signal: np.ndarray
    features: dict[str, float]
    regions: list[dict]


def summarize(anomaly: np.ndarray, size: tuple[int, int], reliability: np.ndarray | None = None, *, threshold: float = REGION_LEVEL, regional_reliability: np.ndarray | None = None) -> Localization:
    """Pool the strongest spatial patches and measure contiguous map support."""
    signal = np.asarray(anomaly, dtype=np.float32)
    if signal.ndim != 2 or not signal.size or not np.isfinite(signal).all():
        raise ValueError("Invalid localization map.")
    if signal.min() < 0 or signal.max() > 1 or min(size) < 1:
        raise ValueError("Localization must use the detector's absolute response scale.")
    if reliability is not None:
        support = np.asarray(reliability, dtype=np.float32)
        if (support.shape != signal.shape or not np.isfinite(support).all()
                or support.min() < 0 or support.max() > 1):
            raise ValueError("Reliability map does not match the localization map.")
        signal = signal * support
    height, width = signal.shape
    patches = cv2.resize(signal, (min(PATCHES_PER_AXIS, width), min(PATCHES_PER_AXIS, height)),
                         interpolation=cv2.INTER_AREA).ravel()
    count = min(patches.size, TOP_PATCHES)
    selected = np.partition(patches, patches.size - count)[-count:]
    if not 0 < threshold < 1:
        raise ValueError('Region threshold must be inside (0, 1).')
    binary = (signal >= threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    support_area = int(areas.sum())
    order = np.argsort(-areas, kind="stable")[:8]
    regions = []
    for idx in order:
        x, y, w, h, area = map(int, stats[idx + 1])
        members = labels[y:y+h, x:x+w] == idx+1
        summary = {}
        if regional_reliability is not None:
            summary["mean_reliability"] = float(regional_reliability[y:y+h,x:x+w][members].mean())
        regions.append({**summary, "box": [x * size[0] // width, y * size[1] // height,
                               ((x + w) * size[0] + width - 1) // width,
                               ((y + h) * size[1] + height - 1) // height],
                        "map_pixels": area, "area_fraction": area / signal.size,
                        "mean_response": float(signal[y:y+h, x:x+w][labels[y:y+h, x:x+w] == idx+1].mean())})
    return Localization(signal, {
        "top_patch_mean": float(selected.mean()), "max_response": float(signal.max()),
        "active_area": support_area / signal.size,
        "largest_region": int(areas.max()) / signal.size if support_area else 0.0,
        "region_consistency": float(np.square(areas / support_area).sum()) if support_area else 0.0,
    }, regions)


def spatial_agreement(first: Localization, second: Localization) -> float:
    """Continuous overlap of two maps after alignment to a shared raster."""
    h, w = second.signal.shape
    aligned = cv2.resize(first.signal, (w, h), interpolation=cv2.INTER_LINEAR)
    union = float(np.maximum(aligned, second.signal).sum(dtype=np.float64))
    return float(np.minimum(aligned, second.signal).sum(dtype=np.float64)) / union if union else 0.0


def render_localization(preview: Image.Image, measured: Localization, original_size: tuple[int, int]) -> dict:
    """Encode a bounded preview and retain boxes in original oriented pixels."""
    heat = Image.fromarray(np.rint(measured.signal * 255).astype(np.uint8))
    return {"heatmap": png_url(heat.resize(preview.size, Image.Resampling.BILINEAR)),
            "overlay": png_url(overlay(preview, measured.signal)),
            "original_size": list(original_size), "regions": measured.regions}
