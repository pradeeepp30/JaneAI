"""Image forensic measurements. These diagnostics supply clues, never verdicts."""
from __future__ import annotations

import base64
import io
from collections import Counter

import cv2
import numpy as np
from PIL import Image


def png_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def overlay(base: Image.Image, signal: np.ndarray) -> Image.Image:
    """Alpha-composite a fixed-scale signal in the coordinate space of the preview."""
    mask = Image.fromarray(np.rint(np.clip(signal, 0, 1) * 180).astype(np.uint8))
    return Image.composite(Image.new("RGB", base.size, "#ff5a30"), base.convert("RGB"),
                           mask.resize(base.size, Image.Resampling.BILINEAR))


def block_statistics(gray: np.ndarray, block: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Measure native luma residual MAD and high frequency energy per block."""
    height, width = gray.shape
    shape = ((height + block - 1) // block, (width + block - 1) // block)
    noise, frequency = np.zeros(shape), np.zeros(shape)
    for row, y in enumerate(range(0, height, block)):
        for col, x in enumerate(range(0, width, block)):
            tile = gray[y:y + block, x:x + block]
            residual = tile.astype(np.float32) - cv2.medianBlur(tile, 3)
            noise[row, col] = np.median(np.abs(residual - np.median(residual)))
            center = tile.astype(np.float32) - tile.mean()
            window = np.outer(np.hanning(tile.shape[0]), np.hanning(tile.shape[1]))
            power = np.abs(np.fft.rfft2(center * window)) ** 2
            radius = np.hypot(np.fft.fftfreq(tile.shape[0])[:, None], np.fft.rfftfreq(tile.shape[1]))
            power[:, 1:-1 if tile.shape[1] % 2 == 0 else None] *= 2
            total = power[radius > 0].sum()
            frequency[row, col] = power[radius >= .25].sum() / total if total else 0
    return noise, frequency


def copy_move(gray: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Search reciprocal SIFT descriptor matches with shared translation."""
    height, width = gray.shape
    sift = cv2.SIFT_create(nfeatures=2500)
    points, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) < 3:
        return np.zeros(gray.shape, np.uint8), len(points), 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors, descriptors, k=3)
    best = {}
    for group in matches:
        nearby = [match for match in group if match.queryIdx != match.trainIdx]
        if len(nearby) == 2 and nearby[0].distance < .75 * nearby[1].distance:
            best[nearby[0].queryIdx] = nearby[0].trainIdx
    pairs = []
    for a, b in best.items():
        if a >= b or best.get(b) != a:
            continue
        first, second = sorted((points[a].pt, points[b].pt))
        dx, dy = np.subtract(second, first)
        if np.hypot(dx, dy) >= 24:
            pairs.append((first, second, (round(dx / 8), round(dy / 8))))
    votes = Counter(key for _, _, key in pairs)
    mask = np.zeros((height, width), np.uint8)
    supported = 0
    for first, second, key in pairs:
        if votes[key] < 4:
            continue
        supported += 1
        for point in (first, second):
            cv2.circle(mask, tuple(int(v) for v in point), 8, 255, -1)
    return mask, len(points), supported


def inspect_forensics(image: Image.Image, mime: str | None) -> dict:
    """Analyze oriented original pixels, bounding global feature extraction."""
    gray = np.asarray(image.convert("L"))
    noise, frequency = block_statistics(gray)
    preview = image.copy()
    preview.thumbnail((640, 640))
    items = []

    def measurement(name, description, signal, scale, statistics):
        display = Image.fromarray(np.clip(signal / scale * 255, 0, 255).astype(np.uint8))
        return {"name": name, "description": description, "measurements": statistics,
                "map": png_url(display.resize(preview.size, Image.Resampling.NEAREST))}

    items.append(measurement("Noise residual", "Native 128 px blocks. Texture, focus and denoising can change residual amplitude.",
                             noise, 12, {"Median block MAD (luma levels)": float(np.median(noise)),
                                         "90th percentile MAD (luma levels)": float(np.quantile(noise, .9))}))
    items.append(measurement("Frequency energy", "Native 128 px blocks. Brightness represents energy above 0.25 cycles per pixel.",
                             frequency, 1, {"Median high-frequency fraction": float(np.median(frequency))}))
    size = min(1, 1600 / max(image.size))
    sift_image = gray if size == 1 else cv2.resize(gray, tuple(max(1, round(n * size)) for n in image.size), interpolation=cv2.INTER_AREA)
    mask, keypoints, supported = copy_move(sift_image)
    items.append(measurement("SIFT copy-move", "Marks both ends of consistent translations. Repeating patterns can produce the same matches.",
                             mask, 255, {"Keypoints": keypoints, "Translation-consistent pairs": supported,
                                         "Analyzed width": sift_image.shape[1], "Analyzed height": sift_image.shape[0]}))
    if mime == "image/jpeg":
        # Single recompression at the original raster size. Work in luma to limit RAM.
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            error = cv2.absdiff(gray, np.asarray(compressed.convert("L")))
        items.append(measurement("JPEG error level", "Original raster versus quality-90 recompression. Edges and compression history influence this map.",
                                 error, 24, {"Mean absolute luma error": float(error.mean()), "Recompression quality": 90}))
    return {"original_size": list(image.size), "items": items,
            "jpeg_error_level_available": mime == "image/jpeg"}
